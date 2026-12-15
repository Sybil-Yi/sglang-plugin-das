from __future__ import annotations

import importlib.util
import logging
import os


logger = logging.getLogger(__name__)
M_SIZES = (256, 512, 1024, 2048, 4096, 8192, 16384)

# Process-wide GemmAllReduce registry: (device, m, n, k, variant) -> [op, refcount].
# The target model and the NEXTN draft model each build their own manager, and their
# row projections very often share the same (m, n, k). Without sharing, the second
# construction hits boltops' _CONSTRUCTED de-duplication branch
# (boltops/dist/gemm_allreduce.py:158-163), which calls env.disable_cache() and
# recompiles from scratch without writing the artifact back to the on-disk cache --
# measured 13.7 min for 12 shapes on this machine. Sharing turns it into a lookup.
_SHARED_OPERATORS: dict[tuple, list] = {}


def _release_shared(key):
    entry = _SHARED_OPERATORS.get(key)
    if entry is None:
        return
    entry[1] -= 1
    if entry[1] <= 0:
        _SHARED_OPERATORS.pop(key, None)
        entry[0].close()


def _has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError):
        return False


def _same_node(ranks, world_size):
    import torch
    import torch.distributed as dist

    local_size = int(os.environ.get("LOCAL_WORLD_SIZE") or torch.cuda.device_count())
    if local_size < world_size:
        return False
    global_rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", global_rank % local_size))
    start = global_rank - local_rank
    return all(start <= rank < start + local_size for rank in ranks)


class BoltOpsGemmAllReduceManager:
    def __init__(self):
        self._operators = {}
        self._layers = []
        self._device = None

    @classmethod
    def create(cls, model):
        manager = cls()
        manager._initialize(model)
        return manager

    def _initialize(self, model):
        import torch
        import torch.distributed as dist
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.layer_boundary.stage import StageBoundary
        from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        group = parallel.tp_group
        cpu_group = getattr(group, "cpu_group", None)
        device_group = getattr(group, "device_group", None)
        if cpu_group is None or device_group is None:
            raise RuntimeError("BoltOPs requires TP CPU and device process groups")
        m_sizes = M_SIZES
        candidates = []
        reason = None
        if group.world_size not in (2, 4, 8) or not _same_node(group.ranks, group.world_size):
            reason = "TP group must be single-node and have 2, 4, or 8 ranks"
        elif (
            dist.get_backend(cpu_group) != "gloo"
            or dist.get_backend(device_group) != "nccl"
            or list(dist.get_process_group_ranks(cpu_group)) != list(group.ranks)
            or list(dist.get_process_group_ranks(device_group)) != list(group.ranks)
        ):
            reason = "TP CPU/device group member order differs"
        else:
            for name, parent in model.named_modules():
                mlp = getattr(parent, "mlp", None)
                boundary = getattr(parent, "ffn_boundary", None)
                targets = []
                if isinstance(mlp, Qwen2MoeMLP) and isinstance(boundary, StageBoundary):
                    targets.append(("mlp.down_proj", getattr(mlp, "down_proj", None), "tp"))
                if isinstance(parent, Qwen3_5AttentionDecoderLayer) and isinstance(getattr(parent, "attn_boundary", None), StageBoundary):
                    targets.append(("o_proj", getattr(parent, "o_proj", None), "attn_tp"))
                for suffix, layer, parallel_group in targets:
                    if not isinstance(layer, RowParallelLinear):
                        continue
                    weight = getattr(layer, "weight", None)
                    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                        continue
                    n, k = map(int, weight.shape)
                    if (
                        layer.reduce_results
                        or not layer.input_is_parallel
                        or layer.use_dp_attention_reduce
                        or layer.use_decode_attn_tp
                        or layer.quant_config is not None
                        or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
                        or layer.bias is not None
                        or layer.skip_bias_add
                        or layer.parallel_group != parallel_group
                        or getattr(layer.tp_group, "ranks", None) != group.ranks
                        or weight.dtype != torch.bfloat16
                        or not weight.is_contiguous()
                        or n <= 0
                        or n % 256
                        or k < 64
                        or k % 64
                    ):
                        continue
                    for m in m_sizes:
                        if (m // 256) * (n // 256) % group.world_size:
                            continue
                        candidates.append((f"{name}.{suffix}", m, n, k, "bf16_nk", layer))

        entries = sorted((name, m_, n, k, variant) for name, m_, n, k, variant, _ in candidates)
        unique = sorted({(m_, n, k, variant) for _, m_, n, k, variant in entries})
        if reason is None and candidates:
            if not all(_has_module(name) for name in ("boltops.dist", "tilelang.distributed.backends.ipc")):
                reason = "BoltOPs distributed API or TileLang IPC support is unavailable"

        gathered = [None] * group.world_size
        dist.all_gather_object(gathered, (entries, reason, m_sizes), group=cpu_group)
        if any(item != gathered[0] for item in gathered):
            raise RuntimeError(f"BoltOPs candidate or support mismatch across TP ranks: {gathered}")
        if reason is not None:
            logger.info("BoltOPs GEMM AllReduce disabled on TP rank %s: %s", get_parallel().tp_rank, reason)
            return
        if not candidates:
            logger.info("BoltOPs GEMM AllReduce: no supported row projection for selected M=%s and TP=%s", m_sizes, group.world_size)
            return

        from boltops.dist import GemmAllReduce

        device = torch.cuda.current_device()
        self._device = device
        acquired = []
        reused = 0
        try:
            for m_, n, k, variant in unique:
                key = (device, m_, n, k, variant)
                entry = _SHARED_OPERATORS.get(key)
                if entry is None:
                    entry = [GemmAllReduce(
                        m_, n, k, group=cpu_group, rccl_group=device_group,
                        device=device, variant=variant,
                    ), 0]
                    _SHARED_OPERATORS[key] = entry
                else:
                    reused += 1
                entry[1] += 1
                acquired.append(key)
                self._operators[(m_, n, k, variant)] = entry[0]
        except BaseException:
            for key in reversed(acquired):
                _release_shared(key)
            self._operators.clear()
            self._device = None
            raise
        for name, m_, n, k, variant, layer in candidates:
            ops = getattr(layer, "_boltops_gemm_allreduce_ops", None)
            if ops is None:
                ops = {}
                layer._boltops_gemm_allreduce_ops = ops
                self._layers.append(layer)
            ops[m_] = (self._operators[(m_, n, k, variant)], (m_, n, k, variant))
        logger.info(
            "BoltOPs GEMM AllReduce prebuilt %s shape(s) for %s row projections on TP rank %s; prebuilt M=%s",
            len(unique), len(candidates), parallel.tp_rank, sorted({item[0] for item in unique}),
        )
        if reused:
            logger.info(
                "BoltOPs GEMM AllReduce reused %s/%s shape(s) from the process registry on TP rank %s",
                reused, len(unique), parallel.tp_rank,
            )

    def close(self):
        for layer in self._layers:
            layer._boltops_gemm_allreduce_ops = None
        self._layers.clear()
        for m_, n, k, variant in reversed(list(self._operators)):
            _release_shared((self._device, m_, n, k, variant))
        self._operators.clear()
        self._device = None

    @property
    def has_operators(self):
        return bool(self._operators)
