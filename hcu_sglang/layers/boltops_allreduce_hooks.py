from __future__ import annotations

import contextvars
import logging
import os
from collections import Counter
from dataclasses import dataclass

from hcu_sglang.utils.detection import is_hcu

from .boltops_gemm_allreduce_manager import OPERATIONS

logger = logging.getLogger(__name__)
ENV_NAME = "SGLANG_ENABLE_BOLTOPS_GEMM_ALLREDUCE"
_ACTIVE_EXITS = contextvars.ContextVar("boltops_gemm_allreduce_ffn_exits", default=())
_ACTIVE_ATTENTION = contextvars.ContextVar("boltops_gemm_allreduce_attention", default=None)
_EXIT_BATCHES = {}
_PENDING_FINISH = {}
_PYTHON_HITS = Counter()
_FFN_FINISH_HITS = 0


@dataclass
class _ExitState:
    exit: object
    batch: object
    fused: object = None


@dataclass
class _AttentionState:
    layer: object
    batch: object
    fused: object = None


def enabled():
    value = os.environ.get(ENV_NAME, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{ENV_NAME} must be 0 or 1, got {value!r}")
    return value == "1"


def around_model_initialize(original, runner, *args, **kwargs):
    result = original(runner, *args, **kwargs)
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    active = enabled()
    group = get_parallel().tp_group
    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, active, group=group.cpu_group)
    if any(value != active for value in gathered):
        raise RuntimeError(f"{ENV_NAME} differs across TP ranks: {gathered}")
    logger.info("BoltOPs GEMM AllReduce switch: enabled=%s TP rank=%s", active, get_parallel().tp_rank)
    if active:
        from .boltops_gemm_allreduce_manager import BoltOpsGemmAllReduceManager

        runner.boltops_gemm_allreduce_manager = BoltOpsGemmAllReduceManager.create(runner.model)
    return result


def around_ffn_exit_init(original, exit_, boundary, forward_batch, *args, **kwargs):
    result = original(exit_, boundary, forward_batch, *args, **kwargs)
    _EXIT_BATCHES[id(exit_)] = forward_batch
    return result


def around_ffn_exit_enter(original, exit_, *args, **kwargs):
    result = original(exit_, *args, **kwargs)
    batch = _EXIT_BATCHES.get(id(exit_))
    if batch is not None:
        _ACTIVE_EXITS.set((*_ACTIVE_EXITS.get(), _ExitState(exit_, batch)))
    return result


def around_ffn_exit_exit(original, exit_, *args, **kwargs):
    completed = False
    try:
        result = original(exit_, *args, **kwargs)
        completed = True
        return result
    finally:
        stack = _ACTIVE_EXITS.get()
        if stack and stack[-1].exit is exit_:
            _ACTIVE_EXITS.set(stack[:-1])
            if completed and (not args or args[0] is None):
                _PENDING_FINISH[id(exit_)] = stack[-1]
        _EXIT_BATCHES.pop(id(exit_), None)


def around_ffn_exit_finish(original, exit_, hidden_states, *args, **kwargs):
    global _FFN_FINISH_HITS
    stack = _ACTIVE_EXITS.get()
    state = _PENDING_FINISH.pop(id(exit_), None)
    if state is None and stack and stack[-1].exit is exit_:
        state = stack[-1]
    if state is None or state.fused is not hidden_states:
        return original(exit_, hidden_states, *args, **kwargs)
    state.fused = None
    _FFN_FINISH_HITS += 1
    if _FFN_FINISH_HITS == 1:
        logger.info("BoltOPs GEMM AllReduce first FFN finish with already_reduced=True")
    return exit_.boundary.complete_now(
        hidden_states, exit_._stream, state.batch, already_reduced=True
    )


def _attention_projection(layer):
    projection = getattr(layer, "o_proj", None)
    if projection is not None:
        return projection
    return getattr(getattr(layer, "self_attn", None), "o_proj", None)


def around_attention_forward(original, layer, *args, **kwargs):
    if not getattr(_attention_projection(layer), "_boltops_gemm_allreduce_ops", None):
        return original(layer, *args, **kwargs)
    batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
    if batch is None:
        return original(layer, *args, **kwargs)
    token = _ACTIVE_ATTENTION.set(_AttentionState(layer, batch))
    try:
        return original(layer, *args, **kwargs)
    finally:
        _ACTIVE_ATTENTION.reset(token)


def around_attention_finish(original, boundary, hidden_states, forward_batch, *args, **kwargs):
    state = _ACTIVE_ATTENTION.get()
    if (
        state is None
        or state.layer.attn_boundary is not boundary
        or state.batch is not forward_batch
        or state.fused is not hidden_states
    ):
        return original(boundary, hidden_states, forward_batch, *args, **kwargs)
    from sglang.srt.layers.layer_boundary.residual.batch import stream_of

    produced = boundary.plan.path_for(forward_batch).output
    state.fused = None
    return stream_of(forward_batch).record(hidden_states, produced.update)


def _operator_for(layer, input_):
    ops = getattr(layer, "_boltops_gemm_allreduce_ops", None)
    if ops is None:
        return None
    return ops.get(input_.shape[0])


def _eligible_common(layer, input_, skip_all_reduce, output_tensor, shape):
    import torch
    from sglang.srt.runtime_context import get_exec, get_forward, get_lora, get_parallel

    if skip_all_reduce or output_tensor is not None or get_forward().sp_active:
        return False
    if get_lora().enable_lora or get_exec().comm.enable_quant_communications:
        return False
    if layer.reduce_results or layer.use_dp_attention_reduce or layer.use_decode_attn_tp:
        return False
    if not layer.input_is_parallel or layer.bias is not None or layer.skip_bias_add:
        return False
    parallel = get_parallel()
    if layer.tp_group.ranks != parallel.tp_group.ranks:
        return False
    if not isinstance(input_, torch.Tensor) or input_.ndim != 2 or not input_.is_contiguous():
        return False
    m, _, k, _ = shape
    return input_.shape == (m, k)


def _eligible_ffn(state):
    from sglang.srt.layers.layer_boundary.layout import SumGroup

    if state.fused is not None:
        return False
    steps = state.exit.boundary.plan.path_for(state.batch)
    if (
        state.exit.defer_moe_finalize
        or steps.output.group is not SumGroup.TP
        or steps.output_move_completes_sum
        or steps.returns_over_dp
        or steps.exit.sum_left_to_next_input is not None
    ):
        return False
    return True


def _eligible_attention(layer, state):
    from sglang.srt.layers.layer_boundary.layout import SumGroup
    from sglang.srt.runtime_context import get_parallel

    if state.fused is not None or _attention_projection(state.layer) is not layer:
        return False
    parallel = get_parallel()
    if parallel.attn_dp_enabled or layer.parallel_group != "attn_tp":
        return False
    boundary = state.layer.attn_boundary
    produced = boundary.plan.path_for(state.batch).output
    return (
        boundary.plan.finishes_directly
        and produced.always_partial
        and produced.group is SumGroup.ATTN_TP
        and not produced.layout.sharded
        and produced.transform is None
        and produced.update.is_plain_add
    )


def around_row_forward(original, layer, *args, **kwargs):
    stack = _ACTIVE_EXITS.get()
    attention = _ACTIVE_ATTENTION.get()
    if (not stack and attention is None) or not args or len(args) > 4:
        return original(layer, *args, **kwargs)
    if any(name in kwargs for name in (
        "use_fused_silu_mul_quant", "use_fused_silu_mul_fp8_quant",
        "swiglu_limit",
    )):
        return original(layer, *args, **kwargs)
    input_quant_args = kwargs.get("input_quant_args")
    if input_quant_args is None and "input_quant_args" in kwargs:
        return original(layer, *args, **kwargs)
    input_ = args[0]
    import torch

    if not isinstance(input_, torch.Tensor) or input_.ndim != 2:
        return original(layer, *args, **kwargs)
    entry = _operator_for(layer, input_)
    if entry is None:
        return original(layer, *args, **kwargs)
    op, shape = entry
    skip_all_reduce = kwargs.get("skip_all_reduce", args[1] if len(args) > 1 else False)
    output_tensor = kwargs.get("output_tensor", args[3] if len(args) > 3 else None)
    operation = OPERATIONS.get(shape[-1])
    if operation is None or not _eligible_common(layer, input_, skip_all_reduce, output_tensor, shape):
        return original(layer, *args, **kwargs)
    if (
        stack and operation.can_run(layer, input_, shape, stack[-1].batch, input_quant_args)
        and _eligible_ffn(stack[-1])
    ):
        state = stack[-1]
        role = "mlp_down"
    elif (
        attention is not None and operation.can_run(layer, input_, shape, attention.batch, input_quant_args)
        and _eligible_attention(layer, attention)
    ):
        state = attention
        role = "attention_o"
    else:
        return original(layer, *args, **kwargs)
    output = operation.run(op, layer, input_, shape, input_quant_args).clone()

    key = (role, *shape, torch.cuda.is_current_stream_capturing() if output.is_cuda else False)
    _PYTHON_HITS[key] += 1
    if _PYTHON_HITS[key] == 1:
        logger.info("BoltOPs GEMM AllReduce first Python invocation: role=%s shape=%s capture=%s", role, shape, key[-1])
    state.fused = output
    return output, None


def around_release_host_resources(original, scheduler, *args, **kwargs):
    import torch

    try:
        return original(scheduler, *args, **kwargs)
    finally:
        workers = [getattr(scheduler, "tp_worker", None), getattr(scheduler, "draft_worker", None)]
        seen = set()
        for worker in workers:
            runners = getattr(worker, "model_runner_list", None) or [getattr(worker, "model_runner", None)]
            for runner in runners:
                if runner is None:
                    continue
                if id(runner) in seen:
                    continue
                seen.add(id(runner))
                manager = getattr(runner, "boltops_gemm_allreduce_manager", None)
                if manager is None or not manager.has_operators:
                    continue
                for name in ("prefill_cuda_graph_runner", "decode_cuda_graph_runner"):
                    backend = getattr(getattr(runner, name, None), "backend", None)
                    if backend is not None:
                        backend.cleanup()
                torch.cuda.synchronize()
                manager.close()
        logger.info("BoltOPs GEMM AllReduce Python invocation counts (Graph replay excluded): %s", dict(_PYTHON_HITS))
        logger.info("BoltOPs GEMM AllReduce FFN finish Python count (Graph replay excluded): %s", _FFN_FINISH_HITS)


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.initialize",
        around_model_initialize, HookType.AROUND,
    )
    if not enabled():
        return
    for operation in OPERATIONS.values():
        HookRegistry.register(operation.ATTENTION_FORWARD, around_attention_forward, HookType.AROUND)
    for target, around in (
        ("sglang.srt.layers.layer_boundary.stage.StageBoundary.finish", around_attention_finish),
        ("sglang.srt.layers.layer_boundary.exit.FfnExit.__init__", around_ffn_exit_init),
        ("sglang.srt.layers.layer_boundary.exit.FfnExit.__enter__", around_ffn_exit_enter),
        ("sglang.srt.layers.layer_boundary.exit.FfnExit.__exit__", around_ffn_exit_exit),
        ("sglang.srt.layers.layer_boundary.exit.FfnExit.finish", around_ffn_exit_finish),
        ("sglang.srt.layers.linear.RowParallelLinear.forward", around_row_forward),
        ("sglang.srt.managers.scheduler.Scheduler.release_host_resources", around_release_host_resources),
    ):
        HookRegistry.register(target, around, HookType.AROUND)
