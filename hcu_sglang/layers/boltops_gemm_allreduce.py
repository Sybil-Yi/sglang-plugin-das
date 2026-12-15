VARIANT = "bf16_nk"
OPERATOR = "GemmAllReduce"
M_SIZES = (256, 512, 1024, 2048, 4096, 8192, 16384)
ATTENTION_FORWARD = "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.forward"


def projections(model):
    from sglang.srt.layers.layer_boundary.stage import StageBoundary
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

    for name, parent in model.named_modules():
        mlp = getattr(parent, "mlp", None)
        if isinstance(mlp, Qwen2MoeMLP) and isinstance(getattr(parent, "ffn_boundary", None), StageBoundary):
            yield f"{name}.mlp.down_proj", getattr(mlp, "down_proj", None), "tp"
        if isinstance(parent, Qwen3_5AttentionDecoderLayer) and isinstance(getattr(parent, "attn_boundary", None), StageBoundary):
            yield f"{name}.o_proj", getattr(parent, "o_proj", None), "attn_tp"


def weight_shape(layer, _parallel_group):
    import torch

    weight = layer.weight
    n, k = map(int, weight.shape)
    if (
        layer.quant_config is None
        and type(layer.quant_method).__name__ == "UnquantizedLinearMethod"
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and n > 0 and n % 256 == 0 and k >= 64 and k % 64 == 0
    ):
        return n, k
    return None


def can_run(layer, input_, shape, _batch, input_quant_args=None):
    import torch

    _, n, k, _ = shape
    return (
        input_quant_args is None
        and input_.dtype == torch.bfloat16
        and layer.quant_config is None
        and type(layer.quant_method).__name__ == "UnquantizedLinearMethod"
        and layer.weight.shape == (n, k)
        and layer.weight.dtype == input_.dtype
        and layer.weight.is_contiguous()
    )


def run(op, layer, input_, _shape, _input_quant_args=None):
    return op(input_, layer.weight)
