VARIANT = "int8_int32_fp32_bf16"
OPERATOR = "GemmDequantAllReduce"
ATTENTION_FORWARD = "sglang.srt.models.deepseek_v2.DeepseekV2DecoderLayer.forward"
M_SIZES = (256, 512, 1024, 2048, 4096, 8192)
GLM5_INT8_N = 6144
GLM5_INT8_DOWN_K = 1536
GLM5_INT8_ATTN_K = 2048


def _glm5_int8_weight(layer, k):
    import torch

    scheme = getattr(layer, "scheme", None)
    if (
        type(getattr(layer, "quant_method", None)).__name__ != "CompressedTensorsLinearMethod"
        or type(scheme).__name__ != "CompressedTensorsW8A8Int8"
        or scheme.strategy != "channel"
        or scheme.is_static_input_scheme
        or not scheme.input_symmetric
    ):
        return None
    weight = layer.weight
    scale = getattr(layer, "weight_scale", None)
    if (
        not isinstance(weight, torch.Tensor) or weight.dtype != torch.int8
        or not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32
        or scale.shape not in ((GLM5_INT8_N,), (GLM5_INT8_N, 1))
        or scale.device != weight.device or not scale.is_contiguous()
    ):
        return None
    strategy = getattr(scheme, "w8a8_strategy", None)
    if strategy == 3 and weight.shape == (GLM5_INT8_N, k) and weight.is_contiguous():
        return weight
    if strategy in (None, 1, 3) and weight.shape == (k, GLM5_INT8_N) and weight.T.is_contiguous():
        return weight.T
    return None


def _is_glm5_prefill(batch):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.SPLIT_PREFILL)


def supports(model, group):
    return (
        group.world_size == 8
        and type(model).__name__ == "GlmMoeDsaForCausalLM"
        and tuple(getattr(getattr(model, "config", None), "architectures", None) or ())
        == ("GlmMoeDsaForCausalLM",)
    )


def projections(model):
    from sglang.srt.layers.layer_boundary.stage import StageBoundary
    from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2MLP

    for name, parent in model.named_modules():
        if not isinstance(parent, DeepseekV2DecoderLayer):
            continue
        mlp = getattr(parent, "mlp", None)
        if isinstance(mlp, DeepseekV2MLP) and isinstance(getattr(parent, "ffn_boundary", None), StageBoundary):
            yield f"{name}.mlp.down_proj", mlp.down_proj, "tp"
        if isinstance(parent.attn_boundary, StageBoundary):
            yield f"{name}.self_attn.o_proj", parent.self_attn.o_proj, "attn_tp"


def weight_shape(layer, parallel_group):
    k = GLM5_INT8_DOWN_K if parallel_group == "tp" else GLM5_INT8_ATTN_K
    if _glm5_int8_weight(layer, k) is not None:
        return GLM5_INT8_N, k
    return None


def _valid_input_quant_args(input_, input_quant_args):
    import torch

    if not isinstance(input_quant_args, (tuple, list)) or len(input_quant_args) != 2:
        return False
    codes, scale = input_quant_args
    m = input_.shape[0]
    return (
        isinstance(codes, torch.Tensor)
        and codes.dtype == torch.int8
        and codes.shape == input_.shape
        and codes.device == input_.device
        and codes.is_contiguous()
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.shape in ((m,), (m, 1))
        and scale.device == input_.device
        and scale.is_contiguous()
    )


def can_run(layer, input_, shape, batch, input_quant_args=None):
    import torch
    from sglang.srt.runtime_context import get_parallel

    return (
        input_.dtype == torch.bfloat16
        and _is_glm5_prefill(batch)
        and not get_parallel().enable_prefill_cp
        and layer.weight.device == input_.device
        and _glm5_int8_weight(layer, shape[2]) is not None
        and (input_quant_args is None or _valid_input_quant_args(input_, input_quant_args))
    )


def run(op, layer, input_, shape, input_quant_args=None):
    if input_quant_args is None:
        from .quantization.compressed_int8 import per_token_quant_int8

        input_int8, input_scale = per_token_quant_int8(input_)
    else:
        input_int8, input_scale = input_quant_args
    weight = _glm5_int8_weight(layer, shape[2])
    return op(input_int8, weight, input_scale, layer.weight_scale)
