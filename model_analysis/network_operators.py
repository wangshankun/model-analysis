"""Semantic boundaries for concrete calls to PyTorch's public APIs.

Resolution and multiplicity are the caller's job. The table only answers what
an already resolved callable means at normal operator granularity.
"""

MODULES = {
    "Linear": "Linear", "Bilinear": "Bilinear", "MultiheadAttention": "Attention",
    "Conv1d": "Conv1D", "Conv2d": "Conv2D", "Conv3d": "Conv3D",
    "ConvTranspose1d": "ConvTranspose1D", "ConvTranspose2d": "ConvTranspose2D", "ConvTranspose3d": "ConvTranspose3D",
    "LayerNorm": "LayerNorm", "RMSNorm": "RMSNorm", "GroupNorm": "GroupNorm",
    "BatchNorm1d": "BatchNorm", "BatchNorm2d": "BatchNorm", "BatchNorm3d": "BatchNorm", "SyncBatchNorm": "BatchNorm",
    "InstanceNorm1d": "InstanceNorm", "InstanceNorm2d": "InstanceNorm", "InstanceNorm3d": "InstanceNorm",
    "Embedding": "Embedding", "EmbeddingBag": "EmbeddingBag",
    "Softmax": "Softmax", "Softmax2d": "Softmax", "LogSoftmax": "LogSoftmax",
    "GELU": "GELU", "SiLU": "SiLU", "ReLU": "ReLU", "ReLU6": "ReLU6", "LeakyReLU": "LeakyReLU",
    "ELU": "ELU", "SELU": "SELU", "PReLU": "PReLU", "Mish": "Mish", "Hardswish": "HardSwish",
    "Sigmoid": "Sigmoid", "Hardsigmoid": "HardSigmoid", "Tanh": "Tanh", "Softplus": "Softplus",
    "AvgPool1d": "AvgPool1D", "AvgPool2d": "AvgPool2D", "AvgPool3d": "AvgPool3D",
    "MaxPool1d": "MaxPool1D", "MaxPool2d": "MaxPool2D", "MaxPool3d": "MaxPool3D",
    "AdaptiveAvgPool1d": "AdaptiveAvgPool1D", "AdaptiveAvgPool2d": "AdaptiveAvgPool2D", "AdaptiveAvgPool3d": "AdaptiveAvgPool3D",
    "AdaptiveMaxPool1d": "AdaptiveMaxPool1D", "AdaptiveMaxPool2d": "AdaptiveMaxPool2D", "AdaptiveMaxPool3d": "AdaptiveMaxPool3D",
    "Upsample": "Resize", "UpsamplingBilinear2d": "Resize", "UpsamplingNearest2d": "Resize",
    "PixelShuffle": "PixelShuffle", "PixelUnshuffle": "PixelUnshuffle",
    "ZeroPad1d": "Pad", "ZeroPad2d": "Pad", "ZeroPad3d": "Pad",
    "ConstantPad1d": "Pad", "ConstantPad2d": "Pad", "ConstantPad3d": "Pad",
    "ReflectionPad1d": "Pad", "ReflectionPad2d": "Pad", "ReflectionPad3d": "Pad",
    "ReplicationPad1d": "Pad", "ReplicationPad2d": "Pad", "ReplicationPad3d": "Pad",
    "Unfold": "Unfold", "Fold": "Fold", "LSTM": "LSTM", "GRU": "GRU", "RNN": "RNN",
}

FUNCTIONS = {
    "linear": "Linear", "bilinear": "Bilinear", "scaled_dot_product_attention": "Attention",
    "multi_head_attention_forward": "Attention", "_scaled_dot_product_flash_attention": "Attention",
    "_scaled_dot_product_efficient_attention": "Attention", "_scaled_dot_product_attention_math": "Attention",
    "conv1d": "Conv1D", "conv2d": "Conv2D", "conv3d": "Conv3D",
    "conv_transpose1d": "ConvTranspose1D", "conv_transpose2d": "ConvTranspose2D", "conv_transpose3d": "ConvTranspose3D",
    "layer_norm": "LayerNorm", "native_layer_norm": "LayerNorm", "rms_norm": "RMSNorm", "group_norm": "GroupNorm",
    "instance_norm": "InstanceNorm", "batch_norm": "BatchNorm", "native_batch_norm": "BatchNorm", "normalize": "Normalize",
    "embedding": "Embedding", "embedding_bag": "EmbeddingBag", "softmax": "Softmax", "_softmax": "Softmax",
    "log_softmax": "LogSoftmax", "_log_softmax": "LogSoftmax",
    "gelu": "GELU", "silu": "SiLU", "relu": "ReLU", "relu_": "ReLU", "relu6": "ReLU6", "leaky_relu": "LeakyReLU",
    "elu": "ELU", "selu": "SELU", "prelu": "PReLU", "mish": "Mish", "hardswish": "HardSwish",
    "sigmoid": "Sigmoid", "hardsigmoid": "HardSigmoid", "tanh": "Tanh", "softplus": "Softplus",
    "avg_pool1d": "AvgPool1D", "avg_pool2d": "AvgPool2D", "avg_pool3d": "AvgPool3D",
    "max_pool1d": "MaxPool1D", "max_pool2d": "MaxPool2D", "max_pool3d": "MaxPool3D",
    "adaptive_avg_pool1d": "AdaptiveAvgPool1D", "adaptive_avg_pool2d": "AdaptiveAvgPool2D", "adaptive_avg_pool3d": "AdaptiveAvgPool3D",
    "adaptive_max_pool1d": "AdaptiveMaxPool1D", "adaptive_max_pool2d": "AdaptiveMaxPool2D", "adaptive_max_pool3d": "AdaptiveMaxPool3D",
    "interpolate": "Resize", "upsample": "Resize", "upsample_bilinear2d": "Resize", "upsample_bicubic2d": "Resize",
    "upsample_nearest2d": "Resize", "pad": "Pad", "pixel_shuffle": "PixelShuffle", "pixel_unshuffle": "PixelUnshuffle",
    "grid_sample": "GridSample", "grid_sampler": "GridSample", "grid_sampler_2d": "GridSample", "grid_sampler_3d": "GridSample",
    "mm": "MatMul", "matmul": "MatMul", "addmm": "MatMulWithBias", "bmm": "BatchMatMul", "baddbmm": "BatchMatMulWithBias",
    "einsum": "Einsum", "topk": "TopK", "sort": "Sort", "argsort": "Sort", "gather": "Gather", "scatter": "Scatter",
    "scatter_add": "ScatterReduce", "scatter_add_": "ScatterReduce", "scatter_reduce": "ScatterReduce",
    "cat": "Concat", "concat": "Concat", "concatenate": "Concat", "unfold": "Unfold", "fold": "Fold",
    "lstm": "LSTM", "gru": "GRU",
}

_TENSOR_FUNCTIONS = {
    "softmax", "log_softmax", "sigmoid", "tanh", "relu", "relu_", "mm", "matmul", "bmm", "addmm", "baddbmm",
    "topk", "sort", "argsort", "gather", "scatter", "scatter_add", "scatter_add_", "scatter_reduce",
}
_CASTS = {"float", "double", "half", "bfloat16", "long", "int", "short", "byte", "bool", "char",
          "cfloat", "cdouble"}
_QUANTIZED_MODULES = {
    "torch.nn.quantized.Linear", "torch.nn.quantized.dynamic.Linear", "torch.ao.nn.quantized.Linear",
    "torch.ao.nn.quantized.dynamic.Linear", "torch.ao.nn.quantized.modules.linear.Linear",
    "torch.ao.nn.quantized.dynamic.modules.linear.Linear", "bitsandbytes.nn.Linear4bit", "bitsandbytes.nn.Linear8bitLt",
    "bitsandbytes.nn.modules.Linear4bit", "bitsandbytes.nn.modules.Linear8bitLt", "awq.modules.linear.WQLinear_GEMM",
    "awq.modules.linear.WQLinear_GEMV", "awq.modules.linear.gemm.WQLinear_GEMM", "awq.modules.linear.gemv.WQLinear_GEMV",
}
_VISION = {
    "roi_align": "ROIAlign", "roi_pool": "ROIPool", "deform_conv2d": "DeformConv2D", "nms": "NMS", "batched_nms": "NMS",
}
_ATTENTION = {
    "torch.nn.attention.flex_attention.flex_attention", "torch.nn.attention.flex_attention",
    # The walker produces this boundary only after proving a PyTorch-backed
    # model registry call. It does not assume which attention kernel is chosen.
    "transformers.modeling_utils.AttentionInterface.selected_attention",
    "flash_attn.flash_attn_func", "flash_attn.flash_attn_varlen_func", "flash_attn.flash_attn_qkvpacked_func",
    "flash_attn.flash_attn_interface.flash_attn_func", "flash_attn.flash_attn_interface.flash_attn_varlen_func",
    "xformers.ops.memory_efficient_attention", "xformers.ops.fmha.memory_efficient_attention",
}


def operator_for_api(qualified_name: str, *, explicit_dtype: bool = False) -> str | None:
    """Map a resolved qualified API. Arbitrary same-named custom calls stay unresolved."""
    if not isinstance(qualified_name, str):
        return None
    if qualified_name in _QUANTIZED_MODULES:
        return "QLinear"
    if qualified_name in _ATTENTION:
        return "Attention"
    if qualified_name.startswith("torch.nn.modules.") or (qualified_name.startswith("torch.nn.") and qualified_name.count(".") == 2):
        return MODULES.get(qualified_name.rsplit(".", 1)[-1])
    if qualified_name.startswith("torch.Tensor."):
        method = qualified_name.rsplit(".", 1)[-1]
        if method in _CASTS or (method in {"to", "type", "type_as"} and explicit_dtype):
            return "Convert"
        if method in _TENSOR_FUNCTIONS:
            return FUNCTIONS.get(method)
        return None
    if qualified_name.startswith("torchvision.ops."):
        return _VISION.get(qualified_name.rsplit(".", 1)[-1])
    if qualified_name.startswith("torch.ops.torchvision."):
        return _VISION.get(qualified_name.split(".")[3])
    if qualified_name.startswith("torch.ops.quantized."):
        name = qualified_name.split(".")[3]
        if name in {"linear", "linear_dynamic", "linear_relu", "linear_relu_dynamic"}:
            return "QLinear"
    if qualified_name.startswith("torch.ops.aten."):
        name = qualified_name.split(".")[3]
        if (name == "to" and qualified_name.endswith(".dtype")) or (name in {"to", "_to_copy"} and explicit_dtype):
            return "Convert"
        return FUNCTIONS.get(name)
    for namespace in ("torch.nn.functional.", "torch._C._nn.", "torch._VF.", "torch."):
        if qualified_name.startswith(namespace):
            name = qualified_name[len(namespace):]
            return FUNCTIONS.get(name)
    return None
