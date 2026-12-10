import torch
from torch import Tensor, nn
from torch.nn import functional as F


BLOCK_SIZE = (128, 128)
FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max


def _block_view(tensor: Tensor, block_size: tuple[int, int]) -> Tensor:
    bm, bn = block_size
    if tensor.ndim != 2 or min(bm, bn) <= 0:
        raise ValueError("Expected a weight matrix and positive block dimensions")
    rows, cols = tensor.shape
    if rows % bm or cols % bn:
        raise ValueError(f"Weight shape {tuple(tensor.shape)} is not divisible by {block_size}")
    return tensor.float().reshape(rows // bm, bm, cols // bn, bn)


def quantize_tensor_fp8_block128(
    tensor: Tensor, block_size: tuple[int, int] = BLOCK_SIZE,
) -> tuple[Tensor, Tensor]:
    blocks = _block_view(tensor, block_size)
    scale_inv = (blocks.abs().amax(dim=(1, 3)) / FP8_MAX).clamp_min(1e-12)
    weight = (blocks / scale_inv[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return weight.reshape(tensor.shape).contiguous(), scale_inv.contiguous()


def dequantize_tensor_fp8_block128(
    weight_fp8: Tensor, scale_inv: Tensor, block_size: tuple[int, int] = BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    blocks = _block_view(weight_fp8, block_size)
    if scale_inv.shape != (blocks.shape[0], blocks.shape[2]):
        raise ValueError("Scale grid does not match the weight blocks")
    return (blocks * scale_inv.float()[:, None, :, None]).reshape(weight_fp8.shape).to(out_dtype).contiguous()


class FP8Block128Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        if in_features % 128 or out_features % 128:
            raise ValueError("Linear dimensions must be multiples of 128")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=FP8_DTYPE))
        self.register_buffer("weight_scale_inv", torch.empty(out_features // 128, in_features // 128))
        self.register_buffer("bias", torch.empty(out_features) if has_bias else None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "FP8Block128Linear":
        result = cls(linear.in_features, linear.out_features, linear.bias is not None).to(linear.weight.device)
        result.weight, result.weight_scale_inv = quantize_tensor_fp8_block128(linear.weight)
        if linear.bias is not None:
            result.bias = linear.bias.detach().clone()
        return result

    def forward(self, x: Tensor) -> Tensor:
        weight = dequantize_tensor_fp8_block128(self.weight, self.weight_scale_inv, out_dtype=x.dtype)
        return F.linear(x, weight, self.bias.to(x.dtype) if self.bias is not None else None)
