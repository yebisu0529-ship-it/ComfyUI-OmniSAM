# Adapted from SuperSAM (https://github.com/alisson-anjos/SuperSAM) and modified for OmniSAM.
# Distributed under GNU GPL-3.0 (see LICENSE).

from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@lru_cache(maxsize=16)
def _regular_hadamard(rot_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    if rot_size < 1 or rot_size & (rot_size - 1):
        raise ValueError("rot_size must be a positive power of two")
    mat = torch.ones((1, 1), device=device)
    # SuperSAM's donor uses the regular, positive-row-sum basis at powers of four.
    regular4 = mat.new_tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]) / 2
    while mat.shape[0] * 4 <= rot_size:
        mat = torch.kron(mat, regular4)
    if mat.shape[0] != rot_size:
        mat = torch.kron(mat, mat.new_tensor([[1, 1], [1, -1]]) * (2 ** -0.5))
    return mat.to(dtype)


def _quantize_rows(value: Tensor) -> tuple[Tensor, Tensor]:
    rows = value.float()
    scale = rows.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127
    return (rows / scale).round().clamp(-127, 127).to(torch.int8), scale


class ConvRotInt8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rot_size: int = 256,
                 has_bias: bool = False, use_convrot: bool = True):
        super().__init__()
        if rot_size < 1 or rot_size & (rot_size - 1):
            raise ValueError("rot_size must be a positive power of two")
        self.in_features = in_features
        self.out_features = out_features
        self.rot_size = rot_size
        self.use_convrot = use_convrot and in_features % rot_size == 0
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32))
        self.register_buffer("bias", torch.empty(out_features) if has_bias else None)

    def _rotate(self, value: Tensor) -> Tensor:
        if not self.use_convrot or value.numel() == 0:
            return value
        basis = _regular_hadamard(self.rot_size, value.device, value.dtype)
        return (value.reshape(-1, self.rot_size) @ basis).reshape(value.shape)

    def forward(self, x: Tensor) -> Tensor:
        rows = self._rotate(x).reshape(-1, self.in_features)
        m, k = rows.shape
        n = self.out_features
        scale = self.weight_scale.reshape(n, 1)
        if rows.is_cuda and m >= 16 and k % 8 == 0 and n % 8 == 0 and hasattr(torch, "_int_mm"):
            quant, activation_scale = _quantize_rows(rows)
            if m == 16:
                # PyTorch's CUDA kernel requires strictly more than 16 rows.
                quant = F.pad(quant, (0, 0, 0, 1))
            accum = torch._int_mm(quant.contiguous(), self.weight.t())[:m]
            out = (accum.float() * activation_scale * scale.T.float()).to(x.dtype)
            if self.bias is not None:
                out = out + self.bias.to(x.dtype)
        else:
            weight = (self.weight.float() * scale.float()).to(x.dtype)
            out = F.linear(rows, weight, self.bias.to(x.dtype) if self.bias is not None else None)
        return out.reshape(*x.shape[:-1], n)


@torch.no_grad()
def quantize_linear_convrot(linear: nn.Linear, rot_size: int = 256,
                            use_convrot: bool = True) -> ConvRotInt8Linear:
    result = ConvRotInt8Linear(linear.in_features, linear.out_features, rot_size,
                              linear.bias is not None, use_convrot).to(linear.weight.device)
    result.weight, result.weight_scale = _quantize_rows(result._rotate(linear.weight.float()))
    if linear.bias is not None:
        result.bias = linear.bias.detach().clone()
    return result
