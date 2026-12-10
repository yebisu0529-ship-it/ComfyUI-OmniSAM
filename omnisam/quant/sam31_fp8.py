import re
from typing import TypeVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)

_TRUNK_LINEAR_RE = re.compile(
    r"^(?:detector\.)?backbone\.vision_backbone\.trunk\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.fc[12])$"
)

ModuleOrState = TypeVar("ModuleOrState", nn.Module, dict[str, Tensor])


def is_vitdet_trunk_linear_name(module_name: str) -> bool:
    return bool(_TRUNK_LINEAR_RE.match(module_name))


def quantize_weight_fp8(weight: Tensor, *, per_row: bool = False) -> tuple[Tensor, Tensor]:
    w_fp32 = weight.detach().float()
    if per_row:
        scale = (w_fp32.abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    else:
        scale = (w_fp32.abs().amax() / FP8_MAX).clamp_min(1e-12).reshape(1)
    q = (w_fp32 / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).contiguous()
    return q, scale.to(torch.float32).contiguous()


class FP8Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        per_row: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.per_row = per_row
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=FP8_DTYPE, device=device))
        scale_shape = (out_features, 1) if per_row else (1,)
        self.register_buffer("weight_scale", torch.ones(scale_shape, dtype=torch.float32, device=device))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=dtype or torch.float16, device=device))
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, per_row: bool = False) -> "FP8Linear":
        q_weight, scale = quantize_weight_fp8(linear.weight, per_row=per_row)
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            per_row=per_row,
            device=linear.weight.device,
            dtype=linear.bias.dtype if linear.bias is not None else linear.weight.dtype,
        )
        layer.weight.copy_(q_weight)
        layer.weight_scale.copy_(scale)
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.detach())
        return layer

    def _can_scaled_mm(self, x2d: Tensor) -> bool:
        # Blackwell SM 12.0 rejects rowwise _scaled_mm; restrict native path to tensorwise scales.
        return (
            x2d.is_cuda
            and self.weight.is_cuda
            and self.weight_scale.numel() == 1
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
            and x2d.shape[0] > 0
        )

    def forward(self, x: Tensor) -> Tensor:
        x2d = x.reshape(-1, self.in_features)
        orig_m = x2d.shape[0]
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16

        if self._can_scaled_mm(x2d):
            pad_m = (-orig_m) % 16
            x_work = F.pad(x2d, (0, 0, 0, pad_m)) if pad_m else x2d
            x_scale = (x_work.float().abs().amax() / FP8_MAX).clamp_min(1e-12).reshape(1)
            x_fp8 = (x_work.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).contiguous()
            w_col = self.weight.contiguous().t()
            bias = self.bias.to(out_dtype) if self.bias is not None else None
            out = torch._scaled_mm(
                x_fp8,
                w_col,
                scale_a=x_scale,
                scale_b=self.weight_scale.float().reshape(1),
                bias=bias,
                out_dtype=out_dtype,
            )
            if pad_m:
                out = out[:orig_m]
            return out.to(x.dtype).reshape(*x.shape[:-1], self.out_features)

        dequant_w = (self.weight.float() * self.weight_scale.float()).to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x2d, dequant_w, bias).reshape(*x.shape[:-1], self.out_features)


def quantize_sam31_vitdet_fp8(
    sam3_model_or_state_dict: ModuleOrState,
    *,
    per_row: bool = False,
) -> ModuleOrState:
    if isinstance(sam3_model_or_state_dict, dict):
        result: dict[str, Tensor] = {}
        for key, tensor in sam3_model_or_state_dict.items():
            if key.endswith(".weight"):
                mod_name = key.removesuffix(".weight")
                if is_vitdet_trunk_linear_name(mod_name) and tensor.ndim == 2:
                    q_weight, scale = quantize_weight_fp8(tensor, per_row=per_row)
                    result[key] = q_weight
                    result[mod_name + ".weight_scale"] = scale
                    continue
            result[key] = tensor
        return result

    target_module = getattr(sam3_model_or_state_dict, "model", sam3_model_or_state_dict)
    if not isinstance(target_module, nn.Module):
        raise TypeError("Expected a SAM31Backend, nn.Module, or state_dict")

    replaced = 0
    for name, module in list(target_module.named_modules()):
        if isinstance(module, nn.Linear) and is_vitdet_trunk_linear_name(name):
            target_module.set_submodule(name, FP8Linear.from_linear(module, per_row=per_row))
            replaced += 1
    if replaced == 0:
        raise ValueError("No SAM 3.1 ViTDet trunk linear layers found to quantize")
    return sam3_model_or_state_dict


def prepare_sam31_fp8_modules(
    model: nn.Module,
    state_dict: dict[str, Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> int:
    scale_keys = [k for k in state_dict if k.endswith(".weight_scale")]
    replaced = 0
    for scale_key in sorted(scale_keys):
        mod_name = scale_key.removesuffix(".weight_scale")
        if not is_vitdet_trunk_linear_name(mod_name):
            continue
        linear = model.get_submodule(mod_name)
        if not isinstance(linear, nn.Linear):
            continue
        scale = state_dict[scale_key]
        fp8_mod = FP8Linear(
            linear.in_features,
            linear.out_features,
            bias=(mod_name + ".bias") in state_dict,
            per_row=scale.numel() > 1,
            device=device,
            dtype=dtype,
        )
        model.set_submodule(mod_name, fp8_mod)
        replaced += 1
    return replaced


def count_fp8_linears(model: nn.Module) -> int:
    target = getattr(model, "model", model)
    return sum(1 for m in target.modules() if isinstance(m, FP8Linear))
