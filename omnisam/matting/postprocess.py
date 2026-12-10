import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ..types import MatteConfig


BG_COLORS = {"black": (0, 0, 0), "white": (1, 1, 1), "green": (0, 1, 0)}
BG_OPTIONS = ("transparent", *BG_COLORS, "custom")


def parse_background_color(background: str, custom_color_hex: str) -> tuple[float, float, float] | None:
    if background == "transparent":
        return None
    if background in BG_COLORS:
        return BG_COLORS[background]
    if background != "custom":
        raise ValueError(f"Expected a background in {BG_OPTIONS}")
    color = custom_color_hex.strip().removeprefix("#") if isinstance(custom_color_hex, str) else ""
    if len(color) != 6 or any(char not in "0123456789abcdefABCDEF" for char in color):
        raise ValueError("Custom background must use #RRGGBB")
    return tuple(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4))


def composite_background(
    fg_thwc: Tensor, alpha_thw: Tensor, background: str = "transparent", custom_color_hex: str = "#00FF00",
) -> Tensor:
    color = parse_background_color(background, custom_color_hex)
    if color is None:
        return torch.cat((fg_thwc, alpha_thw[..., None]), dim=-1)
    return fg_thwc.new_tensor(color).lerp(fg_thwc, alpha_thw[..., None])


def smooth_alpha_temporal(
    alpha_hw: Tensor, prev_alpha_hw: Tensor, frame_hwc: Tensor, prev_frame_hwc: Tensor, *,
    strength: float, motion_threshold: float,
) -> Tensor:
    motion = (frame_hwc[..., :3].float() - prev_frame_hwc[..., :3].float()).abs().mean(dim=-1)
    limits = torch.finfo(torch.float32)
    threshold = min(max(motion_threshold, limits.tiny), limits.max)
    gate = (1.0 - motion / threshold).clamp(0.0, 1.0) * strength
    return alpha_hw.float().lerp(prev_alpha_hw.float(), gate)


def apply_alpha_levels(
    alpha_hw: Tensor, *, alpha_min: float = 0.0, alpha_max: float = 1.0, alpha_gamma: float = 1.0,
) -> Tensor:
    alpha = alpha_hw.float().clamp(0.0, 1.0)
    if (alpha_min, alpha_max, alpha_gamma) == (0.0, 1.0, 1.0):
        return alpha
    if alpha_min == alpha_max:
        return (alpha > 0.0).float() if alpha_min == 0.0 else (alpha >= alpha_min).float()
    span = max(alpha_max - alpha_min, torch.finfo(torch.float32).tiny)
    scaled = ((alpha - alpha_min) / span).clamp(0.0, 1.0)
    return scaled if alpha_gamma == 1.0 else scaled.pow(1.0 / alpha_gamma)


def apply_mask_morphology(alpha_hw: Tensor, grow_px: int) -> Tensor:
    if grow_px == 0:
        return alpha_hw
    radius = abs(grow_px)
    kernel = 2 * radius + 1
    alpha = alpha_hw[None, None].float()
    if grow_px < 0:
        alpha = -alpha
    alpha = F.max_pool2d(F.pad(alpha, (radius, radius, 0, 0), mode="replicate"), (1, kernel), stride=1)
    alpha = F.max_pool2d(F.pad(alpha, (0, 0, radius, radius), mode="replicate"), (kernel, 1), stride=1)[0, 0]
    return (alpha if grow_px > 0 else -alpha).clamp(0.0, 1.0)


def _conv2d_fp32(alpha: Tensor, weights: Tensor) -> Tensor:
    if not alpha.is_cuda:
        return F.conv2d(alpha, weights)
    cudnn = torch.backends.cudnn
    return torch.ops.aten._convolution.default(
        alpha, weights, None, (1, 1), (0, 0), (1, 1), False, (0, 0), 1,
        benchmark=cudnn.benchmark, deterministic=cudnn.deterministic, cudnn_enabled=cudnn.enabled, allow_tf32=False,
    )


def apply_edge_feather(alpha_hw: Tensor, feather_px: float) -> Tensor:
    if feather_px <= 0.0:
        return alpha_hw
    sigma = float(feather_px)
    radius = max(1, math.ceil(3.0 * sigma))
    offsets = torch.arange(-radius, radius + 1, device=alpha_hw.device, dtype=torch.float32)
    offsets = offsets / max(sigma, torch.finfo(torch.float32).tiny)
    weights = (-0.5 * offsets.square()).exp()
    weights /= weights.sum()
    alpha = alpha_hw[None, None].float()
    with torch.autocast(device_type=alpha.device.type, enabled=False):
        alpha = _conv2d_fp32(F.pad(alpha, (radius, radius, 0, 0), mode="replicate"), weights.view(1, 1, 1, -1))
        alpha = _conv2d_fp32(F.pad(alpha, (0, 0, radius, radius), mode="replicate"), weights.view(1, 1, -1, 1))
    return alpha[0, 0].clamp(0.0, 1.0)


def refine_alpha_frame(
    alpha_hw: Tensor, config: MatteConfig, *, frame_hwc: Tensor | None = None,
    prev_alpha_hw: Tensor | None = None, prev_frame_hwc: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    smoothed = alpha_hw.float()
    if config.temporal_smooth > 0.0 and frame_hwc is not None and prev_alpha_hw is not None and prev_frame_hwc is not None:
        smoothed = smooth_alpha_temporal(
            smoothed, prev_alpha_hw, frame_hwc, prev_frame_hwc,
            strength=config.temporal_smooth, motion_threshold=config.temporal_motion_threshold,
        )
    alpha = apply_alpha_levels(
        smoothed, alpha_min=config.alpha_min, alpha_max=config.alpha_max, alpha_gamma=config.alpha_gamma,
    )
    alpha = apply_mask_morphology(alpha, config.mask_grow_px)
    return apply_edge_feather(alpha, config.edge_feather_px), smoothed
