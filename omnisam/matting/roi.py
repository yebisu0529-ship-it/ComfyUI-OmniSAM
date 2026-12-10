from collections.abc import Sequence
from math import ceil

import torch
import torch.nn.functional as F
from torch import Tensor


ROIBox = tuple[int, int, int, int]


def compute_roi_box(
    mask_hw: Tensor, orig_h: int, orig_w: int, pad_ratio: float = 0.18, min_size: int = 128,
    *, threshold: float = 0.5,
) -> ROIBox:
    """Return an exclusive xyxy box in source pixels. An empty mask uses the full image."""
    if mask_hw.ndim != 2 or min(orig_h, orig_w, min_size) <= 0 or pad_ratio < 0:
        raise ValueError("Expected a HW mask, positive sizes, and a nonnegative pad ratio")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and between 0 and 1")
    foreground = mask_hw >= threshold
    ys = foreground.any(dim=1).nonzero().flatten()
    xs = foreground.any(dim=0).nonzero().flatten()
    if not len(xs):
        return 0, 0, orig_w, orig_h

    def bounds(indices: Tensor, mask_size: int, image_size: int) -> tuple[int, int]:
        first, last = indices[[0, -1]].tolist()
        lo = first * image_size // mask_size
        hi = ceil((last + 1) * image_size / mask_size)
        pad = ceil((hi - lo) * pad_ratio)
        extent = min(image_size, max(min_size, hi - lo + 2 * pad))
        start = max(0, min((lo + hi - extent) // 2, image_size - extent))
        return start, start + extent

    x0, x1 = bounds(xs, mask_hw.shape[1], orig_w)
    y0, y1 = bounds(ys, mask_hw.shape[0], orig_h)
    return x0, y0, x1, y1


def choose_bucket_size(roi_w: int, roi_h: int, buckets: Sequence[int] = (512, 768, 1024)) -> int:
    if min(roi_w, roi_h) <= 0 or not buckets or any(bucket <= 0 or bucket % 16 for bucket in buckets):
        raise ValueError("Expected a positive ROI and bucket sizes divisible by 16")
    return next((bucket for bucket in sorted(buckets) if bucket >= max(roi_w, roi_h)), max(buckets))


def _check_box(box: ROIBox, height: int, width: int) -> None:
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("ROI box must be inside the image with positive area")


def crop_to_bucket(image: Tensor, box: ROIBox, bucket_size: int) -> Tensor:
    """Crop and resize HWC or BHWC to a square while keeping the channel order."""
    if image.ndim not in (3, 4) or bucket_size <= 0:
        raise ValueError("Expected HWC or BHWC input and a positive bucket size")
    _check_box(box, *image.shape[-3:-1])
    x0, y0, x1, y1 = box
    crop = image[..., y0:y1, x0:x1, :].movedim(-1, -3).float()
    if image.ndim == 3:
        crop = crop.unsqueeze(0)
    resized = F.interpolate(crop, (bucket_size, bucket_size), mode="bilinear",
                            align_corners=False, antialias=True).movedim(1, -1)
    return resized[0] if image.ndim == 3 else resized


def paste_roi_with_feather(
    roi: Tensor, box: ROIBox, orig_h: int, orig_w: int, feather_px: int = 8, base: Tensor | None = None
) -> Tensor:
    """Paste HW or batched alpha maps, feathering ROI edges that meet the surrounding canvas."""
    _check_box(box, orig_h, orig_w)
    if roi.ndim < 2 or feather_px < 0:
        raise ValueError("Expected at least a HW alpha map and a nonnegative feather radius")
    shape = (*roi.shape[:-2], orig_h, orig_w)
    if base is not None and base.shape != shape:
        raise ValueError(f"Expected base alpha shape {shape}")

    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    resized = F.interpolate(roi.reshape(-1, 1, *roi.shape[-2:]).float(), (h, w),
                            mode="bilinear", align_corners=False).reshape(*roi.shape[:-2], h, w)
    canvas = resized.new_zeros(shape) if base is None else base.to(resized).clone()
    destination = canvas[..., y0:y1, x0:x1]
    if feather_px:
        y = torch.arange(h, device=roi.device, dtype=resized.dtype) + 0.5
        x = torch.arange(w, device=roi.device, dtype=resized.dtype) + 0.5
        y_dist = torch.minimum(y if y0 else torch.full_like(y, feather_px),
                               h - y if y1 < orig_h else torch.full_like(y, feather_px))
        x_dist = torch.minimum(x if x0 else torch.full_like(x, feather_px),
                               w - x if x1 < orig_w else torch.full_like(x, feather_px))
        feather = (torch.minimum(y_dist[:, None], x_dist) / feather_px).clamp_max(1)
        resized = destination.lerp(resized, feather)
    destination.copy_(resized)
    return canvas


def build_trimap_band(mask_probs: Tensor, band_px: int = 8) -> tuple[Tensor, Tensor, Tensor]:
    """Erode and dilate the 0.5 contour to produce disjoint foreground, band, and background."""
    if mask_probs.ndim < 2 or band_px < 0:
        raise ValueError("Expected spatial mask dimensions and a nonnegative band radius")
    binary = (mask_probs >= 0.5).reshape(-1, 1, *mask_probs.shape[-2:]).float()
    kernel = 2 * band_px + 1

    def dilate(mask: Tensor) -> Tensor:
        horizontal = F.max_pool2d(mask, (1, kernel), stride=1, padding=(0, band_px))
        return F.max_pool2d(horizontal, (kernel, 1), stride=1, padding=(band_px, 0))

    core = ~dilate(1 - binary).bool().reshape_as(mask_probs)
    exterior = ~dilate(binary).bool().reshape_as(mask_probs)
    return core, ~(core | exterior), exterior
