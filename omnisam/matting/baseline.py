from collections.abc import Sequence
from time import perf_counter

import torch
from torch import Tensor

from ..backends.ben3 import BEN3Backend
from ..types import MatteResult, TrackMaskBundle
from .color_decontam import estimate_foreground_rgb
from .guided_fusion import guided_target_matte
from .roi import choose_bucket_size, compute_roi_box, paste_roi_with_feather


@torch.inference_mode()
def matte_from_tracks(
    frames_thwc: Tensor,
    tracks: TrackMaskBundle,
    ben3: BEN3Backend,
    *,
    buckets: Sequence[int] = (512, 768, 1024),
    band_px: int = 8,
) -> MatteResult:
    """Refine SAM probability masks using BEN3 on each foreground ROI."""
    if frames_thwc.ndim != 4 or frames_thwc.shape[-1] != 3 or len(frames_thwc) == 0:
        raise ValueError("Expected non-empty THWC RGB frames")
    if band_px < 0:
        raise ValueError("The trimap radius must be nonnegative")
    target_masks = tracks.target_masks.to(device=ben3.device, dtype=torch.float32)
    if target_masks.shape != frames_thwc.shape[:-1]:
        raise ValueError("Expected one target mask per frame")
    other_masks = tracks.distractor_masks
    if other_masks is not None:
        if other_masks.shape != target_masks.shape:
            raise ValueError("Expected one distractor mask per frame")
        other_masks = other_masks.to(target_masks)

    start = perf_counter()
    frames = frames_thwc.to(target_masks)
    height, width = frames.shape[1:3]
    alpha = []
    for i, (frame, target) in enumerate(zip(frames, target_masks, strict=True)):
        if not (target >= 0.5).any():
            alpha.append(torch.zeros_like(target))
            continue
        x0, y0, x1, y1 = compute_roi_box(target, height, width)
        x0, y0 = max(0, x0 - band_px), max(0, y0 - band_px)
        x1, y1 = min(width, x1 + band_px), min(height, y1 + band_px)
        bucket = choose_bucket_size(x1 - x0, y1 - y0, buckets)
        ben = ben3.predict_roi(frame[None, y0:y1, x0:x1], bucket)
        other = other_masks[i, y0:y1, x0:x1] if other_masks is not None else None
        refined = guided_target_matte(
            target[y0:y1, x0:x1], ben.hyp_logits, other, aux_logits=ben.aux_logits, band_px=band_px,
        )
        alpha.append(paste_roi_with_feather(refined, (x0, y0, x1, y1), height, width, feather_px=0))

    alpha_thw = torch.stack(alpha)
    fg_rgb = estimate_foreground_rgb(frames.movedim(-1, 1), alpha_thw[:, None]).movedim(1, -1)
    rgba = torch.cat((fg_rgb, alpha_thw[..., None]), dim=-1)
    if rgba.is_cuda:
        torch.cuda.synchronize(rgba.device)
    return MatteResult(
        alpha_thw, fg_rgb, rgba, target_masks, tracks.source_mode,
        {"matting": (perf_counter() - start) * 1e3},
    )
