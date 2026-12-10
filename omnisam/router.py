import re

import torch
import torch.nn.functional as F
from torch import Tensor

from .types import RouteMode, SegmentRequest


_SEMANTIC_CLAUSE = re.compile(
    r"\b(?:on\s+the\s+(?:left|right)|wearing|holding|behind|between|minus|except)\b",
    re.IGNORECASE,
)


def choose_route(req: SegmentRequest) -> RouteMode:
    if req.reference_images or req.negative_reference_images:
        return RouteMode.FULL_SEMANTIC

    prompt = (req.prompt or "").strip()
    negative = (req.negative_prompt or "").strip()
    if not prompt and not negative and not (req.points or req.boxes):
        return RouteMode.AUTO_FOREGROUND
    if any(not text.isascii() or len(text.split()) > 5 or _SEMANTIC_CLAUSE.search(text)
           for text in (prompt, negative) if text):
        return RouteMode.FULL_SEMANTIC
    return RouteMode.FAST_SAM3


@torch.inference_mode()
def detect_scene_cuts(
    frames_thwc: Tensor, hist_thresh: float = 0.45, l1_thresh: float = 0.22
) -> list[int]:
    """Return indices of frames whose color distribution and appearance both change."""
    if frames_thwc.ndim != 4 or frames_thwc.shape[-1] != 3:
        raise ValueError("Expected THWC RGB frames")
    if len(frames_thwc) < 2:
        return []

    frames = frames_thwc.movedim(-1, 1).float()
    if frames_thwc.dtype == torch.uint8:
        frames = frames / 255
    h, w = frames.shape[-2:]
    frames = F.interpolate(frames, size=(min(48, h), min(48, w)), mode="area").clamp_(0, 1)
    bins = (frames * 8).long().clamp_max_(7)
    rgb_index = (bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]).flatten(1)
    hist = frames.new_zeros((len(frames), 512))
    hist.scatter_add_(1, rgb_index, frames.new_ones(rgb_index.shape))
    hist /= rgb_index.shape[1]

    hist_diff = (hist[1:] - hist[:-1]).abs().sum(dim=1) / 2
    image_diff = (frames[1:] - frames[:-1]).abs().mean(dim=(1, 2, 3))
    return ((hist_diff >= hist_thresh) & (image_diff >= l1_thresh)).nonzero().flatten().add(1).tolist()
