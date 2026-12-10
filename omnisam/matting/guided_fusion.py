import torch
import torch.nn.functional as F
from torch import Tensor

from .roi import build_trimap_band


def guided_target_matte(
    sam_target_prob: Tensor,
    hyp_logits: Tensor,
    sam_other_prob: Tensor | None = None,
    *,
    aux_logits: Tensor | None = None,
    band_px: int = 8,
    frames_thwc: Tensor | None = None,
    temporal_strength: float = 0.0,
    motion_threshold: float = 0.10,
    cut_frames: tuple[int, ...] | list[int] = (),
    _trimap: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Blend three BEN3 hypotheses using target overlap and distractor leakage."""
    if sam_target_prob.ndim not in (2, 3):
        raise ValueError("Expected HW or THW target probabilities")
    single_frame = sam_target_prob.ndim == 2
    target = sam_target_prob.unsqueeze(0) if single_frame else sam_target_prob
    target = target.float().clamp(0, 1)
    hypotheses = hyp_logits.unsqueeze(0) if hyp_logits.ndim == 3 else hyp_logits
    if hypotheses.ndim != 4 or hypotheses.shape[:2] != (len(target), 3):
        raise ValueError("Expected three BEN3 hypotheses per frame, in T3HW order")
    if hypotheses.shape[-2:] != target.shape[-2:]:
        hypotheses = F.interpolate(hypotheses.float(), target.shape[-2:], mode="bilinear", align_corners=False)
    hypotheses = hypotheses.to(target).sigmoid()

    if sam_other_prob is None:
        other = torch.zeros_like(target)
    else:
        if sam_other_prob.shape != sam_target_prob.shape:
            raise ValueError("Target and distractor masks must have the same shape")
        other = sam_other_prob.reshape_as(target).to(target).clamp(0, 1)

    fg, band, _ = build_trimap_band(target, band_px) if _trimap is None else _trimap
    distractor = (other >= 0.5) & (other >= target)
    exclusive_target = (target * (1 - other * distractor))[:, None]
    intersection = (hypotheses * exclusive_target).sum(dim=(-2, -1))
    union = (hypotheses + exclusive_target - hypotheses * exclusive_target).sum(dim=(-2, -1))
    overlap = intersection / union.clamp_min(1e-6)
    leakage = (hypotheses * (other * distractor)[:, None]).sum(dim=(-2, -1))
    leakage /= hypotheses.sum(dim=(-2, -1)).clamp_min(1e-6)
    preference = 6 * overlap - 8 * leakage
    if aux_logits is not None:
        if aux_logits.shape != preference.shape:
            raise ValueError("Expected auxiliary confidence logits shaped [T, 3]")
        preference = preference + 0.25 * aux_logits.to(preference).log_softmax(dim=1)
    alpha = (hypotheses * preference.softmax(dim=1)[..., None, None]).sum(dim=1)
    active_band = band & ~distractor
    alpha = torch.where(active_band, alpha, (fg & ~distractor).float())

    if temporal_strength:
        if not 0 <= temporal_strength <= 1 or motion_threshold <= 0:
            raise ValueError("Expected temporal strength in [0, 1] and a positive motion threshold")
        if frames_thwc is None or frames_thwc.shape != (*target.shape, 3):
            raise ValueError("Temporal stabilization requires matching THWC RGB frames")
        frames = frames_thwc.to(alpha)
        motion = (frames[1:] - frames[:-1]).abs().mean(dim=-1)
        gate = (1 - motion / motion_threshold).clamp(0, 1) * temporal_strength
        stabilized = [alpha[0]]
        cuts = set(cut_frames)
        for i in range(1, len(alpha)):
            blend = gate[i - 1] * (active_band[i] & active_band[i - 1])
            stabilized.append(alpha[i] if i in cuts else alpha[i].lerp(stabilized[-1], blend))
        alpha = torch.stack(stabilized)
    return alpha[0] if single_frame else alpha
