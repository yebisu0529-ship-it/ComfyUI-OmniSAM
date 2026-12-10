import torch
import torch.nn.functional as F
from torch import Tensor


def estimate_foreground_rgb(
    image_b3hw: Tensor,
    alpha_b1hw: Tensor,
    iterations: int = 6,
    *,
    half_res_prior: bool = False,
) -> Tensor:
    """Estimate straight foreground RGB from the compositing equation and nearby opaque colors."""
    if image_b3hw.ndim != 4 or image_b3hw.shape[1] != 3:
        raise ValueError("Expected BCHW RGB images")
    if alpha_b1hw.shape != (len(image_b3hw), 1, *image_b3hw.shape[-2:]) or iterations < 1:
        raise ValueError("Expected matching B1HW alpha and positive iterations")

    rgb = image_b3hw.float().clamp(0, 1)
    alpha = alpha_b1hw.to(rgb).clamp(0, 1)
    weights = torch.cat(((alpha >= 0.95).float(), (alpha <= 0.05).float()), dim=1)
    weighted_rgb = torch.cat((rgb * weights[:, :1], rgb * weights[:, 1:]), dim=1)
    base_level = torch.cat((weighted_rgb, weights), dim=1)
    use_half = half_res_prior and min(rgb.shape[-2:]) >= 512
    if use_half:
        pyramid = [F.avg_pool2d(base_level, 2, stride=2, ceil_mode=True, count_include_pad=False)]
        coarse_steps = max(0, iterations - 2)
    else:
        pyramid = [base_level]
        coarse_steps = iterations - 1
    for _ in range(coarse_steps):
        if pyramid[-1].shape[-2:] == (1, 1):
            break
        pyramid.append(F.avg_pool2d(pyramid[-1], 2, stride=2, ceil_mode=True, count_include_pad=False))

    support = pyramid[-1].mean(dim=(-2, -1), keepdim=True)
    prior = support[:, :6] / support[:, 6:].repeat_interleave(3, dim=1).clamp_min(1e-7)
    for level in reversed(pyramid):
        summary = F.avg_pool2d(level, 3, stride=1, padding=1, count_include_pad=False)
        prior = F.interpolate(prior, level.shape[-2:], mode="bilinear", align_corners=False)
        confidence = summary[:, 6:].repeat_interleave(3, dim=1)
        prior = torch.where(confidence > 1e-7, summary[:, :6] / confidence.clamp_min(1e-7), prior)

    if use_half:
        prior = F.interpolate(prior, rgb.shape[-2:], mode="bilinear", align_corners=False)

    foreground, background = prior.chunk(2, dim=1)
    foreground = torch.where(support[:, 6:7] > 0, foreground, rgb)
    background = torch.where(support[:, 7:8] > 0, background, rgb)
    # Regularization avoids amplifying background estimation errors at low alpha.
    residual = rgb - (1 - alpha) * background
    regularization = 0.03 * (1 - alpha).square()
    estimate = (alpha * residual + regularization * foreground) / (alpha.square() + regularization)
    return torch.where(alpha > 0, estimate.clamp(0, 1), 0)
