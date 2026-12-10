import torch
import torch.nn.functional as F
from torch import Tensor, nn


def sobel(alpha: Tensor) -> Tensor:
    dx = alpha.new_tensor(((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))) / 8
    kernels = torch.stack((dx, dx.T))[:, None]
    return F.conv2d(F.pad(alpha, (1, 1, 1, 1), mode="replicate"), kernels)


def gradient_magnitude(gradient: Tensor) -> Tensor:
    return (gradient.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()


def laplacian_error(error: Tensor) -> Tensor:
    total = error.new_zeros(())
    for level in range(5):
        if min(error.shape[-2:]) < 2:
            break
        coarse = F.avg_pool2d(error, 2, ceil_mode=True, count_include_pad=False)
        smooth = F.interpolate(coarse, error.shape[-2:], mode="bilinear", align_corners=False)
        total = total + (error - smooth).abs().mean() * 2**level
        error = coarse
    return (total + error.abs().mean()) / 32


def temporal_delta_error(alpha: Tensor, gt: Tensor, warp_grids: Tensor, prev_valid: Tensor) -> tuple[Tensor, Tensor]:
    batch, frames = alpha.shape[:2]
    if frames < 2:
        return alpha[:, :0], alpha[:, :0]
    grid = warp_grids[:, 1:].flatten(0, 1)
    error = alpha - gt
    previous = F.grid_sample(error[:, :-1].flatten(0, 1), grid, align_corners=False)
    delta = error[:, 1:] - previous.reshape(batch, frames - 1, *error.shape[2:])
    inside = (grid.abs() <= 1).all(dim=-1).reshape_as(delta)
    valid = prev_valid[:, 1:].reshape(batch, frames - 1, 1, 1, 1)
    return delta, (inside * valid).to(delta)


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask).sum() / mask.expand_as(values).sum().clamp_min(1)


class MattingCompositeLoss(nn.Module):
    def __init__(
        self, distractor_weight: float = 1, temporal_rmse_weight: float = 0, mse_weight: float = 0,
        carve_weight: float = 0.0, bg_clean_weight: float = 0.0,
    ):
        super().__init__()
        self.distractor_weight = distractor_weight
        self.temporal_rmse_weight = temporal_rmse_weight
        self.mse_weight = mse_weight
        self.carve_weight = carve_weight
        self.bg_clean_weight = bg_clean_weight

    def forward(
        self, alpha: Tensor, fg_rgb: Tensor, *, gt_alpha: Tensor, gt_fg: Tensor, bg_rgb: Tensor,
        comp_rgb: Tensor, trimap_band: Tensor, gt_distractor_mask: Tensor,
        warp_grids: Tensor, prev_valid: Tensor, sam_target: Tensor | None = None,
    ) -> Tensor:
        alpha, fg_rgb = alpha.float(), fg_rgb.float()
        error = alpha - gt_alpha
        soft = (gt_alpha > 0.02) & (gt_alpha < 0.98)
        unknown = soft | (trimap_band > 0)
        gradients = sobel(alpha.flatten(0, 1))
        gt_gradients = sobel(gt_alpha.flatten(0, 1))
        edge = (gradients - gt_gradients).abs().mean()
        magnitude = (gradient_magnitude(gradients) - gradient_magnitude(gt_gradients)).abs().mean()
        composed = alpha * gt_fg + (1 - alpha) * bg_rgb
        delta, valid = temporal_delta_error(alpha, gt_alpha, warp_grids, prev_valid)
        temporal = masked_mean(delta.abs(), valid)
        if self.temporal_rmse_weight and alpha.shape[1] > 1:
            temporal = temporal + self.temporal_rmse_weight * (masked_mean(delta.square(), valid) + 1e-8).sqrt()
        loss = (
            error.abs().mean() + self.mse_weight * error.square().mean() + 2.5 * masked_mean(error.abs(), unknown)
            + laplacian_error(error.flatten(0, 1)) + edge + magnitude
            + (composed - comp_rgb).abs().mean() + masked_mean((fg_rgb - gt_fg).abs(), soft)
            + self.distractor_weight * (alpha * gt_distractor_mask).mean() + temporal
        )
        if sam_target is not None:
            if self.carve_weight:
                loss = loss + self.carve_weight * masked_mean(error.abs(), (sam_target >= 0.5) & (gt_alpha < 0.05))
            if self.bg_clean_weight:
                loss = loss + self.bg_clean_weight * masked_mean(alpha, (gt_alpha < 0.01) & (sam_target < 0.05))
        return loss
