from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ..types import BEN3Output
from .guided_fusion import guided_target_matte
from .roi import build_trimap_band


def _safe_logit(p: Tensor, lo: float, hi: float) -> Tensor:
    # Avoid torch.logit so ONNX Opset 20 export stays free of unsupported ops.
    clamped = p.clamp(lo, hi)
    return torch.log(clamped / (1.0 - clamped))


def resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


def conv_bn(cin: int, cout: int, kernel: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2 * dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
    )


def projection(cin: int, cout: int, kernel: int = 1, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return conv_bn(cin, cout, kernel, stride, dilation).append(nn.SiLU())


class MidResBlock(nn.Module):
    def __init__(self, channels: int, mid: int):
        super().__init__()
        self.expand = projection(channels, mid, 3)
        self.contract = conv_bn(mid, channels, 3)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x + self.contract(self.expand(x)))


class LightResBlock(MidResBlock):
    def __init__(self, channels: int):
        super().__init__(channels, channels)


class MultiScaleContext(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        branch_channels = channels // 3
        self.pointwise = projection(channels, branch_channels)
        self.dilated_near = projection(channels, branch_channels, 3, dilation=2)
        self.dilated_far = projection(channels, branch_channels, 3, dilation=4)
        self.fuse = conv_bn(3 * branch_channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        context = torch.cat((self.pointwise(x), self.dilated_near(x), self.dilated_far(x)), dim=1)
        return F.silu(x + self.fuse(context))


class ConvGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = nn.Conv2d(256, 256, 3, padding=1)
        self.candidate = nn.Conv2d(256, 128, 3, padding=1)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        update, reset = self.gates(torch.cat((x, h), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((x, reset * h), dim=1)).tanh()
        return (1 - update) * h + update * candidate


class OmniAlphaFusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_1 = nn.Sequential(projection(15, 24, 3), LightResBlock(24))
        self.down_2 = projection(24, 64, 3, 2)
        self.enc_2 = nn.Sequential(projection(128, 64), MidResBlock(64, 96), MidResBlock(64, 96))
        self.down_4 = projection(64, 128, 3, 2)
        self.path_proj = projection(256, 96)
        self.enc_4 = nn.Sequential(projection(224, 128), MidResBlock(128, 192), MidResBlock(128, 192))
        self.gru = ConvGRU()
        self.state_proj = projection(256, 128)
        self.enc_8 = nn.Sequential(projection(128, 192, 3, 2), MidResBlock(192, 256), MultiScaleContext(192))
        self.dec_4 = nn.Sequential(projection(320, 128), MidResBlock(128, 192), MidResBlock(128, 192))
        self.dec_2 = nn.Sequential(projection(192, 64), MidResBlock(64, 96))
        self.dec_1 = nn.Sequential(projection(88, 24), LightResBlock(24))
        self.delta_alpha_head = nn.Conv2d(24, 1, 3, padding=1)
        self.fg_delta_head = nn.Conv2d(24, 3, 3, padding=1)
        for head in (self.delta_alpha_head, self.fg_delta_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def fold_bn_eval(self) -> "OmniAlphaFusionHead":
        folded = deepcopy(self).eval()
        for module in folded.modules():
            if isinstance(module, nn.Sequential):
                for i, (conv, norm) in enumerate(zip(module, tuple(module)[1:])):
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        module[i] = fuse_conv_bn_eval(conv, norm)
                        module[i + 1] = nn.Identity()
        return folded

    def forward(
        self, x_spatial: Tensor, ben3_feat_half: Tensor, ben3_path1: Tensor, h_prev: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        h2, w2 = ben3_feat_half.shape[-2:]
        h4, w4 = ben3_path1.shape[-2:]
        enc_1 = self.enc_1(x_spatial)
        down_2 = resize(self.down_2(enc_1), (h2, w2))
        enc_2 = self.enc_2(torch.cat((down_2, ben3_feat_half.to(down_2)), dim=1))
        down_4 = resize(self.down_4(enc_2), (h4, w4))
        enc_4 = self.enc_4(torch.cat((down_4, self.path_proj(ben3_path1.to(down_4))), dim=1))
        if h_prev is None:
            h_prev = x_spatial.new_zeros((len(x_spatial), 128, h4, w4))
        valid_q = resize(x_spatial[:, 11:12], (h4, w4))
        h_next = self.gru(enc_4, (h_prev * valid_q).to(enc_4))
        enc_4 = self.state_proj(torch.cat((enc_4, h_next), dim=1))
        enc_8 = self.enc_8(enc_4)
        dec_4 = self.dec_4(torch.cat((resize(enc_8, (h4, w4)), enc_4), dim=1))
        dec_2 = self.dec_2(torch.cat((resize(dec_4, (h2, w2)), enc_2), dim=1))
        dec_1 = self.dec_1(torch.cat((resize(dec_2, enc_1.shape[-2:]), enc_1), dim=1))

        base = x_spatial[:, 9:10].float()
        base_logit = _safe_logit(base, 1e-3, 1.0 - 1e-3)
        shifted = torch.sigmoid(base_logit + self.delta_alpha_head(dec_1).float())
        alpha = (base + (shifted - base_logit.sigmoid())).clamp(0, 1)
        rgb = x_spatial[:, :3]
        fg_rgb = (rgb + (1 - alpha) * self.fg_delta_head(dec_1).float().tanh()).clamp(0, 1)
        return alpha, fg_rgb, h_next


def build_fusion_inputs(
    rgb_b3hw: Tensor,
    sam_tgt_prob: Tensor,
    sam_other_prob: Tensor | None,
    ben3_out: BEN3Output,
    prev_alpha: Tensor | None = None,
    prev_valid: float | Tensor = 0.0,
    prev_rgb: Tensor | None = None,
    band_px: int = 8,
) -> Tensor:
    rgb = rgb_b3hw.float()
    target = sam_tgt_prob.reshape(len(rgb), *rgb.shape[-2:]).to(rgb)
    other = torch.zeros_like(target) if sam_other_prob is None else sam_other_prob.reshape_as(target).to(rgb)
    hyp = ben3_out.hyp_logits.to(rgb)
    if hyp.shape[-2:] != rgb.shape[-2:]:
        hyp = resize(hyp, rgb.shape[-2:])
    effective_band = max(band_px, round(band_px * min(rgb.shape[-2:]) / 512))
    trimap = build_trimap_band(target, effective_band)
    _, band, _ = trimap
    base = guided_target_matte(
        target, hyp, other, aux_logits=ben3_out.aux_logits, band_px=effective_band, _trimap=trimap
    )[:, None]
    valid = torch.as_tensor(prev_valid, device=rgb.device, dtype=rgb.dtype)
    if valid.numel() == len(rgb):
        valid = valid.reshape(-1, 1, 1, 1)
    valid = valid.expand_as(base)
    previous = torch.zeros_like(base) if prev_alpha is None else prev_alpha.reshape_as(base).to(rgb) * valid
    diff = torch.zeros_like(rgb) if prev_rgb is None else (rgb - prev_rgb.to(rgb)).abs() * valid
    target_logit = _safe_logit(target, 1e-2, 1 - 1e-2)[:, None]
    other_logit = _safe_logit(other, 1e-2, 1 - 1e-2)[:, None]
    return torch.cat((rgb, target_logit, other_logit, band[:, None], hyp, base, previous, valid, diff), dim=1)
