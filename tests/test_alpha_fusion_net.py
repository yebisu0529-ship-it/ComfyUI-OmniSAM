import json
from contextlib import nullcontext
from os import environ
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from omnisam.matting.alpha_fusion_net import OmniAlphaFusionHead, build_fusion_inputs
from omnisam.matting.guided_fusion import guided_target_matte
from omnisam.matting.roi import build_trimap_band
from omnisam.train.fusion_validation import apply_self_seed, isolate_bn_recomputation, strict_checks
from omnisam.train.losses import MattingCompositeLoss, temporal_delta_error
from omnisam.types import BEN3Output, select_best_device


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def device():
    return select_best_device("auto")


def inputs(device, batch=2, height=32, width=48):
    x = torch.rand(batch, 15, height, width, device=device)
    half = torch.rand(batch, 64, height // 2, width // 2, device=device)
    quarter = torch.rand(batch, 256, height // 4, width // 4, device=device)
    return x, half, quarter


@pytest.mark.parametrize("frames", [1, 4])
def test_forward_shapes_and_initial_identity(device, frames):
    model = OmniAlphaFusionHead().to(device).eval()
    state = None
    with torch.no_grad():
        for frame in range(frames):
            x, half, quarter = inputs(device)
            x[:, 9, :, 0] = 0
            x[:, 9, :, -1] = 1
            x[:, 11] = float(frame > 0)
            alpha, fg, state = model(x, half, quarter, state)
            assert alpha.shape == (2, 1, 32, 48)
            assert fg.shape == (2, 3, 32, 48)
            assert state.shape == (2, 128, 8, 12)
            torch.testing.assert_close(alpha, x[:, 9:10], rtol=0, atol=1e-5)
            torch.testing.assert_close(fg, x[:, :3], rtol=0, atol=0)


def test_reset_masks_recurrent_state(device):
    model = OmniAlphaFusionHead().to(device).eval()
    x, half, quarter = inputs(device)
    h = torch.randn(2, 128, 8, 12, device=device)
    x[:, 11] = 0
    with torch.no_grad():
        reset = model(x, half, quarter, h)
        zero = model(x, half, quarter, torch.zeros_like(h))
        implicit = model(x, half, quarter)
        x[:, 11] = 1
        recurrent = model(x, half, quarter, h)
    for a, b, c in zip(reset, zero, implicit, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, c, rtol=0, atol=0)
    assert not torch.allclose(recurrent[2], reset[2])


@torch.no_grad()
def test_fold_bn_eval(device):
    model = OmniAlphaFusionHead().to(device)
    x, half, quarter = inputs(device)
    state = torch.randn(2, 128, 8, 12, device=device)
    model(x, half, quarter, state)
    model.delta_alpha_head.weight.normal_(std=0.03)
    model.fg_delta_head.weight.normal_(std=0.03)
    folded = model.fold_bn_eval()
    assert model.training and not folded.training
    assert not any(isinstance(layer, nn.BatchNorm2d) for layer in folded.modules())
    with torch.backends.cudnn.flags(allow_tf32=False):
        expected = model.eval()(x, half, quarter, state)
        actual = folded(x, half, quarter, state)
    for value, reference in zip(actual, expected, strict=True):
        assert (value - reference).abs().max().item() < 1e-5


def test_checkpoint_replay_preserves_bn_buffers(device):
    model = OmniAlphaFusionHead().to(device)
    features = inputs(device)
    _, _, state = checkpoint(
        model, *features, use_reentrant=False,
        context_fn=lambda: (nullcontext(), isolate_bn_recomputation(model)),
    )
    after_forward = [buffer.clone() for buffer in model.buffers()]
    state.mean().backward()
    for before, after in zip(after_forward, model.buffers(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_self_seed_preserves_examples_below_iou_gate(device, monkeypatch):
    raw = torch.zeros(2, 2, 1, 16, 16, device=device)
    raw[..., 4:12, 4:12] = 1
    gt = raw.clone()
    gt[1, 1] = gt[1, 1].roll(6, dims=-1)
    batch = {"gt_alpha": gt, "sam_target": torch.ones_like(gt), "sam_other": torch.ones_like(gt)}
    monkeypatch.setattr(torch, "rand", lambda count, *, device: torch.zeros(count, device=device))
    apply_self_seed(batch, raw)
    expected = F.avg_pool2d(raw[0], 7, stride=1, padding=3)
    torch.testing.assert_close(batch["sam_target"][0], expected)
    assert not batch["sam_other"][0].any()
    assert batch["sam_target"][1].all() and batch["sam_other"][1].all()


@pytest.mark.parametrize(("size", "effective_band"), [(32, 8), (512, 8), (768, 12), (1024, 16)])
def test_resolution_scaled_band(device, size, effective_band):
    rgb = torch.zeros(1, 3, size, size + 16, device=device)
    target = rgb[:, 0].clone()
    target[:, size // 4:3 * size // 4, size // 4:3 * size // 4] = 1
    hyp = torch.randn_like(rgb)
    scores = rgb.new_tensor([[0.1, 0.7, 0.2]])
    ben = BEN3Output(hyp, scores, rgb, rgb)
    stack = build_fusion_inputs(rgb, target, None, ben)
    _, band, _ = build_trimap_band(target, effective_band)
    guided = guided_target_matte(target, hyp, torch.zeros_like(target), aux_logits=scores, band_px=effective_band)
    torch.testing.assert_close(stack[:, 5], band.to(stack))
    torch.testing.assert_close(stack[:, 9], guided)


def test_input_layout_and_cut(device):
    x, half, quarter = inputs(device)
    rgb, target, other = x[:, :3], x[:, 3:4], x[:, 4:5]
    target[..., 0] = 0
    target[..., -1] = 1
    other[..., 0] = 1
    other[..., -1] = 0
    ben = BEN3Output(x[:, 6:9], x[:, 0, 0, :3], half, quarter)
    valid = x.new_tensor((0, 1))
    previous, previous_rgb = x[:, 10:11], 1 - rgb
    stack = build_fusion_inputs(rgb, target, other, ben, previous, valid, previous_rgb)
    assert stack.shape == x.shape
    torch.testing.assert_close(stack[:, :3], rgb)
    torch.testing.assert_close(stack[:, 3:4].sigmoid(), target.clamp(1e-2, 1 - 1e-2))
    torch.testing.assert_close(stack[:, 4:5].sigmoid(), other.clamp(1e-2, 1 - 1e-2))
    torch.testing.assert_close(stack[:, 6:9], ben.hyp_logits)
    assert not stack[0, 10:].count_nonzero()
    torch.testing.assert_close(stack[1, 10:11], previous[1])
    torch.testing.assert_close(stack[1, 12:], (rgb[1] - previous_rgb[1]).abs())


def test_composite_loss_backpropagates_to_all_parameters(device):
    model = OmniAlphaFusionHead().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    criterion = MattingCompositeLoss()
    x, half, quarter = inputs(device)
    x[:, 11] = 1
    gt_alpha = torch.rand((2, 2, 1, 32, 48), device=device)
    gt_fg = torch.rand((2, 2, 3, 32, 48), device=device)
    bg = torch.rand_like(gt_fg)
    grid = torch.nn.functional.affine_grid(torch.eye(2, 3, device=device).expand(4, -1, -1),
                                          (4, 1, 32, 48), align_corners=False).reshape(2, 2, 32, 48, 2)
    for iteration in range(2):
        optimizer.zero_grad(set_to_none=True)
        alpha0, fg0, h = model(x, half, quarter)
        alpha1, fg1, _ = model(x.roll(1, dims=-1), half, quarter, h)
        loss = criterion(
            torch.stack((alpha0, alpha1), 1), torch.stack((fg0, fg1), 1),
            gt_alpha=gt_alpha, gt_fg=gt_fg, bg_rgb=bg, comp_rgb=gt_alpha * gt_fg + (1 - gt_alpha) * bg,
            trimap_band=gt_alpha > 0.7, gt_distractor_mask=(gt_alpha < 0.1).float(),
            warp_grids=grid, prev_valid=x.new_tensor(((0, 1), (0, 1))),
        )
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            if iteration:
                assert param.grad.abs().sum() > 0, name
        optimizer.step()


def test_temporal_loss_warps_motion_and_excludes_scene_cuts(device):
    gt = torch.zeros(1, 3, 1, 16, 16, device=device)
    alpha = gt.clone()
    alpha[:, 0, :, 4:9, 4:9] = 1
    alpha[:, 1] = alpha[:, 0].roll(2, dims=-1)
    transform = torch.eye(2, 3, device=device).repeat(3, 1, 1)
    transform[1, 0, 2] = -4 / 16
    grid = torch.nn.functional.affine_grid(transform, (3, 1, 16, 16), align_corners=False)[None]
    delta, valid = temporal_delta_error(alpha, gt, grid, gt.new_tensor(((0, 1, 0),)))
    torch.testing.assert_close(delta * valid, torch.zeros_like(delta), rtol=0, atol=1e-6)
    assert bool(valid[:, 0].any()) and not bool(valid[:, 1].any())


@pytest.mark.real_gpu
def test_trained_checkpoint_and_held_out_metrics(device):
    path = Path(environ.get("OMNISAM_FUSION_TEST_WEIGHTS", ROOT / "weights/omni_alpha_fusion_v1.safetensors"))
    artifacts = Path(environ.get("OMNISAM_FUSION_TEST_ARTIFACTS", ROOT / "artifacts"))
    model = OmniAlphaFusionHead().to(device).eval()
    model.load_state_dict(load_file(str(path)), strict=True)
    report = json.loads((artifacts / "unit3_val_metrics.json").read_text(encoding="utf-8"))
    assert (artifacts / "val_comparison.png").is_file()
    assert report["parameters"] == sum(p.numel() for p in model.parameters())
    assert report["steps"] == 2300 and report["real_sam_on_originals"]
    assert [(stage["steps"], stage["resolution"]) for stage in report["stages"]] == [(1800, 512), (500, 768)]
    assert report["stages"][-1]["training_sizes"] == [512, 768]
    assert all(0 < stage["best_ema_step"] <= stage["steps"] for stage in report["stages"])
    assert report["best_ema_step"] == 1800 + report["stages"][-1]["best_ema_step"]
    assert report["resolution"] == 512 and report["validation_limit"] is None
    assert report["data_counts"]["val"] == 200
    checks = strict_checks(report["metrics"])
    assert checks == report["strict_checks"]
    assert {split: len(values) for split, values in checks.items()} == {"single": 3, "multi": 4, "video": 5}
    assert {split: counts["SAD"] for split, counts in report["metric_counts"].items()} == {
        "single": 200, "multi": 200, "video": 600,
    }
    assert report["passed"] and all(all(values.values()) for values in checks.values()), checks
    with torch.inference_mode():
        x, half, quarter = inputs(device)
        alpha, fg, state = model(x, half, quarter)
    assert all(torch.isfinite(tensor).all() for tensor in (alpha, fg, state))
    assert not torch.allclose(alpha, x[:, 9:10])
