import pytest
import torch

from omnisam.matting.color_decontam import estimate_foreground_rgb
from omnisam.matting.guided_fusion import guided_target_matte
from omnisam.matting.roi import (
    build_trimap_band,
    choose_bucket_size,
    compute_roi_box,
    crop_to_bucket,
    paste_roi_with_feather,
)
from omnisam.router import choose_route, detect_scene_cuts
from omnisam.types import RouteMode, SegmentRequest, select_best_device


@pytest.mark.parametrize(("request_args", "expected"), [
    ({}, RouteMode.AUTO_FOREGROUND),
    ({"prompt": "  \t"}, RouteMode.AUTO_FOREGROUND),
    ({"prompt": "person"}, RouteMode.FAST_SAM3),
    ({"points": ((1, 2, 1),)}, RouteMode.FAST_SAM3),
    ({"boxes": ((0, 0, 10, 20),)}, RouteMode.FAST_SAM3),
    ({"prompt": "人物"}, RouteMode.FULL_SEMANTIC),
    ({"prompt": "one two three four five six"}, RouteMode.FULL_SEMANTIC),
    ({"prompt": "PERSON on  the RIGHT"}, RouteMode.FULL_SEMANTIC),
    ({"prompt": "person wearing red"}, RouteMode.FULL_SEMANTIC),
    ({"prompt": "person except child"}, RouteMode.FULL_SEMANTIC),
    ({"prompt": "person", "reference_images": (torch.zeros(1, 1, 3),)}, RouteMode.FULL_SEMANTIC),
    ({"negative_reference_images": (torch.zeros(1, 1, 3),)}, RouteMode.FULL_SEMANTIC),
])
def test_choose_route(request_args, expected):
    assert choose_route(SegmentRequest(**request_args)) is expected


def test_detect_scene_cuts():
    frames = torch.zeros(6, 32, 42, 3)
    frames[:3, :, :, 0] = 1
    frames[1, :4, :4] = 0
    frames[3:, :, :, 2] = 1
    assert detect_scene_cuts(frames) == [3]
    assert detect_scene_cuts((frames * 255).byte()) == [3]
    assert detect_scene_cuts(frames[:1]) == []


def test_select_best_device(monkeypatch):
    activated = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: type("Properties", (), {"total_memory": (24, 96, 48)[i]})())
    monkeypatch.setattr(torch.cuda, "set_device", activated.append)
    assert select_best_device() == torch.device("cuda:1")
    assert select_best_device("cuda:2") == torch.device("cuda:2")
    assert activated == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_best_device() == torch.device("cpu")


def test_roi_crop_paste_roundtrip():
    source = torch.zeros(96, 128)
    source[24:56, 46:86] = 1
    box = compute_roi_box(source, 96, 128, min_size=48)
    x0, y0, x1, y1 = box
    bucket = choose_bucket_size(x1 - x0, y1 - y0, (64, 96))
    assert bucket == 64
    assert choose_bucket_size(145, 60, (64, 96)) == 96
    crop = crop_to_bucket(source[..., None], box, bucket)[..., 0]
    assert crop.shape == (64, 64)
    recovered = paste_roi_with_feather(crop, box, 96, 128, feather_px=4)
    torch.testing.assert_close((recovered > 0.5), source.bool())
    assert compute_roi_box(torch.zeros(5, 6), 96, 128) == (0, 0, 128, 96)
    edge = paste_roi_with_feather(torch.ones(16, 16), (0, 0, 16, 16), 32, 32, feather_px=4)
    assert edge[0, 0] == 1 and 0 < edge[15, 15] < 1


def test_build_trimap_band():
    mask = torch.zeros(21, 21)
    mask[5:16, 5:16] = 1
    fg, band, bg = build_trimap_band(mask, band_px=2)
    assert fg[10, 10] and band[5, 5] and band[3, 5] and bg[0, 0]
    assert ((fg.int() + band.int() + bg.int()) == 1).all()
    assert not build_trimap_band(mask, band_px=0)[1].any()


def test_estimate_foreground_rgb_removes_color_bleed():
    fg = torch.tensor([0.8, 0.1, 0.1]).view(1, 3, 1, 1)
    bg = torch.tensor([0.1, 0.9, 0.2]).view(1, 3, 1, 1)
    alpha = torch.tensor([0, 0, 0.2, 0.5, 0.8, 1, 1]).view(1, 1, 1, 7).expand(1, 1, 5, 7)
    composite = alpha * fg + (1 - alpha) * bg
    restored = estimate_foreground_rgb(composite, alpha)
    edge = ((alpha > 0) & (alpha < 1)).expand_as(restored)
    assert (restored - fg).abs()[edge].mean() < 0.03
    assert (composite - fg).abs()[edge].mean() > 0.15
    assert (restored[..., :2] == 0).all()
    torch.testing.assert_close(restored[..., -2:], fg.expand(1, 3, 5, 2))


def test_guided_target_matte_suppresses_distractors():
    target = torch.zeros(32, 40)
    target[6:25, 5:21] = 1
    other = torch.zeros_like(target)
    other[6:25, 21:30] = 1
    hypotheses = torch.full((3, 32, 40), -5.0)
    hypotheses[0, 6:25, 5:30] = 4
    hypotheses[1:, 6:25, 5:21] = 2
    hypotheses[2, 6:25, 5:30] = 3
    hypotheses[2, 6:25, 5:21] = 2
    alpha = guided_target_matte(target, hypotheses, other, band_px=3)
    assert alpha[14, 12] == 1
    assert alpha[14, 23] == 0 and alpha[0, 0] == 0
    assert 0.05 < alpha[14, 20] < 0.95


def test_temporal_stabilization_respects_motion_and_cuts():
    target = torch.zeros(4, 16, 16)
    target[:, 4:12, 4:12] = 1
    logits = torch.zeros(4, 3, 16, 16)
    logits[1] = 2
    logits[2:] = -2
    frames = torch.zeros(4, 16, 16, 3)
    frames[1, 4, 5] = 1
    frames[2:] = 1
    smooth = guided_target_matte(
        target, logits, band_px=2, frames_thwc=frames, temporal_strength=0.5, cut_frames=[2],
    )
    assert smooth[0, 4, 4] < smooth[1, 4, 4] < logits[1, 0, 4, 4].sigmoid()
    torch.testing.assert_close(smooth[1, 4, 5], logits[1, 0, 4, 5].sigmoid())
    torch.testing.assert_close(smooth[2, 4, 4], logits[2, 0, 4, 4].sigmoid())
