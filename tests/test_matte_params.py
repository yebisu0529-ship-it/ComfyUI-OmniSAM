from dataclasses import fields
from pathlib import Path
import subprocess
import sys
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from comfyui import nodes
from omnisam import cli, pipeline
from omnisam.backends.ben3 import BEN3Backend
from omnisam.matting import postprocess as matte
from omnisam.matting.roi import compute_roi_box
from omnisam.types import MatteConfig, RouteMode, SegmentRequest


@pytest.fixture(scope="module")
def ort_sdk():
    pytest.importorskip("onnxruntime", reason="ONNX Runtime required for app SDK tests")
    from app_sdk import omnisam_ort

    return omnisam_ort


@pytest.mark.parametrize(("field", "value"), [
    ("trimap_band_px", 65), ("trimap_band_px", 1.0), ("roi_pad_ratio", -1), ("roi_pad_ratio", float("nan")),
    ("roi_feather_px", True), ("roi_feather_px", 129), ("decontaminate_strength", -0.1),
])
def test_pipeline_matte_validation(field, value):
    with pytest.raises(ValueError, match=field):
        MatteConfig(**{field: value})


@pytest.mark.parametrize("config_name", ["MatteConfig", "ORTMatteConfig"])
@pytest.mark.parametrize(("kwargs", "message"), [
    ({"alpha_min": 1.1}, "alpha_min"), ({"alpha_max": -0.1}, "alpha_max"),
    ({"alpha_min": 0.9, "alpha_max": 0.1}, "alpha_min"),
    ({"alpha_gamma": 0.04}, "alpha_gamma"), ({"alpha_gamma": True}, "alpha_gamma"),
    ({"mask_grow_px": -65}, "mask_grow_px"), ({"mask_grow_px": True}, "mask_grow_px"),
    ({"edge_feather_px": float("inf")}, "edge_feather_px"), ({"edge_feather_px": -0.1}, "edge_feather_px"),
    ({"temporal_smooth": 1.1}, "temporal_smooth"), ({"temporal_motion_threshold": 0}, "temporal_motion_threshold"),
    ({"temporal_motion_threshold": float("inf")}, "temporal_motion_threshold"),
])
def test_common_matte_validation(config_name, kwargs, message, request):
    config = MatteConfig if config_name == "MatteConfig" else request.getfixturevalue("ort_sdk").ORTMatteConfig
    with pytest.raises(ValueError, match=message):
        config(**kwargs)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"background": "purple"}, "background"), ({"background": "custom", "custom_color_hex": "#AABBGG"}, "#RRGGBB"),
    ({"custom_color_hex": "#123"}, "#RRGGBB"), ({"invert_mask": 1}, "invert_mask"),
])
def test_ort_composite_validation(kwargs, message, ort_sdk):
    with pytest.raises(ValueError, match=message):
        ort_sdk.ORTMatteConfig(**kwargs)


@pytest.mark.parametrize(("field", "value"), [
    ("mask_threshold", 0.0), ("mask_threshold", 1.0), ("ref_presence_threshold", 1.1), ("ref_priority", -0.1),
    ("detection_threshold", float("nan")), ("new_det_thresh", float("inf")), ("detect_interval", True),
    ("detect_interval", 0), ("target_max_size", 1.0), ("target_max_size", 0), ("matte", None), ("invert_mask", 1),
    ("isolate_top", "no"), ("batch_is_video", 1),
])
def test_segment_request_validation(field, value):
    with pytest.raises(ValueError, match=field):
        SegmentRequest(**{field: value})


def test_default_fields_and_roi_threshold():
    assert [field.name for field in fields(SegmentRequest)][:17] == [
        "image", "frames", "prompt", "negative_prompt", "reference_images", "negative_reference_images", "points",
        "boxes", "detection_threshold", "new_det_thresh", "detect_interval", "isolate_top", "target_max_size",
        "roi_bucket_sizes", "device", "accel", "batch_is_video",
    ]
    assert not MatteConfig(trimap_band_px=12, temporal_motion_threshold=1).has_alpha_postprocess
    assert type(MatteConfig(alpha_max=1).alpha_max) is float
    assert type(MatteConfig(mask_grow_px=np.int64(3)).mask_grow_px) is int
    mask = torch.zeros(12, 16)
    mask[2:5, 3:9] = 0.3
    assert compute_roi_box(mask, 12, 16, 0, 1, threshold=0.25) == (3, 2, 9, 5)
    assert compute_roi_box(mask, 12, 16, 0, 1) == (0, 0, 16, 12)
    with pytest.raises(ValueError, match="threshold"):
        compute_roi_box(mask, 12, 16, threshold=float("nan"))


def test_ort_matte_normalizes_mask_grow_px(ort_sdk):
    assert type(ort_sdk.ORTMatteConfig(mask_grow_px=np.int64(3)).mask_grow_px) is int


@pytest.mark.parametrize("kwargs", [
    {}, {"alpha_min": 0.23, "alpha_max": 0.76, "alpha_gamma": 1.8},
    {"alpha_min": 0.5, "alpha_max": 0.5}, {"alpha_min": 0, "alpha_max": 0},
    {"mask_grow_px": 5}, {"mask_grow_px": -5}, {"mask_grow_px": 64}, {"mask_grow_px": -64},
    {"edge_feather_px": 2.5}, {"edge_feather_px": 64.0}, {"temporal_smooth": 0.7},
    {"temporal_smooth": 0.7, "temporal_motion_threshold": 1e-100},
    {"temporal_smooth": 0.7, "alpha_min": 0.12, "alpha_gamma": 2, "mask_grow_px": -1, "edge_feather_px": 0.75},
])
def test_alpha_refinement_matches_numpy(kwargs, ort_sdk):
    rng = np.random.default_rng(24)
    prev = rng.random((4, 15), dtype=np.float32)
    alpha = rng.random(prev.shape, dtype=np.float32)
    alpha[0, :4] = [-0.1, 0, 0.5, 1.1]
    frame = rng.random((*prev.shape, 4), dtype=np.float32)
    prev_frame = frame.copy()
    prev_frame[0, 4:, :3] = 1 - frame[0, 4:, :3]
    data = dict(frame_hwc=frame, prev_alpha_hw=prev, prev_frame_hwc=prev_frame)
    expected = ort_sdk.refine_alpha_frame_np(alpha, ort_sdk.ORTMatteConfig(**kwargs), **data)
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        actual = matte.refine_alpha_frame(
            torch.as_tensor(alpha, device=device), MatteConfig(**kwargs),
            **{name: torch.as_tensor(value, device=device) for name, value in data.items()},
        )
        for pt, np_result in zip(actual, expected, strict=True):
            assert pt.dtype == torch.float32 and np_result.dtype == np.float32
            np.testing.assert_allclose(pt.cpu().numpy(), np_result, rtol=0, atol=9e-6)


def test_replicate_padding_and_temporal_non_drift():
    wide = torch.full((2, 8), 0.3)
    for radius in (-64, 64):
        torch.testing.assert_close(matte.apply_mask_morphology(wide, radius), wide)
    torch.testing.assert_close(matte.apply_edge_feather(wide, 2.5), wide)
    alpha = torch.zeros(16, 16)
    alpha[5, 5] = 1
    first = torch.zeros(16, 16, 3)
    cfg = MatteConfig(temporal_smooth=0.7, mask_grow_px=3)
    previous = None
    for _ in range(10):
        refined, previous = matte.refine_alpha_frame(
            alpha, cfg, frame_hwc=first, prev_alpha_hw=previous, prev_frame_hwc=first,
        )
        assert refined.sum() == 49
        assert torch.equal(previous, alpha)
    zero = torch.zeros_like(alpha)
    for frame, history, expected in [(first, first, 0.7), (1 - first, first, 0), (first, None, 0)]:
        refined, _ = matte.refine_alpha_frame(zero, cfg, frame_hwc=frame, prev_alpha_hw=previous, prev_frame_hwc=history)
        assert refined.max().item() == pytest.approx(expected)


def test_wide_feather_matches_numpy_on_each_device(ort_sdk):
    alpha = np.random.default_rng(82).random((180, 320), dtype=np.float32)
    expected = ort_sdk.apply_edge_feather_np(alpha, 64.0)
    for device in ["cpu", *(f"cuda:{i}" for i in range(torch.cuda.device_count()))]:
        actual = matte.apply_edge_feather(torch.as_tensor(alpha, device=device), 64.0).cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=9e-6, err_msg=device)


@pytest.fixture
def fake_pipe(monkeypatch):
    pipe = pipeline.OmniSAMPipeline(device="cpu")
    monkeypatch.setattr(pipe, "_validate_matting", lambda: None)
    monkeypatch.setattr(pipe, "_run_ben", lambda rgb: SimpleNamespace(
        aux_logits=rgb.new_zeros((1, 1)), hyp_logits=rgb.new_zeros((1, 1, *rgb.shape[-2:])),
        dpt_path1=rgb, dpt_feat_half=rgb,
    ))
    inputs = Mock(side_effect=lambda rgb, *_args, **_kwargs: rgb)
    monkeypatch.setattr(pipeline, "build_fusion_inputs", inputs)
    monkeypatch.setattr(pipe, "_matting", SimpleNamespace(run_fusion=lambda rgb, *_: (
        rgb[:, :1] * 0 + 0.4, 1 - rgb, rgb[:, :1],
    )))
    return pipe, inputs


def test_fast_pipeline_settings_and_history(fake_pipe):
    pipe, inputs = fake_pipe
    frame = torch.full((2, 7, 9, 3), 0.2)
    baseline, baseline_composite = pipe.remove_background_fast(frame, resolution=512)
    defaults, defaults_composite = pipe.remove_background_fast(frame, resolution=512, matte=MatteConfig())
    assert torch.equal(baseline_composite, defaults_composite)
    for name in ("alpha", "fg_rgb", "rgba", "coarse_sam_mask"):
        assert torch.equal(getattr(baseline, name), getattr(defaults, name))
    inputs.reset_mock()
    result, composite = pipe.remove_background_fast(
        frame, resolution=512, matte=MatteConfig(
            trimap_band_px=13, alpha_min=0.3, alpha_gamma=2, temporal_smooth=0.7, decontaminate_strength=0,
        ), invert_mask=True, background="white",
    )
    assert [call.kwargs["band_px"] for call in inputs.call_args_list] == [13, 13]
    assert inputs.call_args_list[0].args[4] is None
    assert torch.equal(inputs.call_args_list[1].args[4], torch.full((1, 1, 512, 512), 0.4))
    assert torch.equal(result.fg_rgb, frame)
    torch.testing.assert_close(result.alpha, 1 - (((baseline.alpha - 0.3) / 0.7) ** 0.5))
    assert torch.equal(composite, torch.ones(3).lerp(frame, result.alpha[..., None]))
    no_decontam, _ = pipe.remove_background_fast(frame, resolution=512, decontaminate_fg=False)
    assert torch.equal(no_decontam.fg_rgb, frame)
    with pytest.raises(ValueError, match="cut_threshold"):
        pipe.remove_background_fast(frame, cut_threshold=float("nan"))


def test_tracking_options_and_inverted_blank_frame(fake_pipe, monkeypatch):
    pipe, inputs = fake_pipe
    frames = torch.full((4, 180, 196, 3), 0.3)
    tracks = torch.zeros(4, 180, 196)
    tracks[[0, 1, 3], 55:105, 45:140] = 0.4
    detections = iter(tracks)

    def detect(*_args, **_kwargs):
        target = next(detections)
        return {"target_prob": target, "distractor_prob": torch.zeros_like(target)}

    molmo = SimpleNamespace(make_reid_callback=Mock(), segment_frame=Mock(side_effect=detect))
    pipe.molmo, pipe.sam31 = molmo, object()
    roi, paste = Mock(wraps=pipeline.compute_roi_box), Mock(wraps=pipeline.paste_roi_with_feather)
    monkeypatch.setattr(pipeline, "compute_roi_box", roi)
    monkeypatch.setattr(pipeline, "paste_roi_with_feather", paste)
    request = SegmentRequest(
        frames=frames, prompt="女性", batch_is_video=False, invert_mask=True, matte=MatteConfig(
            roi_pad_ratio=0.3, roi_feather_px=3, alpha_min=0.1, decontaminate_strength=0,
        ), mask_threshold=0.3, ref_priority=0.6, ref_presence_threshold=0.2, use_latent_fallback=False,
        roi_bucket_sizes=(512,),
    )
    result = pipe.segment(request)
    for call in (molmo.make_reid_callback.call_args, *molmo.segment_frame.call_args_list):
        assert call.kwargs == dict(confidence_threshold=0.35, target_max_size=1024, mask_threshold=0.3,
                                   ref_priority=0.6, ref_presence_threshold=0.2, use_latent_fallback=False)
    assert roi.call_args.args[3] == 0.3 and roi.call_args.kwargs["threshold"] == 0.3
    assert paste.call_args.args[4] == 3
    assert torch.equal(result.alpha[2], torch.ones_like(result.alpha[2]))
    assert result.alpha[0, 80, 90].item() == pytest.approx(2 / 3)
    assert torch.equal(result.fg_rgb, frames)
    assert all(call.args[4] is None for call in inputs.call_args_list)
    with pytest.raises(ValueError, match="cut_threshold"):
        pipe.segment(request, cut_threshold=-0.1)


def test_tracked_alpha_history_blank_temporal_and_scene_cut(fake_pipe):
    pipe, inputs = fake_pipe
    frames = torch.zeros(5, 8, 8, 3)
    masks = torch.ones_like(frames[..., 0])
    masks[[2, 3]] = 0
    bundle = pipeline.TrackMaskBundle(masks, None, [], [3], RouteMode.FAST_SAM3)
    result = pipe._matte_tracks(
        frames, bundle, bundle.source_mode, (512,),
        matte=MatteConfig(temporal_smooth=0.7, alpha_gamma=2, decontaminate_strength=0), invert_mask=True,
    )
    expected = torch.tensor([0.4, 0.4, 0.28, 0, 0.12])
    torch.testing.assert_close(result.alpha[:, 0, 0], 1 - expected.sqrt())
    torch.testing.assert_close(inputs.call_args_list[1].args[4], torch.full((512, 512), 0.4))
    assert inputs.call_args_list[2].args[4] is None

    bright = torch.full((2, 8, 8, 3), 0.8)
    blank = pipeline.TrackMaskBundle(torch.zeros(2, 8, 8), None, [], [], RouteMode.FAST_SAM3)
    blank_res = pipe._matte_tracks(
        bright, blank, blank.source_mode, (512,), matte=MatteConfig(edge_feather_px=0.5),
    )
    assert torch.equal(blank_res.fg_rgb, bright)


def test_ben3_cpu_fp16_cast_restores_dtype_without_inference_tensors():
    class _StubDPT(nn.Module):
        def __init__(self):
            super().__init__()
            conv = nn.Conv2d(3, 64, 3, padding=1)
            self.conv = conv
            self.seg_head = SimpleNamespace(
                scratch=SimpleNamespace(refinenet1=nn.Conv2d(64, 256, 1)),
                mask_head=SimpleNamespace(upsample_2x=nn.Conv2d(256, 64, 1)),
            )
            self.add_module("_ref", self.seg_head.scratch.refinenet1)
            self.add_module("_up", self.seg_head.mask_head.upsample_2x)

        def forward(self, x):
            y = self.conv(x)
            r = self.seg_head.scratch.refinenet1(y)
            _ = self.seg_head.mask_head.upsample_2x(r)
            return torch.zeros(len(x), 3, x.shape[-2], x.shape[-1]), torch.zeros(len(x), 3)

    ben = BEN3Backend.__new__(BEN3Backend)
    ben.device = torch.device("cpu")
    ben.dtype = torch.float16
    ben.model = _StubDPT().half().eval()
    ben.mean = torch.zeros(1, 3, 1, 1)
    ben.std = torch.ones(1, 3, 1, 1)
    ben._forward_lock = Lock()

    out = ben.forward_with_features(torch.full((1, 3, 16, 16), 0.5))
    assert torch.isfinite(out.hyp_logits).all()
    assert next(ben.model.parameters()).dtype == torch.float16
    ben.model.requires_grad_(True)
    assert next(ben.model.parameters()).requires_grad


def test_comfyui_settings_and_existing_node_wiring():
    settings = nodes.OmniSAMMatteSettings()
    sliders = settings.INPUT_TYPES()["required"]
    defaults = MatteConfig()
    assert set(sliders) == {field.name for field in fields(defaults)}
    assert all(spec[1]["default"] == getattr(defaults, name) for name, spec in sliders.items())
    config, = settings.settings(alpha_min=0.2)
    assert config == MatteConfig(alpha_min=0.2)
    fast_optional = nodes.OmniSAMFastRemoveBG.INPUT_TYPES()["optional"]
    assert set(fast_optional) == {"matte_settings", "cut_threshold"}
    segment_optional = nodes.OmniSAMSegment.INPUT_TYPES()["optional"]
    assert {"matte_settings", "resolution", "decontaminate_fg", "invert_mask"} <= segment_optional.keys()
    advanced_optional = nodes.OmniSAMSegmentAdvanced.INPUT_TYPES()["optional"]
    assert advanced_optional.keys() - segment_optional.keys() == {
        "new_det_thresh", "detect_interval", "mask_threshold", "ref_priority", "ref_presence_threshold",
        "use_latent_fallback",
    }
    images = torch.zeros(1, 4, 4, 3)
    result = pipeline.OmniSAMPipeline._result(images[..., 0], images, images[..., 0], RouteMode.AUTO_FOREGROUND)
    pipe = SimpleNamespace(remove_background_fast=Mock(return_value=(result, result.rgba)),
                           segment=Mock(return_value=result))
    loaded = SimpleNamespace(run=lambda fn, _: fn(pipe), mode="ultra_fast_bg")
    nodes.OmniSAMFastRemoveBG().remove(loaded, images, matte_settings=config, cut_threshold=0.3)
    assert pipe.remove_background_fast.call_args.kwargs["matte"] is config
    assert pipe.remove_background_fast.call_args.kwargs["cut_threshold"] == 0.3
    nodes.OmniSAMSegmentAdvanced().segment(
        loaded, images, "cat", resolution=768, matte_settings=config, use_latent_fallback=False, mask_threshold=0.4,
    )
    req, = pipe.segment.call_args.args
    assert req.matte is config and req.target_max_size == 768 and req.roi_bucket_sizes == (512, 768)
    assert not req.use_latent_fallback and req.mask_threshold == 0.4


def test_refine_node_identity_resize_and_temporal(monkeypatch):
    node = nodes.OmniSAMRefineMatte()
    images = torch.zeros(2, 16, 12, 3)
    masks = torch.zeros(2, 16, 12)
    masks[0, 7, 6] = 1
    rgba, alpha, fg, _ = node.refine(images, masks)
    assert torch.equal(alpha, masks) and torch.equal(fg, images)
    assert torch.equal(rgba, torch.cat((images, masks[..., None]), -1))
    assert torch.equal(node.refine(images[:1], masks[0])[1], masks[:1])
    assert torch.equal(node.refine(images, masks[..., None])[1], masks)
    small_mask = torch.full((1, 2, 3, 1), 0.36)
    small_fg = torch.ones(1, 2, 3, 3)
    rgb, alpha, fg, rgba = node.refine(images, small_mask, foreground_rgb=small_fg, background="black", alpha_gamma=2)
    assert torch.equal(fg, torch.ones_like(images))
    torch.testing.assert_close(alpha, torch.full_like(masks, 0.6))
    assert torch.equal(rgb, rgba[..., 3:].expand_as(rgb))
    _, alpha, _, _ = node.refine(images, masks, mask_grow_px=3, edge_feather_px=1, temporal_smooth=0.7)
    torch.testing.assert_close(alpha[1], alpha[0] * 0.7)
    assert 49 < torch.count_nonzero(alpha[0]) < alpha[0].numel()
    assert not node.refine(images, masks, temporal_smooth=0.7, batch_is_video=False)[1][1].any()
    monkeypatch.setattr(nodes, "detect_scene_cuts", lambda *_args, **_kwargs: [1])
    assert not node.refine(images, masks, temporal_smooth=0.7)[1][1].any()
    inv_rgb, inv_alpha, inv_fg, _ = node.refine(
        torch.full_like(images, 0.2), masks, foreground_rgb=torch.full_like(images, 0.9), invert_mask=True,
        background="white",
    )
    assert torch.equal(inv_alpha, 1 - masks)
    assert torch.equal(inv_fg, torch.full_like(images, 0.2))
    assert torch.equal(inv_rgb[0, 0, 0], torch.full((3,), 0.2))

    estimate = Mock(return_value=torch.ones_like(images[:1]).movedim(-1, 1))
    monkeypatch.setattr(nodes, "estimate_foreground_rgb", estimate)
    rgb, alpha, fg, _ = node.refine(
        images, masks, invert_mask=True, background="custom", custom_color_hex="#FF0000",
        decontaminate_fg=True, decontaminate_strength=0.4,
    )
    assert torch.equal(alpha, 1 - masks) and torch.equal(fg, torch.full_like(images, 0.4))
    assert torch.equal(rgb[0, 7, 6], torch.tensor([1.0, 0.0, 0.0]))
    assert estimate.call_count == 2
    for i, call in enumerate(estimate.call_args_list):
        assert call.args[0].shape[0] == 1 and torch.equal(call.args[1], alpha[i:i + 1, None])


@pytest.mark.parametrize("flags", [
    ["--point", "1,2,4"], ["--point", "-1,2,0"], ["--point", "1,nan,1"], ["--point", "1,2"],
    ["--box", "6,0,1,8"], ["--box", "0,1,inf,5"], ["--alpha-max", "2"], ["--mask-grow", "65"],
    ["--background", "custom", "--custom-color-hex", "#x12345"],
])
def test_cli_rejects_invalid_args(flags, monkeypatch, capsys):
    infer = Mock()
    monkeypatch.setattr(cli, "_inference", infer)
    with pytest.raises(SystemExit) as exc:
        cli.main(["segment", "--input", "unused", "--output", "unused", *flags])
    assert exc.value.code == 2 and "error:" in capsys.readouterr().err
    infer.assert_not_called()


def test_cli_wires_geometry_matte_and_compositing(monkeypatch):
    frames = torch.ones(1, 12, 12, 3)
    result = pipeline.OmniSAMPipeline._result(frames[..., 0] * 0.5, frames, frames[..., 0], RouteMode.FAST_SAM3)
    pipe = SimpleNamespace(segment=Mock(return_value=result), remove_background_fast=Mock(return_value=(result, frames)))
    monkeypatch.setattr(cli, "_read_input", lambda *_: (frames, 24))
    monkeypatch.setattr(cli.OmniSAMPipeline, "from_unified", Mock(return_value=pipe))
    save = Mock()
    monkeypatch.setattr(cli, "_save_outputs", save)
    common = ["--input", "unused", "--output", "unused"]
    cli.main(["segment", *common, "--point", "1,2.5,1", "--point", "10,1,0", "--box", "0,2,12,10",
              "--alpha-min", "0.2", "--mask-grow", "3", "--no-latent-fallback", "--no-isolate-top",
              "--roi-pad-ratio", "0.4", "--roi-feather", "7", "--detect-interval", "5", "--new-det-thresh", "0.6",
              "--detection-threshold", "0.2", "--ref-priority", "0.7", "--ref-presence-threshold", "0.1",
              "--mask-threshold", "0.4"])
    req, = pipe.segment.call_args.args
    assert req.points == ((1, 2.5, 1), (10, 1, 0)) and req.boxes == ((0, 2, 12, 10),)
    assert req.matte == MatteConfig(alpha_min=0.2, mask_grow_px=3, roi_pad_ratio=0.4, roi_feather_px=7)
    assert (req.detection_threshold, req.new_det_thresh, req.detect_interval) == (0.2, 0.6, 5)
    assert (req.ref_priority, req.ref_presence_threshold, req.mask_threshold) == (0.7, 0.1, 0.4)
    assert not req.use_latent_fallback and not req.isolate_top
    assert torch.equal(save.call_args.args[2], frames * 0.5)
    cli.main(["remove-bg", *common, "--no-batch-is-video", "--no-decontaminate-fg", "--invert-mask", "--trimap-band", "7",
              "--temporal-smooth", "0.7", "--temporal-motion-threshold", "0.2", "--decontaminate-strength", "0.1"])
    args = pipe.remove_background_fast.call_args.kwargs
    assert args["matte"] == MatteConfig(
        trimap_band_px=7, temporal_smooth=0.7, temporal_motion_threshold=0.2, decontaminate_strength=0.1,
    )
    assert args["invert_mask"] and not args["batch_is_video"] and not args["decontaminate_fg"]
    with pytest.raises(SystemExit):
        cli.main(["segment", *common, "--point", "12,1,1"])


@pytest.fixture
def ort_models(tmp_path, export_python):
    code = """
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

def tensor(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

buckets = [1, 1, 8, 8]
rgb_shape = [1, 3, 8, 8]
hidden_shape = [1, 128, 2, 2]
alpha = np.zeros(buckets, dtype=np.float32)
alpha[0, 0, 3:5, 3:5] = 0.4
fg = np.zeros(rgb_shape, dtype=np.float32)
fg[:, 2] = 1
inputs = [tensor("pixels", rgb_shape)]
outputs = [tensor("alpha", buckets), tensor("fg_rgb", rgb_shape)]
weights = [numpy_helper.from_array(alpha, "base"), numpy_helper.from_array(fg, "blue")]
ops = [helper.make_node("Identity", ["blue"], ["fg_rgb"])]
still_graph = helper.make_graph(
    [*ops, helper.make_node("Identity", ["base"], ["alpha"])], "still", inputs, outputs, weights,
)
video_graph = helper.make_graph(
    [*ops, helper.make_node("Mul", ["prev_valid", "delta"], ["offset"]),
     helper.make_node("Add", ["base", "offset"], ["alpha"]),
     helper.make_node("Identity", ["h_prev"], ["h_next"])], "video",
    [*inputs, tensor("prev_alpha", buckets), tensor("prev_rgb", rgb_shape), tensor("prev_valid", [1, 1, 1, 1]),
     tensor("h_prev", hidden_shape)], [*outputs, tensor("h_next", hidden_shape)],
    [*weights, numpy_helper.from_array(np.array(0.5, dtype=np.float32), "delta")],
)
for graph, path in zip((still_graph, video_graph), sys.argv[1:], strict=True):
    onnx.save(helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 13)]), path)
"""
    paths = [tmp_path / "still.onnx", tmp_path / "video.onnx"]
    run = subprocess.run([str(export_python), "-c", code, *map(str, paths)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    return paths


def test_ort_session_defaults_cut_reset_and_raw_history(ort_sdk, ort_models):
    image = Image.new("RGB", (8, 8))
    still = ort_sdk.OmniSAMStillSession(ort_models[0], ["CPUExecutionProvider"])
    old, alpha, _ = still.cutout_image(image)
    new, defaults_alpha, _ = still.cutout_image(image, ort_sdk.ORTMatteConfig())
    assert old.tobytes() == new.tobytes() and np.array_equal(alpha, defaults_alpha)
    session = ort_sdk.OmniSAMVideoSession(ort_models[1], ["CPUExecutionProvider"])
    config = ort_sdk.ORTMatteConfig(temporal_smooth=0.7, mask_grow_px=2, invert_mask=True)
    first, first_alpha, _ = session.step(image, config=config)
    _, second_alpha, _ = session.step(image, config=config)
    assert session._prev_alpha[0, 0, 0, 0] == 0.5
    assert session._prev_alpha[0, 0, 3, 3] == pytest.approx(0.9)
    assert session._prev_smooth_alpha[0, 0] == pytest.approx(0.3 * (128 / 255))
    assert not np.array_equal(first_alpha, second_alpha)
    last, last_alpha, _ = session.step(image, config=config, reset=True)
    assert first.tobytes() == last.tobytes() and np.array_equal(first_alpha, last_alpha)
    cutouts = session.cutout_frames([image, image, image], cut_indices={2}, config=config)
    assert cutouts[0].tobytes() == cutouts[2].tobytes()

    red_img = Image.new("RGB", (8, 8), (200, 40, 20))
    inv_cfg = ort_sdk.ORTMatteConfig(invert_mask=True)
    still_inv, _, still_fg = still.cutout_image(red_img, inv_cfg)
    assert still_inv.getpixel((0, 0))[:3] == (200, 40, 20)
    assert np.allclose(still_fg[0, 0], [200 / 255, 40 / 255, 20 / 255], atol=1e-4)
    vid_inv, _, vid_fg = session.step(red_img, reset=True, config=inv_cfg)
    assert vid_inv.getpixel((0, 0))[:3] == (200, 40, 20)
    assert np.allclose(vid_fg[0, 0], [200 / 255, 40 / 255, 20 / 255], atol=1e-4)
    session.step(red_img, config=inv_cfg)
    assert 0.0 <= float(session._prev_alpha.min()) <= float(session._prev_alpha.max()) <= 1.0


@pytest.mark.parametrize("video", [False, True])
def test_ort_cli_tuned_output_without_torch(ort_sdk, ort_models, tmp_path, video):
    image = Image.new("RGB", (8, 8))
    if video:
        source, output = tmp_path / "frames", tmp_path / "out"
        source.mkdir()
        for i in range(2):
            image.save(source / f"{i}.png")
    else:
        source, output = tmp_path / "in.png", tmp_path / "out.png"
        image.save(source)
    code = """
import runpy
import sys

class NoTorch:
    def find_spec(self, fullname, _path=None, _target=None):
        if fullname.split(".")[0] == "torch":
            raise AssertionError("Unexpected torch import")

sys.meta_path.insert(0, NoTorch())
runpy.run_path(sys.argv.pop(1), run_name="__main__")
assert "torch" not in sys.modules
"""
    sdk = Path(ort_sdk.__file__).resolve()
    run = subprocess.run(
        [sys.executable, "-c", code, str(sdk), "--model", str(ort_models[video]), "--input", str(source),
         "--output", str(output), "--alpha-min", "0.1", "--mask-grow", "1", "--edge-feather", "0.5",
         "--background", "white", *(["--video", "--temporal-smooth", "0.7"] if video else [])],
        capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    with Image.open(output / "0.png" if video else output) as result:
        assert result.mode == "RGB"
        assert result.getpixel((0, 0)) == (255, 255, 255) and result.getpixel((3, 3))[0] < 200
    if video:
        with Image.open(output / "1.png") as result:
            assert 0 < result.getpixel((0, 0))[0] < 255
