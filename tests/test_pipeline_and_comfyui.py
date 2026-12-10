import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
import torch

from omnisam.backends.sam31 import SAM31Backend
from omnisam.matting.color_decontam import estimate_foreground_rgb
from omnisam.pipeline import OmniSAMPipeline
from omnisam.quant.packer import DEFAULT_UNIFIED_PATH
from omnisam.router import detect_scene_cuts
from omnisam.types import AccelMode, RouteMode, SegmentRequest, cuda_device_guard, select_best_device

from .conftest import REPO_ROOT, get_sample_image, require_files

pytestmark = pytest.mark.real_gpu


@pytest.fixture(scope="module")
def device(comfy_root):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the unified pipeline")
    require_files(DEFAULT_UNIFIED_PATH)
    return select_best_device("auto")


@pytest.fixture(scope="module")
def shim(comfy_root):
    path = comfy_root / "custom_nodes/ComfyUI-OmniSAM/__init__.py"
    if not path.is_file():
        pytest.skip(f"ComfyUI plugin shim is unavailable: {path}")
    return path


def read_image(path, size=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size is not None:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(image)).float().div_(255)


@pytest.fixture(scope="module")
def sample():
    image = read_image(get_sample_image(), (256, 448))
    reference = read_image(get_sample_image("ref"), (256, 448))
    left = torch.cat((image, torch.zeros_like(image), torch.zeros_like(image)), dim=1)
    right = torch.cat((torch.ones_like(image), torch.ones_like(image), image), dim=1)
    frames = torch.stack([scene.roll(2 * i, dims=1) for scene in (left, right) for i in range(3)])
    assert detect_scene_cuts(frames) == [3]
    return image, reference, frames


def assert_result(result, frames):
    assert result.alpha.shape == result.coarse_sam_mask.shape == frames.shape[:-1]
    assert result.fg_rgb.shape == frames.shape
    assert result.rgba.shape == (*frames.shape[:-1], 4)
    assert torch.equal(result.rgba[..., 3], result.alpha)
    assert torch.equal(result.rgba[..., :3], result.fg_rgb)
    for tensor in (result.alpha, result.fg_rgb, result.rgba, result.coarse_sam_mask):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all() and tensor.min() >= 0 and tensor.max() <= 1
    assert set(result.timings_ms) == {"route_ms", "track_ms", "matting_ms", "total_ms"}
    assert all(timing >= 0 for timing in result.timings_ms.values())
    assert result.timings_ms["total_ms"] == pytest.approx(sum(
        result.timings_ms[name] for name in ("route_ms", "track_ms", "matting_ms")
    ))


def test_fast_bg_real_image(device):
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    pipeline = OmniSAMPipeline.from_unified(
        device=device, accel=AccelMode.EAGER, load_sam=False, load_molmo=False,
    )
    assert pipeline.sam31 is pipeline.molmo is None
    image = read_image(get_sample_image())
    result, composite = pipeline.remove_background_fast(image, resolution=512, background="green")
    peak = torch.cuda.max_memory_allocated(device) - baseline
    assert_result(result, image[None])
    assert peak < 900_000_000
    print(f"Fast BG 512 on {device}: {peak:,} B peak allocated (load + first inference), "
          f"{result.timings_ms['total_ms']:.2f} ms first inference")
    assert 0.05 < float((result.alpha > 0.5).float().mean()) < 0.95
    assert ((result.alpha > 0.01) & (result.alpha < 0.99)).any()
    opaque = result.alpha >= 0.999
    torch.testing.assert_close(result.fg_rgb[opaque], image[None][opaque], rtol=0, atol=0.002)
    expected = torch.tensor([0., 1., 0.]).lerp(result.fg_rgb, result.alpha[..., None])
    torch.testing.assert_close(composite, expected)
    inverted, transparent = pipeline.remove_background_fast(image, resolution=512, invert_mask=True)
    torch.testing.assert_close(inverted.alpha, 1 - result.alpha)
    assert transparent is inverted.rgba
    print(f"Fast BG 512 warm inference (transparent): {inverted.timings_ms['total_ms']:.2f} ms")


def test_unified_routes_on_still_and_cut_clip(device, sample):
    image, reference, frames = sample
    pipeline = OmniSAMPipeline.from_unified(device=device, accel=AccelMode.EAGER)
    assert pipeline.sam31.image_norm == "signed"
    for route, prompts in (
        (RouteMode.AUTO_FOREGROUND, {}),
        (RouteMode.FAST_SAM3, {"prompt": "person"}),
        (RouteMode.FULL_SEMANTIC, {
            "prompt": "女性", "reference_images": (torch.cat((reference, reference[..., :1]), dim=-1),),
        }),
    ):
        still_image = torch.cat((image, torch.zeros_like(image[..., :1])), dim=-1)
        still = pipeline.segment(SegmentRequest(image=still_image, **prompts), route_override=route)
        assert_result(still, image[None])
        assert still.route == route and (still.alpha > 0.5).any(), route
        with patch.object(pipeline, "_refine", wraps=pipeline._refine) as refine:
            video = pipeline.segment(SegmentRequest(frames=frames, **prompts), route_override=route)
        assert_result(video, frames)
        assert video.route == route
        assert (video.alpha > 0.5).flatten(1).any(dim=1).all(), route
        assert refine.call_count == 6
        assert [i for i, call in enumerate(refine.call_args_list) if call.args[5] is None] == [0, 3]
        if route != RouteMode.AUTO_FOREGROUND:
            left = video.coarse_sam_mask[:, :, :256].sum((1, 2))
            right = video.coarse_sam_mask[:, :, 512:].sum((1, 2))
            assert (left[:3] > right[:3]).all() and (right[3:] > left[3:]).all()
        print(f"{route}: still {still.timings_ms}, clip {video.timings_ms}")


def test_comfyui_discovery_and_real_execution(device, sample, monkeypatch, comfy_root, shim):
    image, _, frames = sample
    monkeypatch.syspath_prepend(str(comfy_root))
    spec = importlib.util.spec_from_file_location("ComfyUI-OmniSAM", shim)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nodes = module.NODE_CLASS_MAPPINGS
    contracts = {
        "OmniSAMFastBGLoader": ("OMNISAM_BG_PIPE",),
        "OmniSAMFastRemoveBG": ("IMAGE", "MASK", "IMAGE", "IMAGE"),
        "OmniSAMUnifiedLoader": ("OMNISAM_PIPE",),
        "OmniSAMSegment": ("MASK", "IMAGE", "IMAGE", "MASK"),
        "OmniSAMSegmentAdvanced": ("MASK", "IMAGE", "IMAGE", "MASK"),
        "OmniSAMMatteSettings": ("OMNISAM_MATTE_SETTINGS",),
        "OmniSAMRefineMatte": ("IMAGE", "MASK", "IMAGE", "IMAGE"),
    }
    assert set(nodes) == set(module.NODE_DISPLAY_NAME_MAPPINGS) == set(contracts)
    for name, contract in contracts.items():
        assert nodes[name].RETURN_TYPES == contract
        assert nodes[name].INPUT_TYPES()["required"]
    checkpoint = DEFAULT_UNIFIED_PATH.name
    bg_loader = nodes["OmniSAMFastBGLoader"]()
    full_loader = nodes["OmniSAMUnifiedLoader"]()
    for loader in (bg_loader, full_loader):
        assert checkpoint in loader.INPUT_TYPES()["required"]["checkpoint"][0]
    bg, = bg_loader.load(checkpoint, "ultra_fast_bg", "eager", "auto")
    assert bg_loader.load(checkpoint, "ultra_fast_bg", "eager", str(device))[0] is bg
    assert bg.pipe.molmo is bg.pipe.sam31 is None
    full, = full_loader.load(checkpoint, "eager", "auto")
    bg_node = nodes["OmniSAMFastRemoveBG"]()
    seg_node = nodes["OmniSAMSegment"]()
    settings, = nodes["OmniSAMMatteSettings"]().settings()
    refine_node = nodes["OmniSAMRefineMatte"]()
    for images in (image[None], frames[:4]):
        rgb, alpha, fg, rgba = bg_node.remove(bg, images, 512, offload_after_run=True, matte_settings=settings)
        assert fg.shape == images.shape
        torch.testing.assert_close(rgb, rgba)
        composite, refined, _, _ = refine_node.refine(images, alpha, foreground_rgb=fg, background="green")
        torch.testing.assert_close(refined, alpha)
        torch.testing.assert_close(composite, fg.new_tensor((0, 1, 0)).lerp(fg, alpha[..., None]))
        assert bg.pipe.device.type == "cpu"
        target, seg_fg, seg_rgba, coarse = seg_node.segment(full, images, "女性", offload_after_run=True)
        assert alpha.shape == target.shape == coarse.shape == images.shape[:-1]
        assert seg_fg.shape == images.shape
        assert rgba.shape == seg_rgba.shape == (*images.shape[:-1], 4)
        assert full.pipe.device.type == "cpu"
        for value in (rgb, alpha, fg, rgba, target, seg_fg, seg_rgba, coarse):
            assert value.device.type == "cpu" and value.dtype == torch.float32
            assert value.is_contiguous() and 0 <= float(value.min()) <= float(value.max()) <= 1
        assert (target > 0.5).any()


def _count_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        count = 0
        while capture.read()[0]:
            count += 1
        return count
    finally:
        capture.release()


def test_cli_still_video_and_showcase(device, sample, tmp_path):
    _, _, frames = sample
    still = get_sample_image()
    proof = os.getenv("OMNISAM_UNIT5_PROOF")
    output = Path(proof) if proof else tmp_path
    output.mkdir(parents=True, exist_ok=True)
    clip = output / "scene-cut.mp4"
    height, width = frames.shape[1:3]
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 12, (width, height))
    assert writer.isOpened()
    try:
        for frame in frames:
            pixels = frame.mul(255).round().byte().numpy()
            writer.write(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    for command, extra in (("remove-bg", []), ("segment", ["--prompt", "女性"])):
        composite_mode = "RGBA" if command == "remove-bg" else "RGB"
        for name, source in (("still", still), ("video", clip)):
            dest = output / f"{command}-{name}"
            args = [
                sys.executable, "-X", "utf8", "-m", "omnisam.cli", command,
                "--input", str(source), "--output", str(dest), "--accel", "eager",
                "--resolution", "512", "--png-sequence", *extra,
            ]
            run = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=180)
            assert run.returncode == 0, run.stdout + run.stderr
            if name == "still":
                for file, mode in (("rgba", "RGBA"), ("alpha", "L"), ("fg", "RGB"), ("composite", composite_mode)):
                    with Image.open(dest / f"{file}.png") as generated:
                        assert generated.mode == mode and generated.getbbox()
            else:
                assert all(_count_video(dest / f"{name}.mp4") == 6 for name in ("alpha", "composite"))
                with Image.open(dest / "rgba/000005.png") as generated:
                    assert generated.mode == "RGBA" and generated.size == (width, height)
                with Image.open(dest / "composite/000005.png") as generated:
                    assert generated.mode == composite_mode and generated.size == (width, height)

    if proof:
        _showcase(device, output)


@torch.inference_mode()
def _showcase(device, output):
    from omnisam.matting.roi import crop_to_bucket

    image = read_image(still)
    height, width = image.shape[:2]
    pipeline = OmniSAMPipeline.from_unified(device=device, accel=AccelMode.EAGER, load_molmo=False)
    sam = pipeline.sam31.detect_image(image, text="person")["target_mask"].cpu()
    rgb = crop_to_bucket(image, (0, 0, width, height), 512).permute(2, 0, 1)[None]
    ben = pipeline.ben3.forward_with_features(rgb)
    best = ben.hyp_logits[0, ben.aux_logits[0].argmax()].float().sigmoid().cpu()
    best = torch.nn.functional.interpolate(best[None, None], (height, width), mode="bilinear", align_corners=False)[0, 0]

    def rgba(alpha):
        value = torch.cat((image, alpha[..., None]), dim=-1).mul(255).round().byte().numpy()
        return Image.fromarray(value)

    def read_rgba(command):
        with Image.open(output / f"{command}-still/rgba.png") as saved:
            return saved.convert("RGBA")

    panels = (
        ("Input", rgba(torch.ones_like(sam))),
        ("Raw SAM 3.1", rgba(sam)),
        ("Raw BEN3", rgba(best)),
        ("OmniSAM Fast BG", read_rgba("remove-bg")),
        ('OmniSAM Full · 女性', read_rgba("segment")),
    )
    tile_width, tile_height, gutter = 294, 504, 14
    sheet = Image.new("RGB", (len(panels) * (tile_width + gutter) + gutter, 564), "#10151d")
    draw = ImageDraw.Draw(sheet)
    for font_name in ("YuGothM.ttc", "NotoSansCJK-Regular.ttc", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(font_name, 22)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()
    for index, (label, panel) in enumerate(panels):
        x = gutter + index * (tile_width + gutter)
        draw.text((x + 12, 14), label, fill="#eef2f6", font=font)
        tile = Image.new("RGBA", (tile_width, tile_height), "#384758")
        panel.thumbnail(tile.size, Image.Resampling.LANCZOS)
        tile.alpha_composite(panel, ((tile_width - panel.width) // 2, (tile_height - panel.height) // 2))
        sheet.paste(tile.convert("RGB"), (x, 46))
    sheet.save(output.parent / "unit5_e2e_showcase.png")


def test_cuda_guard_restores_current_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    with torch.cuda.device(0):
        assert select_best_device("cuda:1") == torch.device("cuda:1")
        assert torch.cuda.current_device() == 0
        with pytest.raises(RuntimeError, match="run failed"):
            with cuda_device_guard(torch.device("cuda:1")):
                assert torch.cuda.current_device() == 1
                raise RuntimeError("run failed")
        assert torch.cuda.current_device() == 0


def test_compile_offload_releases_cuda_memory(device):
    from comfyui.nodes import _LoadedPipeline, OmniSAMFastRemoveBG

    previous = (device.index + 1) % torch.cuda.device_count()
    with torch.cuda.device(previous):
        with cuda_device_guard(device):
            torch.cuda.empty_cache()
            baseline = torch.cuda.memory_reserved(device)
        pipeline = OmniSAMPipeline.from_unified(
            device=device, accel=AccelMode.COMPILE, load_sam=False, load_molmo=False,
        )
        assert pipeline._matting.mode == "default"
        assert torch.cuda.current_device() == previous
        handle = _LoadedPipeline(pipeline, device, "ultra_fast_bg")
        image = read_image(get_sample_image(), (192, 128))
        with patch.object(pipeline, "offload_to_cpu", wraps=pipeline.offload_to_cpu) as offload:
            OmniSAMFastRemoveBG().remove(handle, image[None], 512, offload_after_run=True)
        offload.assert_called_once()
        assert torch.cuda.current_device() == previous
        assert pipeline.device.type == "cpu"
        assert pipeline._sam_trunk is pipeline._matting is pipeline._trt is pipeline._trt_ben3 is None
        assert next(pipeline.ben3.model.parameters()).dtype == torch.float16
        assert torch.cuda.memory_reserved(device) - baseline < 64 * 1024**2


def test_trt_offload_releases_cuda_memory(device):
    import gc

    with cuda_device_guard(device):
        gc.collect()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_reserved(device)
        free_before, _ = torch.cuda.mem_get_info(device)
    pipeline = OmniSAMPipeline.from_unified(
        device=device, accel=AccelMode.TENSORRT, load_sam=False, load_molmo=False,
    )
    assert pipeline._trt is not None and pipeline._trt_ben3 is not None
    still = get_sample_image()
    image = read_image(still, (256, 256))
    result, _ = pipeline.remove_background_fast(image, resolution=512)
    assert_result(result, image[None])
    pipeline.offload_to_cpu()
    assert pipeline.device.type == "cpu"
    assert pipeline._sam_trunk is pipeline._matting is pipeline._trt is pipeline._trt_ben3 is None
    assert torch.cuda.memory_reserved(device) - baseline < 64 * 1024**2
    with cuda_device_guard(device):
        free_after, _ = torch.cuda.mem_get_info(device)
    assert free_before - free_after < 128 * 1024**2
    cpu_small = read_image(still, (128, 128))
    cpu_result, _ = pipeline.remove_background_fast(cpu_small, resolution=512)
    assert_result(cpu_result, cpu_small[None])


def test_offload_restores_sam_trunk_and_releases_compiled_wrapper():
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    trunk = torch.nn.Identity()
    backbone = SimpleNamespace(trunk=trunk, position_encoding=SimpleNamespace(_cache={}))
    sam = SimpleNamespace(_backbone=backbone, model=trunk, clip=torch.nn.Identity())

    pipe = OmniSAMPipeline(sam31=sam, device=select_best_device(), accel=AccelMode.COMPILE)
    runner_ref = ref(pipe._sam_trunk)
    assert runner_ref().mode == "default"
    assert "forward" in vars(trunk)
    pipe.offload_to_cpu()
    assert runner_ref() is None
    assert "forward" not in vars(trunk)
    assert torch.equal(trunk(torch.ones(1)), torch.ones(1))

    pipe.to(select_best_device())
    runner_ref = ref(pipe._sam_trunk)
    del pipe
    assert runner_ref() is None
    assert torch.equal(trunk(torch.ones(1)), torch.ones(1))


@pytest.fixture
def stub_pipe(monkeypatch):
    pipe = OmniSAMPipeline(device="cpu", accel=AccelMode.EAGER)
    monkeypatch.setattr(pipe, "_validate_matting", lambda: None)
    monkeypatch.setattr(pipe, "_run_ben", lambda rgb: SimpleNamespace(
        aux_logits=torch.zeros(1, 1), hyp_logits=torch.zeros(1, 1, *rgb.shape[-2:]),
    ))

    def refine(rgb, target, other, ben, box, history, prev_alpha, prev_rgb):
        alpha = rgb.new_full((1, 1, *rgb.shape[-2:]), 0.25 if history is None else 0.75)
        return alpha, torch.zeros_like(rgb), rgb.new_zeros((1, 1, 1, 1))

    monkeypatch.setattr(pipe, "_refine", refine)
    return pipe


@pytest.mark.parametrize("decontaminate", [False, True])
def test_inverted_rgba_uses_original_colors(stub_pipe, decontaminate):
    rgb = torch.linspace(0.2, 0.9, 8 * 8 * 3).reshape(1, 8, 8, 3)
    rgba = torch.cat((rgb, torch.zeros_like(rgb[..., :1])), dim=-1)
    result, composite = stub_pipe.remove_background_fast(
        rgba, resolution=512, invert_mask=True, decontaminate_fg=decontaminate,
    )
    expected_alpha = torch.full((1, 8, 8), 0.75)
    torch.testing.assert_close(result.alpha, expected_alpha)
    expected_fg = rgb
    if decontaminate:
        expected_fg = estimate_foreground_rgb(rgb.permute(0, 3, 1, 2), expected_alpha[:, None]).permute(0, 2, 3, 1)
    torch.testing.assert_close(result.fg_rgb, expected_fg)
    torch.testing.assert_close(composite, torch.cat((expected_fg, expected_alpha[..., None]), dim=-1))


def test_still_batch_drops_temporal_history(stub_pipe):
    frames = torch.zeros(2, 8, 8, 4)
    frames[0, :, :4, 0] = frames[1, :, 4:, 0] = 1
    stub_pipe.sam31 = SimpleNamespace(
        detect_image=lambda frame, **_: {
            "target_mask": frame[..., 0], "distractor_mask": torch.zeros_like(frame[..., 0]),
        },
    )
    result, _ = stub_pipe.remove_background_fast(frames, resolution=512, batch_is_video=False)
    temporal, _ = stub_pipe.remove_background_fast(frames, resolution=512)
    torch.testing.assert_close(result.alpha, torch.full((2, 8, 8), 0.25))
    torch.testing.assert_close(temporal.alpha[:, 0, 0], torch.tensor([0.25, 0.75]))
    result = stub_pipe.segment(SegmentRequest(
        frames=frames, prompt="person", roi_bucket_sizes=(512,), batch_is_video=False,
    ))
    torch.testing.assert_close(result.coarse_sam_mask, frames[..., 0])
    torch.testing.assert_close(result.alpha, torch.full((2, 8, 8), 0.25))


@pytest.mark.parametrize("route", [RouteMode.FAST_SAM3, RouteMode.FULL_SEMANTIC])
def test_video_recovers_after_blank_start(stub_pipe, route):
    frames = torch.zeros(5, 8, 8, 3)
    frames[2:, :, :4, 0] = 1
    sam = SAM31Backend.__new__(SAM31Backend)
    sam.device = torch.device("cpu")
    sam.dtype = torch.float32
    sam._backbone = None
    sam._unpack_masks = lambda chunk: chunk
    seeds = frames[2, ..., 0]
    reidentified = []
    detections = []
    sam.encode_english_clip = lambda prompt: (detections.append(prompt) or torch.ones(1, 1), torch.ones(1, 1))
    sam.detect_from_embeddings = lambda frame, *args: {
        "scores": (frame.max() * 20 - 10).reshape(1, 1),
        "masks": frame[:, :1] > 0.5,
    }
    sam.detect_image = lambda frame, **_: {
        "target_mask": frame[..., 0], "distractor_mask": torch.zeros_like(seeds),
    }

    def identify(frame, index):
        reidentified.append(index)
        return None if index == 0 else frame[..., 0]

    def track(backbone, clip, initial, detect, *, detect_interval, **kwargs):
        assert detect_interval == 1
        if route == RouteMode.FULL_SEMANTIC:
            torch.testing.assert_close(clip, frames[2:].movedim(-1, 1))
            assert initial is not None and detect is None
            return {"packed_masks": (clip[:, :1] > 0.5), "scores": [1.0]}
        assert initial is None and detect is not None
        masks = torch.zeros_like(clip[:, :1], dtype=torch.bool)
        for index, frame in enumerate(clip.split(1)):
            found = detect(frame)
            if found["scores"].sigmoid().item() > kwargs["new_det_thresh"]:
                masks[index:] = found["masks"]
                break
        return {"packed_masks": masks, "scores": [1.0]}

    sam.tracker = SimpleNamespace(track_video_with_detection=track)
    stub_pipe.sam31 = sam
    stub_pipe.molmo = SimpleNamespace(make_reid_callback=lambda *args, **kwargs: identify)
    request = SegmentRequest(frames=frames, prompt="person", new_det_thresh=0.6)
    tracks = stub_pipe._track(frames, request, route, [])
    assert tracks.target_masks.device.type == "cpu" and tracks.target_masks.dtype == torch.bool
    assert tracks.distractor_masks is None
    torch.testing.assert_close(tracks.target_masks, frames[..., 0].bool())
    assert reidentified == ([0, 1, 2] if route == RouteMode.FULL_SEMANTIC else [])
    assert detections == (["person"] if route == RouteMode.FAST_SAM3 else [])
    result = stub_pipe._matte_tracks(frames, tracks, route, (512,))
    assert not result.alpha[:2].any() and result.alpha[2:].any()


def test_trt_unavailable_preserves_compiled_matting(monkeypatch):
    from contextlib import nullcontext
    from omnisam import pipeline as implementation

    ben = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float16, model=torch.nn.Identity(),
                          mean=torch.zeros(1), std=torch.ones(1))
    fusion = torch.nn.Identity()
    for component in (ben.model, fusion, ben.mean, ben.std):
        monkeypatch.setattr(component, "to", lambda *args, value=component, **kwargs: value)
    compiled = object()
    monkeypatch.setattr(implementation, "cuda_device_guard", lambda device: nullcontext())
    monkeypatch.setattr(implementation, "CompiledMattingRunner", lambda *args, **kwargs: compiled)
    monkeypatch.setattr(implementation, "load_or_fallback_trt_ben3", lambda *args, **kwargs: (ben, "eager"))
    monkeypatch.setattr(implementation, "load_or_fallback_trt_fusion", lambda *args, **kwargs: (fusion, "eager"))
    pipe = OmniSAMPipeline(ben3=ben, alpha_fusion=fusion, device="cuda:1", accel=AccelMode.TENSORRT)
    assert pipe._matting is compiled and pipe._trt is None and pipe._trt_ben3 is None


def test_cache_keeps_two_recent_pipelines_and_offloads_eviction(monkeypatch):
    from collections import OrderedDict
    from comfyui import nodes

    offloaded = []
    monkeypatch.setattr(nodes, "_CACHE", OrderedDict())
    monkeypatch.setattr(nodes, "_checkpoints", lambda: {key: Path(key) for key in "abc"})
    monkeypatch.setattr(nodes.OmniSAMPipeline, "from_unified", lambda path, **kwargs: SimpleNamespace(
        offload_to_cpu=lambda: offloaded.append(path.name),
    ))

    def load(name):
        return nodes._load(name, "eager", "cpu")[0]

    handle_ref = ref(load("a"))
    assert handle_ref() is not None
    load("b")
    assert load("a") is handle_ref()
    load("c")
    assert offloaded == ["b"] and len(nodes._CACHE) == 2


def test_shim_does_not_import_generic_comfyui(shim):
    script = """
import importlib.util
import sys
assert "comfyui" not in sys.modules
spec = importlib.util.spec_from_file_location("ComfyUI-OmniSAM", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert "comfyui" not in sys.modules
assert "OmniSAMFastRemoveBG" in module.NODE_CLASS_MAPPINGS
"""
    run = subprocess.run([sys.executable, "-c", script, str(shim)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
