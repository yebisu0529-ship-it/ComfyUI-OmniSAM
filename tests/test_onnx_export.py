import json
import re
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
from safetensors.torch import load_file
import torch

from omnisam.backends.ben3 import BEN3Backend
from omnisam.matting.alpha_fusion_net import OmniAlphaFusionHead
from omnisam.optimize.onnx_export import (
    DEFAULT_BEN3_WEIGHTS,
    DEFAULT_EXPORT_DIR,
    DEFAULT_FUSION_WEIGHTS,
    OmniSAMFgOnnxGraph,
    OmniSAMFusionHeadOnnxGraph,
    OmniSAMStillOnnxGraph,
    OmniSAMVideoOnnxGraph,
    export_all_onnx_models,
)

from .conftest import REPO_ROOT, get_sample_image, require_files

EXPECTED_MODELS = (
    "omnisam-1024.onnx",
    "omnisam-fg-1024.onnx",
    "omnisam-video-512.onnx",
    "omnisam-fusion-head.onnx",
)


@pytest.fixture(scope="module")
def exported_dir(request):
    missing = [name for name in EXPECTED_MODELS if not (DEFAULT_EXPORT_DIR / name).is_file()]
    if missing:
        python = request.getfixturevalue("export_python")
        root = request.getfixturevalue("comfy_root")
        require_files(DEFAULT_BEN3_WEIGHTS, DEFAULT_FUSION_WEIGHTS)
        export_all_onnx_models(DEFAULT_EXPORT_DIR, comfy_root=root, export_python=python)
    return DEFAULT_EXPORT_DIR


@pytest.fixture(scope="module")
def ort():
    return pytest.importorskip("onnxruntime", reason="ONNX Runtime required for ONNX inference")


def test_onnx_files_exist_checker_and_coreml_metadata(export_python, exported_dir):
    paths = [exported_dir / name for name in EXPECTED_MODELS]
    for path in paths:
        assert path.is_file() and path.stat().st_size > 1_000_000

    checker_code = """
import json, sys, onnx
out = {}
for p in sys.argv[1:]:
    onnx.checker.check_model(p)
    m = onnx.load(p, load_external_data=False)
    props = {prop.key: prop.value for prop in m.metadata_props}
    out[p] = props.get("COREML_CACHE_KEY")
print(json.dumps(out))
"""
    proc = subprocess.run(
        [str(export_python), "-c", checker_code, *[str(p) for p in paths]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"onnx.checker failed:\n{proc.stderr}"
    keys = json.loads(proc.stdout.strip())
    for path in paths:
        cache_key = keys[str(path)]
        assert cache_key is not None and re.fullmatch(r"[0-9a-f]{1,32}", cache_key), (path.name, cache_key)


def test_standalone_contract_and_ort_parity(ort, comfy_root, exported_dir):
    require_files(DEFAULT_BEN3_WEIGHTS, DEFAULT_FUSION_WEIGHTS)
    sess_still = ort.InferenceSession(str(exported_dir / "omnisam-1024.onnx"), providers=["CPUExecutionProvider"])
    inps = sess_still.get_inputs()
    outs = sess_still.get_outputs()
    assert len(inps) == 1 and inps[0].name == "pixels"
    assert inps[0].type == "tensor(float)" and list(inps[0].shape) == [1, 3, 1024, 1024]
    assert len(outs) == 1 and outs[0].name == "alpha"
    assert outs[0].type == "tensor(float)" and list(outs[0].shape) == [1, 1, 1024, 1024]

    ben = BEN3Backend(checkpoint=DEFAULT_BEN3_WEIGHTS, device="cpu", dtype=torch.float32, comfy_root=comfy_root)
    ben.model.encoder.config._attn_implementation = "eager"
    fusion = OmniAlphaFusionHead()
    fusion.load_state_dict(load_file(str(DEFAULT_FUSION_WEIGHTS)), strict=True)
    fusion.float().eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    with Image.open(get_sample_image()) as img:
        rgb_img = img.convert("RGB")
        arr1024 = np.asarray(rgb_img.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        arr512 = np.asarray(rgb_img.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    px1024 = np.ascontiguousarray((np.transpose(arr1024, (2, 0, 1))[None] - mean) / std, dtype=np.float32)
    rgb512 = np.ascontiguousarray(np.transpose(arr512, (2, 0, 1))[None], dtype=np.float32)
    px512 = np.ascontiguousarray((rgb512 - mean) / std, dtype=np.float32)

    with torch.inference_mode():
        pt_still = OmniSAMStillOnnxGraph(ben.model, fusion).eval()(torch.from_numpy(px1024)).numpy()
        (ort_still,) = sess_still.run(["alpha"], {"pixels": px1024})
        assert np.abs(pt_still - ort_still).mean() < 1e-4
        assert np.abs(pt_still - ort_still).max() < 2e-3

        pt_fg_a, pt_fg_rgb = OmniSAMFgOnnxGraph(ben.model, fusion).eval()(torch.from_numpy(px1024))
        sess_fg = ort.InferenceSession(str(exported_dir / "omnisam-fg-1024.onnx"), providers=["CPUExecutionProvider"])
        ort_fg_a, ort_fg_rgb = sess_fg.run(["alpha", "fg_rgb"], {"pixels": px1024})
        assert np.abs(pt_fg_a.numpy() - ort_fg_a).mean() < 1e-4
        assert np.abs(pt_fg_a.numpy() - ort_fg_a).max() < 2e-3
        assert np.abs(pt_fg_rgb.numpy() - ort_fg_rgb).max() < 2e-3

        pa = np.full((1, 1, 512, 512), 0.25, dtype=np.float32)
        pv = np.array([[[[1.0]]]], dtype=np.float32)
        hp = np.zeros((1, 128, 128, 128), dtype=np.float32)
        pt_va, pt_vf, pt_vh = OmniSAMVideoOnnxGraph(ben.model, fusion).eval()(
            torch.from_numpy(px512),
            torch.from_numpy(pa),
            torch.from_numpy(pv),
            torch.from_numpy(rgb512),
            torch.from_numpy(hp),
        )
        sess_vid = ort.InferenceSession(
            str(exported_dir / "omnisam-video-512.onnx"), providers=["CPUExecutionProvider"]
        )
        ort_va, ort_vf, ort_vh = sess_vid.run(
            ["alpha", "fg_rgb", "h_next"],
            {"pixels": px512, "prev_alpha": pa, "prev_valid": pv, "prev_rgb": rgb512, "h_prev": hp},
        )
        assert np.abs(pt_va.numpy() - ort_va).max() < 1e-3
        assert np.abs(pt_vf.numpy() - ort_vf).max() < 1e-3
        assert np.abs(pt_vh.numpy() - ort_vh).max() < 1e-3

        rng = np.random.default_rng(11)
        xs = rng.random((1, 15, 256, 256), dtype=np.float32)
        dh = rng.standard_normal((1, 64, 128, 128), dtype=np.float32) * 0.4
        dp = rng.standard_normal((1, 256, 64, 64), dtype=np.float32) * 0.4
        h0 = rng.standard_normal((1, 128, 64, 64), dtype=np.float32) * 0.2
        pt_ha, pt_hf, pt_hh = OmniSAMFusionHeadOnnxGraph(fusion).eval()(
            torch.from_numpy(xs), torch.from_numpy(dh), torch.from_numpy(dp), torch.from_numpy(h0)
        )
        sess_head = ort.InferenceSession(
            str(exported_dir / "omnisam-fusion-head.onnx"), providers=["CPUExecutionProvider"]
        )
        ort_ha, ort_hf, ort_hh = sess_head.run(
            ["alpha", "fg_rgb", "h_next"],
            {"x_spatial": xs, "ben3_feat_half": dh, "ben3_path1": dp, "h_prev": h0},
        )
        assert np.abs(pt_ha.numpy() - ort_ha).max() < 1e-4
        assert np.abs(pt_hf.numpy() - ort_hf).max() < 1e-4
        assert np.abs(pt_hh.numpy() - ort_hh).max() < 1e-4


def test_app_sdk_runs_without_torch(ort, exported_dir, tmp_path):
    out_png = tmp_path / "cutout_rgba.png"
    image_path = get_sample_image()
    script = f"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, r"{REPO_ROOT / 'app_sdk'}")
import omnisam_ort

assert "torch" not in sys.modules, "app_sdk must not import torch"
still = omnisam_ort.OmniSAMStillSession(r"{exported_dir / 'omnisam-fg-1024.onnx'}", providers=["CPUExecutionProvider"])
still.cutout_file(r"{image_path}", r"{out_png}")

video = omnisam_ort.OmniSAMVideoSession(r"{exported_dir / 'omnisam-video-512.onnx'}", providers=["CPUExecutionProvider"])
with Image.open(r"{image_path}") as img:
    frames = [img.convert("RGB"), img.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    out_frames = video.cutout_frames(frames)
assert len(out_frames) == 2 and all(f.mode == "RGBA" for f in out_frames)
assert "torch" not in sys.modules, "torch was unexpectedly imported during ORT inference"
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"app_sdk zero-torch test failed:\n{proc.stderr}"
    assert out_png.is_file()
    with Image.open(out_png) as rgba:
        assert rgba.mode == "RGBA"
        arr = np.asarray(rgba)
        alpha = arr[..., 3]
        assert (alpha > 240).any() and (alpha < 15).any()
        assert ((alpha > 15) & (alpha < 240)).any()
