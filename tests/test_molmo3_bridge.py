import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn

from omnisam.backends.molmo3_bridge import DONOR, PLATO_KEY, WEIGHTS, Molmo3Bridge
from omnisam.backends.sam31 import SAM31Backend
from omnisam.quant.fp8_block128 import (
    FP8Block128Linear,
    dequantize_tensor_fp8_block128,
    quantize_tensor_fp8_block128,
)
from omnisam.quant.int8_convrot import ConvRotInt8Linear, _regular_hadamard, quantize_linear_convrot
from omnisam.types import select_best_device

from .conftest import REPO_ROOT, get_sample_image, require_files


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    previous = torch.cuda.current_device()
    selected = select_best_device("auto")
    assert torch.cuda.current_device() == previous
    return selected


@pytest.mark.parametrize("rows", [4, 16, 32])
@pytest.mark.real_gpu
@torch.inference_mode()
def test_int8_convrot(device, rows):
    torch.manual_seed(560)
    linear = nn.Linear(256, 128, device=device, dtype=torch.float16)
    x = torch.randn(rows, 256, device=device, dtype=torch.float16)
    quant = quantize_linear_convrot(linear)
    with patch.object(torch, "_int_mm", wraps=torch._int_mm) as kernel:
        actual = quant(x)
    assert kernel.call_count == int(rows >= 16)
    expected = linear(x)
    relative_error = float((actual - expected).norm() / expected.norm())
    print(f"ConvRot rows={rows}, _int_mm={kernel.call_count}, relative L2={relative_error:.5f}")
    assert relative_error < 0.022


@torch.inference_mode()
def test_quant_cpu_and_legacy_flat_scales():
    basis = _regular_hadamard(256, torch.device("cpu"), torch.float32)
    torch.testing.assert_close(basis @ basis.T, torch.eye(256))
    linear = nn.Linear(256, 128)
    quant = quantize_linear_convrot(linear)
    quant.weight_scale = quant.weight_scale.flatten()
    x = torch.randn(2, 3, 256)
    assert ((quant(x) - linear(x)).norm() / linear(x).norm()).item() < 0.022


@pytest.mark.real_gpu
@torch.inference_mode()
def test_fp8_block128(device):
    torch.manual_seed(742)
    linear = nn.Linear(256, 384, device=device, dtype=torch.float16)
    x = torch.randn(23, 256, device=device, dtype=torch.float16)
    weight, scales = quantize_tensor_fp8_block128(linear.weight)
    restored = dequantize_tensor_fp8_block128(weight, scales, out_dtype=linear.weight.dtype)
    assert weight.dtype == torch.float8_e4m3fn and scales.shape == (3, 2)
    assert float((restored - linear.weight).norm() / linear.weight.norm()) < 0.032
    actual, expected = FP8Block128Linear.from_linear(linear)(x), linear(x)
    relative_error = float((actual - expected).norm() / expected.norm())
    print(f"FP8 block128 linear relative L2={relative_error:.5f}")
    assert relative_error < 0.04


@pytest.fixture(scope="module")
def bridge(device, comfy_root):
    require_files(
        comfy_root / "models/checkpoints/sam3.1_multiplex_fp16.safetensors",
        DONOR,
        PLATO_KEY,
        WEIGHTS / "molmo3_config/config.json",
    )
    sam = SAM31Backend(device=device, comfy_root=comfy_root, image_norm="signed")
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    model = Molmo3Bridge(sam)
    torch.cuda.synchronize(device)
    weights_bytes = torch.cuda.memory_allocated(device) - before
    peak_bytes = torch.cuda.max_memory_allocated(device) - before
    print(f"Device={device} {torch.cuda.get_device_name(device)}, Molmo bridge VRAM after load={weights_bytes:,} B, "
          f"load peak={peak_bytes:,} B")
    return model


def _load_image(path, size):
    with Image.open(path) as file:
        image = file.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(image)).float().div(255)


def _scene_image(variable, filename):
    path = Path(os.getenv(variable) or REPO_ROOT / "assets" / filename).expanduser()
    if not path.is_file():
        pytest.skip(f"Molmo scene image is unavailable (set {variable})")
    return path


@pytest.fixture(scope="module")
def images():
    man_path = _scene_image("OMNISAM_TEST_OTHER", "sample_portrait_other.png")
    return _load_image(get_sample_image(), (256, 448)), _load_image(man_path, (256, 448))


@pytest.fixture(scope="module")
def unrelated():
    path = _scene_image("OMNISAM_TEST_ABSENT", "sample_unrelated.png")
    return _load_image(path, (224, 224))


def _metrics(result, label):
    mask = result["target_prob"] > 0.5
    coverage = float(mask.float().mean())
    left = float(mask[:, :mask.shape[1] // 2].sum() / mask.sum().clamp_min(1))
    print(f"{label}: present={result['present']}, score={result['score']:.5f}, coverage={coverage:.5f}, "
          f"left={left:.5f}, heat_peak={float(result['attention_map'].max()):.5f}")
    return coverage, left


@pytest.mark.real_gpu
def test_checkpoint_and_physical_pruning(bridge):
    assert bridge.original_num_layers == 36 and len(bridge.blocks) == 28
    assert not hasattr(bridge.molmo_model, "lm_head")
    with safe_open(DONOR, framework="pt") as donor, safe_open(PLATO_KEY, framework="pt") as key:
        print(f"Donor: {DONOR.stat().st_size:,} B, {len(donor.keys())} tensors, metadata={donor.metadata()}")
        formats = Counter()
        for name in donor.keys():
            if name.endswith(".comfy_quant"):
                meta = json.loads(bytes(donor.get_tensor(name).tolist()))
                formats[(meta["format"], meta.get("convrot"), meta.get("convrot_groupsize"))] += 1
        print(f"Donor quantization metadata: {dict(formats)}")
        print(f"Plato's Key: {PLATO_KEY.stat().st_size:,} B, {len(key.keys())} tensors, "
              f"architecture={key.metadata()['bridge_arch']}, layers={key.metadata()['donor_layers']}")
    n_params = sum(t.numel() for t in bridge.molmo_model.parameters())
    n_quant = sum(m.weight.numel() for m in bridge.molmo_model.modules() if isinstance(m, ConvRotInt8Linear))
    print(f"Pruned Molmo: native parameters={n_params:,}, INT8 weight entries={n_quant:,}, total={n_params + n_quant:,}")
    assert n_quant > n_params > 0


@pytest.mark.real_gpu
def test_japanese_and_input_normalization(bridge, images):
    woman, man = images
    composite = torch.cat((woman, man), dim=1)
    results = {}
    start_vram = torch.cuda.memory_allocated(bridge.device)
    torch.cuda.reset_peak_memory_stats(bridge.device)
    try:
        for norm in ("unit", "signed"):
            bridge.sam31.image_norm = norm
            result = bridge.segment_frame(composite, "女性")
            results[norm] = result
            _metrics(result, f"女性 ({norm})")
    finally:
        bridge.sam31.image_norm = "signed"
    peak_vram = torch.cuda.max_memory_allocated(bridge.device)
    print(f"SAM + bridge inference peak={peak_vram:,} B, incremental peak={peak_vram - start_vram:,} B")
    native = bridge.sam31.detect_image(woman, text="person")["target_mask"] > 0.5
    expected = torch.cat((native, torch.zeros_like(native)), dim=1)
    for norm, result in results.items():
        mask = result["target_prob"] > 0.5
        iou = float((mask & expected).sum() / (mask | expected).sum().clamp_min(1))
        print(f"女性 ({norm}) IoU vs native SAM person on isolated tile={iou:.5f}")
        assert result["present"] and iou > 0.8
    face = bridge.segment_frame(woman[6:118, 80:176], "顔")
    coverage, _ = _metrics(face, "顔")
    assert face["present"] and 0.05 < coverage < 0.7


@pytest.mark.real_gpu
def test_english_referring_expression(bridge, images):
    woman, man = images
    composite = torch.cat((woman, man), dim=1)
    result = bridge.segment_frame(composite, "the person standing on the left")
    coverage, left = _metrics(result, "English left")
    assert result["present"] and 0.05 < coverage < 0.5 and left > 0.85


@pytest.mark.real_gpu
def test_reference_identity_and_absence(bridge, images, unrelated):
    woman, man = images
    composite = torch.cat((woman, man), dim=1)
    result = bridge.segment_frame(composite, reference_images=(woman[:270, 50:206],))
    coverage, left = _metrics(result, "Ref-only match")
    assert result["present"] and 0.05 < coverage < 0.5 and left > 0.85
    absent = bridge.segment_frame(composite, reference_images=(unrelated,))
    coverage, _ = _metrics(absent, "Ref-only absent")
    assert not absent["present"] and coverage == 0


@pytest.mark.real_gpu
def test_negative_reference(bridge, images):
    woman, man = images
    composite = torch.cat((woman, man), dim=1)
    baseline = bridge.segment_frame(composite, "person")
    _, left_before = _metrics(baseline, "Person without negative reference")
    assert 0.3 < left_before < 0.7
    result = bridge.segment_frame(composite, "person", negative_reference_images=(man[:300, 46:210],))
    coverage, left = _metrics(result, "Negative reference")
    assert result["present"] and 0.05 < coverage < 0.5 and left > 0.85


@pytest.mark.real_gpu
def test_ref_reid_multiplex_on_first_frame_and_cut(bridge, images):
    woman, man = images
    before, after = torch.cat((woman, man), dim=1), torch.cat((man, woman), dim=1)
    frames = torch.stack([base.roll(i, dims=1) for base in (before, after) for i in range(3)])
    reid = bridge.make_reid_callback(reference_images=(woman[:270, 50:206],))
    indices = []

    def identify(frame, index):
        indices.append(index)
        return reid(frame, index)

    with patch.object(bridge, "segment_frame", wraps=bridge.segment_frame) as forward:
        result = bridge.sam31.track_video_multiplex(frames, cut_frames=[3], reid_fn=identify)
    assert indices == [0, 3] and forward.call_count == 2
    masks = result.target_masks
    assert masks.shape == frames.shape[:3]
    areas = masks.sum(dim=(1, 2))
    left = masks[:, :, :woman.shape[1]].sum(dim=(1, 2)) / areas.clamp_min(1)
    print(f"Multiplex: frames={len(masks)}, Molmo calls={forward.call_count}, keyframes={indices}, "
          f"areas={areas.tolist()}, left={left.tolist()}")
    assert (areas > 0).all() and (left[:3] > 0.85).all() and (left[3:] < 0.15).all()
