import gc
import time

import numpy as np
from PIL import Image
import pytest
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn

from omnisam.backends.molmo3_bridge import DONOR, PLATO_KEY
from omnisam.matting.alpha_fusion_net import OmniAlphaFusionHead, build_fusion_inputs
from omnisam.matting.color_decontam import estimate_foreground_rgb
from omnisam.optimize.compile_runner import CompiledMattingRunner
from omnisam.optimize.trt_export import (
    TRTAlphaFusionRunner,
    TRTBEN3Runner,
    build_alpha_fusion_trt_engine,
    build_ben3_trt_engine,
    load_or_fallback_trt_ben3,
    load_or_fallback_trt_fusion,
)
from omnisam.quant.packer import (
    DEFAULT_BEN3_PATH,
    DEFAULT_FUSION_PATH,
    DEFAULT_MOLMO_CONFIG_DIR,
    DEFAULT_SAM31_PATH,
    DEFAULT_UNIFIED_PATH,
    inspect_unified_checkpoint,
    load_unified_checkpoint,
    pack_unified_checkpoint,
)
from omnisam.quant.sam31_fp8 import (
    FP8Linear,
    count_fp8_linears,
    is_vitdet_trunk_linear_name,
    quantize_sam31_vitdet_fp8,
)
from omnisam.types import select_best_device

from .conftest import get_sample_image, require_files

@pytest.fixture(scope="module")
def device():
    return select_best_device("auto")


@pytest.mark.parametrize("rows", [7, 64])
@pytest.mark.parametrize("per_row", [False, True])
def test_fp8_linear_parity_vs_fp16(device, rows, per_row):
    torch.manual_seed(1234)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    ref_lin = nn.Linear(1024, 512, bias=True, device=device, dtype=dtype).eval()
    nn.init.normal_(ref_lin.weight, std=0.02)
    nn.init.normal_(ref_lin.bias, std=0.01)

    fp8_lin = FP8Linear.from_linear(ref_lin, per_row=per_row).eval()
    assert fp8_lin.weight.dtype == torch.float8_e4m3fn
    assert fp8_lin.weight_scale.dtype == torch.float32

    x = torch.randn(rows, 1024, device=device, dtype=dtype) * 0.5
    with torch.inference_mode():
        y_ref = ref_lin(x)
        y_fp8 = fp8_lin(x)

    assert y_fp8.shape == y_ref.shape and y_fp8.dtype == y_ref.dtype
    assert torch.isfinite(y_fp8).all()
    mad = (y_ref.float() - y_fp8.float()).abs().mean().item()
    assert mad < 2e-2, f"FP8Linear parity exceeded threshold: mad={mad:.5f}"


def test_vitdet_trunk_name_filter_precision_invariant():
    assert is_vitdet_trunk_linear_name("detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv")
    assert is_vitdet_trunk_linear_name("detector.backbone.vision_backbone.trunk.blocks.31.mlp.fc2")
    assert not is_vitdet_trunk_linear_name("tracker.model.sam_mask_decoder.transformer.layers.0.mlp.lin1")
    assert not is_vitdet_trunk_linear_name("detector.segmentation_head.mask_predictor.0")
    assert not is_vitdet_trunk_linear_name("detector.transformer.encoder.layers.0.linear1")
    assert not is_vitdet_trunk_linear_name("detector.backbone.language_backbone.resizer")


@pytest.mark.real_gpu
def test_unified_pack_partial_and_full_load(device, comfy_root):
    if device.type != "cuda":
        pytest.skip("CUDA required for unified checkpoint GPU tests")

    require_files(DEFAULT_MOLMO_CONFIG_DIR / "config.json")
    if not DEFAULT_UNIFIED_PATH.is_file():
        require_files(DEFAULT_SAM31_PATH, DEFAULT_BEN3_PATH, DEFAULT_FUSION_PATH, DONOR, PLATO_KEY)
    unified_path = pack_unified_checkpoint(DEFAULT_UNIFIED_PATH, overwrite=False)
    assert unified_path.is_file()
    meta = inspect_unified_checkpoint(unified_path)
    assert meta["format"] == "omnisam_unified_v1"
    assert meta["fusion_arch"] == "v2_bn_aspp"
    assert meta["quantization"]["sam31"]["fp8_trunk_linears"] == 128
    assert meta["molmo_metadata"]["donor_layers"] == [16, 22, 28]
    assert meta["molmo_metadata"]["pruned_tensors_omitted"] > 0

    with safe_open(str(unified_path), framework="pt", device="cpu") as src:
        keys = list(src.keys())
        for k in keys:
            if k.startswith("alpha_fusion.") and k.endswith((".running_mean", ".running_var")):
                assert src.get_tensor(k).dtype == torch.float32, f"BN stat must stay FP32: {k}"
    assert not any("lm_head." in k for k in keys if k.startswith("molmo3_l28."))
    assert not any(
        f".blocks.{idx}." in k for idx in range(28, 36) for k in keys if k.startswith("molmo3_l28.")
    )
    for k in keys:
        if k.startswith(("ben3.", "bridge.", "alpha_fusion.")):
            assert not k.endswith(".weight_scale"), f"Unexpected quantized tensor in FP16 component: {k}"

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    fast = load_unified_checkpoint(
        unified_path, device=device, comfy_root=comfy_root,
        load_molmo=False, load_sam=False, load_ben3=True, load_fusion=True,
    )
    fast_load_s = time.perf_counter() - t0
    fast_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert fast.sam31 is None and fast.molmo is None
    assert fast.ben3 is not None and fast.alpha_fusion is not None
    assert fast_vram_gb < 0.5, f"Partial fast-BG VRAM exceeded 0.5 GB: {fast_vram_gb:.3f} GB"
    assert not any(isinstance(m, FP8Linear) for m in fast.ben3.model.modules())
    assert not any(isinstance(m, FP8Linear) for m in fast.alpha_fusion.modules())

    with Image.open(get_sample_image()) as im:
        rgb_hwc = torch.from_numpy(np.array(im.convert("RGB"))).to(device).float() / 255.0
    rgb_512 = torch.nn.functional.interpolate(
        rgb_hwc.permute(2, 0, 1)[None], (512, 512), mode="bilinear", align_corners=False
    )
    ben_out = fast.ben3.forward_with_features(rgb_512)
    target = ben_out.hyp_logits.index_select(1, ben_out.aux_logits.argmax(dim=1)).sigmoid()[:, 0]
    x_in = build_fusion_inputs(rgb_512, target, None, ben_out)
    with torch.inference_mode():
        alpha, fg_rgb, h_next = fast.alpha_fusion(
            x_in.half(), ben_out.dpt_feat_half.half(), ben_out.dpt_path1.half()
        )
    assert alpha.shape == (1, 1, 512, 512) and torch.isfinite(alpha).all()
    assert fg_rgb.shape == (1, 3, 512, 512) and torch.isfinite(fg_rgb).all()
    assert h_next.shape == (1, 128, 128, 128) and torch.isfinite(h_next).all()

    del fast, ben_out, x_in, alpha, fg_rgb, h_next
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)
    full = load_unified_checkpoint(
        unified_path, device=device, comfy_root=comfy_root,
        load_molmo=True, load_sam=True, load_ben3=True, load_fusion=True,
    )
    full_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert full_vram_gb > fast_vram_gb + 3.0
    assert full.sam31 is not None and full.molmo is not None
    assert full.sam31.fp8_linear_count == 128 and count_fp8_linears(full.sam31) == 128
    assert not any(isinstance(m, FP8Linear) for m in full.sam31.tracker.modules())
    assert not any(isinstance(m, FP8Linear) for m in full.sam31.detector.segmentation_head.modules())
    assert not any(isinstance(m, FP8Linear) for m in full.sam31.detector.transformer.modules())

    seg = full.molmo.segment_frame(rgb_hwc, prompt="person")
    assert seg["present"] and seg["score"] > 0.5
    assert (seg["target_prob"] > 0.5).any()
    print(f"Fast BG load={fast_load_s:.2f}s VRAM={fast_vram_gb:.3f}GB | Full VRAM={full_vram_gb:.3f}GB")
    del full
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.real_gpu
def test_trt_alpha_fusion_engine_build_cache_and_parity(device):
    if device.type != "cuda":
        pytest.skip("CUDA required for TensorRT 11.2 verification")

    require_files(DEFAULT_FUSION_PATH)
    model = OmniAlphaFusionHead()
    model.load_state_dict(load_file(str(DEFAULT_FUSION_PATH)), strict=True)
    model_fp16 = model.to(device, torch.float16).eval()

    fallback_fn, mode = load_or_fallback_trt_fusion(model_fp16, device=device, enable_trt=False)
    assert fallback_fn is model_fp16 and mode == "eager"

    engine_path = build_alpha_fusion_trt_engine(model_fp16, device=device)
    assert engine_path.is_file()
    cached_path = build_alpha_fusion_trt_engine(model_fp16, device=device)
    assert cached_path == engine_path

    runner = TRTAlphaFusionRunner(engine_path, device=device)
    torch.manual_seed(2026)
    for size in (512, 768, 1024):
        x = torch.rand(1, 15, size, size, device=device, dtype=torch.float16)
        x[:, 11] = 1.0
        half = torch.randn(1, 64, size // 2, size // 2, device=device, dtype=torch.float16) * 0.5
        path1 = torch.randn(1, 256, size // 4, size // 4, device=device, dtype=torch.float16) * 0.5
        h_prev = torch.randn(1, 128, size // 4, size // 4, device=device, dtype=torch.float16) * 0.25

        with torch.inference_mode():
            a_pt, f_pt, h_pt = model_fp16(x, half, path1, h_prev)
            a_trt, f_trt, h_trt = runner(x, half, path1, h_prev)
        torch.cuda.synchronize(device)

        a_mad = (a_pt.float() - a_trt.float()).abs().mean().item()
        a_max = (a_pt.float() - a_trt.float()).abs().max().item()
        f_mad = (f_pt.float() - f_trt.float()).abs().mean().item()
        f_max = (f_pt.float() - f_trt.float()).abs().max().item()
        assert a_mad < 1e-3 and a_max < 2e-2, f"size={size} alpha parity failed: mad={a_mad}, max={a_max}"
        assert f_mad < 1e-3 and f_max < 2e-2, f"size={size} fg parity failed: mad={f_mad}, max={f_max}"
        assert h_trt.shape == h_pt.shape and torch.isfinite(h_trt).all()
        h_mad = (h_pt.float() - h_trt.float()).abs().mean().item()
        assert h_mad < 2e-3, f"size={size} hidden-state parity failed: mad={h_mad}"

    # Verify out-of-range input shape raises cleanly without corrupting subsequent valid runs.
    with pytest.raises(ValueError, match="outside TensorRT profile range|rejected"):
        runner(
            torch.rand(1, 15, 256, 256, device=device, dtype=torch.float16),
            torch.randn(1, 64, 128, 128, device=device, dtype=torch.float16),
            torch.randn(1, 256, 64, 64, device=device, dtype=torch.float16),
        )
    a_ok, _, _ = runner(
        torch.rand(1, 15, 512, 512, device=device, dtype=torch.float16),
        torch.randn(1, 64, 256, 256, device=device, dtype=torch.float16),
        torch.randn(1, 256, 128, 128, device=device, dtype=torch.float16),
    )
    assert a_ok.shape == (1, 1, 512, 512) and torch.isfinite(a_ok).all()


@pytest.mark.real_gpu
def test_trt_ben3_engine_build_cache_and_parity(device, comfy_root):
    if device.type != "cuda":
        pytest.skip("CUDA required for TensorRT 11.2 BEN3 verification")

    require_files(DEFAULT_UNIFIED_PATH)
    unified = load_unified_checkpoint(
        DEFAULT_UNIFIED_PATH, device=device, comfy_root=comfy_root,
        load_molmo=False, load_sam=False, load_ben3=True, load_fusion=True,
    )
    ben = unified.ben3
    fusion = unified.alpha_fusion
    fallback_ben, mode = load_or_fallback_trt_ben3(ben, device=device, enable_trt=False)
    assert fallback_ben is ben and mode == "eager"

    engine_path = build_ben3_trt_engine(ben, device=device)
    assert engine_path.is_file()
    cached_path = build_ben3_trt_engine(ben, device=device)
    assert cached_path == engine_path

    runner = TRTBEN3Runner(engine_path, device=device)
    fusion_engine = build_alpha_fusion_trt_engine(fusion, device=device)
    fusion_runner = TRTAlphaFusionRunner(fusion_engine, device=device)

    with Image.open(get_sample_image()) as im:
        rgb_hwc = torch.from_numpy(np.array(im.convert("RGB"))).to(device).float() / 255.0
    rgb_b3hw = rgb_hwc.permute(2, 0, 1)[None]

    for size in (512, 768, 1024):
        rgb = torch.nn.functional.interpolate(rgb_b3hw, (size, size), mode="bilinear", align_corners=False)
        with torch.inference_mode():
            ref = ben.forward_with_features(rgb)
            trt_out = runner(rgb)
        torch.cuda.synchronize(device)

        hyp_mad = (ref.hyp_logits.float().sigmoid() - trt_out.hyp_logits.float().sigmoid()).abs().mean().item()
        assert hyp_mad < 2e-3, f"size={size} BEN3 TRT hyp sigmoid MAD failed: {hyp_mad}"
        assert int(ref.aux_logits.argmax(dim=1).item()) == int(trt_out.aux_logits.argmax(dim=1).item())
        assert trt_out.dpt_feat_half.shape == ref.dpt_feat_half.shape and torch.isfinite(trt_out.dpt_feat_half).all()
        assert trt_out.dpt_path1.shape == ref.dpt_path1.shape and torch.isfinite(trt_out.dpt_path1).all()

    # Verify out-of-range BEN3 shape raises cleanly and subsequent 512 run remains valid.
    with pytest.raises(ValueError, match="outside TensorRT profile range|rejected"):
        runner(torch.nn.functional.interpolate(rgb_b3hw, (256, 256), mode="bilinear", align_corners=False))
    rgb_1024 = torch.nn.functional.interpolate(rgb_b3hw, (1024, 1024), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        ref_b = ben.forward_with_features(rgb_1024)
        idx_r = ref_b.aux_logits.argmax(dim=1).reshape(1, 1, 1, 1)
        tgt_r = torch.nn.functional.avg_pool2d(
            ref_b.hyp_logits.gather(1, idx_r.expand(-1, -1, 1024, 1024)).float().sigmoid(), 7, stride=1, padding=3
        )
        x_r = build_fusion_inputs(rgb_1024, tgt_r[:, 0], None, ref_b)
        a_ref, _, _ = fusion(x_r.half(), ref_b.dpt_feat_half, ref_b.dpt_path1, None)

        trt_b = runner(rgb_1024)
        idx_t = trt_b.aux_logits.argmax(dim=1).reshape(1, 1, 1, 1)
        tgt_t = torch.nn.functional.avg_pool2d(
            trt_b.hyp_logits.gather(1, idx_t.expand(-1, -1, 1024, 1024)).float().sigmoid(), 7, stride=1, padding=3
        )
        x_t = build_fusion_inputs(rgb_1024, tgt_t[:, 0], None, trt_b)
        a_trt, _, _ = fusion_runner(x_t.half(), trt_b.dpt_feat_half, trt_b.dpt_path1, None)
    e2e_mad = (a_ref.float() - a_trt.float()).abs().mean().item()
    assert e2e_mad < 1e-3, f"End-to-end TRT BEN3 -> TRT Fusion alpha MAD exceeded 1e-3: {e2e_mad:.6f}"


def test_estimate_foreground_rgb_half_res_prior_parity(device):
    for height, width in ((256, 256), (512, 512), (768, 1344)):
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, height, device=device),
            torch.linspace(0, 1, width, device=device),
            indexing="ij",
        )
        y, x = yy[None, None], xx[None, None]
        fg = torch.cat((0.8 * x + 0.1, 0.6 * y + 0.2, 0.5 * (1 - x) + 0.2), dim=1).clamp(0, 1)
        bg = torch.cat((0.15 + 0.2 * y, 0.25 + 0.2 * x, 0.7 - 0.3 * y), dim=1).clamp(0, 1)
        dist = ((x - 0.5).square() + (y - 0.5).square()).sqrt()
        alpha = ((0.35 - dist) * 16.0).clamp(0, 1)
        comp = alpha * fg + (1 - alpha) * bg

        full = estimate_foreground_rgb(comp, alpha, half_res_prior=False)
        fast = estimate_foreground_rgb(comp, alpha, half_res_prior=True)
        assert fast.shape == full.shape and torch.isfinite(fast).all()
        mad = (full - fast).abs().mean().item()
        if min(height, width) < 512:
            assert mad == 0.0
        else:
            assert mad < 2e-3, f"{height}x{width} half_res_prior parity exceeded 2e-3: mad={mad:.6f}"
