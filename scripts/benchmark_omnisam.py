import gc
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from omnisam.backends._runtime import resolve_comfy_root
from omnisam.backends.ben3 import BEN3Backend
from omnisam.backends.molmo3_bridge import DONOR, PLATO_KEY
from omnisam.backends.sam31 import SAM31Backend
from omnisam.matting.alpha_fusion_net import OmniAlphaFusionHead, build_fusion_inputs
from omnisam.optimize.compile_runner import CompiledMattingRunner, CompiledSAM31Trunk
from omnisam.optimize.onnx_export import (
    DEFAULT_EXPORT_DIR,
    OmniSAMStillOnnxGraph,
    export_all_onnx_models,
    resolve_export_python,
    sha256_file,
)
from omnisam.optimize.trt_export import (
    TRTAlphaFusionRunner,
    TRTBEN3Runner,
    build_alpha_fusion_trt_engine,
    build_ben3_trt_engine,
)
from omnisam.quant.packer import (
    DEFAULT_BEN3_PATH,
    DEFAULT_FUSION_PATH,
    DEFAULT_SAM31_PATH,
    DEFAULT_UNIFIED_PATH,
    inspect_unified_checkpoint,
    load_unified_checkpoint,
    pack_unified_checkpoint,
)
from omnisam.train.fusion_validation import measure, move_batch
from omnisam.train.synth_dataset import MattingDataset
from omnisam.types import select_best_device

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO_ROOT / "artifacts/unit4_benchmark.json"


def _timed_ms(device: torch.device, fn, *, warmup: int = 3, runs: int = 5) -> dict:
    for _ in range(warmup):
        out = fn()
        assert out is not None
    torch.cuda.synchronize(device)
    samples: list[float] = []
    for _ in range(runs):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
        assert out is not None
    return {
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "runs": runs,
        "warmup": warmup,
    }


def _make_video_clip(img_hwc: torch.Tensor, num_frames: int = 16, size: int = 512) -> torch.Tensor:
    base = F.interpolate(
        img_hwc.permute(2, 0, 1)[None], (size, size), mode="bilinear", align_corners=False
    )[0].permute(1, 2, 0)
    return torch.stack([base.roll(i * 2, dims=1) for i in range(num_frames)], dim=0)


def _auto_foreground_step(
    rgb_b3hw: torch.Tensor,
    ben_fn,
    fusion_fn,
    *,
    h_prev: torch.Tensor | None = None,
    prev_alpha: torch.Tensor | None = None,
    prev_rgb: torch.Tensor | None = None,
    prev_valid: float = 0.0,
):
    ben_out = ben_fn(rgb_b3hw)
    best_logit = ben_out.hyp_logits.index_select(1, ben_out.aux_logits.argmax(dim=1))
    seed = F.avg_pool2d(best_logit.sigmoid(), 7, stride=1, padding=3)[:, 0]
    x = build_fusion_inputs(
        rgb_b3hw,
        seed,
        None,
        ben_out,
        prev_alpha=prev_alpha,
        prev_valid=prev_valid,
        prev_rgb=prev_rgb,
    )
    alpha, fg_rgb, h_next = fusion_fn(x, ben_out.dpt_feat_half, ben_out.dpt_path1, h_prev)
    return alpha, fg_rgb, h_next


def _eval_standalone_val(device: torch.device) -> dict:
    ben = BEN3Backend(device=device, dtype=torch.float32)
    fusion = OmniAlphaFusionHead()
    fusion.load_state_dict(load_file(str(DEFAULT_FUSION_PATH)), strict=True)
    fusion.to(device, torch.float32).eval()
    graph = OmniSAMStillOnnxGraph(ben.model, fusion).to(device).eval()

    ds = MattingDataset(REPO_ROOT / "data/prepared", "val", "real", 512, seed=1307)
    raw_scores: dict[str, list[torch.Tensor]] = {}
    omni_scores: dict[str, list[torch.Tensor]] = {}
    with torch.inference_mode():
        for start in range(0, len(ds), 8):
            batch = move_batch(default_collate([ds[i] for i in range(start, min(len(ds), start + 8))]), device)
            rgb = batch["comp_rgb"][:, 0]
            pixels = (rgb - ben.mean) / ben.std
            omni_list, raw_list = [], []
            for b in range(len(pixels)):
                p = pixels[b : b + 1]
                omni_list.append(graph(p))
                hyp, aux = ben.model(p)
                raw_list.append(hyp.index_select(1, aux.argmax(dim=1)).sigmoid())
            omni_pred = torch.cat(omni_list, dim=0)[:, None]
            raw_pred = torch.cat(raw_list, dim=0)[:, None]
            for k, v in measure(raw_pred, batch, "single").items():
                raw_scores.setdefault(k, []).append(v.cpu())
            for k, v in measure(omni_pred, batch, "single").items():
                omni_scores.setdefault(k, []).append(v.cpu())

    del ben, fusion, graph
    gc.collect()
    torch.cuda.empty_cache()

    raw_m = {k: float(torch.cat(v).mean()) for k, v in raw_scores.items()}
    omni_m = {k: float(torch.cat(v).mean()) for k, v in omni_scores.items()}
    return {
        "samples": len(ds),
        "raw_ben3": raw_m,
        "standalone_omnisam_onnx": omni_m,
        "beats_raw_ben3_all": all(omni_m[k] < raw_m[k] for k in ("SAD", "MSE", "Grad")),
    }


def _eval_fp8_parity(device: torch.device, img_hwc: torch.Tensor, comfy_root: Path) -> dict:
    ben = BEN3Backend(device=device, dtype=torch.float16)
    fusion = OmniAlphaFusionHead()
    fusion.load_state_dict(load_file(str(DEFAULT_FUSION_PATH)), strict=True)
    fusion.to(device, torch.float16).eval()

    img_512 = F.interpolate(img_hwc.permute(2, 0, 1)[None], (512, 512), mode="bilinear", align_corners=False)
    ben_out = ben.forward_with_features(img_512)

    sam_fp16 = SAM31Backend(device=device, comfy_root=comfy_root)
    det16 = sam_fp16.detect_image(img_hwc, text="person")
    m16 = det16["target_mask"].clone()
    m16_512 = F.interpolate(m16[None, None], (512, 512), mode="bilinear", align_corners=False)[0, 0]
    x16 = build_fusion_inputs(img_512, m16_512, None, ben_out)
    with torch.inference_mode():
        a16, _, _ = fusion(x16.half(), ben_out.dpt_feat_half.half(), ben_out.dpt_path1.half())
    del sam_fp16
    gc.collect()
    torch.cuda.empty_cache()

    comp = load_unified_checkpoint(
        DEFAULT_UNIFIED_PATH, device=device, load_molmo=False, load_sam=True, load_ben3=False, load_fusion=False
    )
    det8 = comp.sam31.detect_image(img_hwc, text="person")
    m8 = det8["target_mask"].clone()
    m8_512 = F.interpolate(m8[None, None], (512, 512), mode="bilinear", align_corners=False)[0, 0]
    x8 = build_fusion_inputs(img_512, m8_512, None, ben_out)
    with torch.inference_mode():
        a8, _, _ = fusion(x8.half(), ben_out.dpt_feat_half.half(), ben_out.dpt_path1.half())
    del comp, ben, fusion
    gc.collect()
    torch.cuda.empty_cache()

    b16, b8 = m16 > 0.5, m8 > 0.5
    iou = float((b16 & b8).sum().item() / max(1, (b16 | b8).sum().item()))
    delta_sad = float((a16 - a8).abs().sum().item() / 1000.0)
    return {
        "sam_mask_iou": round(iou, 6),
        "sam_delta_iou": round(1.0 - iou, 6),
        "sam_prob_mad": round(float((m16 - m8).abs().mean().item()), 6),
        "fusion_alpha_delta_sad": round(delta_sad, 6),
        "fusion_alpha_mad": round(float((a16 - a8).abs().mean().item()), 6),
    }


def main() -> None:
    comfy_root = resolve_comfy_root()
    image_path = Path(os.getenv("OMNISAM_TEST_IMAGE") or REPO_ROOT / "assets/sample_portrait.png").expanduser()
    device = select_best_device("auto")
    assert device.type == "cuda", "GPU benchmark requires CUDA"
    gpu_name = torch.cuda.get_device_name(device)
    sm = torch.cuda.get_device_capability(device)

    unified_path = pack_unified_checkpoint(DEFAULT_UNIFIED_PATH, overwrite=False)
    manifest = inspect_unified_checkpoint(unified_path)

    raw_sizes_bytes = {
        "molmo3_donor_unpruned": Path(DONOR).stat().st_size,
        "platos_key": Path(PLATO_KEY).stat().st_size,
        "sam31_fp16": Path(DEFAULT_SAM31_PATH).stat().st_size,
        "ben3_fp16": Path(DEFAULT_BEN3_PATH).stat().st_size,
        "alpha_fusion_fp32": Path(DEFAULT_FUSION_PATH).stat().st_size,
    }
    raw_total_gb = sum(raw_sizes_bytes.values()) / (1024**3)
    unified_gb = unified_path.stat().st_size / (1024**3)

    with Image.open(image_path) as im:
        img_hwc = torch.from_numpy(np.array(im.convert("RGB"))).to(device).float() / 255.0
    img_1024 = F.interpolate(img_hwc.permute(2, 0, 1)[None], (1024, 1024), mode="bilinear", align_corners=False)
    img_512 = F.interpolate(img_hwc.permute(2, 0, 1)[None], (512, 512), mode="bilinear", align_corners=False)
    clip_16 = _make_video_clip(img_hwc, num_frames=16, size=512)
    clip_16_b3hw = clip_16.permute(0, 3, 1, 2).contiguous()

    standalone_val = _eval_standalone_val(device)
    fp8_parity = _eval_fp8_parity(device, img_hwc, comfy_root)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    fast_comp = load_unified_checkpoint(
        unified_path, device=device, load_molmo=False, load_sam=False, load_ben3=True, load_fusion=True
    )
    fast_load_s = time.perf_counter() - t0
    fast_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    del fast_comp
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    full = load_unified_checkpoint(
        unified_path, device=device, load_molmo=True, load_sam=True, load_ben3=True, load_fusion=True
    )
    full_load_s = time.perf_counter() - t0
    full_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    trt_engine_path = build_alpha_fusion_trt_engine(full.alpha_fusion, device=device)
    trt_runner = TRTAlphaFusionRunner(trt_engine_path, device=device)
    trt_ben3_engine_path = build_ben3_trt_engine(full.ben3, device=device)
    trt_ben3_runner = TRTBEN3Runner(trt_ben3_engine_path, device=device)

    trt_parity = {}
    torch.manual_seed(42)
    for sz in (512, 768, 1024):
        x = torch.rand(1, 15, sz, sz, device=device, dtype=torch.float16)
        x[:, 11] = 1.0
        half = torch.randn(1, 64, sz // 2, sz // 2, device=device, dtype=torch.float16) * 0.5
        path1 = torch.randn(1, 256, sz // 4, sz // 4, device=device, dtype=torch.float16) * 0.5
        h_prev = torch.randn(1, 128, sz // 4, sz // 4, device=device, dtype=torch.float16) * 0.25
        with torch.inference_mode():
            a_pt, f_pt, h_pt = full.alpha_fusion(x, half, path1, h_prev)
            a_trt, f_trt, h_trt = trt_runner(x, half, path1, h_prev)
        trt_parity[str(sz)] = {
            "alpha_mad": round(float((a_pt - a_trt).abs().mean().item()), 6),
            "alpha_max": round(float((a_pt - a_trt).abs().max().item()), 6),
            "fg_mad": round(float((f_pt - f_trt).abs().mean().item()), 6),
            "fg_max": round(float((f_pt - f_trt).abs().max().item()), 6),
            "h_next_mad": round(float((h_pt.float() - h_trt.float()).abs().mean().item()), 6),
        }

    trt_ben3_parity = {}
    for sz in (512, 768, 1024):
        rgb_sz = F.interpolate(img_hwc.permute(2, 0, 1)[None], (sz, sz), mode="bilinear", align_corners=False)
        with torch.inference_mode():
            ref_ben = full.ben3.forward_with_features(rgb_sz)
            trt_ben = trt_ben3_runner(rgb_sz)
        trt_ben3_parity[str(sz)] = {
            "hyp_sigmoid_mad": round(
                float((ref_ben.hyp_logits.float().sigmoid() - trt_ben.hyp_logits.float().sigmoid()).abs().mean().item()),
                6,
            ),
            "aux_argmax_match": int(ref_ben.aux_logits.argmax(dim=1).item())
            == int(trt_ben.aux_logits.argmax(dim=1).item()),
        }

    compiled_matting = CompiledMattingRunner(full.ben3, full.alpha_fusion, buckets=(512, 768, 1024))
    compiled_sam = CompiledSAM31Trunk(full.sam31)

    def eager_fusion_call(x, half, path1, h_prev):
        return full.alpha_fusion(
            x.half(), half.half(), path1.half(), None if h_prev is None else h_prev.half()
        )

    ben3_micro = {}
    fusion_micro = {}
    for sz in (512, 768, 1024):
        rgb_sz = F.interpolate(img_hwc.permute(2, 0, 1)[None], (sz, sz), mode="bilinear", align_corners=False)
        x = torch.rand(1, 15, sz, sz, device=device, dtype=torch.float16)
        half = torch.randn(1, 64, sz // 2, sz // 2, device=device, dtype=torch.float16) * 0.5
        path1 = torch.randn(1, 256, sz // 4, sz // 4, device=device, dtype=torch.float16) * 0.5
        h0 = torch.zeros(1, 128, sz // 4, sz // 4, device=device, dtype=torch.float16)
        with torch.inference_mode():
            ben3_micro[str(sz)] = {
                "eager": _timed_ms(device, lambda: full.ben3.forward_with_features(rgb_sz)),
                "compile": _timed_ms(device, lambda: compiled_matting.run_ben3(rgb_sz)),
                "tensorrt": _timed_ms(device, lambda: trt_ben3_runner(rgb_sz)),
            }
            fusion_micro[str(sz)] = {
                "eager": _timed_ms(device, lambda: full.alpha_fusion(x, half, path1, h0)),
                "compile": _timed_ms(device, lambda: compiled_matting.run_fusion(x, half, path1, h0)),
                "tensorrt": _timed_ms(device, lambda: trt_runner(x, half, path1, h0)),
            }

    def run_auto_still(rgb, ben_fn, fusion_fn):
        with torch.inference_mode():
            alpha, fg, _ = _auto_foreground_step(rgb, ben_fn, fusion_fn)
        return alpha

    def run_auto_video(ben_fn, fusion_fn):
        h_prev = prev_a = prev_rgb = None
        with torch.inference_mode():
            for t in range(16):
                frame = clip_16_b3hw[t : t + 1]
                prev_a, _, h_prev = _auto_foreground_step(
                    frame,
                    ben_fn,
                    fusion_fn,
                    h_prev=h_prev,
                    prev_alpha=prev_a,
                    prev_rgb=prev_rgb,
                    prev_valid=1.0 if t > 0 else 0.0,
                )
                prev_rgb = frame
        return prev_a

    def run_fast_sam3_still(sam_obj, ben_fn, fusion_fn):
        with torch.inference_mode():
            det = sam_obj.detect_image(img_hwc, text="person")
            ben_out = ben_fn(img_1024)
            tgt = F.interpolate(det["target_mask"][None, None], (1024, 1024), mode="bilinear", align_corners=False)[0, 0]
            x = build_fusion_inputs(img_1024, tgt, None, ben_out)
            alpha, _, _ = fusion_fn(x, ben_out.dpt_feat_half, ben_out.dpt_path1, None)
        return alpha

    def run_fast_sam3_video(sam_obj, ben_fn, fusion_fn):
        with torch.inference_mode():
            det0 = sam_obj.detect_image(clip_16[0], text="person")
            tracks = sam_obj.track_video_multiplex(clip_16, det0["target_mask"])
            h_prev = prev_a = prev_rgb = None
            for t in range(16):
                frame = clip_16_b3hw[t : t + 1]
                ben_out = ben_fn(frame)
                x = build_fusion_inputs(
                    frame,
                    tracks.target_masks[t],
                    None if tracks.distractor_masks is None else tracks.distractor_masks[t],
                    ben_out,
                    prev_alpha=prev_a,
                    prev_valid=1.0 if t > 0 else 0.0,
                    prev_rgb=prev_rgb,
                )
                prev_a, _, h_prev = fusion_fn(x, ben_out.dpt_feat_half, ben_out.dpt_path1, h_prev)
                prev_rgb = frame
        return prev_a

    def run_full_semantic_still(ben_fn, fusion_fn):
        with torch.inference_mode():
            seg = full.molmo.segment_frame(img_hwc, prompt="person")
            ben_out = ben_fn(img_1024)
            tgt = F.interpolate(seg["target_prob"][None, None], (1024, 1024), mode="bilinear", align_corners=False)[0, 0]
            x = build_fusion_inputs(img_1024, tgt, None, ben_out)
            alpha, _, _ = fusion_fn(x, ben_out.dpt_feat_half, ben_out.dpt_path1, None)
        return alpha

    def run_full_semantic_video(ben_fn, fusion_fn):
        with torch.inference_mode():
            seg0 = full.molmo.segment_frame(clip_16[0], prompt="person")
            tracks = full.sam31.track_video_multiplex(clip_16, seg0["target_prob"] > 0.5)
            h_prev = prev_a = prev_rgb = None
            for t in range(16):
                frame = clip_16_b3hw[t : t + 1]
                ben_out = ben_fn(frame)
                x = build_fusion_inputs(
                    frame,
                    tracks.target_masks[t],
                    None if tracks.distractor_masks is None else tracks.distractor_masks[t],
                    ben_out,
                    prev_alpha=prev_a,
                    prev_valid=1.0 if t > 0 else 0.0,
                    prev_rgb=prev_rgb,
                )
                prev_a, _, h_prev = fusion_fn(x, ben_out.dpt_feat_half, ben_out.dpt_path1, h_prev)
                prev_rgb = frame
        return prev_a

    orig_encode = full.sam31.encode_vision_trunk

    auto_1024_eager = _timed_ms(device, lambda: run_auto_still(img_1024, full.ben3.forward_with_features, eager_fusion_call))
    auto_512_eager = _timed_ms(device, lambda: run_auto_still(img_512, full.ben3.forward_with_features, eager_fusion_call))
    auto_vid_eager = _timed_ms(device, lambda: run_auto_video(full.ben3.forward_with_features, eager_fusion_call))
    fast_1024_eager = _timed_ms(device, lambda: run_fast_sam3_still(full.sam31, full.ben3.forward_with_features, eager_fusion_call))
    fast_vid_eager = _timed_ms(device, lambda: run_fast_sam3_video(full.sam31, full.ben3.forward_with_features, eager_fusion_call), warmup=2, runs=5)
    sem_1024_eager = _timed_ms(device, lambda: run_full_semantic_still(full.ben3.forward_with_features, eager_fusion_call), warmup=2, runs=5)
    sem_vid_eager = _timed_ms(device, lambda: run_full_semantic_video(full.ben3.forward_with_features, eager_fusion_call), warmup=2, runs=5)

    full.sam31.encode_vision_trunk = compiled_sam.encode_vision_trunk
    auto_1024_comp = _timed_ms(device, lambda: run_auto_still(img_1024, compiled_matting.run_ben3, compiled_matting.run_fusion))
    auto_512_comp = _timed_ms(device, lambda: run_auto_still(img_512, compiled_matting.run_ben3, compiled_matting.run_fusion))
    auto_vid_comp = _timed_ms(device, lambda: run_auto_video(compiled_matting.run_ben3, compiled_matting.run_fusion))
    fast_1024_comp = _timed_ms(device, lambda: run_fast_sam3_still(full.sam31, compiled_matting.run_ben3, compiled_matting.run_fusion))
    fast_vid_comp = _timed_ms(device, lambda: run_fast_sam3_video(full.sam31, compiled_matting.run_ben3, compiled_matting.run_fusion), warmup=2, runs=5)
    sem_1024_comp = _timed_ms(device, lambda: run_full_semantic_still(compiled_matting.run_ben3, compiled_matting.run_fusion), warmup=2, runs=5)
    sem_vid_comp = _timed_ms(device, lambda: run_full_semantic_video(compiled_matting.run_ben3, compiled_matting.run_fusion), warmup=2, runs=5)

    auto_1024_trt = _timed_ms(device, lambda: run_auto_still(img_1024, trt_ben3_runner, trt_runner))
    auto_512_trt = _timed_ms(device, lambda: run_auto_still(img_512, trt_ben3_runner, trt_runner))
    auto_vid_trt = _timed_ms(device, lambda: run_auto_video(trt_ben3_runner, trt_runner))
    fast_1024_trt = _timed_ms(device, lambda: run_fast_sam3_still(full.sam31, trt_ben3_runner, trt_runner))
    fast_vid_trt = _timed_ms(device, lambda: run_fast_sam3_video(full.sam31, trt_ben3_runner, trt_runner), warmup=2, runs=5)
    sem_1024_trt = _timed_ms(device, lambda: run_full_semantic_still(trt_ben3_runner, trt_runner), warmup=2, runs=5)
    sem_vid_trt = _timed_ms(device, lambda: run_full_semantic_video(trt_ben3_runner, trt_runner), warmup=2, runs=5)
    full.sam31.encode_vision_trunk = orig_encode

    def _per_frame(stat: dict, frames: int = 16) -> dict:
        return {
            **stat,
            "ms_per_frame_median": round(stat["median_ms"] / frames, 3),
            "fps_median": round(1000.0 * frames / stat["median_ms"], 2),
        }

    onnx_files = {}
    for name in ("omnisam-1024.onnx", "omnisam-fg-1024.onnx", "omnisam-video-512.onnx", "omnisam-fusion-head.onnx"):
        p = DEFAULT_EXPORT_DIR / name
        if not p.is_file():
            export_all_onnx_models(DEFAULT_EXPORT_DIR, comfy_root=comfy_root, export_python=resolve_export_python())
        onnx_files[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    free_gb = shutil.disk_usage(REPO_ROOT).free / (1024**3)
    report = {
        "device": str(device),
        "gpu": gpu_name,
        "sm": f"sm_{sm[0]}{sm[1]}",
        "disk_free_gb": round(free_gb, 2),
        "checkpoint": {
            "unified_path": str(unified_path),
            "unified_gib": round(unified_gb, 3),
            "raw_total_gib": round(raw_total_gb, 3),
            "saved_gib": round(raw_total_gb - unified_gb, 3),
            "raw_component_bytes": raw_sizes_bytes,
            "packed_components": manifest["quantization"],
        },
        "vram_and_load": {
            "fast_bg_partial": {"load_seconds": round(fast_load_s, 3), "peak_vram_gib": round(fast_vram_gb, 3)},
            "full_unified": {"load_seconds": round(full_load_s, 3), "peak_vram_gib": round(full_vram_gb, 3)},
        },
        "fp8_quant_parity": fp8_parity,
        "trt_engine": {
            "path": str(trt_engine_path),
            "size_mib": round(trt_engine_path.stat().st_size / (1024**2), 2),
            "parity_vs_pytorch_fp16": trt_parity,
        },
        "trt_ben3_engine": {
            "path": str(trt_ben3_engine_path),
            "size_mib": round(trt_ben3_engine_path.stat().st_size / (1024**2), 2),
            "parity_vs_pytorch_fp16": trt_ben3_parity,
        },
        "ben3_micro_ms": ben3_micro,
        "fusion_head_micro_ms": fusion_micro,
        "routes_ms": {
            "auto_foreground_still_1024": {"eager": auto_1024_eager, "compile": auto_1024_comp, "trt_fp8": auto_1024_trt},
            "auto_foreground_still_512": {"eager": auto_512_eager, "compile": auto_512_comp, "trt_fp8": auto_512_trt},
            "auto_foreground_video16_512": {
                "eager": _per_frame(auto_vid_eager),
                "compile": _per_frame(auto_vid_comp),
                "trt_fp8": _per_frame(auto_vid_trt),
            },
            "fast_sam3_still_1024": {"eager": fast_1024_eager, "compile": fast_1024_comp, "trt_fp8": fast_1024_trt},
            "fast_sam3_video16_512": {
                "eager": _per_frame(fast_vid_eager),
                "compile": _per_frame(fast_vid_comp),
                "trt_fp8": _per_frame(fast_vid_trt),
            },
            "full_semantic_still_1024": {"eager": sem_1024_eager, "compile": sem_1024_comp, "trt_fp8": sem_1024_trt},
            "full_semantic_video16_512": {
                "eager": _per_frame(sem_vid_eager),
                "compile": _per_frame(sem_vid_comp),
                "trt_fp8": _per_frame(sem_vid_trt),
            },
        },
        "standalone_onnx_val": standalone_val,
        "onnx_exports": onnx_files,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
