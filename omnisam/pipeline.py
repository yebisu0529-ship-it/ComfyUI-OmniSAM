from dataclasses import dataclass
import gc
from pathlib import Path
from time import perf_counter
from weakref import WeakMethod, ref

import torch
import torch.nn.functional as F
from torch import Tensor

from .backends.ben3 import BEN3Backend
from .backends.molmo3_bridge import Molmo3Bridge
from .backends.sam31 import SAM31Backend
from .matting.alpha_fusion_net import OmniAlphaFusionHead, build_fusion_inputs
from .matting.color_decontam import estimate_foreground_rgb
from .matting.postprocess import (
    BG_COLORS as BG_COLORS, BG_OPTIONS as BG_OPTIONS, composite_background,
    parse_background_color as _background_color, refine_alpha_frame,
)
from .matting.roi import ROIBox, choose_bucket_size, compute_roi_box, crop_to_bucket, paste_roi_with_feather
from .optimize.compile_runner import CompiledMattingRunner, CompiledSAM31Trunk
from .optimize.trt_export import load_or_fallback_trt_ben3, load_or_fallback_trt_fusion
from .quant.packer import DEFAULT_UNIFIED_PATH, load_unified_checkpoint
from .router import choose_route, detect_scene_cuts
from .types import (
    AccelMode, MatteConfig, MatteResult, RouteMode, SegmentRequest, TrackMaskBundle, _bounded_float,
    cuda_device_guard, select_best_device,
)

BUCKETS = (512, 768, 1024)


def _as_frames(images: Tensor) -> Tensor:
    frames = images.unsqueeze(0) if images.ndim == 3 else images
    if frames.ndim != 4 or frames.shape[-1] < 3 or not frames.numel():
        raise ValueError("Expected non-empty HWC or THWC images with at least three channels")
    frames = frames[..., :3]
    return frames.float() / 255 if frames.dtype == torch.uint8 else frames.float()


def _resize(value: Tensor, size: tuple[int, int]) -> Tensor:
    if value.shape[-2:] == size:
        return value
    return F.interpolate(value, size, mode="bilinear", align_corners=False)


@dataclass
class _MatteHistory:
    alpha: Tensor
    rgb: Tensor
    hidden: Tensor
    box: ROIBox

    def hidden_for(self, box: ROIBox, size: tuple[int, int]) -> Tensor:
        if self.box == box:
            return _resize(self.hidden, size)
        x0, y0, x1, y1 = box
        ox0, oy0, ox1, oy1 = self.box
        h, w = size
        x = x0 + (torch.arange(w, device=self.hidden.device) + 0.5) * ((x1 - x0) / w)
        y = y0 + (torch.arange(h, device=self.hidden.device) + 0.5) * ((y1 - y0) / h)
        yy, xx = torch.meshgrid(2 * (y - oy0) / (oy1 - oy0) - 1, 2 * (x - ox0) / (ox1 - ox0) - 1, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1)[None]
        return F.grid_sample(self.hidden.float(), grid, align_corners=False).to(self.hidden.dtype)


class OmniSAMPipeline:
    def __init__(
        self,
        sam31: SAM31Backend | None = None,
        ben3: BEN3Backend | None = None,
        molmo: Molmo3Bridge | None = None,
        alpha_fusion: OmniAlphaFusionHead | None = None,
        device: str | torch.device = "auto",
        accel: AccelMode = AccelMode.COMPILE,
    ):
        self.sam31 = sam31 if sam31 is not None else (molmo.sam31 if molmo is not None else None)
        if molmo is not None and molmo.sam31 is not self.sam31:
            raise ValueError("Molmo and the pipeline must share a SAM31Backend")
        self.ben3 = ben3
        self.molmo = molmo
        self.alpha_fusion = alpha_fusion
        self.accel = AccelMode(accel)
        self._sam_trunk = None
        self._matting = None
        self._trt = None
        self._trt_ben3 = None
        self.device = None
        self.to(device)

    @classmethod
    def from_unified(
        cls,
        checkpoint_path: str | Path = DEFAULT_UNIFIED_PATH,
        *,
        device: str | torch.device = "auto",
        accel: AccelMode = AccelMode.COMPILE,
        load_molmo: bool = True,
        load_sam: bool = True,
        load_ben3: bool = True,
        load_fusion: bool = True,
        sam_image_norm: str = "signed",
    ) -> "OmniSAMPipeline":
        components = load_unified_checkpoint(
            checkpoint_path, device=device, load_molmo=load_molmo, load_sam=load_sam,
            load_ben3=load_ben3, load_fusion=load_fusion,
            sam_image_norm=sam_image_norm if load_sam else None,
        )
        return cls(
            sam31=components.sam31, ben3=components.ben3, molmo=components.molmo,
            alpha_fusion=components.alpha_fusion, device=components.device, accel=accel,
        )

    def to(self, device: str | torch.device) -> "OmniSAMPipeline":
        target = select_best_device(str(device))
        with cuda_device_guard(target):
            if self.device == target:
                return self
            if self._sam_trunk is not None:
                trunk = self.sam31._backbone.trunk
                eager_forward = self._sam_trunk.eager_forward
                if getattr(eager_forward, "__self__", None) is trunk and getattr(
                    eager_forward, "__func__", None
                ) is type(trunk).forward:
                    del trunk.forward
                else:
                    trunk.forward = eager_forward
            self._sam_trunk = self._matting = self._trt = self._trt_ben3 = None
            if self.sam31 is not None:
                # ComfyUI keeps these device-specific tensors outside registered buffers.
                self.sam31._backbone.position_encoding._cache.clear()
                self.sam31.model.to(target)
                self.sam31.clip.to(target)
                self.sam31.device = target
            if self.molmo is not None:
                self.molmo.to(target)
                self.molmo.device = target
            if self.ben3 is not None:
                self.ben3.model.to(device=target, dtype=self.ben3.dtype)
                self.ben3.mean = self.ben3.mean.to(target)
                self.ben3.std = self.ben3.std.to(target)
                self.ben3.device = target
            if self.alpha_fusion is not None:
                if target.type == "cpu":
                    self.alpha_fusion.to(device=target, dtype=torch.float32)
                else:
                    self.alpha_fusion.to(device=target, dtype=torch.float16)
                    for module in self.alpha_fusion.modules():
                        if isinstance(module, torch.nn.BatchNorm2d):
                            if module.running_mean is not None:
                                module.running_mean = module.running_mean.float()
                            if module.running_var is not None:
                                module.running_var = module.running_var.float()
            self.device = target
            if self.accel != AccelMode.EAGER and target.type == "cuda":
                if self.sam31 is not None:
                    self._sam_trunk = CompiledSAM31Trunk(self.sam31)
                    trunk = self.sam31._backbone.trunk
                    compiled = ref(self._sam_trunk)
                    eager = self._sam_trunk.eager_forward
                    original = WeakMethod(eager) if getattr(eager, "__self__", None) is trunk else lambda: eager

                    def forward(normed):
                        runner = compiled()
                        if runner is None:
                            return original()(normed)
                        return runner.forward_normalized(normed)

                    trunk.forward = forward
                if self.ben3 is not None and self.alpha_fusion is not None:
                    self._matting = CompiledMattingRunner(self.ben3, self.alpha_fusion, buckets=BUCKETS)
                if self.accel == AccelMode.TENSORRT and self.ben3 is not None:
                    ben_runner, ben_mode = load_or_fallback_trt_ben3(self.ben3, device=target, enable_trt=True)
                    if ben_mode == "tensorrt":
                        self._trt_ben3 = ben_runner
                if self.accel == AccelMode.TENSORRT and self.alpha_fusion is not None:
                    runner, mode = load_or_fallback_trt_fusion(self.alpha_fusion, device=target, enable_trt=True)
                    if mode == "tensorrt":
                        self._trt = runner
            return self

    def offload_to_cpu(self) -> "OmniSAMPipeline":
        previous_device = self.device
        with cuda_device_guard(previous_device):
            self.to("cpu")
            if previous_device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
        return self

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def _validate_matting(self) -> None:
        if self.ben3 is None or self.alpha_fusion is None:
            raise RuntimeError("This pipeline requires BEN3 and the alpha fusion head for matting")

    def _run_ben(self, rgb: Tensor):
        if (
            self._trt_ben3 is not None
            and rgb.shape[0] == 1
            and rgb.shape[-2] == rgb.shape[-1]
            and rgb.shape[-1] in BUCKETS
        ):
            return self._trt_ben3(rgb)
        if self._matting is not None:
            return self._matting.run_ben3(rgb)
        return self.ben3.forward_with_features(rgb)

    def _refine(self, rgb, target, other, ben, box, history, prev_alpha, prev_rgb, *, band_px: int = 8):
        hidden = history.hidden_for(box, ben.dpt_path1.shape[-2:]) if history is not None else None
        spatial = build_fusion_inputs(
            rgb, target, other, ben, prev_alpha, float(history is not None), prev_rgb, band_px=band_px,
        )
        if self._trt is None and self._matting is not None:
            return self._matting.run_fusion(spatial, ben.dpt_feat_half, ben.dpt_path1, hidden)
        fusion = self._trt if self._trt is not None else self.alpha_fusion
        dtype = next(self.alpha_fusion.parameters()).dtype
        return fusion(spatial.to(dtype), ben.dpt_feat_half, ben.dpt_path1, hidden)

    @torch.inference_mode()
    def remove_background_fast(
        self,
        frames: Tensor,
        *,
        mode: str = "ultra_fast_bg",
        resolution: int = 1024,
        background: str = "transparent",
        custom_color_hex: str = "#00FF00",
        invert_mask: bool = False,
        batch_size: int = 4,
        cut_threshold: float = 0.45,
        decontaminate_fg: bool = True,
        batch_is_video: bool = True,
        matte: MatteConfig | None = None,
    ) -> tuple[MatteResult, Tensor]:
        _bounded_float("cut_threshold", cut_threshold, 0.0, 1.0)
        config = MatteConfig() if matte is None else matte
        decontam = config.decontaminate_strength if decontaminate_fg else 0.0
        extra = {"band_px": config.trimap_band_px} if config.trimap_band_px != 8 else {}
        with cuda_device_guard(self.device):
            start = self._now()
            if mode not in ("ultra_fast_bg", "sam_confirmed_bg"):
                raise ValueError("Expected ultra_fast_bg or sam_confirmed_bg")
            if resolution not in BUCKETS or batch_size < 1:
                raise ValueError("Expected resolution 512, 768, or 1024 and a positive batch size")
            if mode == "sam_confirmed_bg" and self.sam31 is None:
                raise RuntimeError("sam_confirmed_bg requires SAM 3.1")
            self._validate_matting()
            _background_color(background, custom_color_hex)
            frames = _as_frames(frames)
            cuts = set(detect_scene_cuts(frames, hist_thresh=cut_threshold)) if batch_is_video else set()
            height, width = frames.shape[1:3]
            box = (0, 0, width, height)
            alpha_out, fg_out, coarse_out = [], [], []
            history = None
            prev_smooth_alpha = prev_frame = None
            route_end = self._now()
            track_seconds = 0.0
            track_events = []
            for first in range(0, len(frames), batch_size):
                chunk = frames[first:first + batch_size].to(self.device)
                for i, frame in enumerate(chunk, first):
                    if not batch_is_video or i in cuts:
                        history = None
                        prev_smooth_alpha = prev_frame = None
                    rgb = crop_to_bucket(frame, box, resolution).permute(2, 0, 1)[None]
                    ben = self._run_ben(rgb)
                    index = ben.aux_logits.argmax(dim=1).reshape(1, 1, 1, 1)
                    logit = ben.hyp_logits.gather(1, index.expand(-1, -1, resolution, resolution)).float()
                    if mode == "sam_confirmed_bg":
                        if self.device.type == "cuda":
                            begin = torch.cuda.Event(enable_timing=True)
                            finish = torch.cuda.Event(enable_timing=True)
                            begin.record()
                            coarse = self.sam31.confirm_foreground_mask(frame, logit[0, 0])
                            finish.record()
                            track_events.append((begin, finish))
                        else:
                            track_start = perf_counter()
                            coarse = self.sam31.confirm_foreground_mask(frame, logit[0, 0])
                            track_seconds += perf_counter() - track_start
                        target = _resize(coarse[None, None], (resolution, resolution))
                    else:
                        target = F.avg_pool2d(logit.sigmoid(), 7, stride=1, padding=3)
                        coarse = _resize(target, (height, width))[0, 0]
                    alpha_bucket, fg, hidden = self._refine(
                        rgb, target, None, ben, box, history,
                        history.alpha if history is not None else None,
                        history.rgb if history is not None else None,
                        **extra,
                    )
                    history = _MatteHistory(alpha_bucket, rgb, hidden, box)
                    alpha = _resize(alpha_bucket, (height, width))
                    if config.has_alpha_postprocess:
                        refined, prev_smooth_alpha = refine_alpha_frame(
                            alpha[0, 0], config, frame_hwc=frame, prev_alpha_hw=prev_smooth_alpha,
                            prev_frame_hwc=prev_frame,
                        )
                        alpha = refined[None, None]
                        prev_frame = frame
                    if invert_mask:
                        alpha = 1 - alpha
                    rgb_full = frame.permute(2, 0, 1)[None]
                    if decontam == 0.0:
                        fg = rgb_full
                    elif invert_mask:
                        fg = estimate_foreground_rgb(rgb_full, alpha, half_res_prior=True)
                        if decontam < 1.0:
                            fg = rgb_full.lerp(fg, decontam)
                    else:
                        alpha_for_est = (
                            _resize(alpha, (resolution, resolution)) if config.has_alpha_postprocess else alpha_bucket
                        )
                        fg = fg.lerp(estimate_foreground_rgb(rgb, alpha_for_est, half_res_prior=True), 0.5)
                        correction = _resize(fg - rgb, (height, width))
                        fg = rgb_full + correction * (alpha < 0.999)
                        if decontam < 1.0:
                            fg = rgb_full.lerp(fg, decontam)
                    alpha_out.append(alpha[0, 0].to(frames.device))
                    fg_out.append(fg[0].permute(1, 2, 0).to(frames.device))
                    coarse_out.append(coarse.to(frames.device))
            alpha = torch.stack(alpha_out)
            result = self._result(alpha, torch.stack(fg_out), torch.stack(coarse_out), RouteMode.AUTO_FOREGROUND)
            composite = result.rgba if background == "transparent" else composite_background(
                result.fg_rgb, result.alpha, background, custom_color_hex,
            )
            end = self._now()
            track_seconds += sum(begin.elapsed_time(finish) for begin, finish in track_events) / 1000
            result.timings_ms = self._timings(start, route_end, track_seconds, end)
            return result, composite

    @staticmethod
    def _result(alpha, fg, coarse, route) -> MatteResult:
        alpha, fg, coarse = (value.float().clamp(0, 1) for value in (alpha, fg, coarse))
        return MatteResult(alpha, fg, composite_background(fg, alpha), coarse, route)

    @staticmethod
    def _timings(start, route_end, tracking_seconds, end) -> dict[str, float]:
        return {
            "route_ms": (route_end - start) * 1000,
            "track_ms": tracking_seconds * 1000,
            "matting_ms": (end - route_end - tracking_seconds) * 1000,
            "total_ms": (end - start) * 1000,
        }

    @torch.inference_mode()
    def segment(
        self, req: SegmentRequest, *, route_override: RouteMode | None = None, cut_threshold: float = 0.45,
    ) -> MatteResult:
        _bounded_float("cut_threshold", cut_threshold, 0.0, 1.0)
        with cuda_device_guard(self.device):
            start = self._now()
            if (req.frames is None) == (req.image is None):
                raise ValueError("Supply exactly one of image or frames")
            frames = _as_frames(req.frames if req.frames is not None else req.image)
            route = RouteMode(route_override) if route_override is not None else choose_route(req)
            self._validate_matting()
            if not req.roi_bucket_sizes or any(size not in BUCKETS for size in req.roi_bucket_sizes):
                raise ValueError(f"Expected ROI buckets drawn from {BUCKETS}")
            if route == RouteMode.AUTO_FOREGROUND:
                mode = "sam_confirmed_bg" if self.sam31 is not None else "ultra_fast_bg"
                result, _ = self.remove_background_fast(
                    frames, mode=mode, resolution=max(req.roi_bucket_sizes), cut_threshold=cut_threshold,
                    batch_is_video=req.batch_is_video, decontaminate_fg=req.decontaminate_fg,
                    invert_mask=req.invert_mask, matte=req.matte,
                )
                routing = (self._now() - start) * 1000 - result.timings_ms["total_ms"]
                result.timings_ms["route_ms"] += routing
                result.timings_ms["total_ms"] += routing
                return result
            if self.sam31 is None:
                raise RuntimeError(f"{route} requires SAM 3.1")
            cuts = (
                detect_scene_cuts(frames, hist_thresh=cut_threshold)
                if req.batch_is_video else list(range(1, len(frames)))
            )
            route_end = self._now()
            tracks = self._track(frames, req, route, cuts)
            track_end = self._now()
            result = self._matte_tracks(
                frames, tracks, route, req.roi_bucket_sizes, matte=req.matte, decontaminate_fg=req.decontaminate_fg,
                invert_mask=req.invert_mask, mask_threshold=req.mask_threshold, batch_is_video=req.batch_is_video,
            )
            result.timings_ms = self._timings(start, route_end, track_end - route_end, self._now())
            return result

    def _track(self, frames, req, route, cuts) -> TrackMaskBundle:
        prompt = (req.prompt or "").strip()
        negative = (req.negative_prompt or "").strip()
        semantic = route == RouteMode.FULL_SEMANTIC
        if semantic:
            if self.molmo is None:
                raise RuntimeError("full_semantic requires Molmo-3")
            args = (prompt or ("object" if not req.reference_images else ""),
                    req.reference_images, req.negative_reference_images)
            options = dict(
                confidence_threshold=req.detection_threshold, target_max_size=req.target_max_size,
                mask_threshold=req.mask_threshold, ref_presence_threshold=req.ref_presence_threshold,
                ref_priority=req.ref_priority, use_latent_fallback=req.use_latent_fallback,
            )
            identify = self.molmo.make_reid_callback(*args, **options)

        def seeds(frame, _index, *, still=False):
            if semantic and not still and not negative:
                return identify(frame, _index)
            if semantic:
                detection = self.molmo.segment_frame(frame, *args, **options)
                target, other = detection["target_prob"], detection["distractor_prob"]
            elif req.boxes and not (prompt or req.points):
                boxes = req.boxes[:1] if req.isolate_top else req.boxes
                target = torch.stack([self.sam31.segment_box(frame, box) for box in boxes]).amax(dim=0)
                other = torch.zeros_like(target)
            else:
                detection = self.sam31.detect_image(
                    frame, text=prompt, points=req.points, boxes=req.boxes,
                    threshold=req.detection_threshold, isolate_top=req.isolate_top,
                )
                target, other = detection["target_mask"], detection["distractor_mask"]
            if negative:
                if semantic:
                    veto = self.molmo.segment_frame(frame, negative, **options)["target_prob"]
                else:
                    veto = self.sam31.detect_image(
                        frame, text=negative, threshold=req.detection_threshold, isolate_top=False,
                    )["target_mask"]
                target = target.masked_fill(veto >= req.mask_threshold, 0)
                other = torch.maximum(other, veto)
            if still:
                return target, other
            target, other = target >= req.mask_threshold, (other >= req.mask_threshold) & (target < req.mask_threshold)
            return (target, other if other.any() else None) if target.any() else None

        if len(frames) == 1 or not req.batch_is_video:
            targets, distractors = [], []
            for i, frame in enumerate(frames):
                target, other = seeds(frame, i, still=True)
                targets.append(target.to(frames.device))
                distractors.append(other.to(frames.device))
            return TrackMaskBundle(torch.stack(targets), torch.stack(distractors), [], cuts, route)
        return self.sam31.track_video_multiplex(
            frames, reid_fn=seeds, cut_frames=cuts, new_det_thresh=req.new_det_thresh,
            detect_interval=req.detect_interval,
            text_prompts=prompt if not (semantic or negative or req.points or req.boxes) else None,
        )

    def _matte_tracks(
        self, frames, tracks, route, buckets, *, matte: MatteConfig | None = None, decontaminate_fg: bool = True,
        invert_mask: bool = False, mask_threshold: float = 0.5, batch_is_video: bool = True,
    ) -> MatteResult:
        config = MatteConfig() if matte is None else matte
        decontam = config.decontaminate_strength if decontaminate_fg else 0.0
        extra = {"band_px": config.trimap_band_px} if config.trimap_band_px != 8 else {}
        height, width = frames.shape[1:3]
        alpha_out, fg_out = [], []
        history = None
        prev_smooth_alpha = prev_frame = None
        cuts = set(tracks.cut_frames)
        for i, source_frame in enumerate(frames):
            if not batch_is_video or i in cuts:
                history = None
                prev_smooth_alpha = prev_frame = None
            frame = source_frame.to(self.device)
            target = tracks.target_masks[i].to(self.device, dtype=torch.float32)
            has_target = bool((target >= mask_threshold).any())
            if not has_target and not (config.has_alpha_postprocess or invert_mask):
                alpha_out.append(torch.zeros_like(source_frame[..., 0]))
                fg_out.append(source_frame)
                history = None
                continue
            original = frame.permute(2, 0, 1)
            fg = original
            if has_target:
                other = (
                    tracks.distractor_masks[i].to(self.device, dtype=torch.float32)
                    if tracks.distractor_masks is not None else None
                )
                box = compute_roi_box(target, height, width, config.roi_pad_ratio, threshold=mask_threshold)
                x0, y0, x1, y1 = box
                bucket = choose_bucket_size(x1 - x0, y1 - y0, buckets)
                rgb = crop_to_bucket(frame, box, bucket).permute(2, 0, 1)[None]
                target_roi = crop_to_bucket(target[..., None], box, bucket)[..., 0]
                other_roi = crop_to_bucket(other[..., None], box, bucket)[..., 0] if other is not None else None
                prev_alpha = prev_rgb = None
                if history is not None:
                    prev_alpha = crop_to_bucket(history.alpha[..., None], box, bucket)[..., 0]
                    prev_rgb = crop_to_bucket(history.rgb, box, bucket).permute(2, 0, 1)[None]
                ben = self._run_ben(rgb)
                alpha_roi, fg_roi, hidden = self._refine(
                    rgb, target_roi, other_roi, ben, box, history, prev_alpha, prev_rgb, **extra,
                )
                raw_alpha = paste_roi_with_feather(alpha_roi[0, 0], box, height, width, config.roi_feather_px)
                if other is not None:
                    raw_alpha = raw_alpha.masked_fill((other >= mask_threshold) & (other >= target), 0)
                history = _MatteHistory(raw_alpha, frame, hidden, box)
                if decontam > 0.0 and not invert_mask:
                    fg = paste_roi_with_feather(fg_roi[0], box, height, width, config.roi_feather_px, base=original)
            else:
                raw_alpha = torch.zeros_like(frame[..., 0])
                history = None
            alpha = raw_alpha
            if config.has_alpha_postprocess:
                alpha, prev_smooth_alpha = refine_alpha_frame(
                    raw_alpha, config, frame_hwc=frame, prev_alpha_hw=prev_smooth_alpha, prev_frame_hwc=prev_frame,
                )
                prev_frame = frame
            if invert_mask:
                alpha = 1 - alpha
            if decontam > 0.0:
                if not bool(alpha.any()):
                    fg = original
                elif invert_mask or not has_target:
                    estimated = estimate_foreground_rgb(original[None], alpha[None, None], half_res_prior=True)[0]
                    fg = estimated if decontam == 1.0 else original.lerp(estimated, decontam)
                else:
                    estimated = estimate_foreground_rgb(original[None], alpha[None, None], half_res_prior=True)[0]
                    fg = fg.lerp(estimated, 0.5)
                    if decontam < 1.0:
                        fg = original.lerp(fg, decontam)
            alpha_out.append(alpha.to(frames.device))
            fg_out.append(fg.permute(1, 2, 0).to(frames.device))
        return self._result(torch.stack(alpha_out), torch.stack(fg_out), tracks.target_masks.to(frames.device), route)
