from collections import OrderedDict
import json
from math import isfinite
import os
from pathlib import Path
from threading import RLock

import torch

from omnisam.backends._runtime import DEFAULT_COMFY_ROOT
from omnisam.matting.color_decontam import estimate_foreground_rgb
from omnisam.matting.postprocess import BG_OPTIONS, composite_background, refine_alpha_frame
from omnisam.pipeline import BUCKETS, OmniSAMPipeline, _as_frames, _resize
from omnisam.quant.packer import DEFAULT_UNIFIED_PATH
from omnisam.router import detect_scene_cuts
from omnisam.types import AccelMode, MatteConfig, RouteMode, SegmentRequest, _bounded_float, cuda_device_guard, select_best_device

DEVICES = ["auto", "comfyui", "cuda:1", "cuda:0", "cpu"]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIRS = (
    DEFAULT_COMFY_ROOT / "models/omnisam",
    DEFAULT_COMFY_ROOT / "models/checkpoints",
    DEFAULT_UNIFIED_PATH.parent,
    PACKAGE_ROOT / "weights",
)
_CACHE = OrderedDict()
_CACHE_MAX_SIZE = 2
_CACHE_LOCK = RLock()


def _checkpoint_dirs():
    weights_dir = os.environ.get("OMNISAM_WEIGHTS_DIR")
    if weights_dir:
        yield Path(weights_dir).expanduser()

    try:
        import folder_paths
    except ModuleNotFoundError as exc:
        if exc.name != "folder_paths":
            raise
    else:
        models_dir = Path(folder_paths.models_dir)
        for name in ("omnisam", "checkpoints", "sam3", "background_removal", "molmo3"):
            yield models_dir / name

    yield from CHECKPOINT_DIRS


def _checkpoints() -> dict[str, Path]:
    paths = {}
    seen = set()
    for root in dict.fromkeys(path.resolve() for path in _checkpoint_dirs()):
        for path in sorted(root.glob("omnisam*.safetensors")):
            if path.is_file():
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                label = path.name if path.name not in paths else str(path)
                paths[label] = resolved
    return paths


def _loader_inputs(accels):
    return {
        "checkpoint": (list(_checkpoints()),),
        "accel": (accels,),
        "device": (DEVICES,),
    }


class _LoadedPipeline:
    def __init__(self, pipe, device, mode):
        self.pipe = pipe
        self.device = device
        self.mode = mode
        self.lock = RLock()

    def run(self, fn, offload):
        with self.lock, cuda_device_guard(self.device):
            try:
                self.pipe.to(self.device)
                return fn(self.pipe)
            finally:
                if offload:
                    self.pipe.offload_to_cpu()


def _load(checkpoint, accel, device, mode=None):
    try:
        path = _checkpoints()[checkpoint]
    except KeyError:
        raise ValueError(f"OmniSAM checkpoint is unavailable: {checkpoint}") from None
    if device == "comfyui":
        from comfy.model_management import get_torch_device

        device = str(get_torch_device())
    resolved_device = select_best_device(device)
    load_molmo = mode is None
    load_sam = mode != "ultra_fast_bg"
    key = (path, mode, load_molmo, load_sam, AccelMode(accel), resolved_device)
    with _CACHE_LOCK, cuda_device_guard(resolved_device):
        handle = _CACHE.get(key)
        if handle is None:
            if len(_CACHE) >= _CACHE_MAX_SIZE:
                _, evicted = _CACHE.popitem(last=False)
                with evicted.lock:
                    evicted.pipe.offload_to_cpu()
            pipe = OmniSAMPipeline.from_unified(
                path, accel=accel, device=resolved_device, load_molmo=load_molmo, load_sam=load_sam,
            )
            handle = _LoadedPipeline(pipe, resolved_device, mode)
            _CACHE[key] = handle
        else:
            _CACHE.move_to_end(key)
    return (handle,)


def _cpu_outputs(*tensors):
    return tuple(tensor.detach().float().clamp(0, 1).cpu().contiguous() for tensor in tensors)


class OmniSAMFastBGLoader:
    CATEGORY = "OmniSAM/Background Removal"
    RETURN_TYPES = ("OMNISAM_BG_PIPE",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        inputs = _loader_inputs(["tensorrt", "compile", "eager"])
        inputs["mode"] = (["ultra_fast_bg", "sam_confirmed_bg"],)
        return {"required": inputs}

    def load(self, checkpoint, mode, accel, device):
        if mode not in ("ultra_fast_bg", "sam_confirmed_bg"):
            raise ValueError(f"Unknown background removal mode: {mode}")
        return _load(checkpoint, accel, device, mode)


class OmniSAMFastRemoveBG:
    CATEGORY = "OmniSAM/Background Removal"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("composite_image", "alpha_mask", "foreground_rgb", "rgba_image")
    FUNCTION = "remove"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "bg_pipe": ("OMNISAM_BG_PIPE",),
            "images": ("IMAGE",),
            "resolution": (list(reversed(BUCKETS)),),
            "background": (list(BG_OPTIONS),),
            "custom_color_hex": ("STRING", {"default": "#00FF00"}),
            "invert_mask": ("BOOLEAN", {"default": False}),
            "batch_size": ("INT", {"default": 4, "min": 1, "max": 64}),
            "decontaminate_fg": ("BOOLEAN", {"default": True}),
            "offload_after_run": ("BOOLEAN", {"default": False}),
            "batch_is_video": ("BOOLEAN", {"default": True}),
        }, "optional": {
            "matte_settings": ("OMNISAM_MATTE_SETTINGS",),
            "cut_threshold": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    def remove(
        self, bg_pipe, images, resolution=1024, background="transparent", custom_color_hex="#00FF00",
        invert_mask=False, batch_size=4, decontaminate_fg=True, offload_after_run=False, batch_is_video=True,
        matte_settings=None, cut_threshold=0.45,
    ):
        result, composite = bg_pipe.run(
            lambda pipe: pipe.remove_background_fast(
                images, mode=bg_pipe.mode, resolution=resolution, background=background,
                custom_color_hex=custom_color_hex, invert_mask=invert_mask, batch_size=batch_size,
                decontaminate_fg=decontaminate_fg, batch_is_video=batch_is_video,
                matte=matte_settings, cut_threshold=cut_threshold,
            ),
            offload_after_run,
        )
        return _cpu_outputs(composite, result.alpha, result.fg_rgb, result.rgba)


class OmniSAMUnifiedLoader:
    CATEGORY = "OmniSAM"
    RETURN_TYPES = ("OMNISAM_PIPE",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _loader_inputs(["compile", "tensorrt", "eager"])}

    def load(self, checkpoint, accel, device):
        return _load(checkpoint, accel, device)


def _references(images):
    if images is None:
        return ()
    return (images,) if images.ndim == 3 else tuple(images)


def _geometry(text, size, name):
    try:
        rows = json.loads(text.strip() or "[]")
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be a JSON list of {size}-number lists") from exc
    if not isinstance(rows, list) or any(
        not isinstance(row, list) or len(row) != size or any(
            type(value) not in (int, float) or not isfinite(value) for value in row
        ) for row in rows
    ):
        raise ValueError(f"{name} must be a JSON list of {size}-number lists")
    return tuple(map(tuple, rows))


class OmniSAMSegment:
    CATEGORY = "OmniSAM"
    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("alpha_mask", "foreground_rgb", "rgba_image", "coarse_sam_mask")
    FUNCTION = "segment"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "omnisam_pipe": ("OMNISAM_PIPE",),
                "images": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "negative_reference_image": ("IMAGE",),
                "offload_after_run": ("BOOLEAN", {"default": False}),
                "batch_is_video": ("BOOLEAN", {"default": True}),
                "matte_settings": ("OMNISAM_MATTE_SETTINGS",),
                "resolution": (list(reversed(BUCKETS)), {"default": 1024}),
                "decontaminate_fg": ("BOOLEAN", {"default": True}),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
        }

    def segment(
        self, omnisam_pipe, images, prompt, reference_image=None, negative_reference_image=None,
        offload_after_run=False, batch_is_video=True,
        matte_settings=None, resolution=1024, decontaminate_fg=True, invert_mask=False,
    ):
        req = SegmentRequest(
            frames=images, prompt=prompt, reference_images=_references(reference_image),
            negative_reference_images=_references(negative_reference_image), batch_is_video=batch_is_video,
            target_max_size=resolution, roi_bucket_sizes=tuple(size for size in BUCKETS if size <= resolution),
            matte=MatteConfig() if matte_settings is None else matte_settings,
            decontaminate_fg=decontaminate_fg, invert_mask=invert_mask,
        )
        result = omnisam_pipe.run(lambda pipe: pipe.segment(req), offload_after_run)
        return _cpu_outputs(result.alpha, result.fg_rgb, result.rgba, result.coarse_sam_mask)


class OmniSAMSegmentAdvanced(OmniSAMSegment):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"].update({
            "route_override": (["auto", *[route.value for route in RouteMode]],),
            "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
            "detection_threshold": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
            "isolate_top_instance": ("BOOLEAN", {"default": True}),
            "cut_threshold": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.01}),
            "positive_coords": ("STRING", {"default": "[]"}),
            "negative_coords": ("STRING", {"default": "[]"}),
            "bboxes": ("STRING", {"default": "[]"}),
        })
        inputs["optional"].update({
            "new_det_thresh": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.01}),
            "detect_interval": ("INT", {"default": 1, "min": 1, "max": 60, "step": 1}),
            "mask_threshold": ("FLOAT", {"default": 0.50, "min": 0.05, "max": 0.95, "step": 0.01}),
            "ref_priority": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.01}),
            "ref_presence_threshold": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.01}),
            "use_latent_fallback": ("BOOLEAN", {"default": True}),
        })
        return inputs

    def segment(
        self, omnisam_pipe, images, prompt, route_override="auto", negative_prompt="",
        detection_threshold=0.35, isolate_top_instance=True, cut_threshold=0.45, positive_coords="[]",
        negative_coords="[]", bboxes="[]", reference_image=None, negative_reference_image=None,
        offload_after_run=False, batch_is_video=True,
        matte_settings=None, resolution=1024, decontaminate_fg=True, invert_mask=False,
        new_det_thresh=0.45, detect_interval=1, mask_threshold=0.50, ref_priority=0.80,
        ref_presence_threshold=0.40, use_latent_fallback=True,
    ):
        points = tuple((x, y, label) for name, text, label in (
            ("positive_coords", positive_coords, 1), ("negative_coords", negative_coords, 0),
        ) for x, y in _geometry(text, 2, name))
        boxes = _geometry(bboxes, 4, "bboxes")
        if any(x0 >= x1 or y0 >= y1 for x0, y0, x1, y1 in boxes):
            raise ValueError("bboxes must be [x0, y0, x1, y1] with positive area")
        req = SegmentRequest(
            frames=images, prompt=prompt, negative_prompt=negative_prompt, points=points, boxes=boxes,
            reference_images=_references(reference_image), negative_reference_images=_references(negative_reference_image),
            detection_threshold=detection_threshold, isolate_top=isolate_top_instance, batch_is_video=batch_is_video,
            target_max_size=resolution, roi_bucket_sizes=tuple(size for size in BUCKETS if size <= resolution),
            matte=MatteConfig() if matte_settings is None else matte_settings,
            decontaminate_fg=decontaminate_fg, invert_mask=invert_mask, new_det_thresh=new_det_thresh,
            detect_interval=detect_interval, mask_threshold=mask_threshold, ref_priority=ref_priority,
            ref_presence_threshold=ref_presence_threshold, use_latent_fallback=use_latent_fallback,
        )
        route = None if route_override == "auto" else RouteMode(route_override)
        result = omnisam_pipe.run(
            lambda pipe: pipe.segment(req, route_override=route, cut_threshold=cut_threshold), offload_after_run,
        )
        return _cpu_outputs(result.alpha, result.fg_rgb, result.rgba, result.coarse_sam_mask)


def _matte_inputs():
    defaults = MatteConfig()
    return {
        name: (kind, {"default": getattr(defaults, name), "min": low, "max": high, "step": step})
        for name, kind, low, high, step in (
            ("trimap_band_px", "INT", 0, 64, 1),
            ("roi_pad_ratio", "FLOAT", 0.0, 2.0, 0.01),
            ("roi_feather_px", "INT", 0, 128, 1),
            ("decontaminate_strength", "FLOAT", 0.0, 1.0, 0.01),
            ("alpha_min", "FLOAT", 0.0, 1.0, 0.01),
            ("alpha_max", "FLOAT", 0.0, 1.0, 0.01),
            ("alpha_gamma", "FLOAT", 0.05, 10.0, 0.05),
            ("mask_grow_px", "INT", -64, 64, 1),
            ("edge_feather_px", "FLOAT", 0.0, 64.0, 0.1),
            ("temporal_smooth", "FLOAT", 0.0, 1.0, 0.01),
            ("temporal_motion_threshold", "FLOAT", 0.001, 1.0, 0.001),
        )
    }


class OmniSAMMatteSettings:
    CATEGORY = "OmniSAM/Settings"
    RETURN_TYPES = ("OMNISAM_MATTE_SETTINGS",)
    RETURN_NAMES = ("matte_settings",)
    FUNCTION = "settings"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _matte_inputs()}

    def settings(self, **values):
        return (MatteConfig(**values),)


class OmniSAMRefineMatte:
    CATEGORY = "OmniSAM/Post-Process"
    RETURN_TYPES = OmniSAMFastRemoveBG.RETURN_TYPES
    RETURN_NAMES = OmniSAMFastRemoveBG.RETURN_NAMES
    FUNCTION = "refine"

    @classmethod
    def INPUT_TYPES(cls):
        sliders = _matte_inputs()
        return {"required": {
            "images": ("IMAGE",),
            "alpha_mask": ("MASK",),
            **{name: sliders[name] for name in (
                "alpha_min", "alpha_max", "alpha_gamma", "mask_grow_px", "edge_feather_px",
                "temporal_smooth", "temporal_motion_threshold",
            )},
            "decontaminate_fg": ("BOOLEAN", {"default": False}),
            "decontaminate_strength": sliders["decontaminate_strength"],
            "invert_mask": ("BOOLEAN", {"default": False}),
            "background": (list(BG_OPTIONS),),
            "custom_color_hex": ("STRING", {"default": "#00FF00"}),
            "batch_is_video": ("BOOLEAN", {"default": True}),
            "cut_threshold": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {"foreground_rgb": ("IMAGE",)}}

    @torch.inference_mode()
    def refine(
        self, images, alpha_mask, alpha_min=0.0, alpha_max=1.0, alpha_gamma=1.0, mask_grow_px=0, edge_feather_px=0.0,
        temporal_smooth=0.0, temporal_motion_threshold=0.10, decontaminate_fg=False, decontaminate_strength=1.0,
        invert_mask=False, background="transparent", custom_color_hex="#00FF00", batch_is_video=True,
        cut_threshold=0.45, foreground_rgb=None,
    ):
        config = MatteConfig(
            alpha_min=alpha_min, alpha_max=alpha_max, alpha_gamma=alpha_gamma, mask_grow_px=mask_grow_px,
            edge_feather_px=edge_feather_px, temporal_smooth=temporal_smooth,
            temporal_motion_threshold=temporal_motion_threshold, decontaminate_strength=decontaminate_strength,
        )
        _bounded_float("cut_threshold", cut_threshold, 0.0, 1.0)
        frames = _as_frames(images)
        size = frames.shape[1:3]
        if alpha_mask.ndim == 4 and alpha_mask.shape[-1] == 1:
            alpha_mask = alpha_mask[..., 0]
        elif alpha_mask.ndim == 4 and alpha_mask.shape[1] == 1:
            alpha_mask = alpha_mask[:, 0]
        if alpha_mask.ndim == 2:
            alpha_mask = alpha_mask[None]
        if alpha_mask.ndim != 3 or len(alpha_mask) not in (1, len(frames)) or not alpha_mask.numel():
            raise ValueError("Expected a mask batch matching images or a single mask")
        masks = _resize(alpha_mask[:, None].to(frames), size)[:, 0].expand(len(frames), -1, -1)
        fg_frames = frames
        if foreground_rgb is not None and not invert_mask:
            fg_frames = _as_frames(foreground_rgb).to(frames)
            if len(fg_frames) not in (1, len(frames)):
                raise ValueError("Expected a foreground batch matching images or a single foreground")
            fg_frames = _resize(fg_frames.movedim(-1, 1), size).movedim(1, -1).expand_as(frames)
        cuts = set(detect_scene_cuts(frames, hist_thresh=cut_threshold)) if batch_is_video and temporal_smooth else set()
        prev_alpha = prev_frame = None
        refined = []
        fg_refined = []
        for i, (frame, mask) in enumerate(zip(frames, masks, strict=True)):
            if not batch_is_video or i in cuts:
                prev_alpha = prev_frame = None
            alpha, prev_alpha = refine_alpha_frame(
                mask, config, frame_hwc=frame, prev_alpha_hw=prev_alpha, prev_frame_hwc=prev_frame,
            )
            out_alpha = 1 - alpha if invert_mask else alpha
            out_fg = fg_frames[i]
            if decontaminate_fg and config.decontaminate_strength:
                estimated = estimate_foreground_rgb(
                    frame.permute(2, 0, 1)[None], out_alpha[None, None], half_res_prior=True,
                )[0].permute(1, 2, 0)
                out_fg = out_fg.lerp(estimated, config.decontaminate_strength)
            refined.append(out_alpha)
            fg_refined.append(out_fg)
            prev_frame = frame
        alpha = torch.stack(refined)
        fg = torch.stack(fg_refined)
        composite = composite_background(fg, alpha, background, custom_color_hex)
        rgba = composite if background == "transparent" else composite_background(fg, alpha)
        return _cpu_outputs(composite, alpha, fg, rgba)


NODE_CLASS_MAPPINGS = {node.__name__: node for node in (
    OmniSAMFastBGLoader, OmniSAMFastRemoveBG, OmniSAMUnifiedLoader, OmniSAMSegment, OmniSAMSegmentAdvanced,
    OmniSAMMatteSettings, OmniSAMRefineMatte,
)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniSAMFastBGLoader": "OmniSAM Fast BG Loader",
    "OmniSAMFastRemoveBG": "OmniSAM Fast Remove BG",
    "OmniSAMUnifiedLoader": "OmniSAM Unified Loader",
    "OmniSAMSegment": "OmniSAM Segment",
    "OmniSAMSegmentAdvanced": "OmniSAM Segment Advanced",
    "OmniSAMMatteSettings": "OmniSAM Matte Settings",
    "OmniSAMRefineMatte": "OmniSAM Refine Matte",
}
