"""Zero-PyTorch ONNX Runtime runner for OmniSAM still and video cutout models."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
BG_COLORS = {"black": (0, 0, 0), "white": (1, 1, 1), "green": (0, 1, 0)}
BG_OPTIONS = ("transparent", *BG_COLORS, "custom")


@dataclass(frozen=True, slots=True)
class ORTMatteConfig:
    alpha_min: float = 0.0
    alpha_max: float = 1.0
    alpha_gamma: float = 1.0
    mask_grow_px: int = 0
    edge_feather_px: float = 0.0
    temporal_smooth: float = 0.0
    temporal_motion_threshold: float = 0.10
    invert_mask: bool = False
    background: str = "transparent"
    custom_color_hex: str = "#00FF00"

    def __post_init__(self):
        for name, low, high in (
            ("alpha_min", 0.0, 1.0), ("alpha_max", 0.0, 1.0), ("alpha_gamma", 0.05, 10.0),
            ("edge_feather_px", 0.0, 64.0), ("temporal_smooth", 0.0, 1.0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
                raise ValueError(f"{name} must be finite and between {low} and {high}")
            object.__setattr__(self, name, float(value))
        motion = self.temporal_motion_threshold
        if isinstance(motion, bool) or not isinstance(motion, Real) or not 0 < motion < math.inf:
            raise ValueError("temporal_motion_threshold must be finite and positive")
        object.__setattr__(self, "temporal_motion_threshold", float(motion))
        if self.alpha_min > self.alpha_max:
            raise ValueError("alpha_min must be <= alpha_max")
        if (isinstance(self.mask_grow_px, bool) or not isinstance(self.mask_grow_px, Integral)
                or not -64 <= self.mask_grow_px <= 64):
            raise ValueError("mask_grow_px must be an integer between -64 and 64")
        object.__setattr__(self, "mask_grow_px", int(self.mask_grow_px))
        if not isinstance(self.invert_mask, bool):
            raise ValueError("invert_mask must be a bool")
        if self.background not in BG_OPTIONS:
            raise ValueError(f"Expected a background in {BG_OPTIONS}")
        color = self.custom_color_hex.strip().removeprefix("#") if isinstance(self.custom_color_hex, str) else ""
        if len(color) != 6 or any(char not in "0123456789abcdefABCDEF" for char in color):
            raise ValueError("Custom background must use #RRGGBB")

    @property
    def has_alpha_postprocess(self) -> bool:
        return (
            self.alpha_min > 0.0 or self.alpha_max < 1.0 or self.alpha_gamma != 1.0
            or self.mask_grow_px != 0 or self.edge_feather_px > 0.0 or self.temporal_smooth > 0.0
        )


def smooth_alpha_temporal_np(
    alpha_hw: np.ndarray, prev_alpha_hw: np.ndarray, frame_hwc: np.ndarray, prev_frame_hwc: np.ndarray, *,
    strength: float, motion_threshold: float,
) -> np.ndarray:
    motion = np.abs(
        np.asarray(frame_hwc[..., :3], dtype=np.float32) - np.asarray(prev_frame_hwc[..., :3], dtype=np.float32)
    ).mean(axis=-1)
    limits = np.finfo(np.float32)
    threshold = min(max(motion_threshold, limits.tiny), limits.max)
    gate = np.clip(1.0 - motion / threshold, 0.0, 1.0) * strength
    alpha = np.asarray(alpha_hw, dtype=np.float32)
    return alpha + (np.asarray(prev_alpha_hw, dtype=np.float32) - alpha) * gate


def apply_alpha_levels_np(
    alpha_hw: np.ndarray, *, alpha_min: float = 0.0, alpha_max: float = 1.0, alpha_gamma: float = 1.0,
) -> np.ndarray:
    alpha = np.clip(np.asarray(alpha_hw, dtype=np.float32), 0.0, 1.0)
    if (alpha_min, alpha_max, alpha_gamma) == (0.0, 1.0, 1.0):
        return alpha
    if alpha_min == alpha_max:
        return (alpha > 0.0 if alpha_min == 0.0 else alpha >= alpha_min).astype(np.float32)
    span = max(alpha_max - alpha_min, np.finfo(np.float32).tiny)
    scaled = np.clip((alpha - alpha_min) / span, 0.0, 1.0)
    return scaled if alpha_gamma == 1.0 else scaled ** (1.0 / alpha_gamma)


def apply_mask_morphology_np(alpha_hw: np.ndarray, grow_px: int) -> np.ndarray:
    if grow_px == 0:
        return alpha_hw
    radius = abs(grow_px)
    kernel = 2 * radius + 1
    alpha = np.asarray(alpha_hw, dtype=np.float32)
    reduce = np.maximum if grow_px > 0 else np.minimum
    for axis in (1, 0):
        strip = np.moveaxis(alpha, axis, -1)
        width = strip.shape[-1]
        padded = np.pad(strip, ((0, 0), (radius, radius)), mode="edge")
        result = padded[..., :width].copy()
        for j in range(1, kernel):
            reduce(result, padded[..., j:j + width], out=result)
        alpha = np.moveaxis(result, -1, axis)
    return np.clip(alpha, 0.0, 1.0)


def apply_edge_feather_np(alpha_hw: np.ndarray, feather_px: float) -> np.ndarray:
    if feather_px <= 0:
        return alpha_hw
    sigma = float(feather_px)
    radius = max(1, math.ceil(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32) / max(sigma, np.finfo(np.float32).tiny)
    with np.errstate(over="ignore"):
        weights = np.exp(-0.5 * np.square(offsets))
    weights /= weights.sum()
    alpha = np.asarray(alpha_hw, dtype=np.float32)
    for axis in (1, 0):
        strip = np.moveaxis(alpha, axis, -1)
        width = strip.shape[-1]
        padded = np.pad(strip, ((0, 0), (radius, radius)), mode="edge")
        result = np.zeros_like(strip)
        tap = np.empty_like(result)
        for j, weight in enumerate(weights):
            np.multiply(padded[..., j:j + width], weight, out=tap)
            np.add(result, tap, out=result)
        alpha = np.moveaxis(result, -1, axis)
    return np.clip(alpha, 0.0, 1.0)


def refine_alpha_frame_np(
    alpha_hw: np.ndarray, config: ORTMatteConfig, *, frame_hwc: np.ndarray | None = None,
    prev_alpha_hw: np.ndarray | None = None, prev_frame_hwc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    smoothed = np.asarray(alpha_hw, dtype=np.float32)
    if config.temporal_smooth > 0.0 and frame_hwc is not None and prev_alpha_hw is not None and prev_frame_hwc is not None:
        smoothed = smooth_alpha_temporal_np(
            smoothed, prev_alpha_hw, frame_hwc, prev_frame_hwc,
            strength=config.temporal_smooth, motion_threshold=config.temporal_motion_threshold,
        )
    alpha = apply_alpha_levels_np(
        smoothed, alpha_min=config.alpha_min, alpha_max=config.alpha_max, alpha_gamma=config.alpha_gamma,
    )
    alpha = apply_mask_morphology_np(alpha, config.mask_grow_px)
    return apply_edge_feather_np(alpha, config.edge_feather_px), smoothed


def _default_providers(providers: Sequence[str] | None) -> list[str]:
    if providers is not None:
        return list(providers)
    available = ort.get_available_providers()
    preferred = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in preferred if p in available]
    return selected or available


def _preprocess_pil(image: Image.Image, size: int) -> tuple[np.ndarray, np.ndarray]:
    rgb = image.convert("RGB")
    resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    rgb_01 = np.transpose(arr, (2, 0, 1))[None, ...].copy()
    pixels = (rgb_01 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(pixels, dtype=np.float32), np.ascontiguousarray(rgb_01, dtype=np.float32)


def _resize_mask(alpha_hw: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    alpha_u8 = np.clip(np.round(alpha_hw * 255.0), 0, 255).astype(np.uint8)
    resized = Image.fromarray(alpha_u8, mode="L").resize(size_wh, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _resize_rgb(rgb_chw: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    hwc = np.transpose(np.clip(rgb_chw, 0.0, 1.0), (1, 2, 0))
    rgb_u8 = np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)
    resized = Image.fromarray(rgb_u8, mode="RGB").resize(size_wh, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _compose_rgba(orig_rgb: Image.Image, alpha_hw: np.ndarray, fg_hwc: np.ndarray | None) -> Image.Image:
    if fg_hwc is None:
        rgb_u8 = np.asarray(orig_rgb.convert("RGB"), dtype=np.uint8)
    else:
        rgb_u8 = np.clip(np.round(fg_hwc * 255.0), 0, 255).astype(np.uint8)
    alpha_u8 = np.clip(np.round(alpha_hw * 255.0), 0, 255).astype(np.uint8)[..., None]
    return Image.fromarray(np.concatenate((rgb_u8, alpha_u8), axis=-1), mode="RGBA")


def _compose_cutout(frame, alpha, fg, config):
    if config is None or config.background == "transparent":
        return _compose_rgba(frame, alpha, fg)
    if config.background == "custom":
        color = config.custom_color_hex.strip().removeprefix("#")
        rgb = tuple(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4))
    else:
        rgb = BG_COLORS[config.background]
    bg = np.asarray(rgb, dtype=np.float32)
    if fg is None:
        fg = np.asarray(frame.convert("RGB"), dtype=np.float32) / 255
    composite = bg + (fg - bg) * alpha[..., None]
    return Image.fromarray(np.clip(np.round(composite * 255), 0, 255).astype(np.uint8), mode="RGB")


class OmniSAMStillSession:
    """Runs omnisam-1024.onnx or omnisam-fg-1024.onnx via ONNX Runtime without PyTorch."""

    def __init__(self, model_path: str | Path, providers: Sequence[str] | None = None):
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(self.model_path), providers=_default_providers(providers))
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "pixels":
            raise ValueError(f"Expected single input 'pixels', got {[i.name for i in inputs]}")
        shape = inputs[0].shape
        if len(shape) != 4 or shape[0] != 1 or shape[1] != 3 or shape[2] != shape[3]:
            raise ValueError(f"Unexpected still input shape: {shape}")
        self.size = int(shape[2])
        self.output_names = [o.name for o in outputs]
        if "alpha" not in self.output_names:
            raise ValueError(f"Expected 'alpha' output, got {self.output_names}")
        self.has_fg = "fg_rgb" in self.output_names

    def cutout_image(
        self, image: Image.Image, config: ORTMatteConfig | None = None,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray | None]:
        orig_wh = image.size
        pixels, _ = _preprocess_pil(image, self.size)
        outputs = self.session.run(self.output_names, {"pixels": pixels})
        out_map = dict(zip(self.output_names, outputs, strict=True))
        alpha_raw = np.clip(out_map["alpha"][0, 0], 0.0, 1.0)
        alpha = _resize_mask(alpha_raw, orig_wh)
        fg_hwc = _resize_rgb(out_map["fg_rgb"][0], orig_wh) if self.has_fg else None
        if config is not None:
            if config.has_alpha_postprocess:
                alpha, _ = refine_alpha_frame_np(alpha, config)
            if config.invert_mask:
                alpha = 1 - alpha
                if fg_hwc is not None:
                    fg_hwc = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        compose_fg = None if (config is not None and config.invert_mask) else fg_hwc
        return _compose_cutout(image, alpha, compose_fg, config), alpha, fg_hwc

    def cutout_file(
        self, input_path: str | Path, output_path: str | Path, config: ORTMatteConfig | None = None,
    ) -> Path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(input_path) as img:
            cutout, _, _ = self.cutout_image(img, config)
        cutout.save(out_path, format="PNG")
        return out_path


class OmniSAMVideoSession:
    """Runs stateful omnisam-video-512.onnx across image sequences via ONNX Runtime."""

    def __init__(self, model_path: str | Path, providers: Sequence[str] | None = None):
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(self.model_path), providers=_default_providers(providers))
        input_map = {inp.name: inp for inp in self.session.get_inputs()}
        required = ("pixels", "prev_alpha", "prev_valid", "prev_rgb", "h_prev")
        missing = [name for name in required if name not in input_map]
        if missing:
            raise ValueError(f"Video ONNX model is missing inputs: {missing}")
        self.size = int(input_map["pixels"].shape[2])
        self.quarter = self.size // 4
        self.output_names = ["alpha", "fg_rgb", "h_next"]
        self.reset()

    def reset(self) -> None:
        self._has_prev = False
        self._prev_alpha = np.zeros((1, 1, self.size, self.size), dtype=np.float32)
        self._prev_rgb = np.zeros((1, 3, self.size, self.size), dtype=np.float32)
        self._h_prev = np.zeros((1, 128, self.quarter, self.quarter), dtype=np.float32)
        self._prev_smooth_alpha = self._prev_orig_rgb = None

    def step(
        self, frame: Image.Image, *, reset: bool = False, config: ORTMatteConfig | None = None,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        if reset:
            self.reset()
        orig_wh = frame.size
        pixels, rgb_01 = _preprocess_pil(frame, self.size)
        prev_valid = np.array([[[[1.0 if self._has_prev else 0.0]]]], dtype=np.float32)
        alpha_raw, fg_raw, h_next = self.session.run(
            self.output_names,
            {
                "pixels": pixels,
                "prev_alpha": self._prev_alpha,
                "prev_valid": prev_valid,
                "prev_rgb": self._prev_rgb,
                "h_prev": self._h_prev,
            },
        )
        self._prev_alpha = np.ascontiguousarray(np.clip(alpha_raw, 0.0, 1.0), dtype=np.float32)
        self._prev_rgb = rgb_01
        self._h_prev = np.ascontiguousarray(h_next, dtype=np.float32)
        self._has_prev = True

        alpha = _resize_mask(self._prev_alpha[0, 0], orig_wh)
        fg_hwc = _resize_rgb(fg_raw[0], orig_wh)
        orig_rgb = None
        if config is not None and (config.temporal_smooth > 0 or config.invert_mask):
            orig_rgb = np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0
        if config is not None and config.temporal_smooth > 0:
            if self._prev_orig_rgb is not None and self._prev_orig_rgb.shape != orig_rgb.shape:
                self._prev_smooth_alpha = self._prev_orig_rgb = None
        else:
            self._prev_smooth_alpha = self._prev_orig_rgb = None
        if config is not None:
            if config.has_alpha_postprocess:
                alpha, smoothed = refine_alpha_frame_np(
                    alpha, config, frame_hwc=orig_rgb, prev_alpha_hw=self._prev_smooth_alpha,
                    prev_frame_hwc=self._prev_orig_rgb,
                )
                if config.temporal_smooth > 0:
                    self._prev_smooth_alpha = smoothed
                    self._prev_orig_rgb = orig_rgb
            if config.invert_mask:
                alpha = 1 - alpha
                fg_hwc = orig_rgb
        compose_fg = None if (config is not None and config.invert_mask) else fg_hwc
        return _compose_cutout(frame, alpha, compose_fg, config), alpha, fg_hwc

    def cutout_frames(
        self,
        frames: Sequence[Image.Image],
        *,
        cut_indices: set[int] | None = None,
        config: ORTMatteConfig | None = None,
    ) -> list[Image.Image]:
        cuts = cut_indices or set()
        self.reset()
        results: list[Image.Image] = []
        for idx, frame in enumerate(frames):
            cutout, _, _ = self.step(frame, reset=(idx == 0 or idx in cuts), config=config)
            results.append(cutout)
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-PyTorch OmniSAM ONNX Runtime CLI.")
    parser.add_argument("--model", type=Path, required=True, help="Path to .onnx model.")
    parser.add_argument("--input", type=Path, required=True, help="Input image file or directory of video frames.")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG file or output directory.")
    parser.add_argument("--video", action="store_true", help="Treat --input as a sorted frame directory.")
    defaults = ORTMatteConfig()
    for flag, name, value_type in (
        ("alpha-min", "alpha_min", float), ("alpha-max", "alpha_max", float), ("alpha-gamma", "alpha_gamma", float),
        ("mask-grow", "mask_grow_px", int), ("edge-feather", "edge_feather_px", float),
        ("temporal-smooth", "temporal_smooth", float), ("temporal-motion-threshold", "temporal_motion_threshold", float),
    ):
        parser.add_argument(f"--{flag}", dest=name, type=value_type, default=getattr(defaults, name))
    parser.add_argument("--invert-mask", action="store_true")
    parser.add_argument("--background", choices=BG_OPTIONS, default=defaults.background)
    parser.add_argument("--custom-color-hex", default=defaults.custom_color_hex)
    args = parser.parse_args()
    try:
        config = ORTMatteConfig(**{name: value for name, value in vars(args).items() if hasattr(defaults, name)})
    except ValueError as exc:
        parser.error(str(exc))

    if args.video:
        session = OmniSAMVideoSession(args.model)
        frame_paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        args.output.mkdir(parents=True, exist_ok=True)
        session.reset()
        for idx, frame_path in enumerate(frame_paths):
            with Image.open(frame_path) as img:
                cutout, _, _ = session.step(img, reset=(idx == 0), config=config)
            cutout.save(args.output / f"{frame_path.stem}.png", format="PNG")
    else:
        session = OmniSAMStillSession(args.model)
        session.cutout_file(args.input, args.output, config)


if __name__ == "__main__":
    main()
