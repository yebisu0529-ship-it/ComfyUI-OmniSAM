from contextlib import nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from numbers import Integral, Real
from pathlib import Path
import warnings

from safetensors import safe_open
import torch
from torch import Tensor


class RouteMode(StrEnum):
    AUTO_FOREGROUND = "auto_foreground"
    FAST_SAM3 = "fast_sam3"
    FULL_SEMANTIC = "full_semantic"


class AccelMode(StrEnum):
    EAGER = "eager"
    COMPILE = "compile"
    TENSORRT = "tensorrt"


PointPrompt = tuple[float, float, int]
Box = tuple[float, float, float, float]


def _bounded_float(name, value, low, high, *, exclusive_min=False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be numeric")
    if not (low <= value <= high and value != float("inf") and (not exclusive_min or value > low)):
        interval = f"greater than {low}" if exclusive_min else f"between {low} and {high}"
        raise ValueError(f"{name} must be finite and {interval}")
    return float(value)


def _bounded_int(name, value, low, high=None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < low or (high is not None and value > high):
        interval = f"at least {low}" if high is None else f"between {low} and {high}"
        raise ValueError(f"{name} must be an integer {interval}")
    return int(value)


@dataclass(frozen=True, slots=True)
class MatteConfig:
    trimap_band_px: int = 8
    roi_pad_ratio: float = 0.18
    roi_feather_px: int = 8
    decontaminate_strength: float = 1.0
    alpha_min: float = 0.0
    alpha_max: float = 1.0
    alpha_gamma: float = 1.0
    mask_grow_px: int = 0
    edge_feather_px: float = 0.0
    temporal_smooth: float = 0.0
    temporal_motion_threshold: float = 0.10

    def __post_init__(self):
        object.__setattr__(self, "trimap_band_px", _bounded_int("trimap_band_px", self.trimap_band_px, 0, 64))
        object.__setattr__(self, "roi_feather_px", _bounded_int("roi_feather_px", self.roi_feather_px, 0, 128))
        object.__setattr__(self, "mask_grow_px", _bounded_int("mask_grow_px", self.mask_grow_px, -64, 64))
        for name, low, high in (
            ("roi_pad_ratio", 0.0, 2.0),
            ("decontaminate_strength", 0.0, 1.0),
            ("alpha_min", 0.0, 1.0),
            ("alpha_max", 0.0, 1.0),
            ("alpha_gamma", 0.05, 10.0),
            ("edge_feather_px", 0.0, 64.0),
            ("temporal_smooth", 0.0, 1.0),
        ):
            object.__setattr__(self, name, _bounded_float(name, getattr(self, name), low, high))
        name = "temporal_motion_threshold"
        object.__setattr__(self, name, _bounded_float(name, self.temporal_motion_threshold, 0, float("inf"),
                                                     exclusive_min=True))
        if self.alpha_min > self.alpha_max:
            raise ValueError("alpha_min must be <= alpha_max")

    @property
    def has_alpha_postprocess(self) -> bool:
        return (
            self.alpha_min > 0.0 or self.alpha_max < 1.0 or self.alpha_gamma != 1.0
            or self.mask_grow_px != 0 or self.edge_feather_px > 0.0 or self.temporal_smooth > 0.0
        )


@dataclass(slots=True)
class SegmentRequest:
    """HWC image or THWC batch, with point and xyxy box prompts in source pixels."""

    image: Tensor | None = None
    frames: Tensor | None = None
    prompt: str | None = None
    negative_prompt: str | None = None
    reference_images: tuple[Tensor, ...] = ()
    negative_reference_images: tuple[Tensor, ...] = ()
    points: tuple[PointPrompt, ...] = ()
    boxes: tuple[Box, ...] = ()
    detection_threshold: float = 0.35
    new_det_thresh: float = 0.45
    detect_interval: int = 1
    isolate_top: bool = True
    target_max_size: int = 1024
    roi_bucket_sizes: tuple[int, ...] = (512, 768, 1024)
    device: str = "auto"
    accel: AccelMode = AccelMode.EAGER
    batch_is_video: bool = True
    mask_threshold: float = 0.50
    ref_presence_threshold: float = 0.40
    ref_priority: float = 0.80
    use_latent_fallback: bool = True
    decontaminate_fg: bool = True
    invert_mask: bool = False
    matte: MatteConfig = field(default_factory=MatteConfig)

    def __post_init__(self):
        for name in ("detection_threshold", "new_det_thresh", "ref_presence_threshold", "ref_priority"):
            setattr(self, name, _bounded_float(name, getattr(self, name), 0.0, 1.0))
        self.mask_threshold = _bounded_float("mask_threshold", self.mask_threshold, 0.01, 0.99)
        self.detect_interval = _bounded_int("detect_interval", self.detect_interval, 1)
        self.target_max_size = _bounded_int("target_max_size", self.target_max_size, 1)
        for name in ("isolate_top", "batch_is_video", "use_latent_fallback", "decontaminate_fg", "invert_mask"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if not isinstance(self.matte, MatteConfig):
            raise ValueError("matte must be a MatteConfig")


@dataclass(slots=True)
class TrackMaskBundle:
    """Target and optional distractor mask unions in THW order, with per-track scores."""

    target_masks: Tensor
    distractor_masks: Tensor | None
    scores: list[float]
    cut_frames: list[int]
    source_mode: RouteMode


@dataclass(slots=True)
class BEN3Output:
    hyp_logits: Tensor
    aux_logits: Tensor
    dpt_feat_half: Tensor
    dpt_path1: Tensor


@dataclass(slots=True)
class MatteResult:
    """Float32 alpha in THW order and straight RGB(A) in THWC order, in [0, 1]."""

    alpha: Tensor
    fg_rgb: Tensor
    rgba: Tensor
    coarse_sam_mask: Tensor
    route: RouteMode
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class QuantSpec:
    weights: str = "fp16"
    activations: str = "fp16"
    group_size: int | None = None


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    model: str
    path: Path
    sha256: str | None = None
    quant: QuantSpec | None = None


def select_best_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        index = max(
            range(torch.cuda.device_count()),
            key=lambda i: torch.cuda.get_device_properties(i).total_memory,
        )
        device = torch.device("cuda", index)
    else:
        device = torch.device(device_spec)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())

    return device


def cuda_device_guard(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def safe_open_cpu(path: str | Path):
    # Avoid multi-GB Windows PAGE_WRITECOPY mmap reservations and >4 GB slice faults.
    try:
        return safe_open(str(path), framework="pt", device="cpu", backend="pread")
    except TypeError:
        warnings.warn(
            "safetensors does not support backend='pread'; falling back to mmap", RuntimeWarning, stacklevel=2,
        )
        return safe_open(str(path), framework="pt", device="cpu")
