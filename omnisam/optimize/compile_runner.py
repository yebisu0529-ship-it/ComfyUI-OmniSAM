from collections.abc import Callable, Sequence
from contextlib import nullcontext
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..backends.ben3 import BEN3Backend
from ..backends.sam31 import SAM31Backend
from ..matting.alpha_fusion_net import OmniAlphaFusionHead
from ..types import BEN3Output, cuda_device_guard


class BEN3FeatureExtractor(nn.Module):
    """Hook-free DPTSegmentation wrapper suitable for torch.compile and ONNX export."""

    def __init__(self, dpt_model: nn.Module):
        super().__init__()
        self.model = dpt_model

    def forward(self, pixels_norm: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        h, w = pixels_norm.shape[-2:]
        patch_h, patch_w = h // 16, w // 16
        out_features = self.model.extract_intermediate_features(pixels_norm)
        head = self.model.seg_head
        processed = head.process_encoder_features(out_features, patch_h, patch_w)
        layer_1_rn = head.scratch.layer1_rn(processed[0])
        layer_2_rn = head.scratch.layer2_rn(processed[1])
        layer_3_rn = head.scratch.layer3_rn(processed[2])
        layer_4_rn = head.scratch.layer4_rn(processed[3])
        path_4 = head.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = head.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = head.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = head.scratch.refinenet1(path_2, layer_1_rn)
        aux_logits = head.classifier_head(path_1)

        mask_head = head.mask_head
        feat = mask_head.output_conv1(path_1)
        half_up = mask_head.upsample_2x(feat)
        full_feat = F.interpolate(half_up, size=(h, w), mode="bilinear", align_corners=False, antialias=False)
        hyp_logits = torch.cat([sub_head(full_feat) for sub_head in mask_head.mask_heads], dim=1)
        # Match BEN3Backend.forward_with_features taps (one pool below decoder upsample).
        dpt_feat_half = F.avg_pool2d(half_up, 2)
        dpt_path1 = F.avg_pool2d(path_1, 2)
        return hyp_logits, aux_logits, dpt_feat_half, dpt_path1


def _try_compile(fn: Callable, *, mode: str = "default") -> tuple[Callable, bool]:
    if not hasattr(torch, "compile"):
        return fn, False
    try:
        return torch.compile(fn, mode=mode), True
    except Exception as exc:
        warnings.warn(f"torch.compile(mode={mode!r}) unavailable, falling back to eager: {exc}", RuntimeWarning)
        return fn, False


class CompiledSAM31Trunk:
    """Fixed-shape [1, 3, 1008, 1008] torch.compile wrapper for SAM31 ViTDet trunk."""

    def __init__(self, sam31: SAM31Backend, *, mode: str = "default"):
        self.sam31 = sam31
        self.mode = mode
        self.eager_forward = sam31._backbone.trunk.forward
        self._compiled_trunk, self.is_compiled = _try_compile(self.eager_forward, mode=mode)
        self._failed = False

    @torch.inference_mode()
    def encode_vision_trunk(self, images_b3hw_1008: Tensor) -> Tensor:
        with cuda_device_guard(self.sam31.device):
            if images_b3hw_1008.ndim != 4 or images_b3hw_1008.shape[1:] != (3, self.sam31.image_size, self.sam31.image_size):
                raise ValueError("Expected Bx3x1008x1008 RGB images")
            images = images_b3hw_1008.to(device=self.sam31.device, dtype=self.sam31.dtype)
            normed = images.mul(2).sub(1) if self.sam31.image_norm == "signed" else images
            return self.forward_normalized(normed)

    @torch.inference_mode()
    def forward_normalized(self, normed: Tensor) -> Tensor:
        with cuda_device_guard(normed.device):
            if self.is_compiled and not self._failed and normed.shape[0] == 1 and normed.is_cuda:
                try:
                    return self._compiled_trunk(normed)
                except Exception as exc:
                    self._failed = True
                    warnings.warn(f"Compiled SAM31 trunk failed at runtime, reverting to eager: {exc}", RuntimeWarning)
            return self.eager_forward(normed)


class CompiledMattingRunner:
    """Bucket-specialized torch.compile runner for BEN3 and OmniAlphaFusionHead."""

    def __init__(
        self,
        ben3: BEN3Backend,
        alpha_fusion: OmniAlphaFusionHead,
        *,
        buckets: Sequence[int] = (512, 768, 1024),
        mode: str = "default",
    ):
        self.ben3 = ben3
        self.alpha_fusion = alpha_fusion
        self.device = ben3.device
        self.dtype = ben3.dtype
        self.buckets = tuple(buckets)
        self.mode = mode
        self._extractor = BEN3FeatureExtractor(ben3.model).eval()
        self._ben_compiled: dict[int, Callable] = {}
        self._fusion_compiled: dict[int, Callable] = {}
        self._ben_failed: set[int] = set()
        self._fusion_failed: set[int] = set()
        self.compile_enabled = self.device.type == "cuda" and hasattr(torch, "compile")

    def _get_ben_fn(self, bucket: int) -> Callable:
        if not self.compile_enabled or bucket in self._ben_failed or bucket not in self.buckets:
            return self._extractor
        fn = self._ben_compiled.get(bucket)
        if fn is None:
            fn, ok = _try_compile(self._extractor, mode=self.mode)
            if ok:
                self._ben_compiled[bucket] = fn
            else:
                self._ben_failed.add(bucket)
                return self._extractor
        return fn

    def _get_fusion_fn(self, bucket: int) -> Callable:
        if not self.compile_enabled or bucket in self._fusion_failed or bucket not in self.buckets:
            return self.alpha_fusion
        fn = self._fusion_compiled.get(bucket)
        if fn is None:
            fn, ok = _try_compile(self.alpha_fusion, mode=self.mode)
            if ok:
                self._fusion_compiled[bucket] = fn
            else:
                self._fusion_failed.add(bucket)
                return self.alpha_fusion
        return fn

    @torch.inference_mode()
    def run_ben3(self, images_b3hw: Tensor, *, normalized: bool = False) -> BEN3Output:
        with cuda_device_guard(self.device):
            images = images_b3hw.to(device=self.device, dtype=torch.float32)
            if not normalized:
                images = (images - self.ben3.mean) / self.ben3.std
            h, w = images.shape[-2:]
            bucket = h if h == w and images.shape[0] == 1 else -1
            fn = self._get_ben_fn(bucket)
            autocast = (
                torch.autocast(device_type="cuda", dtype=self.dtype)
                if self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)
                else nullcontext()
            )
            try:
                with autocast:
                    hyp, aux, half, path1 = fn(images)
            except Exception as exc:
                self._ben_failed.add(bucket)
                warnings.warn(f"Compiled BEN3 bucket {bucket} failed, falling back to eager: {exc}", RuntimeWarning)
                with autocast:
                    hyp, aux, half, path1 = self._extractor(images)
            return BEN3Output(hyp, aux, half, path1)

    @torch.inference_mode()
    def run_fusion(
        self,
        x_spatial: Tensor,
        ben3_feat_half: Tensor,
        ben3_path1: Tensor,
        h_prev: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with cuda_device_guard(self.device):
            fusion_dtype = next(self.alpha_fusion.parameters()).dtype
            x_in = x_spatial.to(device=self.device, dtype=fusion_dtype)
            half_in = ben3_feat_half.to(device=self.device, dtype=fusion_dtype)
            path_in = ben3_path1.to(device=self.device, dtype=fusion_dtype)
            if h_prev is None:
                h_in = torch.zeros(
                    (x_in.shape[0], 128, path_in.shape[-2], path_in.shape[-1]),
                    device=self.device,
                    dtype=fusion_dtype,
                )
            else:
                h_in = h_prev.to(device=self.device, dtype=fusion_dtype)

            h, w = x_in.shape[-2:]
            bucket = h if h == w and x_in.shape[0] == 1 else -1
            fn = self._get_fusion_fn(bucket)
            try:
                return fn(x_in, half_in, path_in, h_in)
            except Exception as exc:
                self._fusion_failed.add(bucket)
                warnings.warn(f"Compiled fusion bucket {bucket} failed, falling back to eager: {exc}", RuntimeWarning)
                return self.alpha_fusion(x_in, half_in, path_in, h_in)
