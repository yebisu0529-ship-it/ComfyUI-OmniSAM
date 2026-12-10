from contextlib import nullcontext
from pathlib import Path
from threading import Lock

import torch
import torch.nn.functional as F
from torch import Tensor

from ..types import BEN3Output, cuda_device_guard, select_best_device
from ._runtime import DEFAULT_COMFY_ROOT, import_runtime, resolve_comfy_root


class BEN3Backend:
    def __init__(
        self,
        checkpoint: str | Path | None = None,
        device: str | torch.device = "auto",
        *,
        comfy_root: str | Path = DEFAULT_COMFY_ROOT,
        dtype: torch.dtype | None = None,
        state_dict: dict[str, Tensor] | None = None,
    ):
        self.device = select_best_device(str(device))
        with cuda_device_guard(self.device):
            self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
            root = resolve_comfy_root(comfy_root)
            checkpoint = checkpoint or root / "models/background_removal/ben3_fp16.safetensors"
            with import_runtime(root / "custom_nodes/ComfyUI-BEN3"):
                from ben3_runtime import (
                    DPTSegmentation,
                    IMAGENET_MEAN,
                    IMAGENET_STD,
                    load_state_dict_file,
                    normalize_state_dict_keys,
                )

            self.model = DPTSegmentation(num_outputs=3)
            state = load_state_dict_file(checkpoint) if state_dict is None else state_dict
            state = normalize_state_dict_keys(state, self.model.state_dict().keys())
            self.load_info = self.model.load_state_dict(state, strict=True)
            self.model.to(device=self.device, dtype=self.dtype).eval()
            self.mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self.std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self._forward_lock = Lock()

    @torch.inference_mode()
    def forward_with_features(self, images_b3hw: Tensor, *, normalized: bool = False) -> BEN3Output:
        """Run RGB [0, 1] BCHW input. Set normalized=True for ImageNet-normalized input."""
        with cuda_device_guard(self.device):
            if images_b3hw.ndim != 4 or images_b3hw.shape[1] != 3:
                raise ValueError("Expected BCHW RGB images")
            if any(size < 16 or size % 16 for size in images_b3hw.shape[-2:]):
                raise ValueError("BEN3 height and width must be positive multiples of 16")

            images = images_b3hw.to(device=self.device, dtype=torch.float32)
            if not normalized:
                images = (images - self.mean) / self.std
            cast_cpu_fp32 = self.device.type == "cpu" and self.dtype == torch.float16
            if self.device.type == "cpu" and not cast_cpu_fp32:
                images = images.to(self.dtype)

            features = {}

            def capture(name):
                def save(_module, _inputs, output):
                    features[name] = output

                return save

            head = self.model.seg_head
            autocast = (
                torch.autocast(device_type="cuda", dtype=self.dtype)
                if self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)
                else nullcontext()
            )
            with self._forward_lock:
                path_hook = head.scratch.refinenet1.register_forward_hook(capture("path1"))
                half_hook = head.mask_head.upsample_2x.register_forward_hook(capture("half"))
                try:
                    if cast_cpu_fp32:
                        with torch.inference_mode(False), torch.no_grad():
                            self.model.to(dtype=torch.float32)
                    with autocast:
                        hyp_logits, aux_logits = self.model(images)
                finally:
                    if cast_cpu_fp32:
                        with torch.inference_mode(False), torch.no_grad():
                            self.model.to(dtype=self.dtype)
                    path_hook.remove()
                    half_hook.remove()
            # The checkpoint's decoder upsamples both taps one level beyond the fusion contract.
            half = F.avg_pool2d(features["half"], 2)
            path1 = F.avg_pool2d(features["path1"], 2)
            return BEN3Output(hyp_logits, aux_logits, half, path1)

    @torch.inference_mode()
    def predict_roi(self, roi_bhwc: Tensor, bucket_size: int) -> BEN3Output:
        with cuda_device_guard(self.device):
            if roi_bhwc.ndim != 4 or roi_bhwc.shape[-1] != 3:
                raise ValueError("Expected BHWC RGB ROIs")
            if bucket_size < 16 or bucket_size % 16:
                raise ValueError("BEN3 bucket size must be a positive multiple of 16")
            rgb = roi_bhwc.movedim(-1, 1).to(device=self.device, dtype=torch.float32)
            if rgb.shape[-2:] != (bucket_size, bucket_size):
                rgb = F.interpolate(rgb, (bucket_size, bucket_size), mode="bicubic", align_corners=False, antialias=True)
            return self.forward_with_features(rgb.clamp(0, 1))
