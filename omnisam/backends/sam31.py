from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ..quant.sam31_fp8 import prepare_sam31_fp8_modules
from ..router import detect_scene_cuts
from ..types import Box, PointPrompt, RouteMode, TrackMaskBundle, cuda_device_guard, select_best_device
from ._runtime import DEFAULT_COMFY_ROOT, import_runtime, resolve_comfy_root


Detector = Callable[[Tensor], dict[str, Tensor]]
Reidentify = Callable[[Tensor, int], Tensor | tuple[Tensor, Tensor | None] | None]


class SAM31Backend:
    image_size = 1008

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        device: str | torch.device = "auto",
        *,
        comfy_root: str | Path = DEFAULT_COMFY_ROOT,
        dtype: torch.dtype | None = None,
        state_dict: dict[str, Tensor] | None = None,
        clip_state_dict: dict[str, Tensor] | None = None,
        image_norm: str = "unit",
    ):
        if image_norm not in ("unit", "signed"):
            raise ValueError("image_norm must be 'unit' or 'signed'")
        self.image_norm = image_norm
        self.device = select_best_device(str(device))
        with cuda_device_guard(self.device):
            self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
            root = resolve_comfy_root(comfy_root)
            checkpoint = checkpoint or root / "models/checkpoints/sam3.1_multiplex_fp16.safetensors"
            state = load_file(str(checkpoint), device="cpu") if state_dict is None else dict(state_dict)

            with import_runtime(root):
                from comfy.ldm.sam3.detector import SAM3Model, box_cxcywh_to_xyxy
                from comfy.ldm.sam3.tracker import SAM31Tracker, unpack_masks
                from comfy.ops import disable_weight_init
                from comfy.supported_models import SAM31

                config = SAM31({"image_model": "SAM31"})
                clip_target = config.clip_target()
                self.model = SAM3Model(
                    image_model="SAM31",
                    device=self.device,
                    dtype=self.dtype,
                    operations=disable_weight_init,
                ).eval()
                self.clip = clip_target.clip(device=self.device, dtype=self.dtype).eval()
                self.tokenizer = clip_target.tokenizer()

            model_state = config.process_unet_state_dict(state)
            self.fp8_linear_count = prepare_sam31_fp8_modules(
                self.model, model_state, device=self.device, dtype=self.dtype
            )
            self.load_info = self.model.load_state_dict(model_state, strict=True)
            clip_state = config.process_clip_state_dict({}) if clip_state_dict is None else clip_state_dict
            self.clip_load_info = self.clip.load_state_dict(clip_state, strict=False)
            allowed_missing = {"sam3_clip.logit_scale", "sam3_clip.transformer.text_projection.weight"}
            if set(self.clip_load_info.missing_keys) - allowed_missing or self.clip_load_info.unexpected_keys:
                raise RuntimeError(f"Unexpected SAM 3.1 CLIP checkpoint keys: {self.clip_load_info}")

            self.detector = self.model.detector
            self.tracker = self.model.tracker
            if not isinstance(self.tracker, SAM31Tracker) or self.tracker.num_multiplex != 16:
                raise RuntimeError("Expected the SAM 3.1 tracker with 16 slots per Multiplex bucket")
            self._backbone = self.detector.backbone["vision_backbone"]
            self._resizer = self.detector.backbone["language_backbone"]["resizer"]
            self._unpack_masks = unpack_masks
            self._box_to_xyxy = box_cxcywh_to_xyxy

    @torch.inference_mode()
    def encode_raw_clip(self, texts: str | Sequence[str]) -> tuple[Tensor, Tensor]:
        """Return 1024-d CLIP token states, including BOS at index 0, and a valid-token mask."""
        with cuda_device_guard(self.device):
            prompts = [texts] if isinstance(texts, str) else list(texts)
            if not prompts:
                raise ValueError("At least one CLIP prompt is required")
            tokenizer = getattr(self.tokenizer, self.tokenizer.clip)
            encoder = getattr(self.clip, self.clip.clip)
            states, masks = [], []
            for prompt in prompts:
                tokens = tokenizer.tokenize_with_weights(prompt)
                embedding, _, metadata = encoder.encode_token_weights(tokens)
                states.append(embedding[0].to(device=self.device, dtype=self.dtype))
                masks.append(metadata["attention_mask"][0].to(device=self.device, dtype=torch.bool))
            return pad_sequence(states, batch_first=True), pad_sequence(masks, batch_first=True)

    @torch.inference_mode()
    def encode_english_clip(self, texts: str | Sequence[str]) -> tuple[Tensor, Tensor]:
        with cuda_device_guard(self.device):
            embeddings, valid = self.encode_raw_clip(texts)
            return self._resizer(embeddings), valid

    @torch.inference_mode()
    def encode_vision_trunk(self, images_b3hw_1008: Tensor) -> Tensor:
        """Encode [0, 1] RGB resized to 1008×1008 using the configured SAM normalization."""
        with cuda_device_guard(self.device):
            if images_b3hw_1008.ndim != 4 or images_b3hw_1008.shape[1:] != (3, self.image_size, self.image_size):
                raise ValueError("Expected Bx3x1008x1008 RGB images")
            images = images_b3hw_1008.to(device=self.device, dtype=self.dtype)
            return self._backbone.trunk(images.mul(2).sub(1) if self.image_norm == "signed" else images)

    @torch.inference_mode()
    def get_visual_and_bos_tokens(self) -> tuple[Tensor, Tensor, Tensor]:
        visual, valid = self.encode_english_clip("visual")
        person, _ = self.encode_english_clip("person")
        return visual, valid, person[:, :1]

    def _detector_pyramid(self, trunk_out: Tensor):
        features, positions, _, _ = self._backbone(None, cached_trunk=trunk_out)
        scalp = self.detector.scalp
        return (features[:-scalp], positions[:-scalp]) if scalp else (features, positions)

    @torch.inference_mode()
    def get_detector_visual_features(self, trunk_out: Tensor) -> tuple[Tensor, Tensor, tuple[int, int]]:
        with cuda_device_guard(self.device):
            features, positions = self._detector_pyramid(trunk_out)
            feat, pos = features[-1], positions[-1]
            return feat.flatten(2).permute(2, 0, 1), pos.flatten(2).permute(2, 0, 1), tuple(feat.shape[-2:])

    @torch.inference_mode()
    def detect_with_geo_feats(
        self, trunk_out: Tensor, pred_geo_feats: Tensor, vis_emb_256d: Tensor, vis_valid_mask: Tensor,
    ) -> dict[str, Tensor]:
        with cuda_device_guard(self.device):
            features, positions = self._detector_pyramid(trunk_out)
            height, width = features[-1].shape[-2:]
            image, pos = (x.flatten(2).transpose(1, 2) for x in (features[-1], positions[-1]))
            geo = pred_geo_feats.transpose(0, 1).to(image)
            batch = image.shape[0]
            prompt = torch.cat((vis_emb_256d.to(image).expand(batch, -1, -1), geo), dim=1)
            valid = torch.cat((vis_valid_mask.to(image.device).bool().expand(batch, -1),
                               torch.ones(geo.shape[:2], device=image.device, dtype=torch.bool)), dim=1)
            detector = self.detector
            memory = detector.transformer.encoder(image, pos, prompt, valid)
            decoded = detector.transformer.decoder(memory, pos, prompt, valid, height, width)
            queries = decoded["decoder_output"]
            scores = detector.dot_prod_scoring(queries, prompt, valid)
            masks = detector.segmentation_head(queries, features, encoder_hidden_states=memory,
                                               prompt=prompt, prompt_mask=valid)
            return {"boxes": self._box_to_xyxy(decoded["pred_boxes"]), "scores": scores,
                    "masks": masks, "presence": decoded.get("presence")}

    @torch.inference_mode()
    def detect_from_embeddings(
        self,
        trunk_out: Tensor,
        emb_256d: Tensor,
        valid_mask_bool: Tensor,
        threshold: float = 0.30,
        points: tuple[Tensor, Tensor] | None = None,
        boxes: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Detect with valid=True text tokens, normalized point coords, and normalized cxcywh boxes."""
        with cuda_device_guard(self.device):
            # SplitMHA uses True to attend. CLIP masks always start with a valid BOS token.
            assert valid_mask_bool.dtype == torch.bool, "Expected bool mask with True for valid tokens"
            if emb_256d.ndim != 3 or emb_256d.shape[-1] != 256 or valid_mask_bool.shape != emb_256d.shape[:2]:
                raise ValueError("Expected embeddings [B,L,256] and valid mask [B,L]")
            assert valid_mask_bool.numel() and valid_mask_bool[:, 0].all(), "True must mark valid tokens, including BOS"
            if emb_256d.shape[0] not in (1, trunk_out.shape[0]):
                raise ValueError("Expected one prompt batch or one prompt per image")
            embeddings = emb_256d.to(device=self.device, dtype=self.dtype)
            valid = valid_mask_bool.to(self.device)
            if points is not None:
                coords, labels = points
                points = coords.to(device=self.device, dtype=self.dtype), labels.to(self.device)
            if boxes is not None:
                boxes = boxes.to(device=self.device, dtype=self.dtype)
            features, positions, _, _ = self._backbone(None, cached_trunk=trunk_out)
            xyxy, scores, masks, decoded = self.detector._detect(features, positions, embeddings, valid, points, boxes)
            detection = {"boxes": xyxy, "scores": scores, "masks": masks, "presence": decoded.get("presence")}
            detection["keep"] = detection["scores"].float().sigmoid() >= threshold
            return detection

    @torch.inference_mode()
    def detect_image(
        self,
        image_hwc: Tensor,
        text: str | None = None,
        points: Sequence[PointPrompt] | None = None,
        boxes: Sequence[Box] | None = None,
        threshold: float = 0.35,
        isolate_top: bool = True,
    ) -> dict[str, Tensor]:
        """Return source-resolution mask probabilities and xyxy boxes in source pixels."""
        with cuda_device_guard(self.device):
            if image_hwc.ndim != 3 or image_hwc.shape[-1] != 3:
                raise ValueError("Expected HWC RGB image")
            height, width = image_hwc.shape[:2]
            rgb = image_hwc.to(device=self.device, dtype=torch.float32)
            image = F.interpolate(
                rgb.permute(2, 0, 1)[None], (self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
            trunk = self.encode_vision_trunk(image)
            embedding, valid = self.encode_english_clip((text or "").strip() or ("" if points or boxes else "visual"))
            point_input = None
            if points:
                coords = torch.tensor([[(x / width, y / height) for x, y, _ in points]], device=self.device)
                labels = torch.tensor([[label for _, _, label in points]], device=self.device)
                point_input = coords, labels
            box_input = None
            if boxes:
                box_input = torch.tensor([[
                    ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height), (x1 - x0) / width, (y1 - y0) / height)
                    for x0, y0, x1, y1 in boxes
                ]], device=self.device)
            det = self.detect_from_embeddings(trunk, embedding, valid, threshold, point_input, box_input)
            scores = det["scores"][0].float().sigmoid()
            order = scores.argsort(descending=True)
            order = order[det["keep"][0, order]]
            boxes_xyxy = det["boxes"][0, order].float().clamp(0, 1) * scores.new_tensor([width, height, width, height])
            logits = det["masks"][0, order].float()

            target = rgb.new_zeros((height, width))
            other = torch.zeros_like(target)
            if len(logits):
                primary = logits[:1] if isolate_top else logits
                target = F.interpolate(primary.amax(dim=0)[None, None], (height, width),
                                       mode="bilinear", align_corners=False)[0, 0].sigmoid()
            if isolate_top and len(logits) > 1:
                binary = logits > 0
                overlap = (binary[1:] & binary[:1]).sum(dim=(1, 2))
                smaller_area = torch.minimum(binary[1:].sum(dim=(1, 2)), binary[0].sum()).clamp_min(1)
                secondary = logits[1:][overlap / smaller_area < 0.5]
                if len(secondary):
                    other = F.interpolate(secondary.amax(dim=0)[None, None], (height, width),
                                          mode="bilinear", align_corners=False)[0, 0].sigmoid()
            return {
                "target_mask": target,
                "distractor_mask": other,
                "boxes": boxes_xyxy,
                "scores": scores[order],
                "presence": det["presence"],
                "trunk_out": trunk,
            }

    def _segment_image(self, image_hwc: Tensor) -> Tensor:
        if image_hwc.ndim != 3 or image_hwc.shape[-1] != 3:
            raise ValueError("Expected HWC RGB image")
        image = F.interpolate(
            image_hwc.movedim(-1, 0)[None].to(device=self.device, dtype=torch.float32),
            (self.image_size, self.image_size), mode="bilinear", align_corners=False,
        ).to(self.dtype)
        return image.mul(2).sub(1) if self.image_norm == "signed" else image

    @torch.inference_mode()
    def confirm_foreground_mask(self, image_hwc: Tensor, coarse_logits_hw: Tensor) -> Tensor:
        with cuda_device_guard(self.device):
            image = self._segment_image(image_hwc)
            if coarse_logits_hw.ndim != 2:
                raise ValueError("Expected HW mask logits")
            mask = F.interpolate(
                coarse_logits_hw[None, None].to(device=self.device, dtype=torch.float32),
                (288, 288), mode="bilinear", align_corners=False,
            ).to(self.dtype)
            logits = self.model.forward_segment(image, mask_inputs=mask)
            return F.interpolate(logits.float(), image_hwc.shape[:2], mode="bilinear", align_corners=False)[0, 0].sigmoid()

    @torch.inference_mode()
    def segment_box(self, image_hwc: Tensor, box_xyxy: Box) -> Tensor:
        with cuda_device_guard(self.device):
            image = self._segment_image(image_hwc)
            height, width = image_hwc.shape[:2]
            box = torch.tensor(box_xyxy, device=self.device, dtype=torch.float32).reshape(1, 2, 2)
            box = box * box.new_tensor([self.image_size / width, self.image_size / height])
            logits = self.model.forward_segment(image, box_inputs=box)
            return F.interpolate(logits.float(), (height, width), mode="bilinear", align_corners=False)[0, 0].sigmoid()

    @torch.inference_mode()
    def track_video_multiplex(
        self,
        frames_thwc: Tensor,
        initial_target_masks: Tensor | None = None,
        distractor_masks: Tensor | None = None,
        text_prompts: str | Sequence[str] | None = None,
        detect_fn: Detector | None = None,
        new_det_thresh: float = 0.45,
        detect_interval: int = 1,
        cut_frames: Sequence[int] | None = None,
        reid_fn: Reidentify | None = None,
    ) -> TrackMaskBundle:
        """Track seed targets first. With detection alone, the first detected track is the target.

        Re-ID receives frames at the detection interval until it finds a seed in each shot.
        It receives the absolute frame index and can return target seeds or a target/distractor pair.
        A detector can recover a missing seed. The mask unions are returned as CPU bool tensors.
        """
        with cuda_device_guard(self.device):
            if frames_thwc.ndim != 4 or frames_thwc.shape[-1] != 3 or len(frames_thwc) == 0:
                raise ValueError("Expected a non-empty THWC RGB clip")
            if initial_target_masks is None and distractor_masks is not None:
                raise ValueError("Distractor seeds require initial target seeds")
            if detect_interval < 1:
                raise ValueError("detect_interval must be positive")

            prompts = None

            def detect_prompts(trunk: Tensor) -> dict[str, Tensor]:
                nonlocal prompts
                if prompts is None:
                    embeddings, valid = self.encode_english_clip(text_prompts)
                    prompts = tuple(zip(embeddings.split(1), valid.split(1), strict=True))
                detections = [self.detect_from_embeddings(trunk, emb, mask) for emb, mask in prompts]
                return {key: torch.cat([item[key] for item in detections], dim=1) for key in ("scores", "masks")}

            if initial_target_masks is None and detect_fn is None and not text_prompts and reid_fn is None:
                raise ValueError("Supply target seeds, text prompts, a detector, or a Re-ID callback")

            def backbone(frame: Tensor, frame_idx: int | None = None):
                trunk = self.encode_vision_trunk(frame)
                _, _, features, positions = self._backbone(
                    frame, tracker_mode="propagation", cached_trunk=trunk, tracker_only=True
                )
                return features, positions, trunk

            frames = frames_thwc.movedim(-1, 1)
            height, width = frames.shape[-2:]
            if cut_frames is None and reid_fn is not None:
                cut_frames = detect_scene_cuts(frames_thwc)
            cuts = sorted({index for index in (cut_frames or ()) if 0 < index < len(frames)})
            starts = [0, *cuts] if reid_fn is not None else [0]
            stops = [*starts[1:], len(frames)]
            targets = torch.zeros((len(frames), height, width), dtype=torch.bool, device="cpu")
            distractors = None
            scores = []

            for start, stop in zip(starts, stops, strict=True):
                seeds, other_seeds = initial_target_masks, distractor_masks
                if reid_fn is not None and (start or seeds is None):
                    stop_search = start + 1 if detect_fn is not None or text_prompts else stop
                    for index in range(start, stop_search, detect_interval):
                        identified = reid_fn(frames_thwc[index], index)
                        seeds, other_seeds = identified if isinstance(identified, tuple) else (identified, None)
                        if seeds is not None and (seeds >= 0.5).any():
                            start = index
                            break
                    else:
                        seeds = other_seeds = None

                initial, target_count = self._prepare_seeds(seeds, other_seeds, (height, width))
                shot_detector = detect_fn
                if shot_detector is None and text_prompts and (reid_fn is None or initial is None):
                    shot_detector = detect_prompts
                if initial is None and shot_detector is None:
                    continue
                result = self.tracker.track_video_with_detection(
                    backbone, frames[start:stop], initial, shot_detector,
                    new_det_thresh=new_det_thresh, detect_interval=detect_interval, backbone_obj=self._backbone,
                    target_device=self.device, target_dtype=self.dtype,
                )
                scores.extend(result["scores"])
                packed = result["packed_masks"]
                if packed is None:
                    continue
                has_distractors = packed.shape[1] > target_count
                if has_distractors and distractors is None:
                    distractors = torch.zeros_like(targets)
                for offset, chunk in enumerate(packed.split(16)):
                    masks = self._unpack_masks(chunk)
                    target = masks[:, :target_count].any(dim=1)
                    unions = target[:, None]
                    if has_distractors:
                        other = masks[:, target_count:].any(dim=1) & ~target
                        unions = torch.stack((target, other), dim=1)
                    resized = F.interpolate(
                        unions.to(device=self.device, dtype=torch.float32), (height, width), mode="nearest-exact",
                    )
                    span = slice(start + offset * 16, start + offset * 16 + len(chunk))
                    targets[span] = resized[:, 0].bool().cpu()
                    if has_distractors:
                        distractors[span] = resized[:, 1].bool().cpu()

            return TrackMaskBundle(
                targets, distractors,
                scores, cuts, RouteMode.FULL_SEMANTIC if reid_fn is not None else RouteMode.FAST_SAM3,
            )

    def _prepare_seeds(
        self, targets: Tensor | None, distractors: Tensor | None, size: tuple[int, int]
    ) -> tuple[Tensor | None, int]:
        if targets is None:
            return None, 1

        def prepare(mask: Tensor) -> Tensor:
            if mask.ndim == 2:
                mask = mask[None, None]
            elif mask.ndim == 3:
                mask = mask[:, None]
            if mask.ndim != 4 or mask.shape[1:] != (1, *size) or len(mask) == 0:
                raise ValueError(f"Expected one or more seed masks with spatial size {size}")
            return mask.to(device=self.device, dtype=self.dtype)

        masks = prepare(targets)
        return (torch.cat((masks, prepare(distractors))) if distractors is not None else masks), len(masks)
