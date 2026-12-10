# Adapted from SuperSAM (https://github.com/alisson-anjos/SuperSAM) and modified for OmniSAM.
# Distributed under GNU GPL-3.0 (see LICENSE).

import json
import re
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import NamedTuple, TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..quant.int8_convrot import ConvRotInt8Linear
from ..types import cuda_device_guard, safe_open_cpu, select_best_device
from ._runtime import WEIGHTS_DIR
from .sam31 import Reidentify, SAM31Backend


WEIGHTS = WEIGHTS_DIR
DONOR = WEIGHTS / "raw/donors/molmo3_4b_int8_convrot.safetensors"
PLATO_KEY = WEIGHTS / "raw/platos_keys/molmo3_4b_to_sam31_v12_openworld_28x28_L16_22_28.safetensors"
LOW_RES_TOKEN_ID = 151942
PATCH_COUNT = 14 * 14


class LoRALinear(nn.Module):
    def __init__(self, base_mod: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base_mod
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, base_mod.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_mod.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        return out + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(out.dtype)


class MultiLayerFusion(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int = 2560):
        super().__init__()
        self.layer_norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.spatial_logits = nn.Parameter(torch.linspace(-0.5, 0.5, num_layers))
        self.spatial_mix = nn.Parameter(torch.tensor(-1.1))
        lang_logits = torch.full((num_layers,), -4.0)
        lang_logits[-1] = 4.0
        self.lang_logits = nn.Parameter(lang_logits)
        self.lang_mix = nn.Parameter(torch.tensor(0.0))

    def _blend(self, states: Sequence[Tensor], logits: Tensor) -> Tensor:
        coeffs = logits.softmax(dim=0)
        top_rms = states[-1].square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
        return sum(weight * norm(state) for weight, norm, state in
                   zip(coeffs, self.layer_norms, states, strict=True)) * top_rms

    def fuse_spatial(self, states: Sequence[Tensor]) -> Tensor:
        if len(states) == 1:
            return states[0]
        alpha = self.spatial_mix.sigmoid()
        return states[-1] * (1 - alpha) + alpha * self._blend(states, self.spatial_logits)

    def fuse_lang(self, states: Sequence[Tensor]) -> Tensor:
        if len(states) == 1:
            return states[0]
        return states[-1] + self.lang_mix.tanh() * self._blend(states, self.lang_logits)


def _resize_map(value: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(value[None, None], size, mode="bilinear", align_corners=False)[0, 0]


def _patch_map(tokens: Tensor) -> Tensor:
    return tokens.reshape(14, 14, -1).permute(2, 0, 1).unsqueeze(0)


def _cosine_matrix(a: Tensor, b: Tensor) -> Tensor:
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


class UnifiedMolmo3BridgeV10(nn.Module):
    def __init__(self, donor_dim: int = 2560, sam_dim: int = 256, mid_dim: int = 256, num_heads: int = 4):
        super().__init__()

        def project() -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())

        def conv_norm(in_ch: int, out_ch: int) -> list[nn.Module]:
            return [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch)]

        def spatial_input(channels: int) -> nn.Sequential:
            return nn.Sequential(*conv_norm(channels, mid_dim), nn.GELU())

        def residual() -> nn.Sequential:
            return nn.Sequential(*conv_norm(mid_dim, mid_dim), nn.GELU(), *conv_norm(mid_dim, mid_dim))

        def heat_head() -> nn.Sequential:
            return nn.Sequential(*conv_norm(mid_dim, mid_dim // 2), nn.GELU(), nn.Conv2d(mid_dim // 2, 1, 1))

        def geo_head() -> nn.Sequential:
            return nn.Sequential(nn.Linear(2 * (sam_dim + mid_dim), 2 * sam_dim), nn.LayerNorm(2 * sam_dim),
                                 nn.GELU(), nn.Linear(2 * sam_dim, sam_dim))

        self.tgt_proj, self.ref_proj, self.prompt_proj = project(), project(), project()
        self.null_ref_token = nn.Parameter(torch.zeros(1, mid_dim))
        self.ref_type_emb = nn.Parameter(torch.zeros(1, mid_dim))
        self.txt_type_emb = nn.Parameter(torch.zeros(1, mid_dim))
        self.tgt_pos_emb = nn.Parameter(torch.zeros(PATCH_COUNT, mid_dim))
        self.cross_attn = nn.MultiheadAttention(mid_dim, num_heads, dropout=0.05, batch_first=True)
        self.cross_norm, self.ffn_norm = nn.LayerNorm(mid_dim), nn.LayerNorm(mid_dim)
        self.cross_ffn = nn.Sequential(nn.Linear(mid_dim, 2 * mid_dim), nn.GELU(), nn.Linear(2 * mid_dim, mid_dim))
        self.spatial_in = spatial_input(mid_dim * 3 + 3)
        self.spatial_res1 = residual()
        self.spatial_out = heat_head()
        self.box_token_head, self.cls_token_head = geo_head(), geo_head()

        self.txt_q_proj, self.txt_k_proj = project(), project()
        self.txt_p2i_attn = nn.MultiheadAttention(mid_dim, 8, dropout=0.05, batch_first=True)
        self.txt_spatial_in = spatial_input(mid_dim * 2 + 10)
        self.txt_spatial_res1, self.txt_spatial_res2 = residual(), residual()
        self.txt_spatial_out = heat_head()
        self.txt_sam_refine_28 = nn.Sequential(*conv_norm(sam_dim + 1, 128), nn.GELU(),
                                               *conv_norm(128, 64), nn.GELU(), nn.Conv2d(64, 1, 1))
        self.txt_box_token_head, self.txt_cls_token_head = geo_head(), geo_head()

    def _reference_features(self, ref: Tensor, target: Tensor, prompt: Tensor | None):
        target, ref = self.tgt_proj(target), self.ref_proj(ref)
        ref_similarity = _cosine_matrix(target, ref).amax(dim=-1)
        context, pooled = ref + self.ref_type_emb, ref.mean(dim=0)
        text_similarity = torch.zeros_like(ref_similarity)
        if prompt is not None:
            text = self.prompt_proj(prompt)
            text_similarity = _cosine_matrix(target, text).amax(dim=-1)
            context = torch.cat((context, text + self.txt_type_emb))
            pooled = pooled + text.mean(dim=0)
        attended, _ = self.cross_attn((target + self.tgt_pos_emb)[None], context[None], context[None],
                                      need_weights=False)
        attended = self.cross_norm(target + attended[0])
        attended = self.ffn_norm(attended + self.cross_ffn(attended))
        features = torch.cat((target, attended, pooled.expand_as(target), ref_similarity[:, None],
                              text_similarity[:, None], torch.ones_like(ref_similarity[:, None])), dim=-1)
        spatial = self.spatial_in(_patch_map(features))
        return self.spatial_out(F.gelu(spatial + self.spatial_res1(spatial))), attended, pooled

    def _text_features(self, target: Tensor, prompt: Tensor):
        keys, queries = self.txt_k_proj(target), self.txt_q_proj(prompt)
        pooled = queries.mean(dim=0)
        _, attention = self.txt_p2i_attn(queries[None], (keys + self.tgt_pos_emb)[None], keys[None],
                                        average_attn_weights=False)
        heads = attention.mean(dim=2).reshape(1, 8, 14, 14) * PATCH_COUNT
        similarity = _cosine_matrix(keys, queries)
        spatial = self.txt_spatial_in(torch.cat((_patch_map(keys), _patch_map(keys * pooled), heads,
                                                _patch_map(similarity.amax(dim=-1)),
                                                _patch_map(similarity.mean(dim=-1))), dim=1))
        for residual in (self.txt_spatial_res1, self.txt_spatial_res2):
            spatial = F.gelu(spatial + residual(spatial))
        return self.txt_spatial_out(spatial), keys, pooled

    def forward(self, h_ref: Tensor | None, h_tgt: Tensor, h_prompt: Tensor | None,
                sam_img_feat: Tensor, sam_pos_emb: Tensor, sam_hw: tuple[int, int]) -> tuple[Tensor, Tensor]:
        sam_features, sam_positions = sam_img_feat[:, 0].float(), sam_pos_emb[:, 0].float()
        if h_ref is not None:
            coarse, molmo, context = self._reference_features(h_ref, h_tgt, h_prompt)
            heat = coarse[0, 0]
            box_head, cls_head = self.box_token_head, self.cls_token_head
        else:
            if h_prompt is None:
                raise ValueError("Text grounding requires prompt states")
            coarse, molmo, context = self._text_features(h_tgt, h_prompt)
            base = _resize_map(coarse[0, 0], (28, 28))
            sam_map = sam_features.T.reshape(1, -1, *sam_hw)
            sam_map = F.adaptive_avg_pool2d(sam_map, (28, 28))
            heat = base + self.txt_sam_refine_28(torch.cat((sam_map, base[None, None]), dim=1))[0, 0]
            box_head, cls_head = self.txt_box_token_head, self.txt_cls_token_head
        image_weights = _resize_map(heat, sam_hw).flatten().softmax(dim=0)
        molmo_weights = coarse.flatten().softmax(dim=0)
        fused = torch.cat((image_weights @ sam_features, image_weights @ sam_positions,
                           molmo_weights @ molmo, context))
        return torch.stack((box_head(fused), cls_head(fused)))[:, None], heat[None, None]


def _is_retained_donor_key(name: str) -> bool:
    block = re.search(r"(?:^|\.)blocks\.(\d+)\.", name)
    return not name.startswith("lm_head.") and (block is None or int(block[1]) < 28)


def _load_pruned_donor_from_mapping(
    model: nn.Module,
    key_names: Sequence[str],
    get_tensor,
    dtype: torch.dtype,
) -> list[str]:
    keys = {key.removeprefix("molmo."): key for key in key_names if _is_retained_donor_key(key.removeprefix("molmo."))}
    quant_layers = sorted({name.removesuffix(".weight_scale") for name in keys if name.endswith(".weight_scale")})
    for path_name in quant_layers:
        meta_name = path_name + ".comfy_quant"
        config = json.loads(bytes(get_tensor(keys[meta_name]).tolist())) if meta_name in keys else {}
        if config.get("format", "int8_convrot") not in ("int8_convrot", "int8", "int8_tensorwise"):
            raise ValueError(f"Unsupported quantization on {path_name}: {config}")
        linear = model.get_submodule(path_name)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"Expected a donor linear at {path_name}")
        with torch.device("meta"):
            replacement = ConvRotInt8Linear(
                linear.in_features,
                linear.out_features,
                rot_size=int(config.get("convrot_groupsize", 256)),
                has_bias=path_name + ".bias" in keys,
                use_convrot=bool(config.get("convrot", config.get("format", "int8_convrot") == "int8_convrot")),
            )
        model.set_submodule(path_name, replacement)

    state = {}
    for name, key in keys.items():
        if name.endswith(".comfy_quant"):
            if name.removesuffix(".comfy_quant") not in quant_layers:
                raise ValueError(f"Quantization metadata without weight scales: {name}")
            continue
        value = get_tensor(key)
        if name.endswith(".weight_scale"):
            value = value.float().reshape(-1, 1)
        elif value.is_floating_point():
            value = value.to(dtype=dtype)
        state[name] = value
    info = model.load_state_dict(state, strict=False, assign=True)
    if info.missing_keys or info.unexpected_keys:
        raise RuntimeError(f"Molmo donor checkpoint keys do not match the pruned model: {info}")
    return quant_layers


def _load_pruned_donor(model: nn.Module, path: str | Path, dtype: torch.dtype) -> list[str]:
    with safe_open_cpu(path) as source:
        return _load_pruned_donor_from_mapping(model, list(source.keys()), source.get_tensor, dtype)


class _States(NamedTuple):
    reference: Tensor | None
    target: Tensor
    spatial_prompt: Tensor
    language_prompt: Tensor
    reference_language: Tensor | None


class SegmentResult(TypedDict):
    target_prob: Tensor
    distractor_prob: Tensor
    attention_map: Tensor
    score: float
    present: bool


def _pil_image(image: Tensor, max_size: int):
    from PIL import Image

    if image.ndim != 3 or image.shape[-1] < 3 or min(image.shape[:2]) == 0:
        raise ValueError("Expected a non-empty HWC image with at least three channels")
    rgb = image[..., :3].detach()
    if rgb.dtype != torch.uint8:
        rgb = rgb.clamp(0, 1).mul(255)
    array = rgb.to(device="cpu", dtype=torch.uint8).numpy()
    im = Image.fromarray(array)
    if max(im.size) > max_size:
        factor = max_size / max(im.size)
        im = im.resize(tuple(max(1, int(dim * factor)) for dim in im.size), Image.Resampling.LANCZOS)
    return im


def _candidates(det: dict, threshold: float, *, top_if_empty: bool = False) -> tuple[Tensor, Tensor]:
    scores = det["scores"][0].float().sigmoid()
    if det["presence"] is not None:
        scores = scores * det["presence"][0].float().sigmoid()
    keep = torch.where(scores >= threshold)[0]
    if not len(keep) and top_if_empty:
        keep = scores.topk(min(5, scores.numel())).indices
    return scores[keep], det["masks"][0, keep].float().sigmoid()


def _overlap(masks: Tensor, heat: Tensor, mask_threshold: float) -> tuple[Tensor, Tensor, Tensor]:
    heat = _resize_map(heat, tuple(masks.shape[-2:]))
    binary = masks > mask_threshold
    overlap = binary * heat
    area = binary.sum(dim=(-2, -1)).clamp_min(1)
    mass = overlap.sum(dim=(-2, -1))
    return 2 * mass / (area + heat.sum().clamp_min(1)), overlap.amax(dim=(-2, -1)), mass / area


class Molmo3Bridge(nn.Module):
    def __init__(
        self,
        sam31: SAM31Backend | None = None,
        device: str | torch.device = "auto",
        *,
        config_dir: str | Path = WEIGHTS / "molmo3_config",
        donor_path: str | Path = DONOR,
        platos_key: str | Path = PLATO_KEY,
        molmo_state_dict: dict[str, Tensor] | None = None,
        bridge_state_dict: dict[str, Tensor] | None = None,
        platos_key_tensors: dict[str, Tensor] | None = None,
        metadata_dict: dict | None = None,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        self.device = select_best_device(str(sam31.device if sam31 is not None else device))
        with cuda_device_guard(self.device):
            self.sam31 = sam31 if sam31 is not None else SAM31Backend(device=self.device, image_norm="signed")
            self._capture_lock = Lock()
            self.processor = AutoProcessor.from_pretrained(config_dir, trust_remote_code=True, local_files_only=True)
            cfg = AutoConfig.from_pretrained(config_dir, trust_remote_code=True, local_files_only=True)
            self.original_num_layers = cfg.text_config.num_hidden_layers
            if self.original_num_layers < 28 or cfg.image_low_res_id != LOW_RES_TOKEN_ID:
                raise ValueError("Molmo config is incompatible with SuperSAM's L28 bridge")
            cfg.text_config.num_hidden_layers = 28
            self.hidden_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            with torch.device("meta"):
                self.molmo_model = AutoModelForImageTextToText.from_config(
                    cfg, trust_remote_code=True, attn_implementation="sdpa"
                )
            del self.molmo_model.lm_head
            assert len(self.blocks) == 28 and not hasattr(self.molmo_model, "lm_head")
            if molmo_state_dict is not None:
                self.quant_layers = _load_pruned_donor_from_mapping(
                    self.molmo_model, list(molmo_state_dict.keys()), molmo_state_dict.__getitem__, self.hidden_dtype
                )
            else:
                self.quant_layers = _load_pruned_donor(self.molmo_model, donor_path, self.hidden_dtype)

            preloaded_bridge: dict[str, Tensor] | None = None
            if bridge_state_dict is not None or platos_key_tensors is not None:
                preloaded_bridge = {}
                if bridge_state_dict is not None:
                    preloaded_bridge.update(bridge_state_dict)
                if platos_key_tensors is not None:
                    preloaded_bridge.update(platos_key_tensors)

            def _parse_metadata(raw_meta: dict) -> tuple[tuple[int, ...], bool, int, float]:
                raw_layers = raw_meta["donor_layers"]
                layers = tuple(json.loads(raw_layers) if isinstance(raw_layers, str) else raw_layers)
                raw_gen = raw_meta.get("text_uses_gen_prompt", False)
                uses_gen = raw_gen.lower() == "true" if isinstance(raw_gen, str) else bool(raw_gen)
                return layers, uses_gen, int(raw_meta["lora_rank"]), float(raw_meta["lora_alpha"])

            hidden_dim = cfg.text_config.hidden_size
            if preloaded_bridge is not None:
                if metadata_dict is None:
                    raise ValueError("metadata_dict is required when loading preloaded bridge tensors")
                self.donor_layers, self.text_uses_gen_prompt, rank, alpha = _parse_metadata(metadata_dict)
                if self.donor_layers != (16, 22, 28):
                    raise ValueError(f"Expected v12 L16/L22/L28, got {self.donor_layers}")
                self.layer_fusion = MultiLayerFusion(len(self.donor_layers), hidden_dim)
                self.instance_bridge = UnifiedMolmo3BridgeV10(hidden_dim)
                for name, module in (("layer_fusion", self.layer_fusion), ("instance_bridge", self.instance_bridge)):
                    prefix = name + "."
                    module.load_state_dict(
                        {key.removeprefix(prefix): val.float() for key, val in preloaded_bridge.items() if key.startswith(prefix)},
                        strict=True,
                    )
                for name in ("R", "scale", "donor_mean", "target_mean"):
                    self.register_buffer(name, preloaded_bridge[name].float())
                lora = {
                    key.removeprefix("te_lora."): val.float()
                    for key, val in preloaded_bridge.items()
                    if key.startswith("te_lora.")
                }
            else:
                with safe_open_cpu(platos_key) as source:
                    metadata = dict(source.metadata() or {})
                    if metadata_dict:
                        metadata.update(metadata_dict)
                    self.donor_layers, self.text_uses_gen_prompt, rank, alpha = _parse_metadata(metadata)
                    if self.donor_layers != (16, 22, 28):
                        raise ValueError(f"Expected v12 L16/L22/L28, got {self.donor_layers}")
                    self.layer_fusion = MultiLayerFusion(len(self.donor_layers), hidden_dim)
                    self.instance_bridge = UnifiedMolmo3BridgeV10(hidden_dim)
                    for name, module in (("layer_fusion", self.layer_fusion), ("instance_bridge", self.instance_bridge)):
                        prefix = name + "."
                        module.load_state_dict(
                            {key.removeprefix(prefix): source.get_tensor(key) for key in source.keys() if key.startswith(prefix)},
                            strict=True,
                        )
                    for name in ("R", "scale", "donor_mean", "target_mean"):
                        self.register_buffer(name, source.get_tensor(name).float())
                    lora = {
                        key.removeprefix("te_lora."): source.get_tensor(key).float()
                        for key in source.keys()
                        if key.startswith("te_lora.")
                    }
            for path in sorted({name.rsplit(".", 1)[0] for name in lora}):
                linear = self.molmo_model.model.transformer.get_submodule(path)
                wrapped = LoRALinear(linear, rank, alpha)
                with torch.no_grad():
                    wrapped.lora_A.copy_(lora.pop(path + ".lora_A"))
                    wrapped.lora_B.copy_(lora.pop(path + ".lora_B"))
                self.molmo_model.model.transformer.set_submodule(path, wrapped)
            self.to(self.device).eval().requires_grad_(False)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.molmo_model.model.transformer.blocks

    def _capture_states(self, inputs: dict) -> list[Tensor]:
        captured = {}

        def capture(layer: int):
            def hook(_module, _args, output):
                captured[layer] = output[0].float()
            return hook

        with self._capture_lock:
            handles = [self.blocks[layer - 1].register_forward_hook(capture(layer)) for layer in self.donor_layers]
            try:
                self.molmo_model.model(**inputs, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
        return [captured[layer] for layer in self.donor_layers]

    def _extract_states(self, target, references: Sequence, prompt: str) -> _States:
        tokenizer = self.processor.tokenizer
        prompt_str = " " + ("object" if references and not prompt else prompt)
        n_p = max(1, len(tokenizer.encode(prompt_str, add_special_tokens=False)))
        gen_prompt = self.text_uses_gen_prompt and not references
        content = [{"type": "image"} for _ in range(len(references) + 1)]
        content.append({"type": "text", "text": prompt_str.strip() if gen_prompt else prompt_str})
        messages = [{"role": "user", "content": content}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen_prompt)
        inputs = self.processor(images=[*references, target], text=rendered, return_tensors="pt")
        inputs = dict(inputs.to(device=self.device, dtype=self.hidden_dtype))
        ids = inputs["input_ids"][0]
        low_pos = torch.where(ids == LOW_RES_TOKEN_ID)[0]
        ref_end = len(references) * PATCH_COUNT
        if len(low_pos) != ref_end + PATCH_COUNT:
            raise RuntimeError(f"Expected {ref_end + PATCH_COUNT} Molmo low-resolution tokens, got {len(low_pos)}")
        eos = torch.where(ids == tokenizer.eos_token_id)[0]
        eos_idx = int(eos[-1]) if len(eos) else len(ids) - 1
        start = max(0, eos_idx - n_p)
        states = self._capture_states(inputs)
        prompt_states = [hs[start:eos_idx + 1] for hs in states]
        language = self.layer_fusion.fuse_lang(prompt_states)
        if gen_prompt:
            spatial_start = max(int(low_pos[-1]) + 1, len(ids) - 48)
            prompt_states = [hs[spatial_start:] for hs in states]
        spatial = self.layer_fusion.fuse_spatial(prompt_states)
        target_states = self.layer_fusion.fuse_spatial([hs.index_select(0, low_pos[ref_end:]) for hs in states])
        ref_spatial = ref_language = None
        if references:
            ref_states = [hs.index_select(0, low_pos[:ref_end]) for hs in states]
            ref_spatial = self.layer_fusion.fuse_spatial(ref_states)
            ref_language = self.layer_fusion.fuse_lang(ref_states)
        return _States(ref_spatial, target_states, spatial, language, ref_language)

    @torch.inference_mode()
    def segment_frame(self, image_hwc: Tensor, prompt: str = "", reference_images: Sequence[Tensor] = (),
                      negative_reference_images: Sequence[Tensor] = (), *, confidence_threshold: float = 0.30,
                      mask_threshold: float = 0.50, ref_presence_threshold: float = 0.40, ref_priority: float = 0.8,
                      target_max_size: int = 768, ref_max_size: int = 384,
                      use_latent_fallback: bool = True) -> SegmentResult:
        with cuda_device_guard(self.device):
            if len(reference_images) > 8 or len(negative_reference_images) > 4:
                raise ValueError("Use at most eight positive and four negative references")
            if min(target_max_size, ref_max_size) < 1:
                raise ValueError("Image size limits must be positive")
            ref_priority = max(0.0, min(1.0, ref_priority))
            prompt = prompt.strip()
            image = _pil_image(image_hwc, target_max_size)
            refs = [_pil_image(ref, ref_max_size) for ref in reference_images]
            neg_refs = [_pil_image(ref, ref_max_size) for ref in negative_reference_images]
            size = tuple(image_hwc.shape[:2])
            side = self.sam31.image_size
            rgb = image_hwc[..., :3].to(self.device, torch.float32).permute(2, 0, 1)[None]
            if image_hwc.dtype == torch.uint8:
                rgb = rgb / 255
            trunk = self.sam31.encode_vision_trunk(F.interpolate(rgb, (side, side), mode="bilinear", align_corners=False))
            sam_features = self.sam31.get_detector_visual_features(trunk)
            visual, valid, bos = self.sam31.get_visual_and_bos_tokens()

            states = self._extract_states(image, refs, prompt)
            ref_only = bool(refs) and not prompt
            geo, logits = self.instance_bridge(states.reference, states.target,
                                                None if ref_only else states.spatial_prompt, *sam_features)
            heat = logits[0, 0].sigmoid()
            neg_heat = neg_geo = None
            if neg_refs:
                neg_states = self._extract_states(image, neg_refs, "")
                neg_geo, neg_logits = self.instance_bridge(neg_states.reference, neg_states.target, None, *sam_features)
                neg_heat = neg_logits[0, 0].sigmoid()
                heat = (heat - 0.85 * _resize_map(neg_heat, tuple(heat.shape))).clamp(0, 1)

            language = states.reference_language.mean(dim=0, keepdim=True) if ref_only else states.language_prompt
            projected = ((language - self.donor_mean) @ (self.R * self.scale)) + self.target_mean
            embeddings = torch.cat((bos, projected[None].to(bos)), dim=1)
            language_valid = torch.ones(embeddings.shape[:2], dtype=torch.bool, device=self.device)
            detection = self.sam31.detect_from_embeddings(trunk, embeddings, language_valid)
            threshold = min(confidence_threshold, 0.10) if ref_only else confidence_threshold
            scores, masks = _candidates(detection, threshold)
            language_masks = masks

            target = heat.new_zeros(size)
            distractor = torch.zeros_like(target)
            score = 0.0
            peak = float(heat.max())
            rejected = bool(refs) and peak < ref_presence_threshold
            if len(masks) and not rejected:
                affinity, peaks, means = _overlap(masks, heat, mask_threshold)
                if refs:
                    index = ((1 - ref_priority) * scores + ref_priority * affinity).argmax()
                    if ref_priority > 0 and (peaks[index] < ref_presence_threshold or
                                             means[index] < 0.12 * ref_presence_threshold):
                        rejected = True
                    else:
                        target = _resize_map(masks[index], size)
                        score = float(scores[index])
                        remaining = torch.arange(len(masks), device=self.device) != index
                        if remaining.any():
                            distractor = _resize_map(masks[remaining].amax(dim=0), size)
                else:
                    keep = peaks >= 0.50 * peak
                    if self.text_uses_gen_prompt and peak >= 0.70 and keep.any():
                        keep &= means >= 0.25 * means[keep].max()
                        distractor = _resize_map(masks[~keep].amax(dim=0), size) if (~keep).any() else distractor
                        masks, scores = masks[keep], scores[keep]
                    target = _resize_map(masks.amax(dim=0), size)
                    score = float(scores.max())

            vis_thr = max(0.70, ref_presence_threshold) if refs else 0.55
            if (use_latent_fallback and not rejected and peak >= vis_thr and not (target > mask_threshold).any()
                    and (ref_priority > 0 if refs else self.text_uses_gen_prompt)):
                detection = self.sam31.detect_with_geo_feats(trunk, geo, visual, valid)
                scores, masks = _candidates(detection, max(0.20, confidence_threshold * 0.60), top_if_empty=not refs)
                if len(masks):
                    affinity, peaks, means = _overlap(masks, heat, mask_threshold)
                    best = (0.25 * scores + 0.75 * affinity).argmax()
                    if peaks[best] >= (vis_thr if refs else 0.50) and means[best] >= (0.20 if refs else 0.15):
                        target = _resize_map(masks[best], size)
                        score = float(scores[best])

            if neg_heat is not None and neg_heat.max() >= max(0.50, ref_presence_threshold):
                veto_masks = language_masks
                if len(veto_masks):
                    _, peaks, means = _overlap(veto_masks, neg_heat, mask_threshold)
                    veto_masks = veto_masks[(peaks >= 0.45) & (means >= 0.25)]
                if not len(veto_masks):
                    detection = self.sam31.detect_with_geo_feats(trunk, neg_geo, visual, valid)
                    scores = detection["scores"][0].float().sigmoid()
                    scores, indices = scores.topk(min(5, scores.numel()))
                    masks = detection["masks"][0, indices].float().sigmoid()
                    affinity, peaks, _ = _overlap(masks, neg_heat, mask_threshold)
                    best = (0.30 * scores + 0.70 * affinity).argmax()
                    if peaks[best] >= 0.45:
                        veto_masks = masks[best[None]]
                if len(veto_masks):
                    veto = _resize_map(veto_masks.amax(dim=0), size)
                    target = target.masked_fill(veto > mask_threshold, 0)
                    distractor = torch.maximum(distractor, veto)

            foreground = target > mask_threshold
            present = bool(foreground.any())
            return {
                "target_prob": target if present else torch.zeros_like(target),
                "distractor_prob": distractor.masked_fill(foreground, 0),
                "attention_map": _resize_map(heat, size),
                "score": score if present else 0.0,
                "present": present,
            }

    def make_reid_callback(self, prompt: str = "", reference_images: Sequence[Tensor] = (),
                           negative_reference_images: Sequence[Tensor] = (), **segment_options) -> Reidentify:
        references, negative = tuple(reference_images), tuple(negative_reference_images)
        threshold = segment_options.get("mask_threshold", 0.5)

        def identify(frame: Tensor, _index: int):
            result = self.segment_frame(frame, prompt, references, negative, **segment_options)
            if not result["present"]:
                return None
            distractor = result["distractor_prob"] > threshold
            return result["target_prob"] > threshold, distractor if distractor.any() else None

        return identify
