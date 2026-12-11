from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from ..backends._runtime import DEFAULT_COMFY_ROOT
from ..backends.ben3 import BEN3Backend
from ..backends.molmo3_bridge import DONOR, PLATO_KEY, WEIGHTS, Molmo3Bridge, _is_retained_donor_key
from ..backends.sam31 import SAM31Backend
from ..matting.alpha_fusion_net import OmniAlphaFusionHead
from ..types import CheckpointManifest, QuantSpec, safe_open_cpu, select_best_device
from .sam31_fp8 import FP8_DTYPE, quantize_sam31_vitdet_fp8

DEFAULT_UNIFIED_PATH = WEIGHTS / "omnisam_v1_unified.safetensors"
DEFAULT_SAM31_PATH = DEFAULT_COMFY_ROOT / "models/checkpoints/sam3.1_multiplex_fp16.safetensors"
DEFAULT_BEN3_PATH = DEFAULT_COMFY_ROOT / "models/background_removal/ben3_fp16.safetensors"
DEFAULT_FUSION_PATH = WEIGHTS / "omni_alpha_fusion_v1.safetensors"
DEFAULT_MOLMO_CONFIG_DIR = WEIGHTS / "molmo3_config"

PREFIX_MOLMO = "molmo3_l28."
PREFIX_SAM31 = "sam31."
PREFIX_BEN3 = "ben3."
PREFIX_BRIDGE = "bridge."
PREFIX_FUSION = "alpha_fusion."

LICENSES = {
    "omnisam": {"license": "GPL-3.0 (runtime) + Apache-2.0 (alpha_fusion weights)", "component": "alpha_fusion + runtime"},
    "molmo3_4b": {"license": "Apache-2.0", "attribution": "Allen Institute for AI (Molmo3-4B) / LatentFlow INT8 ConvRot"},
    "sam31": {"license": "SAM License", "attribution": "Meta Platforms, Inc. (SAM 3.1 Multiplex)"},
    "ben3": {"license": "MIT + Meta DINOv3 License", "attribution": "PramaLLC (BEN3 / ComfyUI-BEN3) + Meta Platforms, Inc. (DINOv3 encoder)"},
    "platos_key": {"license": "GPL-3.0 / Apache-2.0", "attribution": "SuperSAM / Plato's Key v12 bridge"},
}


@dataclass(slots=True)
class UnifiedComponents:
    path: Path
    device: torch.device
    manifest: dict
    sam31: SAM31Backend | None = None
    molmo: Molmo3Bridge | None = None
    ben3: BEN3Backend | None = None
    alpha_fusion: OmniAlphaFusionHead | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cast_fp16_if_float(tensor: Tensor) -> Tensor:
    if tensor.is_floating_point() and tensor.dtype != FP8_DTYPE:
        return tensor.to(torch.float16).contiguous()
    return tensor.contiguous()


def _component_stats(tensors: dict[str, Tensor], prefix: str) -> dict:
    selected = [t for k, t in tensors.items() if k.startswith(prefix)]
    dtypes = sorted({str(t.dtype).removeprefix("torch.") for t in selected})
    total_bytes = sum(t.numel() * t.element_size() for t in selected)
    return {"tensors": len(selected), "bytes": total_bytes, "dtypes": dtypes}


def pack_unified_checkpoint(
    output_path: str | Path = DEFAULT_UNIFIED_PATH,
    *,
    molmo_donor_path: str | Path = DONOR,
    platos_key_path: str | Path = PLATO_KEY,
    sam31_path: str | Path = DEFAULT_SAM31_PATH,
    ben3_path: str | Path = DEFAULT_BEN3_PATH,
    alpha_fusion_path: str | Path = DEFAULT_FUSION_PATH,
    fp8_per_row: bool = False,
    overwrite: bool = True,
) -> Path:
    dest = Path(output_path)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    packed: dict[str, Tensor] = {}

    molmo_quant_layers: list[str] = []
    molmo_pruned_count = 0
    with safe_open_cpu(molmo_donor_path) as src:
        for key in src.keys():
            clean = key.removeprefix("molmo.")
            if not _is_retained_donor_key(clean):
                molmo_pruned_count += 1
                continue
            tensor = src.get_tensor(key)
            if clean.endswith(".weight_scale"):
                molmo_quant_layers.append(clean.removesuffix(".weight_scale"))
                tensor = tensor.float().contiguous()
            else:
                tensor = tensor.contiguous()
            packed[PREFIX_MOLMO + clean] = tensor
    molmo_quant_layers.sort()

    sam_raw = load_file(str(sam31_path), device="cpu")
    sam_q = quantize_sam31_vitdet_fp8(sam_raw, per_row=fp8_per_row)
    del sam_raw
    fp8_trunk_layers = 0
    for key, tensor in sam_q.items():
        if key.endswith(".weight_scale"):
            fp8_trunk_layers += 1
            packed[PREFIX_SAM31 + key] = tensor.float().contiguous()
        elif tensor.dtype == FP8_DTYPE:
            packed[PREFIX_SAM31 + key] = tensor.contiguous()
        else:
            packed[PREFIX_SAM31 + key] = _cast_fp16_if_float(tensor)
    del sam_q

    ben_raw = load_file(str(ben3_path), device="cpu")
    for key, tensor in ben_raw.items():
        packed[PREFIX_BEN3 + key] = _cast_fp16_if_float(tensor)
    del ben_raw

    with safe_open_cpu(platos_key_path) as src:
        plato_meta = dict(src.metadata() or {})
        for key in src.keys():
            packed[PREFIX_BRIDGE + key] = _cast_fp16_if_float(src.get_tensor(key))

    fusion_raw = load_file(str(alpha_fusion_path), device="cpu")
    for key, tensor in fusion_raw.items():
        if key.endswith((".running_mean", ".running_var")):
            packed[PREFIX_FUSION + key] = tensor.float().contiguous()
        else:
            packed[PREFIX_FUSION + key] = _cast_fp16_if_float(tensor)
    del fusion_raw

    manifest_obj = CheckpointManifest(
        model="omnisam_v1_unified",
        path=Path(dest.name),
        sha256=None,
        quant=QuantSpec(weights="mixed(int8_convrot+fp8_e4m3fn+fp16)", activations="fp16/bf16"),
    )
    manifest_dict = asdict(manifest_obj)
    manifest_dict["path"] = str(manifest_obj.path)

    donor_layers = json.loads(plato_meta["donor_layers"])
    molmo_meta = {
        "donor_layers": donor_layers,
        "lora_rank": int(plato_meta["lora_rank"]),
        "lora_alpha": float(plato_meta["lora_alpha"]),
        "text_uses_gen_prompt": plato_meta.get("text_uses_gen_prompt", "false").lower() == "true",
        "quant_layers": molmo_quant_layers,
        "pruned_blocks_from": 28,
        "pruned_tensors_omitted": molmo_pruned_count,
    }
    quant_summary = {
        "molmo3_l28": {
            **_component_stats(packed, PREFIX_MOLMO),
            "scheme": "int8_convrot",
            "quantized_linears": len(molmo_quant_layers),
        },
        "sam31": {
            **_component_stats(packed, PREFIX_SAM31),
            "scheme": "selective_fp8_vitdet_trunk+fp16_rest",
            "fp8_trunk_linears": fp8_trunk_layers,
            "fp8_per_row": fp8_per_row,
        },
        "ben3": {**_component_stats(packed, PREFIX_BEN3), "scheme": "fp16"},
        "bridge": {**_component_stats(packed, PREFIX_BRIDGE), "scheme": "fp16"},
        "alpha_fusion": {
            **_component_stats(packed, PREFIX_FUSION),
            "scheme": "fp16+fp32_bn_stats",
            "fusion_arch": "v2_bn_aspp",
        },
    }
    payload = {
        "format": "omnisam_unified_v1",
        "fusion_arch": "v2_bn_aspp",
        "manifest": manifest_dict,
        "quantization": quant_summary,
        "molmo_metadata": molmo_meta,
        "licenses": LICENSES,
    }
    metadata = {"omnisam_manifest_json": json.dumps(payload, separators=(",", ":"))}

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(packed, str(tmp_path), metadata=metadata)
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest


def inspect_unified_checkpoint(path: str | Path = DEFAULT_UNIFIED_PATH) -> dict:
    with safe_open_cpu(path) as src:
        raw_meta = src.metadata() or {}
        if "omnisam_manifest_json" not in raw_meta:
            raise ValueError(f"Missing omnisam_manifest_json metadata in {path}")
        return json.loads(raw_meta["omnisam_manifest_json"])


def _resolve_molmo_config_dir(ckpt_path: Path, molmo_config_dir: str | Path) -> Path:
    """Prefer explicit molmo_config_dir when valid, else sibling molmo3_config next to checkpoint."""
    configured = Path(molmo_config_dir)
    if (configured / "config.json").is_file():
        return configured
    sibling = ckpt_path.parent / "molmo3_config"
    if (sibling / "config.json").is_file():
        return sibling
    return configured


def load_unified_checkpoint(
    path: str | Path = DEFAULT_UNIFIED_PATH,
    device: str | torch.device = "auto",
    *,
    load_molmo: bool = True,
    load_sam: bool = True,
    load_ben3: bool = True,
    load_fusion: bool = True,
    comfy_root: str | Path = DEFAULT_COMFY_ROOT,
    molmo_config_dir: str | Path = DEFAULT_MOLMO_CONFIG_DIR,
    dtype: torch.dtype | None = None,
    sam_image_norm: str | None = None,
) -> UnifiedComponents:
    if load_molmo and not load_sam:
        raise ValueError("load_molmo=True requires load_sam=True because Molmo3Bridge binds to SAM31Backend")

    ckpt_path = Path(path)
    target_device = select_best_device(str(device))
    target_dtype = dtype or (torch.float16 if target_device.type == "cuda" else torch.float32)

    sam_state: dict[str, Tensor] | None = {} if load_sam else None
    molmo_state: dict[str, Tensor] | None = {} if load_molmo else None
    bridge_state: dict[str, Tensor] | None = {} if load_molmo else None
    ben_state: dict[str, Tensor] | None = {} if load_ben3 else None
    fusion_state: dict[str, Tensor] | None = {} if load_fusion else None

    with safe_open_cpu(ckpt_path) as src:
        raw_meta = src.metadata() or {}
        if "omnisam_manifest_json" not in raw_meta:
            raise ValueError(f"Checkpoint {ckpt_path} is not a valid OmniSAM unified safetensors file")
        manifest = json.loads(raw_meta["omnisam_manifest_json"])

        for key in src.keys():
            if sam_state is not None and key.startswith(PREFIX_SAM31):
                sam_state[key.removeprefix(PREFIX_SAM31)] = src.get_tensor(key)
            elif molmo_state is not None and key.startswith(PREFIX_MOLMO):
                molmo_state[key.removeprefix(PREFIX_MOLMO)] = src.get_tensor(key)
            elif bridge_state is not None and key.startswith(PREFIX_BRIDGE):
                bridge_state[key.removeprefix(PREFIX_BRIDGE)] = src.get_tensor(key)
            elif ben_state is not None and key.startswith(PREFIX_BEN3):
                ben_state[key.removeprefix(PREFIX_BEN3)] = src.get_tensor(key)
            elif fusion_state is not None and key.startswith(PREFIX_FUSION):
                fusion_state[key.removeprefix(PREFIX_FUSION)] = src.get_tensor(key)

    sam31 = None
    if sam_state is not None:
        norm = sam_image_norm or ("signed" if load_molmo else "unit")
        sam31 = SAM31Backend(
            device=target_device,
            comfy_root=comfy_root,
            dtype=target_dtype,
            state_dict=sam_state,
            image_norm=norm,
        )
        del sam_state

    molmo = None
    if molmo_state is not None and bridge_state is not None:
        resolved_molmo_config_dir = _resolve_molmo_config_dir(ckpt_path, molmo_config_dir)
        molmo = Molmo3Bridge(
            sam31=sam31,
            device=target_device,
            config_dir=resolved_molmo_config_dir,
            molmo_state_dict=molmo_state,
            bridge_state_dict=bridge_state,
            metadata_dict=manifest["molmo_metadata"],
        )
        del molmo_state, bridge_state

    ben3 = None
    if ben_state is not None:
        ben3 = BEN3Backend(
            device=target_device,
            comfy_root=comfy_root,
            dtype=target_dtype,
            state_dict=ben_state,
        )
        del ben_state

    alpha_fusion = None
    if fusion_state is not None:
        alpha_fusion = OmniAlphaFusionHead()
        alpha_fusion.load_state_dict(fusion_state, strict=True)
        for param in alpha_fusion.parameters():
            param.data = param.data.to(device=target_device, dtype=target_dtype)
        for buf in alpha_fusion.buffers():
            buf_dtype = torch.float32 if buf.is_floating_point() else buf.dtype
            buf.data = buf.data.to(device=target_device, dtype=buf_dtype)
        alpha_fusion.eval().requires_grad_(False)
        del fusion_state

    return UnifiedComponents(
        path=ckpt_path,
        device=target_device,
        manifest=manifest,
        sam31=sam31,
        molmo=molmo,
        ben3=ben3,
        alpha_fusion=alpha_fusion,
    )
