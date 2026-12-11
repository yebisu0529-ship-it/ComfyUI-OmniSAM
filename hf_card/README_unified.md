---
license: other
license_name: sam-dinov3-multi
license_link: https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified/blob/main/NOTICE
library_name: safetensors
pipeline_tag: image-segmentation
tags:
  - omnisam
  - image-segmentation
  - image-matting
  - alpha-matting
  - video-matting
  - background-removal
  - sam3
  - ben3
  - molmo3
  - comfyui
---

# OmniSAM v1 Unified Checkpoint

Pre-packed single-file checkpoint (`omnisam_v1_unified.safetensors`, `5,684,582,708` bytes, ~5.29 GiB) and sibling `molmo3_config/` (`11,643,204` bytes across 9 files) for [ComfyUI-OmniSAM](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM). It combines the pruned Molmo3-4B INT8 language-vision backbone, SuperSAM Plato's Key bridge, selective-FP8 SAM 3.1 Multiplex, BEN3 FP16, and the self-trained `OmniAlphaFusionHead` v2 (`v2_bn_aspp`) so ComfyUI and CLI users can run OmniSAM without downloading five separate upstream repositories and running `omnisam pack`.

Because this unified archive bundles Meta SAM 3.1, Meta DINOv3 (via BEN3), BEN3 MIT code, SuperSAM, Molmo3-4B, and the OmniSAM fusion head, this repository is published under a multi-license declaration (`license: other`, detailed in `NOTICE`). If you only need the pure Apache-2.0 self-trained fusion head weights, use [`StudioYebisu-ship-it/OmniSAM`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM).

## Related Repositories

| Repository | Contents | License |
| --- | --- | --- |
| [`StudioYebisu-ship-it/OmniSAM-v1-Unified`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified) (this repo) | Pre-packed all-in-one checkpoint (`omnisam_v1_unified.safetensors`) + `molmo3_config/` | Multi-license (SAM License, DINOv3 License, MIT, Apache-2.0, GPL-3.0; see `NOTICE`) |
| [`StudioYebisu-ship-it/OmniSAM`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM) | Standalone fusion head only (`omni_alpha_fusion_v1.safetensors`, `18,578,552` bytes) | Apache-2.0 |
| [`StudioYebisu-ship-it/AlphaCut-maxxing-ONNX`](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX) | Standalone zero-PyTorch ONNX Runtime models (`omnisam-1024.onnx`, `omnisam-fg-1024.onnx`, `omnisam-video-512.onnx`, `omnisam-fusion-head.onnx`) | MIT + DINOv3 License + Apache-2.0 |
| [`yebisu0529-ship-it/ComfyUI-OmniSAM`](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM) | Source repository: 7 ComfyUI custom nodes, CLI, Python API, and runtime | GNU GPL-3.0 (`omnisam/`, `comfyui/`), Apache-2.0 (`app_sdk/`) |

## What is in this repository

| Path | Size (bytes) | SHA-256 / Role |
| --- | ---: | --- |
| `omnisam_v1_unified.safetensors` | `5,684,582,708` | `9a058e85e8272206b13a6e2d72b29b50528323caefe1656c74f7f02036a15b39` |
| `molmo3_config/` (9 files) | `11,643,204` | Molmo3-4B config, tokenizer, and custom HF modeling/processing scripts (`allenai/Molmo3-4B`) |
| `SAM_LICENSE.md` | `7,352` | Meta SAM License (covers `sam31.*` materials) |
| `DINOV3_LICENSE.md` | `7,503` | Meta DINOv3 License (covers DINOv3 encoder weights inside `ben3.*`) |
| `BEN3-MIT.txt` | - | MIT License notice for BEN3 implementation |
| `LICENSE-APACHE` | - | Apache License 2.0 (Molmo3-4B code/weights and `alpha_fusion.*`) |
| `LICENSE-GPL3` | - | GNU GPL-3.0 (SuperSAM upstream `LICENSE` covering `bridge.*` and `molmo3_l28.*` packaging) |
| `NOTICE` | - | Full component attribution, redistribution obligations, and research notices |
| `SHA256SUMS.txt` | - | Verification checksums for `omnisam_v1_unified.safetensors` and `molmo3_config/*` |

<details>
<summary>molmo3_config/ files and SHA-256 digests</summary>

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `molmo3_config/chat_template.jinja` | `2,919` | `ca8881757179c6d72ee512b5fc445279320cdde6189e53b4952a52344e4430a2` |
| `molmo3_config/config.json` | `2,689` | `949a3bb0b0934cd1f5ab970fcfd6c5d516a5f8489cf8a0c1fe9f972ecc4fb055` |
| `molmo3_config/configuration_molmo3.py` | `14,169` | `f7aa019b17b43901552976aadb40ff208970354871dbdf36c98dd47e883be7f0` |
| `molmo3_config/generation_config.json` | `138` | `f5438f45c9900301b92569f17a923688d86e5d6eaaaa1fed9c1097863a3677ac` |
| `molmo3_config/modeling_molmo3.py` | `43,604` | `57a148b116584deb7a5064fa376cbfe411dfcf8c71475e85f31bf794d4f694e4` |
| `molmo3_config/processing_molmo3.py` | `67,739` | `6d542c2e351768656c1e79fb62e00e11fec1fdeabf1c3cfa783e16a07ab35148` |
| `molmo3_config/processor_config.json` | `1,299` | `5c6a9926da0034b96147f4d95568e7e29eba8c80e9916325dc4fea92270c0be` |
| `molmo3_config/tokenizer.json` | `11,499,339` | `0f668f214176a05a05096f603fc944092ea11ebeeb65970550ff25dd01686b85` |
| `molmo3_config/tokenizer_config.json` | `11,308` | `a7e98f541a8983de872d329317f5d49ae075c3a3785f4aa34f2bc8f5ca99c617` |

</details>

## Packed Component Breakdown

Embedded `omnisam_manifest_json` format: `omnisam_unified_v1` (`fusion_arch: v2_bn_aspp`).

| Prefix | Component | Tensors | Payload Bytes | Quantization / Dtypes | Notes |
| --- | --- | ---: | ---: | --- | --- |
| `molmo3_l28.*` | Molmo3-4B INT8 | `1,220` | `4,086,536,904` | `int8_convrot` (`bfloat16`, `float32`, `int8`, `uint8`) | `276` quantized linears; pruned at block `28` (`129` unused tensors omitted) |
| `sam31.*` | SAM 3.1 Multiplex | `1,718` | `1,300,727,768` | `selective_fp8_vitdet_trunk+fp16_rest` (`float16`, `float32`, `float8_e4m3fn`) | `128` FP8 E4M3FN trunk linears; detector/tracker/decoder kept in FP16 |
| `ben3.*` | BEN3 | `371` | `232,212,492` | `fp16` (`float16`, `int64`) | Full-precision FP16 for feature fidelity |
| `bridge.*` | SuperSAM Plato's Key v12 | `196` | `55,292,952` | `fp16` (`float16`) | Donor layers `[16, 22, 28]`, LoRA rank `32`, alpha `32.0` |
| `alpha_fusion.*` | `OmniAlphaFusionHead` v2 | `218` | `9,294,192` | `fp16+fp32_bn_stats` (`float16`, `float32`, `int64`) | `4,632,044` params; BatchNorm stats preserved in FP32 |

## Quick Start

Install [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3) and [ComfyUI-OmniSAM](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM) in a ComfyUI environment with SAM 3.1 (`comfy.ldm.sam3`).

### Download with the helper script

From `ComfyUI/custom_nodes/ComfyUI-OmniSAM`:

```bash
pip install -e .
# Save into ComfyUI-OmniSAM/weights/
python scripts/download_assets.py --unified --verify-sha256

# Or save directly into ComfyUI/models/omnisam/
python scripts/download_assets.py --unified --comfy-root ../.. --verify-sha256
```

### Manual installation

Download `omnisam_v1_unified.safetensors` and the `molmo3_config/` folder into either:

- `ComfyUI/models/omnisam/` (for ComfyUI nodes and explicit `--checkpoint` paths), or
- `ComfyUI/custom_nodes/ComfyUI-OmniSAM/weights/`

When `molmo3_config/` sits next to `omnisam_v1_unified.safetensors`, `load_unified_checkpoint` discovers it automatically even when installed under `ComfyUI/models/omnisam/`.

### Routing and Runtime Notes

- `auto_foreground` (prompt-free Fast BG) and `fast_sam3` (short ASCII prompts, points, or boxes) run directly from `omnisam_v1_unified.safetensors`.
- `full_semantic` (long/relational prompts, non-ASCII text such as Japanese, or reference images) also requires `molmo3_config/`, `transformers>=5.14.1`, and `torchvision`, and loads Molmo3 custom modeling scripts from `molmo3_config/` with `trust_remote_code=True`.

## Multi-License Terms and Required Notices

This unified file combines components from multiple upstream publishers. Keep `SAM_LICENSE.md`, `DINOV3_LICENSE.md`, `BEN3-MIT.txt`, `LICENSE-APACHE`, `LICENSE-GPL3`, and `NOTICE` alongside any copy or redistribution of `omnisam_v1_unified.safetensors`.

Required DINOv3 attribution:

> Contains Meta DINOv3 materials, subject to the DINOv3 License.

Component terms:

- **SAM 3.1 (`sam31.*`)**: Subject to the **Meta SAM License** (`SAM_LICENSE.md`). Redistribution must remain under the SAM License with a copy of the license included, pass on trade-control/ITAR/military/reverse-engineering restrictions, and acknowledge SAM 3 in research publications.
- **BEN3 (`ben3.*`)**: Subject to the **MIT License** (`BEN3-MIT.txt`) for the BEN3 implementation and the **Meta DINOv3 License** (`DINOV3_LICENSE.md`) for the DINOv3 ViT-B/16 encoder weights, including acceptable-use restrictions and research acknowledgement.
- **Molmo3-4B (`molmo3_l28.*`, `molmo3_config/`)**: Licensed under **Apache-2.0** (`LICENSE-APACHE`). Upstream model card states research and educational intent under Ai2's Responsible Use Guidelines and notes that third-party training data is restricted to academic and non-commercial research use; review before commercial deployment.
- **SuperSAM Bridge (`bridge.*`, INT8 ConvRot `molmo3_l28.*` packaging)**: Upstream `Alissonerdx/SuperSAM` repository ships a **GNU GPL-3.0** `LICENSE` file (`LICENSE-GPL3`) while its README and model card mention Apache-2.0. Both are noted in `NOTICE`.
- **OmniSAM Alpha Fusion Head (`alpha_fusion.*`)**: Released under **Apache-2.0** (`LICENSE-APACHE`), and also available standalone without third-party weights at [`StudioYebisu-ship-it/OmniSAM`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM).
