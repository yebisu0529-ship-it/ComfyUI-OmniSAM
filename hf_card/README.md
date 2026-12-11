---
license: apache-2.0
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
datasets:
  - nobg/AIM-500
  - nobg/P3M-10K
  - nobg/am2k-rgba
---

# OmniSAM Alpha Fusion Head (`v2_bn_aspp`)

A 4,632,044 parameter matting head that refines coarse masks into alpha and straight foreground RGB using BEN3 features. It is the trained component of [OmniSAM](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM), an image and video segmentation and matting pipeline built on BEN3, SAM 3.1, and Molmo3-4B.

## Related Repositories

| Repository | Contents | License |
| --- | --- | --- |
| [`StudioYebisu-ship-it/OmniSAM`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM) (this repo) | Fusion head only (`omni_alpha_fusion_v1.safetensors`, `18,578,552` bytes) | Apache-2.0 |
| [`StudioYebisu-ship-it/OmniSAM-v1-Unified`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified) | Ready-to-use all-in-one checkpoint (`omnisam_v1_unified.safetensors`, ~5.29 GiB) + `molmo3_config/` | Multi-license (SAM License, DINOv3 License, MIT, Apache-2.0, GPL-3.0) |
| [`StudioYebisu-ship-it/AlphaCut-maxxing-ONNX`](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX) | Standalone zero-PyTorch ONNX Runtime exports (`omnisam-1024.onnx`, `omnisam-fg-1024.onnx`, `omnisam-video-512.onnx`, `omnisam-fusion-head.onnx`) | MIT + DINOv3 License + Apache-2.0 |
| [`yebisu0529-ship-it/ComfyUI-OmniSAM`](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM) | Source repository: 7 ComfyUI custom nodes, CLI, and Python API | GNU GPL-3.0 (`omnisam/`, `comfyui/`), Apache-2.0 (`app_sdk/`) |

## What is in this repository

| File | Contents |
| --- | --- |
| `omni_alpha_fusion_v1.safetensors` | Fusion head weights, FP32 including BatchNorm statistics (18,578,552 bytes). Apache-2.0 |
| `config.json` | Architecture fields |
| `SHA256SUMS.txt` | Checksums read by `download_assets.py --verify-sha256` |
| `LICENSE` | Apache License 2.0 covering these weights |
| `NOTICE` | Upstream model and component attribution notes |

The `v1` in the file name does not refer to the architecture: these are the `v2_bn_aspp` weights.

SAM 3.1, BEN3, and Molmo3 weights are not included. The head is not a standalone model: it needs BEN3 decoder features and a coarse target mask.

## Architecture

| Field | Value |
| --- | --- |
| Class | `OmniAlphaFusionHead` |
| Parameters | 4,632,044 |
| Input | 15-channel spatial stack, plus BEN3 features at 1/2 (64 channels) and 1/4 (256 channels) resolution |
| Encoder widths | 24, 64, 128, 192 (full to 1/8 resolution) |
| Temporal state | 128-channel ConvGRU hidden state at 1/4 resolution |
| Outputs | Alpha, straight foreground RGB, next hidden state |
| Buckets | 512, 768, 1024 |

The input channels are RGB (3), target and distractor mask logits (2), trimap band (1), BEN3 hypotheses (3), guided base matte (1), previous alpha (1), previous-frame validity (1), and RGB frame difference (3).

## Use with OmniSAM

Install [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3) first, then clone OmniSAM into `ComfyUI/custom_nodes/`.

### Option A: Download the pre-packed unified checkpoint (fastest)

If you want one ready-to-run file without packing locally, download `omnisam_v1_unified.safetensors` and `molmo3_config/` from [`StudioYebisu-ship-it/OmniSAM-v1-Unified`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified):

```bash
cd ComfyUI/custom_nodes/ComfyUI-OmniSAM
pip install -e .
python scripts/download_assets.py --unified --verify-sha256
```

### Option B: Pack locally from this Apache-2.0 head and upstream checkpoints

```bash
cd ComfyUI/custom_nodes/ComfyUI-OmniSAM
pip install -e .
python scripts/download_assets.py --fusion-weights --verify-sha256
python scripts/download_assets.py --sam --comfy-root ../..
python scripts/download_assets.py --ben3 --comfy-root ../..
python scripts/download_assets.py --molmo-bridge
omnisam pack
```

`omnisam pack` builds `weights/omnisam_v1_unified.safetensors` (about 5.29 GiB) on your machine from the upstream checkpoints:

| Part | Source | Stored as |
| --- | --- | --- |
| Molmo3-4B | INT8 ConvRot donor | INT8 ConvRot, blocks from index 28 dropped |
| Plato's Key bridge | SuperSAM v12 | FP16 |
| SAM 3.1 Multiplex | `sam3.1_multiplex_fp16.safetensors` | FP8 on the ViTDet trunk, FP16 elsewhere |
| BEN3 | `ben3_fp16.safetensors` | FP16 |
| Fusion head | `omni_alpha_fusion_v1.safetensors` | FP16 with FP32 BatchNorm statistics |

The [project README](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM#readme) covers the ComfyUI nodes, CLI, Python API, and tunable matte parameters.

## Load the head directly

With the OmniSAM package installed:

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from omnisam.matting.alpha_fusion_net import OmniAlphaFusionHead

path = hf_hub_download("StudioYebisu-ship-it/OmniSAM", "omni_alpha_fusion_v1.safetensors")
head = OmniAlphaFusionHead()
head.load_state_dict(load_file(path), strict=True)
head.eval()
```

`build_fusion_inputs` in the same module assembles the 15-channel input from RGB, coarse masks, and a BEN3 output. The forward pass is `head(x_spatial, ben3_feat_half, ben3_path1, h_prev)`.

## Training

- 2,300 steps in two stages: 1,800 at 512 px, then 500 at 512 and 768 px.
- 1,755 training and 200 validation images from AIM-500, P3M-10K, and AM-2K. Check each dataset's terms before reusing its data.
- Coarse masks from real SAM 3.1 on original photos, simulated masks on synthetic composites, and some BEN3-seeded masks.

## Evaluation

### Validation Set (200 samples/split, used during v2 iteration)

These samples guided the choice between v2 training rounds, so read them as selection metrics, not as an unbiased test. Lower is better. `single` uses original photos with SAM 3.1 foreground confirmation, `multi` uses composites with overlapping distractors, and `video` uses three-frame synthetic affine clips tracked by SAM 3.1.

| Split | Metric | SAM 3.1 | BEN3 | Guided baseline | OmniSAM v2 |
| --- | --- | ---: | ---: | ---: | ---: |
| single | SAD | 7.390 | 4.738 | 4.522 | **3.996** |
| single | MSE | 0.00879 | 0.01096 | 0.01008 | **0.00712** |
| single | Grad | 0.00730 | 0.00687 | 0.00612 | **0.00497** |
| multi | SAD | 9.295 | 31.713 | 4.384 | **4.044** |
| multi | MSE | 0.02435 | 0.11407 | 0.01143 | **0.00889** |
| multi | Grad | 0.01042 | 0.00901 | 0.00724 | **0.00591** |
| multi | DistractorLeak | 0.00470 | 0.10628 | 0.00305 | **0.00073** |
| video | SAD | 7.673 | 23.143 | 4.113 | **3.445** |
| video | MSE | 0.02425 | 0.08154 | 0.01022 | **0.00698** |
| video | Grad | 0.01063 | 0.00818 | 0.00666 | **0.00522** |
| video | DistractorLeak | 0.00332 | 0.10832 | 0.00394 | **0.00145** |
| video | dtSSD | 0.0915 | 0.1326 | 0.0663 | **0.0533** |

SAD is the summed absolute alpha error divided by 1000 at 512 x 512. Grad is the mean absolute Sobel gradient magnitude error.

### Untouched test split

<!-- UNTOUCHED_TEST_METRICS_START -->
Single-shot PyTorch evaluation at `512 x 512` on an NVIDIA RTX PRO 6000 Blackwell (`cuda:1`), using 200 previously unseen images (100 `P3M-500-P` + 100 `AM-2K` shard `00001`, seed `99999`) with zero overlap against all 1,955 training/validation samples by decoded RGB SHA-256 and normalized key. Single uses BEN3-prompted SAM confirmation, multi uses simulated coarse masks, and video uses SAM 3.1 Multiplex tracking across 200 three-frame clips. Lower is better across all 12 metrics.

| Split | Metric | SAM 3.1 | BEN3 | Guided baseline | OmniSAM v2 |
| --- | --- | ---: | ---: | ---: | ---: |
| single | SAD | 5.415 | 2.650 | 2.427 | **2.235** |
| single | MSE | 0.00510 | 0.00659 | 0.00566 | **0.00454** |
| single | Grad | 0.00579 | 0.00482 | 0.00420 | **0.00307** |
| multi | SAD | 8.116 | 33.311 | 3.054 | **2.910** |
| multi | MSE | 0.02179 | 0.12206 | 0.00871 | **0.00693** |
| multi | Grad | 0.00904 | 0.00776 | 0.00587 | **0.00466** |
| multi | DistractorLeak | 0.00503 | 0.11954 | 0.00298 | **0.00057** |
| video | SAD | 5.408 | 21.338 | 2.438 | **1.975** |
| video | MSE | 0.01791 | 0.07710 | 0.00616 | **0.00392** |
| video | Grad | 0.00888 | 0.00675 | 0.00505 | **0.00370** |
| video | DistractorLeak | 0.00279 | 0.11020 | 0.00349 | **0.00134** |
| video | dtSSD | 0.08530 | 0.12438 | 0.05560 | **0.04424** |
<!-- UNTOUCHED_TEST_METRICS_END -->

## Standalone ONNX distribution

The still and video ONNX files written by `omnisam export-onnx` combine BEN3 and this head. BEN3 includes encoder parameters derived from Meta's DINOv3, so those files are governed by the DINOv3 License when you use or redistribute them, in addition to Apache-2.0 for the head. See [`DINOV3_LICENSE.md`](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM/blob/main/DINOV3_LICENSE.md) and [`NOTICE`](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM/blob/main/NOTICE) for the required attribution. `omnisam-fusion-head.onnx` contains only the head and is Apache-2.0.

## Limitations

- The head depends on BEN3 features and a coarse mask, so errors in either can carry through.
- Training and validation images come from portrait, animal, and general matting datasets. Quality in other domains has not been measured.
- The video validation clips use synthetic affine motion, not real footage.

## License

The fusion head weights (`omni_alpha_fusion_v1.safetensors`) are released under Apache-2.0. They were trained from scratch and contain no third-party pretrained parameters.

The upstream models and full OmniSAM repository keep their own licenses:

- `ComfyUI-OmniSAM` repository: GNU GPL-3.0 (`LICENSE`).
- Standalone `app_sdk/`: Apache-2.0 (`LICENSE-APACHE`).
- SAM 3.1: SAM License.
- BEN3: MIT implementation, with the DINOv3 License covering its encoder weights.
- Molmo3-4B: Apache-2.0. Its model card states research and educational intent.
- SuperSAM bridge and INT8 Molmo3 weights: shipped under GPL-3.0 upstream (`LICENSE`; model card mentions Apache-2.0).

Full terms are in [`THIRD_PARTY_LICENSES.md`](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM/blob/main/THIRD_PARTY_LICENSES.md).
