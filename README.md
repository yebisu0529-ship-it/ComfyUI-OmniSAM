# ComfyUI-OmniSAM

**Segment, track, and matte images and video with BEN3, SAM 3.1, and Molmo3-4B.**

![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue) ![Weights & App SDK: Apache-2.0](https://img.shields.io/badge/weights%20%26%20app__sdk-Apache--2.0-brightgreen)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![ComfyUI custom nodes](https://img.shields.io/badge/ComfyUI-7%20nodes-green)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-OmniSAM%20Head-yellow)](https://huggingface.co/StudioYebisu-ship-it/OmniSAM) [![Hugging Face Unified](https://img.shields.io/badge/Hugging%20Face-OmniSAM%20Unified-orange)](https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified) [![Hugging Face ONNX](https://img.shields.io/badge/Hugging%20Face-ONNX-lightgrey)](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX)

> 日本語: 画像と動画の背景除去・アルファマット生成ツールです。ComfyUI カスタムノード、CLI、Python API として使え、テキスト、参照画像、点、矩形で対象を指定できます。

OmniSAM turns a coarse mask into a soft alpha matte with straight (unpremultiplied) foreground colors. It picks the lightest route that can answer your request, then refines the result with `OmniAlphaFusionHead` v2, a 4.63M parameter network that fuses BEN3 features with those coarse masks.

![OmniSAM v2 semantic video matting split demo: isolating the woman wearing a red coat from a multi-person street cafe scene](assets/omnisam_demo.webp)

Full-resolution 24fps comparison video: [omnisam_demo_split.mp4](https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM/releases/download/v1.0.0/omnisam_demo_split.mp4)

![OmniSAM v2 full-frame semantic isolation and macro wind-blown hair detail](assets/omnisam_video_showcase.png)

## How it works

```mermaid
flowchart LR
    IN["Image or video"] --> BEN["BEN3<br/>features and mask logits"]
    IN --> R{"Router"}
    R -->|"short text, points, boxes"| SAM["SAM 3.1 Multiplex<br/>detect and track"]
    R -->|"semantic text, references"| MOL["Molmo3-4B bridge"]
    MOL --> SAM
    BEN --> FUSE["OmniAlphaFusionHead v2"]
    SAM -->|"target and distractor masks"| FUSE
    FUSE --> OUT["Alpha, foreground RGB, RGBA"]
```

| Route | Chosen when | What runs |
| --- | --- | --- |
| `auto_foreground` | No prompt, points, boxes, or reference images | BEN3 and the fusion head, plus a SAM 3.1 foreground check when SAM is loaded |
| `fast_sam3` | An ASCII prompt of up to five words, or points or boxes | SAM 3.1, BEN3, fusion head |
| `full_semantic` | Longer or relational prompts, non-ASCII text, or reference images | Molmo3-4B bridge, SAM 3.1, BEN3, fusion head |

Relational wording means "on the left", "on the right", "wearing", "holding", "behind", "between", "minus", or "except". Force a route with `--route` (CLI), `route_override` (ComfyUI), or `route_override=` (Python).

## Key capabilities

- **Fast background removal** with no prompt, in two modes: `ultra_fast_bg` (BEN3 plus the head) and `sam_confirmed_bg` (adds SAM 3.1 confirmation).
- **Targeted segmentation** from text, reference images (up to 8 positive and 4 negative), points, and boxes. The best match is the target by default and the other detections are suppressed as distractors. Turn off `isolate_top` to keep every match.
- **Video** tracking with SAM 3.1 Multiplex, ConvGRU temporal refinement in the head, and automatic reset at scene cuts.
- **Acceleration** with `torch.compile` or TensorRT 11.2, and a single unified checkpoint with an FP8 SAM 3.1 trunk and INT8 Molmo3.
- **PyTorch-free deployment** through standalone ONNX models and an ONNX Runtime SDK.

## Installation

### Requirements

- Python 3.11+ and PyTorch 2.4+. An NVIDIA GPU is recommended.
- ComfyUI with SAM 3.1 support (`comfy.ldm.sam3`).
- [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3), whose BEN3 runtime OmniSAM loads.
- `transformers>=4.56`. The semantic route needs `transformers>=5.14.1` and `torchvision`.
- Optional, for TensorRT: `tensorrt` 11.2 and `onnx`.

### 1. Install the nodes

**ComfyUI Manager:** search for `ComfyUI OmniSAM` and install it together with ComfyUI-BEN3.

**Manual:**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/yebisu0529-ship-it/ComfyUI-BEN3.git
git clone https://github.com/yebisu0529-ship-it/ComfyUI-OmniSAM.git ComfyUI-OmniSAM
pip install -r ComfyUI-BEN3/requirements.txt -r ComfyUI-OmniSAM/requirements.txt
```

Run `pip` with the Python environment that runs ComfyUI.

### 2. Download the models and build the checkpoint

From `ComfyUI/custom_nodes/ComfyUI-OmniSAM`:

#### Option A: Download the pre-packed unified checkpoint (fastest)

Fetch `omnisam_v1_unified.safetensors` (about 5.29 GiB) and `molmo3_config/` directly from [`StudioYebisu-ship-it/OmniSAM-v1-Unified`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified) without running `omnisam pack` (redistributed under the combined upstream terms detailed in that repository's `NOTICE`):

```bash
pip install -e .   # adds the `omnisam` command
python scripts/download_assets.py --unified --verify-sha256
# Or install directly into ComfyUI/models/omnisam/:
# python scripts/download_assets.py --unified --comfy-root ../.. --verify-sha256
```

#### Option B: Pack locally from upstream checkpoints

Keep the pure Apache-2.0 fusion head from [`StudioYebisu-ship-it/OmniSAM`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM) separate and build `weights/omnisam_v1_unified.safetensors` locally:

```bash
pip install -e .   # adds the `omnisam` command
python scripts/download_assets.py --fusion-weights --verify-sha256
python scripts/download_assets.py --sam --comfy-root ../..
python scripts/download_assets.py --ben3 --comfy-root ../..
python scripts/download_assets.py --molmo-bridge
omnisam pack
```

| Asset | Source on Hugging Face | Saved to |
| --- | --- | --- |
| Pre-packed unified checkpoint + `molmo3_config/` | [`StudioYebisu-ship-it/OmniSAM-v1-Unified`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM-v1-Unified) (`--unified`) | `weights/` (or `ComfyUI/models/omnisam/` with `--comfy-root`) |
| Fusion head (Apache-2.0) | [`StudioYebisu-ship-it/OmniSAM`](https://huggingface.co/StudioYebisu-ship-it/OmniSAM) (`--fusion-weights`) | `weights/` |
| SAM 3.1 Multiplex FP16 | `Comfy-Org/sam3.1` | `ComfyUI/models/checkpoints/` |
| BEN3 FP16 | `StudioYebisu-ship-it/BEN3-safetensors-ComfyUI` | `ComfyUI/models/background_removal/` |
| Molmo3 INT8 donor and Plato's Key bridge | `Alissonerdx/SuperSAM` | `weights/raw/` |
| Molmo3 processor, config, and model code | `allenai/Molmo3-4B` | `weights/molmo3_config/` |

Every loader reads `omnisam_v1_unified.safetensors`. The local Molmo bridge download requires at least 25 GB of free disk space; the `--unified` download requires at least 8 GB. The ComfyUI loaders find the checkpoint in `ComfyUI/models/omnisam/` or `weights/`, and `load_unified_checkpoint` also discovers a sibling `molmo3_config/` placed next to `omnisam_v1_unified.safetensors` (for example `ComfyUI/models/omnisam/molmo3_config/`). If you move only the `.safetensors` file, pass `--checkpoint` to the CLI (or the path to `from_unified`) and keep `weights/molmo3_config/` or a sibling `molmo3_config/` alongside it.

| Environment variable | Purpose |
| --- | --- |
| `OMNISAM_COMFY_ROOT` | ComfyUI root. Auto-detected when installed under `custom_nodes`. |
| `OMNISAM_WEIGHTS_DIR` | Location of the `weights/` folder. |
| `OMNISAM_HF_REPO` | Alternative Hugging Face repository for the fusion weights. |
| `OMNISAM_UNIFIED_HF_REPO` | Alternative Hugging Face repository for `--unified`. |

The semantic route loads Molmo3's custom model code from `weights/molmo3_config/` with `trust_remote_code=True`.

## Quick start

### ComfyUI

Restart ComfyUI and find the nodes under the **OmniSAM** category.

| Node | Purpose |
| --- | --- |
| **OmniSAM Fast BG Loader** | Loads what background removal needs. Choose `ultra_fast_bg` or `sam_confirmed_bg`. |
| **OmniSAM Fast Remove BG** | Prompt-free cutout of images and video batches: composite, alpha, foreground, RGBA. |
| **OmniSAM Unified Loader** | Loads the full pipeline for prompted segmentation. |
| **OmniSAM Segment** | Segments and mattes from a text prompt and optional reference images. |
| **OmniSAM Segment Advanced** | Adds route override, negative prompt, points, boxes, and thresholds. |
| **OmniSAM Matte Settings** | Bundles matte tuning for any `matte_settings` input. |
| **OmniSAM Refine Matte** | Post-processes any `IMAGE` and `MASK` pair. No checkpoint needed. |

Loader options: `accel` (`compile`, `tensorrt`, `eager`) and `device` (`auto` picks the CUDA GPU with the most VRAM; `comfyui`, `cuda:0`, `cuda:1`, `cpu`). Loaders list `omnisam*.safetensors` files from the ComfyUI model folders and from `weights/`.

### CLI

```bash
# Remove the background without a prompt
omnisam remove-bg --input photo.jpg --output out/

# Video with TensorRT, keeping transparent frames
omnisam remove-bg --input clip.mp4 --output out/ --accel tensorrt --png-sequence

# Short English prompt (SAM 3.1 route)
omnisam segment --input photo.jpg --output out/ --prompt "red car"

# Relational or non-English prompt (Molmo3 route)
omnisam segment --input photo.jpg --output out/ --prompt "the woman holding an umbrella"

# Reference image, point (x,y,label), or box (x0,y0,x1,y1)
omnisam segment --input photo.jpg --output out/ --ref product.png
omnisam segment --input photo.jpg --output out/ --point 640,360,1
omnisam segment --input photo.jpg --output out/ --box 100,80,520,700

# Tune the matte edge
omnisam segment --input photo.jpg --output out/ --prompt "person" --mask-grow -1 --edge-feather 1.0
```

Image input writes `rgba.png`, `alpha.png`, `fg.png`, and `composite.png`. Video input (`.mp4`, `.mov`, `.mkv`, `.webm`, or a folder of frames) writes `alpha.mp4` and `composite.mp4`. MP4 has no alpha channel, so add `--png-sequence` to keep transparent frames. Other commands: `pack`, `export-trt`, `export-onnx`, `bench`, `train-fusion`.

### Python

```python
import numpy as np
import torch
from PIL import Image

from omnisam.pipeline import OmniSAMPipeline
from omnisam.types import MatteConfig, SegmentRequest

# HWC float RGB in [0, 1]. Video is THWC and goes in SegmentRequest(frames=...).
image = torch.from_numpy(np.array(Image.open("photo.jpg").convert("RGB"))).float() / 255

pipe = OmniSAMPipeline.from_unified()  # weights/omnisam_v1_unified.safetensors, accel="compile"
request = SegmentRequest(image=image, prompt="person", matte=MatteConfig(edge_feather_px=1.0))
result = pipe.segment(request)  # alpha (T,H,W), fg_rgb (T,H,W,3), rgba (T,H,W,4)

Image.fromarray((result.rgba[0].numpy() * 255).round().astype(np.uint8)).save("person.png")
```

Background removal alone needs only BEN3 and the fusion head:

```python
fast = OmniSAMPipeline.from_unified(load_molmo=False, load_sam=False)
result, composite = fast.remove_background_fast(image, mode="ultra_fast_bg", resolution=1024)
```

## Tunable parameters

![Example matte settings on two frames: default, tighter matte, softer hair, choke plus feather, expand plus feather, and color decontamination off](assets/omnisam_param_sweep.png)

### Matte output

Set these in **OmniSAM Matte Settings**, with CLI flags, or with `MatteConfig`. The order is temporal smoothing, levels (`alpha_min`, `alpha_max`, `alpha_gamma`), grow or shrink, feather, then inversion.

| Parameter | CLI flag | Default | Range | Effect |
| --- | --- | --- | --- | --- |
| `alpha_min` | `--alpha-min` | 0.0 | 0 to 1 | Alpha at or below this becomes transparent |
| `alpha_max` | `--alpha-max` | 1.0 | 0 to 1 | Alpha at or above this becomes opaque. Set it equal to `alpha_min` for a hard threshold |
| `alpha_gamma` | `--alpha-gamma` | 1.0 | 0.05 to 10 | Above 1 lifts semi-transparent areas such as fine hair, below 1 thins them |
| `mask_grow_px` | `--mask-grow` | 0 | -64 to 64 | Positive grows the matte, negative chokes it |
| `edge_feather_px` | `--edge-feather` | 0.0 | 0 to 64 | Gaussian blur sigma in source pixels |
| `temporal_smooth` | `--temporal-smooth` | 0.0 | 0 to 1 | Blends the previous frame's alpha into low-motion areas |
| `temporal_motion_threshold` | `--temporal-motion-threshold` | 0.10 | above 0 (node: 0.001 to 1) | Mean RGB change at which smoothing stops |
| `decontaminate_strength` | `--decontaminate-strength` | 1.0 | 0 to 1 | Blend toward the estimated foreground color. Needs `decontaminate_fg` (on by default) |
| `trimap_band_px` | `--trimap-band` | 8 | 0 to 64 | Radius of the uncertain edge band the head refines. Scales up above 512 px |
| `roi_pad_ratio` | `--roi-pad-ratio` | 0.18 | 0 to 2 | Padding around the target before matting (`segment` only) |
| `roi_feather_px` | `--roi-feather` | 8 | 0 to 128 | Blend width when pasting the cropped matte back (`segment` only) |

`alpha_min` must not exceed `alpha_max`. Other switches: `--invert-mask`, `--decontaminate-fg` / `--no-decontaminate-fg`, `--background` (`transparent`, `black`, `white`, `green`, `custom`), `--custom-color-hex`, and `--resolution` (512, 768, 1024).

### Selection and tracking

These apply to prompted segmentation (`segment`, **OmniSAM Segment Advanced**, `SegmentRequest`), except `cut_threshold` and `batch_is_video`, which also apply to background removal.

| Parameter | CLI flag | Default | Effect |
| --- | --- | --- | --- |
| `detection_threshold` | `--detection-threshold` | 0.35 | Minimum detection score |
| `mask_threshold` | `--mask-threshold` | 0.50 | Probability that binarizes target and distractor masks (0.01 to 0.99) |
| `isolate_top` | `--isolate-top` / `--no-isolate-top` | on | Keep the best match as the target and treat the rest as distractors. The node calls it `isolate_top_instance` |
| `new_det_thresh` | `--new-det-thresh` | 0.45 | Score needed to start a new video track |
| `detect_interval` | `--detect-interval` | 1 | Run detection every N frames |
| `ref_priority` | `--ref-priority` | 0.80 | Weight of the reference-image match against the detection score |
| `ref_presence_threshold` | `--ref-presence-threshold` | 0.40 | Reject a frame when the reference response is weaker than this |
| `use_latent_fallback` | `--latent-fallback` / `--no-latent-fallback` | on | Try a second detection from grounding features when the first finds nothing |
| `cut_threshold` | `--cut-threshold` | 0.45 | Color-histogram change (together with an appearance change) that marks a scene cut |
| `batch_is_video` | `--batch-is-video` / `--no-batch-is-video` | on | Turn off to treat a batch as unrelated stills |

## Performance

Measured with `scripts/benchmark_omnisam.py` on an NVIDIA RTX PRO 6000 Blackwell Max-Q, median of 5 runs after warmup.

**Single images (ms)**

| Route | Resolution | PyTorch eager | `torch.compile` | TensorRT |
| --- | ---: | ---: | ---: | ---: |
| Fast BG | 512 | 22.7 | 11.4 | **7.8** |
| Fast BG | 1024 | 43.2 | 34.0 | **22.1** |
| Fast SAM 3.1, text prompt | 1024 | 143.0 | 107.1 | **97.6** |
| Full semantic (Molmo3) | 1024 | 399.4 | 362.0 | **352.6** |

**16-frame video at 512 (ms per frame)**

| Route | PyTorch eager | `torch.compile` | TensorRT |
| --- | ---: | ---: | ---: |
| Fast BG | 24.4 (41.0 fps) | 10.8 (92.2 fps) | **7.5 (133.1 fps)** |
| Fast SAM 3.1, text prompt | 100.6 (9.9 fps) | 59.2 (16.9 fps) | **55.4 (18.0 fps)** |
| Full semantic (Molmo3) | 114.1 (8.8 fps) | 71.4 (14.0 fps) | **68.3 (14.6 fps)** |

TensorRT replaces BEN3 and the fusion head; the SAM 3.1 trunk stays on `torch.compile`. All columns use the FP8 SAM 3.1 trunk. Times cover model inference and fusion-input assembly only. File I/O, full-resolution resizing, color decontamination, and matte post-processing are not included, so end-to-end times are higher. Stills use one test image; the video clip is that image shifted 2 px per frame.

**Weight loading**

| Load | Time | Peak allocated VRAM while loading |
| --- | ---: | ---: |
| Fast BG (BEN3 and fusion head) | 1.57 s | 0.40 GiB |
| Full (Molmo3, SAM 3.1, BEN3, fusion head) | 5.37 s | 5.60 GiB |

Inference working memory and TensorRT engines are not counted. On the same test image, the FP8 SAM 3.1 trunk matches FP16 with a mask IoU of 0.9993.

### Matting quality: Validation Set (200 samples/split, used during v2 iteration)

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

SAD is the summed absolute alpha error divided by 1000 at 512 x 512. Grad is the mean absolute Sobel gradient magnitude error. DistractorLeak is the alpha leaked onto distractors. dtSSD measures temporal error in motion-compensated alpha changes.

### Untouched test split

<!-- UNTOUCHED_TEST_METRICS_START -->
Single-shot PyTorch evaluation at `512 x 512` on an NVIDIA RTX PRO 6000 Blackwell (`cuda:1`), using 200 previously unseen images (100 `P3M-500-P` + 100 `AM-2K` shard `00001`, seed `99999`) with zero overlap against all 1,955 training and validation samples by decoded RGB SHA-256 and normalized key. Lower is better across all 12 metrics.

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

## Standalone ONNX SDK

Pre-exported ONNX binaries are hosted at [`StudioYebisu-ship-it/AlphaCut-maxxing-ONNX`](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX), or you can export locally with `omnisam export-onnx` (needs `onnx`), then run without PyTorch:

```bash
pip install -r app_sdk/requirements.txt
python app_sdk/omnisam_ort.py --model exports/onnx/omnisam-fg-1024.onnx --input photo.png --output cutout.png
```

The SDK covers still and video models and the same alpha levels, grow, feather, and temporal smoothing controls. See [app_sdk/README.md](app_sdk/README.md) for tensor contracts and parity results.

The still and video ONNX files embed BEN3 weights, so the DINOv3 License applies when you redistribute them. See [NOTICE](NOTICE) for the required attribution. `omnisam-fusion-head.onnx` contains no BEN3 weights.

## Tests

```bash
pip install -e ".[test]"
pytest
```

Tests that need the ComfyUI runtime, model files, or ONNX are skipped when those are missing. Release history is in [CHANGELOG.md](CHANGELOG.md).

## License

The `ComfyUI-OmniSAM` repository (`omnisam/`, `comfyui/`, `scripts/`, `tests/`, and `__init__.py`) is released under [GNU GPL-3.0](LICENSE), consistent with the ComfyUI runtime and the SuperSAM modules adapted in `omnisam/backends/molmo3_bridge.py` and `omnisam/quant/int8_convrot.py`.

Standalone components free of GPL-3.0 code (`app_sdk/` and the self-trained `omni_alpha_fusion_v1.safetensors` fusion head weights) are released under [Apache-2.0](LICENSE-APACHE).

The upstream models that OmniSAM loads keep their own licenses:

| Component | License |
| --- | --- |
| SAM 3.1 | SAM License (Meta) |
| BEN3 implementation | MIT |
| BEN3 weights (DINOv3 encoder) | [DINOv3 License](DINOV3_LICENSE.md) |
| Molmo3-4B | Apache-2.0. Its model card states research and educational intent, so review it before commercial use |
| SuperSAM bridge and INT8 Molmo3 weights | GPL-3.0 `LICENSE` file upstream (README mentions Apache-2.0) |
| ComfyUI runtime (not bundled) | GPL-3.0 |

The unified checkpoint built by `omnisam pack`, and the ONNX files that embed BEN3, include third-party weights, so the upstream terms apply if you redistribute them. See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Sample and showcase visual assets under `assets/` (`sample_portrait.png`, `sample_portrait_ref.png`, `omnisam_param_sweep.png`, `omnisam_video_showcase.png`, `omnisam_demo.webp`) are synthetic AI-generated evaluation media produced specifically for OmniSAM and contain no third-party copyrighted media or real individuals.
