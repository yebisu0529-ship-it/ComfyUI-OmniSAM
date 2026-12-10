# OmniSAM Standalone ONNX Runtime SDK

`app_sdk/omnisam_ort.py` runs the OmniSAM still and video cutout models with `numpy`, `Pillow`, and `onnxruntime`. It does not need PyTorch.

`omnisam-1024.onnx` is a drop-in model for the standalone desktop ONNX matting contract. It takes `pixels: float32[1, 3, 1024, 1024]` (ImageNet-normalized RGB) and returns `alpha: float32[1, 1, 1024, 1024]`. It uses opset 20 and carries `COREML_CACHE_KEY` metadata.

## Install

The runner needs Python 3.10 or newer.

```bash
pip install -r app_sdk/requirements.txt
```

The requirements file lists the default `onnxruntime` package. To run on CUDA or DirectML, install `onnxruntime-gpu` or `onnxruntime-directml` in its place. Install only one of the three packages.

## Run from the command line

Run these commands from the repository root.

Cut out one image:

```bash
python app_sdk/omnisam_ort.py \
  --model exports/onnx/omnisam-fg-1024.onnx \
  --input path/to/photo.png \
  --output path/to/cutout.png
```

Cut out a folder of video frames:

```bash
python app_sdk/omnisam_ort.py \
  --model exports/onnx/omnisam-video-512.onnx \
  --input path/to/frames_dir \
  --output path/to/rgba_frames_dir \
  --video
```

Tune the matte and put it on a solid background:

```bash
python app_sdk/omnisam_ort.py \
  --model exports/onnx/omnisam-fg-1024.onnx \
  --input path/to/photo.png \
  --output path/to/composite.png \
  --alpha-min 0.05 --alpha-max 0.95 --mask-grow -1 --edge-feather 0.5 \
  --background custom --custom-color-hex "#112233"
```

| Flag | Meaning |
| --- | --- |
| `--model` | Path to the `.onnx` file. Required. |
| `--input` | Image file, or a frame directory with `--video`. Required. |
| `--output` | Output PNG file, or an output directory with `--video`. Required. |
| `--video` | Treats `--input` as a directory of frames. Use it with `omnisam-video-512.onnx`. |

The matte options are listed under [Tune the matte](#tune-the-matte).

- The runner resizes the whole image to the square model input, without letterboxing, and resizes the matte back to the source size.
- The runner does not apply EXIF orientation. Rotate photos upright before you run it.
- The output is always PNG data, whatever extension `--output` has.
- `--video` reads the `.png`, `.jpg`, `.jpeg`, and `.webp` files in filename order and writes `<name>.png` files. Zero-pad your frame numbers.
- `--video` treats the whole folder as one shot. To reset at scene cuts, use the Python API.
- The runner picks from the available ONNX Runtime providers in this order: CUDA, DirectML, CoreML, CPU. The CLI has no provider option. In Python, pass `providers`.

## Use it from Python

The SDK is a single file. Add `app_sdk` to `sys.path`, or copy `omnisam_ort.py` into your project.

```python
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, "app_sdk")
from omnisam_ort import ORTMatteConfig, OmniSAMStillSession, OmniSAMVideoSession

providers = ["CPUExecutionProvider"]  # Leave out to select providers automatically.

still = OmniSAMStillSession("exports/onnx/omnisam-fg-1024.onnx", providers=providers)
with Image.open("photo.png") as image:
    cutout, alpha, fg = still.cutout_image(image, config=ORTMatteConfig(alpha_min=0.05, edge_feather_px=0.5))
cutout.save("cutout.png")

video = OmniSAMVideoSession("exports/onnx/omnisam-video-512.onnx", providers=providers)
config = ORTMatteConfig(temporal_smooth=0.5)
scene_cuts = {48}  # Frame indexes that start a new shot.
out_dir = Path("rgba_frames")
out_dir.mkdir(exist_ok=True)
for index, path in enumerate(sorted(Path("frames").glob("*.png"))):
    with Image.open(path) as frame:
        cutout, alpha, fg = video.step(frame, reset=index in scene_cuts, config=config)
    cutout.save(out_dir / path.name)
```

`cutout_image` and `step` return three values:

- `cutout` is a PIL image. It is RGBA with a transparent background and RGB with a solid background.
- `alpha` is the refined matte, `float32[H, W]` in `[0, 1]`, at source size.
- `fg` is the foreground RGB, `float32[H, W, 3]` in `[0, 1]`, at source size. It is `None` for `omnisam-1024.onnx`.

The sessions also have these methods:

- `cutout_file(input_path, output_path, config=...)` on a still session writes one PNG.
- `cutout_frames(frames, cut_indices=..., config=...)` on a video session resets it first and returns a list of cutouts.
- `reset()` on a video session clears the model state and the smoothing history.

## Tune the matte

Set these options as CLI flags or as `ORTMatteConfig` fields. The defaults keep the cutout that the model produces.

| CLI flag | Config field | Default | Valid values | Effect |
| --- | --- | --- | --- | --- |
| `--alpha-min` | `alpha_min` | `0.0` | `0` to `1` | Alpha at or below this value becomes transparent. |
| `--alpha-max` | `alpha_max` | `1.0` | `0` to `1`, at least `alpha_min` | Alpha at or above this value becomes opaque. |
| `--alpha-gamma` | `alpha_gamma` | `1.0` | `0.05` to `10` | Values above 1 raise midrange opacity. Values below 1 lower it. |
| `--mask-grow` | `mask_grow_px` | `0` | Integer, `-64` to `64` | Grows the matte (positive) or shrinks it (negative), in source pixels. |
| `--edge-feather` | `edge_feather_px` | `0.0` | `0` to `64` | Gaussian blur sigma in source pixels. |
| `--temporal-smooth` | `temporal_smooth` | `0.0` | `0` to `1` | Video only. Blends the previous alpha into low-motion areas. |
| `--temporal-motion-threshold` | `temporal_motion_threshold` | `0.10` | Above `0` | Mean RGB change, on a 0 to 1 scale, at which smoothing stops. |
| `--invert-mask` | `invert_mask` | `False` | Switch | Inverts the refined alpha. The cutout then uses the source colors. |
| `--background` | `background` | `transparent` | `transparent`, `black`, `white`, `green`, `custom` | A color other than `transparent` composites the cutout and returns RGB. |
| `--custom-color-hex` | `custom_color_hex` | `#00FF00` | `#RRGGBB`, `#` optional | Color for `--background custom`. |

The runner applies temporal smoothing first, then the alpha levels, grow or shrink, feather, inversion, and the background. When `alpha_min` equals `alpha_max`, the levels step is a hard threshold. Alpha at or above that value becomes opaque and the rest transparent. At 0, only alpha above 0 becomes opaque.

An out-of-range value stops the CLI with a usage error. In Python, `ORTMatteConfig` raises `ValueError`.

### Foreground color decontamination

Decontamination has no flag. The model you choose decides it:

- `omnisam-fg-1024.onnx` and `omnisam-video-512.onnx` output decontaminated `fg_rgb`, and the runner uses it for the cutout colors. The runner resizes `fg_rgb` from the model resolution to the source size, so large images lose fine texture.
- `omnisam-1024.onnx` has no `fg_rgb` output, so the cutout keeps the source colors.

### Preset examples

![Matte presets compared on two video frames](../assets/omnisam_param_sweep.png)

The image shows example presets, including a `Decontam Off` column. This runner has no decontamination switch. To keep the source colors, use `omnisam-1024.onnx`.

## Models

All four files are FP32, opset 20, with the weights stored inside the file. They contain no `BatchNormalization` ops. They are built from `ben3_fp16.safetensors` and the BN-folded fusion head `omni_alpha_fusion_v1.safetensors` (`v2_bn_aspp`), and exported to `exports/onnx/`, which git ignores.

Pre-exported binaries (with `DINOV3_LICENSE.md`, `BEN3-MIT.txt`, and `LICENSE-APACHE`) are hosted at [StudioYebisu-ship-it/AlphaCut-maxxing-ONNX](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX).

| Model | Size (bytes) | Size (MiB) | `COREML_CACHE_KEY` | SHA-256 |
| --- | ---: | ---: | --- | --- |
| `omnisam-1024.onnx` | 462,792,398 | 441.4 | `c81c135610fbbe154c2b104c17a4c8be` | `244bedb55d9d95bd3a04a3caed3833067a1d9e4b417c5bdf6b0a2acda035b64b` |
| `omnisam-fg-1024.onnx` | 462,796,762 | 441.4 | `fc825191020e674b7b9eb4f7b1217809` | `c9037b0408d56626856aacc22a175233fe1d294a952e7a12112b79358e21ce24` |
| `omnisam-video-512.onnx` | 450,213,427 | 429.4 | `ed6c793c29c80433cb27a0f71a72b6dc` | `0f64800f9146725c76d689fcee4f4f7f547153e1c6fad37cdf152676770e1cfe` |
| `omnisam-fusion-head.onnx` | 18,560,779 | 17.7 | `535bcdfe70dccefe98ebed027a2734e3` | `df2855226278628d5932631656e58c0bb82a91a4ef0e32e29350ac4cdd93300f` |

### Tensor contracts

ImageNet normalization uses `mean = [0.485, 0.456, 0.406]` and `std = [0.229, 0.224, 0.225]`, applied to `[0, 1]` RGB. Each standalone graph recovers `[0, 1]` RGB internally for the alpha fusion head and smooths the winning BEN3 hypothesis with a `7x7` average pool as the coarse prior.

#### `omnisam-1024.onnx` (standalone desktop drop-in)

- Input `pixels`: `float32[1, 3, 1024, 1024]` (ImageNet-normalized RGB).
- Output `alpha`: `float32[1, 1, 1024, 1024]` in `[0, 1]`.

#### `omnisam-fg-1024.onnx`

- Input `pixels`: `float32[1, 3, 1024, 1024]` (ImageNet-normalized RGB).
- Output `alpha`: `float32[1, 1, 1024, 1024]` in `[0, 1]`.
- Output `fg_rgb`: `float32[1, 3, 1024, 1024]` decontaminated straight foreground RGB in `[0, 1]`.

#### `omnisam-video-512.onnx`

- Input `pixels`: `float32[1, 3, 512, 512]` (ImageNet-normalized RGB).
- Input `prev_alpha`: `float32[1, 1, 512, 512]` previous frame alpha in `[0, 1]`.
- Input `prev_valid`: `float32[1, 1, 1, 1]` (`0.0` on frame 0 or scene cuts, `1.0` otherwise).
- Input `prev_rgb`: `float32[1, 3, 512, 512]` previous frame `[0, 1]` RGB.
- Input `h_prev`: `float32[1, 128, 128, 128]` previous ConvGRU hidden state.
- Output `alpha`: `float32[1, 1, 512, 512]` in `[0, 1]`.
- Output `fg_rgb`: `float32[1, 3, 512, 512]` in `[0, 1]`.
- Output `h_next`: `float32[1, 128, 128, 128]` next ConvGRU hidden state.

When `prev_valid` is `0.0`, the runner also passes zeros for `prev_alpha`, `prev_rgb`, and `h_prev`.

#### `omnisam-fusion-head.onnx`

`omnisam_ort.py` does not run this model. It is for apps that compute BEN3 features and external masks themselves.

- Input `x_spatial`: `float32[1, 15, H, W]` fusion input stack built from RGB (`[0, 1]`), clamped external target/other mask logits (`[1e-2, 1 - 1e-2]` before logit), resolution-scaled trimap band (`max(8, round(8 * min(H, W) / 512))` px: `8` at 512, `12` at 768, `16` at 1024), BEN3 hypotheses, guided base, and temporal channels.
- Input `ben3_feat_half`: `float32[1, 64, H/2, W/2]`.
- Input `ben3_path1`: `float32[1, 256, H/4, W/4]`.
- Input `h_prev`: `float32[1, 128, H/4, W/4]`.
- Output `alpha`: `float32[1, 1, H, W]`.
- Output `fg_rgb`: `float32[1, 3, H, W]`.
- Output `h_next`: `float32[1, 128, H/4, W/4]`.

## Quality

### Validation split

These are mean errors against ground-truth alpha on 200 real photos (100 AIM-500, 80 P3M-500-NP, 20 AM-2k). Lower is better. The OmniSAM row uses the PyTorch graph that is exported as `omnisam-1024.onnx`, run at 512x512 without SAM 3.1. The same split was used for model selection, so treat these numbers as optimistic.

| Method | SAD | MSE | Grad |
| --- | ---: | ---: | ---: |
| Raw BEN3 | 4.7357 | 0.010947 | 0.006875 |
| Standalone OmniSAM graph | **3.8543** (-18.6%) | **0.007040** (-35.7%) | **0.004875** (-29.1%) |

### Untouched test split

<!-- UNTOUCHED_TEST_METRICS_START -->
Untouched test split metrics produced by the PyTorch `512 x 512` OmniSAM v2 graph (the same fusion architecture exported to `omnisam-1024.onnx`) on `cuda:1` (`NVIDIA RTX PRO 6000 Blackwell`, PyTorch `2.14.1+cu130`, CUDA `13.0`) across 200 previously unseen images (100 `P3M-500-P` + 100 `AM-2K` shard `00001`, seed `99999`, zero overlap against all 1,955 train/validation rows). `single` uses BEN3-prompted SAM confirmation, `multi` uses simulated coarse masks, and `video` uses SAM 3.1 Multiplex tracking across 200 three-frame clips. Lower is better across all 12 metrics.

| Split | Metric | SAM 3.1 | Raw BEN3 | Guided baseline | OmniSAM v2 |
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

## ONNX Runtime parity with PyTorch

These values compare `onnxruntime 1.28.0` (`CPUExecutionProvider`) with PyTorch FP32. The three standalone models ran on one real test image. `omnisam-fusion-head.onnx` ran on random 256x256 inputs.

| Model | Alpha mean abs diff | Alpha max abs diff | FG max abs diff | State max abs diff |
| --- | ---: | ---: | ---: | ---: |
| `omnisam-1024.onnx` | `2.29e-08` | `1.03e-05` | n/a | n/a |
| `omnisam-fg-1024.onnx` | `2.29e-08` | `1.03e-05` | `8.17e-06` | n/a |
| `omnisam-video-512.onnx` | `2.70e-08` | `1.42e-05` | `1.54e-05` | `9.93e-05` |
| `omnisam-fusion-head.onnx` | `3.34e-08` | `5.36e-07` | `1.19e-07` | `8.20e-07` |

## Licensing and redistribution

`omnisam-1024.onnx`, `omnisam-fg-1024.onnx`, and `omnisam-video-512.onnx` embed BEN3 weights, which contain a Meta DINOv3 encoder. They are subject to the Meta DINOv3 License in [`DINOV3_LICENSE.md`](../DINOV3_LICENSE.md) and to the terms in [`NOTICE`](../NOTICE).

If you redistribute any of these files, alone or inside an app:

- Ship a copy of `DINOV3_LICENSE.md` with them.
- Keep this attribution with them: "Contains Meta DINOv3 materials, subject to the DINOv3 License."
- Include the BEN3 MIT notice from [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

Section 4 of `NOTICE` has the full terms, including the acceptable-use rules that you must pass on.

`omnisam-fusion-head.onnx` contains no BEN3 or DINOv3 weights and is Apache-2.0. It needs BEN3 features at run time, and BEN3's terms apply to the model that produces them.

The Apache-2.0 license in [`LICENSE-APACHE`](../LICENSE-APACHE) covers `app_sdk/omnisam_ort.py` and the standalone `omnisam-fusion-head.onnx` weights. It does not replace the terms on the BEN3 or DINOv3 weights. The full ComfyUI-OmniSAM repository is released under [`LICENSE`](../LICENSE) (GNU GPL-3.0).
