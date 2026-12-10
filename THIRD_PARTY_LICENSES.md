# Third-party licenses

This file lists what OmniSAM adapts, imports, downloads and trains on. The ComfyUI-OmniSAM repository code is licensed under [GNU GPL-3.0](LICENSE), while the standalone `app_sdk/` and fusion head weights (`omni_alpha_fusion_v1.safetensors`) remain available under [Apache-2.0](LICENSE-APACHE). The redistribution summary is in [NOTICE](NOTICE).

License names were checked against upstream pages in December 2026. Upstream terms can change, so check the terms of the exact version you download.

## Code adapted into OmniSAM

| OmniSAM file | Upstream | License | What was reused |
| --- | --- | --- | --- |
| `omnisam/backends/molmo3_bridge.py` | [SuperSAM](https://github.com/alisson-anjos/SuperSAM) by alisson-anjos | GPL-3.0 | Bridge, multi-layer fusion and LoRA modules, restructured for OmniSAM |
| `omnisam/quant/int8_convrot.py` | [SuperSAM](https://github.com/alisson-anjos/SuperSAM) by alisson-anjos | GPL-3.0 | ConvRot INT8 linear layer, modified for OmniSAM |
| `omnisam/optimize/compile_runner.py` (`BEN3FeatureExtractor`) | [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3) | MIT | BEN3 decoder forward path |

### SuperSAM license alignment

SuperSAM's README and Hugging Face model card mention Apache-2.0, while the root `LICENSE` file in both the GitHub and Hugging Face repositories is GNU GPL-3.0. To follow the upstream `LICENSE` file cleanly, OmniSAM distributes those two adapted files and the ComfyUI-OmniSAM repository as GNU GPL-3.0 (`LICENSE`).

## Model weights

None of these weights is part of the OmniSAM source repository. `scripts/download_assets.py` fetches them from their publishers.

| Component | Upstream and download | License | Notes |
| --- | --- | --- | --- |
| SAM 3.1 Multiplex | [facebook/sam3.1](https://huggingface.co/facebook/sam3.1), repackaged as [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) (`--sam`) | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | Meta Platforms. Redistribution needs the same license and a copy of it. Research publications that use it must acknowledge it. Trade-control and use restrictions apply. |
| BEN3 | [PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3), converted at [StudioYebisu-ship-it/BEN3-safetensors-ComfyUI](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI) (`--ben3`) | MIT for code; DINOv3 License for the encoder weights | Prama LLC. The MIT notice is below. |
| DINOv3 ViT-B/16 | Meta [DINOv3](https://github.com/facebookresearch/dinov3) (`facebook/dinov3-vitb16-pretrain-lvd1689m`), contained in the BEN3 checkpoint | [DINOv3 License](DINOV3_LICENSE.md) | Redistribution needs the license and a copy of it. Research publications that use it must acknowledge it. Trade-control and use restrictions apply. |
| Molmo3-4B | [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) (`--molmo3`: configuration, tokenizer, processor and model code) | Apache-2.0 | Allen Institute for AI. The model card states research and educational intent under [Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use), and training data restricted to academic and non-commercial research use. |
| SuperSAM bridge and INT8 ConvRot Molmo3-4B weights | [Alissonerdx/SuperSAM](https://huggingface.co/Alissonerdx/SuperSAM) (`--molmo3`) | Declared Apache-2.0, see above | The INT8 weights are a quantized Molmo3-4B, so the Molmo3-4B notes also apply. OmniSAM's download contains no SAM weights. |
| OmniSAM fusion head (`omni_alpha_fusion_v1.safetensors`) | OmniSAM release repository (`--fusion-weights`) | Apache-2.0 | Trained from scratch for this project. |

## Exported and packed artifacts

The ONNX exporter writes no license text into the model files, so ship the license files next to them.

| Artifact | Contains | Ship with it |
| --- | --- | --- |
| `omnisam-1024.onnx`, `omnisam-fg-1024.onnx`, `omnisam-video-512.onnx`, and any custom export that embeds BEN3 | BEN3, DINOv3, fusion head | `DINOV3_LICENSE.md`, BEN3 MIT notice, `LICENSE`, `NOTICE` |
| TensorRT `ben3_fp16*.engine` | BEN3, DINOv3 | `DINOV3_LICENSE.md`, BEN3 MIT notice |
| `omnisam-fusion-head.onnx`, TensorRT `alpha_fusion*.engine` | Fusion head only | `LICENSE`, `NOTICE` |
| `omnisam_v1_unified.safetensors` (`omnisam pack`) | SAM 3.1, BEN3, DINOv3, Molmo3-4B, SuperSAM bridge, fusion head | Every license above, including a copy of the SAM License. Do not redistribute it otherwise. |

## Host runtime

These are imported from an existing ComfyUI installation and are not included in OmniSAM.

| Component | Upstream | License | Used by |
| --- | --- | --- | --- |
| ComfyUI | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) | GPL-3.0 | SAM 3.1 implementation in `omnisam/backends/sam31.py`; device selection in `comfyui/nodes.py` |
| ComfyUI-BEN3 (`ben3_runtime`) | [yebisu0529-ship-it/ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3) | MIT | BEN3 inference and export. Includes S3OD and DPT derived modules (MIT). |

## Python packages

Installed separately from their publishers; OmniSAM does not bundle them.

| Package | License | Used for |
| --- | --- | --- |
| `torch` | BSD-3-Clause | Core inference and training |
| `torchvision` | BSD-3-Clause | Optional `molmo` extra |
| `transformers` | Apache-2.0 | Molmo3 loading |
| `safetensors` | Apache-2.0 | Checkpoint reading and writing |
| `huggingface_hub` | Apache-2.0 | Asset downloads |
| `numpy` | BSD-3-Clause | CLI, training and app SDK |
| `opencv-python` | MIT (packaging) and Apache-2.0 (OpenCV) | Image and video processing. Its wheels also bundle FFmpeg (LGPL-2.1), and some bundle Qt (LGPL-3.0). |
| `pillow` | MIT-CMU (HPND family) | Image reading and writing |
| `polars` | MIT | Training data preparation |
| `onnx` | Apache-2.0 | ONNX export |
| `onnxruntime` | MIT | App SDK inference |
| `tensorrt` | NVIDIA TensorRT SDK terms (proprietary wheel; the [open-source repository](https://github.com/NVIDIA/TensorRT) is Apache-2.0) | Optional acceleration. Follow NVIDIA's terms if you redistribute its runtime. |
| `pytest` | MIT | Tests |
| `setuptools` | MIT | Package build |

## Training datasets (research notes)

OmniSAM does not redistribute any dataset images. They were used to train and validate the fusion head.

| Dataset | Upstream | Mirror used and split | License stated in the release agreement |
| --- | --- | --- | --- |
| P3M-10K | [JizhiziLi/P3M](https://github.com/JizhiziLi/P3M) | `nobg/P3M-10K`: first train shard and P3M-500-NP | [MIT](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf) |
| AIM-500 | [JizhiziLi/AIM](https://github.com/JizhiziLi/AIM) | `nobg/AIM-500`: test split | [MIT](https://jizhizili.github.io/files/aim_dataset_agreement/AIM-500_Dataset_Release_Agreement.pdf) |
| AM-2K | [JizhiziLi/GFM](https://github.com/JizhiziLi/GFM) | `nobg/am2k-rgba`: first train shard | [MIT](https://jizhizili.github.io/files/gfm_datasets_agreements/AM-2k_Dataset_Release_Agreement.pdf) |

The three agreements also say:

- The source photos came from sites with free-use licenses, and their copyright stays with the original owners.
- Users agree to indemnify the University of Sydney (USYD).
- Research documents and papers that use a dataset must cite it.

P3M-500-NP shows public figures without face obfuscation, so handle it with privacy in mind.

Citations:

- Li, Ma, Zhang and Tao. "Privacy-Preserving Portrait Matting." ACM Multimedia, 2021 (P3M-10K).
- Li, Zhang and Tao. "Deep Automatic Natural Image Matting." IJCAI, 2021 (AIM-500).
- Li, Zhang, Maybank and Tao. "Bridging Composite and Real: Towards End-to-end Deep Image Matting." IJCV (AM-2K).

## BEN3 MIT notice

Reproduced from the ComfyUI-BEN3 `LICENSE`. Keep it with anything that contains BEN3 code or weights, together with the [DINOv3 License](DINOV3_LICENSE.md) for the weights.

```text
MIT License

Copyright (c) 2026 Prama LLC (BEN3 implementation and generator, per PramaLLC/BEN3 README)
Copyright (c) 2026 yebisu0529-ship-it (ComfyUI-BEN3 integration)
Copyright (c) 2024 S3OD Team (S3OD segmentation architecture, https://github.com/KupynOrest/s3od)
Copyright (c) 2021 Intel ISL (DPT decoder blocks, https://github.com/isl-org/DPT)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
