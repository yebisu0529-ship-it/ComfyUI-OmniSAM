# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-11

First public release. The "v1" and "v2" below refer to fusion head revisions, not package versions.

### Added

- Multi-route segmentation and matting: automatic foreground with BEN3, text, point, and box segmentation with video tracking through SAM 3.1 Multiplex, and multilingual or reference-image grounding through a Molmo3-4B bridge.
- `OmniAlphaFusionHead`, which refines alpha and straight foreground color from BEN3 features and coarse masks. A ConvGRU carries temporal state and resets at scene cuts.
- Seven ComfyUI nodes, the `omnisam` command line interface, and the `OmniSAMPipeline` Python API.
- Unified checkpoint packer with an INT8 ConvRot Molmo3, a selective FP8 SAM 3.1 trunk, FP16 BEN3 and bridge weights, and FP32 BatchNorm statistics for the fusion head.
- TensorRT 11.2 engines for BEN3 and the fusion head, plus `torch.compile` runners.
- Standalone ONNX exports and a PyTorch-free ONNX Runtime SDK in `app_sdk/`.
- Tunable matting and tracking parameters: alpha levels and gamma, grow and shrink, edge feather, temporal smoothing, trimap and ROI controls, color decontamination strength, and detection thresholds. The ONNX SDK exposes the output controls.
- Open source and ComfyUI Registry release: a root custom node entry point, `requirements.txt`, registry metadata, an asset downloader with SHA-256 verification, a release checker, license and third-party notices, and a Hugging Face model card for the fusion head.

### Changed

- Fusion head v2 (`v2_bn_aspp`) replaces the v1 GroupNorm design with BatchNorm and a multi-scale dilated context block, cutting parameters from 11,860,852 to 4,632,044.
- Retrained v2 for 2,300 steps in two stages (512 px, then 512 and 768 px). On the validation set it passes the same gates as v1 (every split metric beats SAM 3.1, BEN3, and the guided baseline) but does not beat v1 on every metric; multi-object SAD is higher.
- The trimap band width now scales with the matting resolution.
- Model and runtime locations resolve from `OMNISAM_COMFY_ROOT` and `OMNISAM_WEIGHTS_DIR`, and are auto-detected when the repository sits under `custom_nodes`.
