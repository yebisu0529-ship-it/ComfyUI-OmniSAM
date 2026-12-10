import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from ..backends._runtime import DEFAULT_COMFY_ROOT, REPO_ROOT, WEIGHTS_DIR, import_runtime, resolve_comfy_root
from ..matting.alpha_fusion_net import OmniAlphaFusionHead, _safe_logit
from .compile_runner import BEN3FeatureExtractor


def resolve_export_python(python_exe: str | Path | None = None) -> Path:
    # Resolving a venv's Python symlink could launch the base interpreter.
    if python_exe is not None:
        return Path(python_exe).expanduser().absolute()
    if configured := os.environ.get("OMNISAM_EXPORT_PYTHON"):
        return Path(configured).expanduser().absolute()
    if importlib.util.find_spec("onnx") is not None:
        return Path(sys.executable)

    venv = REPO_ROOT / ".export-venv"
    for candidate in (venv / "Scripts/python.exe", venv / "bin/python"):
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


DEFAULT_EXPORT_DIR = REPO_ROOT / "exports/onnx"
DEFAULT_EXPORT_PYTHON = resolve_export_python()
_configured_ben3_weights = os.environ.get("OMNISAM_BEN3_WEIGHTS")
DEFAULT_BEN3_WEIGHTS = (
    Path(_configured_ben3_weights).expanduser().resolve() if _configured_ben3_weights
    else resolve_comfy_root() / "models/background_removal/ben3_fp16.safetensors"
)
DEFAULT_FUSION_WEIGHTS = WEIGHTS_DIR / "omni_alpha_fusion_v1.safetensors"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _run_export_python(python_exe: str | Path, args: list[str], *, timeout: int | None = None) -> str:
    python = resolve_export_python(None if python_exe is DEFAULT_EXPORT_PYTHON else python_exe)
    if not python.is_file():
        raise RuntimeError(
            f"Export Python was not found at {python}. "
            "Set OMNISAM_EXPORT_PYTHON to a Python with onnx installed."
        )

    cmd = [
        str(python),
        "-c",
        "import onnx; from omnisam.optimize.onnx_export import main; main()",
        *args,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO_ROOT), env.get("PYTHONPATH"))))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False, timeout=timeout)
    if proc.returncode != 0:
        if "No module named 'onnx'" in proc.stderr:
            raise RuntimeError(
                f"onnx is missing from {python}. "
                "Set OMNISAM_EXPORT_PYTHON to a Python with onnx installed."
            )
        raise RuntimeError(f"ONNX export subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dilate_float(mask: Tensor, band_px: int = 8) -> Tensor:
    kernel = 2 * band_px + 1
    horizontal = F.max_pool2d(mask, (1, kernel), stride=1, padding=(0, band_px))
    return F.max_pool2d(horizontal, (kernel, 1), stride=1, padding=(band_px, 0))


def _build_standalone_spatial_inputs(
    rgb_01: Tensor,
    hyp_logits: Tensor,
    aux_logits: Tensor,
    *,
    prev_alpha: Tensor | None = None,
    prev_valid: Tensor | None = None,
    prev_rgb: Tensor | None = None,
    band_px: int = 8,
) -> Tensor:
    best_idx = aux_logits.argmax(dim=1)
    best_logit = hyp_logits.index_select(1, best_idx)
    raw_ben_prob = best_logit.sigmoid()
    # 7x7 smoothing turns raw BEN3 into a soft coarse prior matching training-time SAM masks.
    target = F.avg_pool2d(raw_ben_prob, 7, stride=1, padding=3)

    effective_band = max(band_px, round(band_px * min(int(rgb_01.shape[-2]), int(rgb_01.shape[-1])) / 512))
    binary = (target >= 0.5).to(target.dtype)
    core = 1.0 - _dilate_float(1.0 - binary, effective_band)
    exterior = 1.0 - _dilate_float(binary, effective_band)
    band = (1.0 - core - exterior).clamp(0.0, 1.0)

    hyps = hyp_logits.sigmoid()
    intersection = (hyps * target).sum(dim=(2, 3))
    union = (hyps + target - hyps * target).sum(dim=(2, 3))
    overlap = intersection / union.clamp(min=1e-6)
    preference = 6.0 * overlap + 0.25 * F.log_softmax(aux_logits, dim=1)
    weights = F.softmax(preference, dim=1).unsqueeze(-1).unsqueeze(-1)
    blended = (hyps * weights).sum(dim=1, keepdim=True)
    base = band * blended + (1.0 - band) * core

    target_logit = _safe_logit(target, 1e-2, 1.0 - 1e-2)
    zeros_1 = torch.zeros_like(target)
    other_logit = _safe_logit(zeros_1, 1e-2, 1.0 - 1e-2)

    if prev_valid is None:
        valid = zeros_1
        previous = zeros_1
        diff = torch.zeros_like(rgb_01)
    else:
        valid = prev_valid.expand_as(base)
        previous = zeros_1 if prev_alpha is None else prev_alpha * valid
        diff = torch.zeros_like(rgb_01) if prev_rgb is None else (rgb_01 - prev_rgb).abs() * valid

    return torch.cat((rgb_01, target_logit, other_logit, band, hyp_logits, base, previous, valid, diff), dim=1)


class _StandaloneBase(nn.Module):
    def __init__(self, ben3_model: nn.Module, fusion_head: OmniAlphaFusionHead):
        super().__init__()
        self.ben3 = BEN3FeatureExtractor(ben3_model)
        self.fusion = fusion_head
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def _run(
        self,
        pixels: Tensor,
        prev_alpha: Tensor | None = None,
        prev_valid: Tensor | None = None,
        prev_rgb: Tensor | None = None,
        h_prev: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Standalone ONNX contract feeds ImageNet-normalized pixels; recover [0, 1] RGB for the fusion head.
        rgb_01 = (pixels * self.std + self.mean).clamp(0.0, 1.0)
        hyp_logits, aux_logits, dpt_feat_half, dpt_path1 = self.ben3(pixels)
        x_spatial = _build_standalone_spatial_inputs(
            rgb_01,
            hyp_logits,
            aux_logits,
            prev_alpha=prev_alpha,
            prev_valid=prev_valid,
            prev_rgb=prev_rgb,
        )
        if h_prev is None:
            h_prev = torch.zeros(
                (pixels.shape[0], 128, dpt_path1.shape[2], dpt_path1.shape[3]),
                dtype=x_spatial.dtype,
                device=x_spatial.device,
            )
        return self.fusion(x_spatial, dpt_feat_half, dpt_path1, h_prev)


class OmniSAMStillOnnxGraph(_StandaloneBase):
    """Drop-in standalone desktop matting graph: ImageNet-normalized pixels [1, 3, 1024, 1024] -> alpha [1, 1, 1024, 1024]."""

    def forward(self, pixels: Tensor) -> Tensor:
        alpha, _, _ = self._run(pixels)
        return alpha


class OmniSAMFgOnnxGraph(_StandaloneBase):
    """Extended standalone still graph: pixels -> (alpha, fg_rgb)."""

    def forward(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        alpha, fg_rgb, _ = self._run(pixels)
        return alpha, fg_rgb


class OmniSAMVideoOnnxGraph(_StandaloneBase):
    """Stateful standalone video graph with temporal ConvGRU recurrence."""

    def forward(
        self,
        pixels: Tensor,
        prev_alpha: Tensor,
        prev_valid: Tensor,
        prev_rgb: Tensor,
        h_prev: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self._run(pixels, prev_alpha=prev_alpha, prev_valid=prev_valid, prev_rgb=prev_rgb, h_prev=h_prev)


class OmniSAMFusionHeadOnnxGraph(nn.Module):
    """Standalone OmniAlphaFusionHead for apps supplying external SAM or brush masks."""

    def __init__(self, fusion_head: OmniAlphaFusionHead):
        super().__init__()
        self.fusion = fusion_head

    def forward(
        self,
        x_spatial: Tensor,
        ben3_feat_half: Tensor,
        ben3_path1: Tensor,
        h_prev: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.fusion(x_spatial, ben3_feat_half, ben3_path1, h_prev)


def _load_ben3_and_fusion_fp32(
    *,
    comfy_root: Path = DEFAULT_COMFY_ROOT,
    ben3_weights: Path = DEFAULT_BEN3_WEIGHTS,
    fusion_weights: Path = DEFAULT_FUSION_WEIGHTS,
    unified_checkpoint: Path | None = None,
) -> tuple[nn.Module, OmniAlphaFusionHead, str]:
    with import_runtime(resolve_comfy_root(comfy_root) / "custom_nodes/ComfyUI-BEN3"):
        from ben3_runtime import DPTSegmentation, load_state_dict_file, normalize_state_dict_keys

    ben3_model = DPTSegmentation(num_outputs=3)
    fusion_head = OmniAlphaFusionHead()

    if unified_checkpoint is not None:
        ben_state = {}
        fusion_state = {}
        with safe_open(str(unified_checkpoint), framework="pt", device="cpu") as src:
            for key in src.keys():
                if key.startswith("ben3."):
                    ben_state[key.removeprefix("ben3.")] = src.get_tensor(key)
                elif key.startswith("alpha_fusion."):
                    fusion_state[key.removeprefix("alpha_fusion.")] = src.get_tensor(key)
        weight_tag = sha256_file(unified_checkpoint)
    else:
        ben_state = load_state_dict_file(ben3_weights)
        fusion_state = load_file(str(fusion_weights), device="cpu")
        weight_tag = hashlib.sha256(
            f"{sha256_file(ben3_weights)}:{sha256_file(fusion_weights)}".encode("utf-8")
        ).hexdigest()

    ben_state = normalize_state_dict_keys(ben_state, ben3_model.state_dict().keys())
    ben3_model.load_state_dict(ben_state, strict=True)
    fusion_head.load_state_dict(fusion_state, strict=True)

    # Eager attention avoids exporter-incompatible SDPA custom ops in Opset 20.
    ben3_model.encoder.config._attn_implementation = "eager"
    ben3_model.float().eval().requires_grad_(False)
    fusion_head.float().eval().requires_grad_(False)
    return ben3_model, fusion_head, weight_tag


def _export_single_onnx(
    module: nn.Module,
    example_inputs: tuple[Tensor, ...],
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    cache_seed: str,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> dict:
    import onnx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".exporting.onnx")
    os.close(fd)
    partial = Path(tmp_name)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                example_inputs,
                str(partial),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=20,
                dynamo=False,
                external_data=False,
            )
        # CoreML EP requires COREML_CACHE_KEY to be <= 64 alphanumeric chars; use 32-char lowercase hex.
        cache_key = hashlib.sha256(cache_seed.encode("utf-8")).hexdigest()[:32]
        model_proto = onnx.load(str(partial))
        prop = model_proto.metadata_props.add()
        prop.key = "COREML_CACHE_KEY"
        prop.value = cache_key
        onnx.save(model_proto, str(partial))
        onnx.checker.check_model(str(partial))
        partial.replace(output_path)
    finally:
        partial.unlink(missing_ok=True)

    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
        "coreml_cache_key": cache_key,
    }


def export_all_onnx_models(
    output_dir: str | Path = DEFAULT_EXPORT_DIR,
    *,
    comfy_root: str | Path = DEFAULT_COMFY_ROOT,
    ben3_weights: str | Path = DEFAULT_BEN3_WEIGHTS,
    fusion_weights: str | Path = DEFAULT_FUSION_WEIGHTS,
    unified_checkpoint: str | Path | None = None,
    export_python: str | Path = DEFAULT_EXPORT_PYTHON,
    models: tuple[str, ...] = ("still", "fg", "video", "fusion_head"),
) -> dict[str, dict]:
    out_dir = Path(output_dir)
    try:
        import onnx  # noqa: F401
    except ImportError:
        args = [
            "--output-dir",
            str(out_dir),
            "--comfy-root",
            str(comfy_root),
            "--ben3-weights",
            str(ben3_weights),
            "--fusion-weights",
            str(fusion_weights),
            "--models",
            ",".join(models),
        ]
        if unified_checkpoint is not None:
            args.extend(["--unified-checkpoint", str(unified_checkpoint)])
        stdout = _run_export_python(export_python, args)
        return json.loads(stdout.strip().splitlines()[-1])

    torch.set_num_threads(8)
    ben3_model, fusion_head, weight_tag = _load_ben3_and_fusion_fp32(
        comfy_root=Path(comfy_root),
        ben3_weights=Path(ben3_weights),
        fusion_weights=Path(fusion_weights),
        unified_checkpoint=Path(unified_checkpoint) if unified_checkpoint is not None else None,
    )
    fusion_head = fusion_head.fold_bn_eval()

    results: dict[str, dict] = {}
    if "still" in models:
        still_graph = OmniSAMStillOnnxGraph(ben3_model, fusion_head).eval()
        results["omnisam-1024.onnx"] = _export_single_onnx(
            still_graph,
            (torch.zeros((1, 3, 1024, 1024), dtype=torch.float32),),
            out_dir / "omnisam-1024.onnx",
            input_names=["pixels"],
            output_names=["alpha"],
            cache_seed=f"{weight_tag}:omnisam-1024:v2",
        )

    if "fg" in models:
        fg_graph = OmniSAMFgOnnxGraph(ben3_model, fusion_head).eval()
        results["omnisam-fg-1024.onnx"] = _export_single_onnx(
            fg_graph,
            (torch.zeros((1, 3, 1024, 1024), dtype=torch.float32),),
            out_dir / "omnisam-fg-1024.onnx",
            input_names=["pixels"],
            output_names=["alpha", "fg_rgb"],
            cache_seed=f"{weight_tag}:omnisam-fg-1024:v2",
        )

    if "video" in models:
        video_graph = OmniSAMVideoOnnxGraph(ben3_model, fusion_head).eval()
        results["omnisam-video-512.onnx"] = _export_single_onnx(
            video_graph,
            (
                torch.zeros((1, 3, 512, 512), dtype=torch.float32),
                torch.zeros((1, 1, 512, 512), dtype=torch.float32),
                torch.zeros((1, 1, 1, 1), dtype=torch.float32),
                torch.zeros((1, 3, 512, 512), dtype=torch.float32),
                torch.zeros((1, 128, 128, 128), dtype=torch.float32),
            ),
            out_dir / "omnisam-video-512.onnx",
            input_names=["pixels", "prev_alpha", "prev_valid", "prev_rgb", "h_prev"],
            output_names=["alpha", "fg_rgb", "h_next"],
            cache_seed=f"{weight_tag}:omnisam-video-512:v2",
        )

    if "fusion_head" in models:
        head_graph = OmniSAMFusionHeadOnnxGraph(fusion_head).eval()
        results["omnisam-fusion-head.onnx"] = _export_single_onnx(
            head_graph,
            (
                torch.zeros((1, 15, 512, 512), dtype=torch.float32),
                torch.zeros((1, 64, 256, 256), dtype=torch.float32),
                torch.zeros((1, 256, 128, 128), dtype=torch.float32),
                torch.zeros((1, 128, 128, 128), dtype=torch.float32),
            ),
            out_dir / "omnisam-fusion-head.onnx",
            input_names=["x_spatial", "ben3_feat_half", "ben3_path1", "h_prev"],
            output_names=["alpha", "fg_rgb", "h_next"],
            dynamic_axes={
                "x_spatial": {2: "height", 3: "width"},
                "ben3_feat_half": {2: "half_height", 3: "half_width"},
                "ben3_path1": {2: "quarter_height", 3: "quarter_width"},
                "h_prev": {2: "quarter_height", 3: "quarter_width"},
                "alpha": {2: "height", 3: "width"},
                "fg_rgb": {2: "height", 3: "width"},
                "h_next": {2: "quarter_height", 3: "quarter_width"},
            },
            cache_seed=f"{weight_tag}:omnisam-fusion-head:v2",
        )

    return results


def _convert_ben3_onnx_to_mixed_fp16(model_proto) -> None:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # Keep Resize roi/scales, LayerNorm params, RoPE math, and reduction/softmax ops in FP32
    # so TensorRT 11.2 strongly-typed FP16 matches PyTorch autocast(float16) without overflow.
    f32_inits: set[str] = set()
    resize_f32_names: set[str] = set()

    def collect(graph) -> None:
        for node in graph.node:
            if node.op_type == "Resize":
                for idx in (1, 2):
                    if idx < len(node.input) and node.input[idx]:
                        resize_f32_names.add(node.input[idx])
            elif node.op_type == "LayerNormalization":
                for inp in node.input[1:]:
                    if inp:
                        f32_inits.add(inp)
            elif node.op_type == "If":
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        collect(attr.g)

    collect(model_proto.graph)
    rope_trig_outs = {
        out
        for node in model_proto.graph.node
        if "/rope_embeddings/" in node.name and node.op_type in ("Cos", "Sin")
        for out in node.output
    }
    fp32_ops = {"LayerNormalization", "Softmax", "GlobalAveragePool"}

    def convert(graph) -> None:
        for inp in graph.input:
            if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
                inp.type.tensor_type.elem_type = TensorProto.FLOAT16
        for out in graph.output:
            if out.type.tensor_type.elem_type == TensorProto.FLOAT:
                out.type.tensor_type.elem_type = TensorProto.FLOAT16
        graph.ClearField("value_info")
        for init in graph.initializer:
            if (
                init.data_type == TensorProto.FLOAT
                and init.name not in resize_f32_names
                and init.name not in f32_inits
                and "rope_embeddings" not in init.name
            ):
                arr = numpy_helper.to_array(init).astype(np.float16)
                init.CopyFrom(numpy_helper.from_array(arr, name=init.name))

        new_nodes = []
        cast_id = 0
        for node in graph.node:
            if "/rope_embeddings/" in node.name:
                if node.op_type == "Cast" and any(inp in rope_trig_outs for inp in node.input):
                    for attr in node.attribute:
                        if attr.name == "to" and attr.i == TensorProto.FLOAT:
                            attr.i = TensorProto.FLOAT16
                new_nodes.append(node)
                continue
            if node.op_type in fp32_ops:
                in0, out0 = node.input[0], node.output[0]
                in_f32 = f"{in0}__fp32_{cast_id}"
                out_f32 = f"{out0}__fp32_{cast_id}"
                cast_id += 1
                new_nodes.append(helper.make_node("Cast", [in0], [in_f32], to=TensorProto.FLOAT))
                node.input[0] = in_f32
                node.output[0] = out_f32
                new_nodes.append(node)
                new_nodes.append(helper.make_node("Cast", [out_f32], [out0], to=TensorProto.FLOAT16))
                continue
            if node.op_type == "Constant":
                if not any(out in resize_f32_names for out in node.output):
                    for attr in node.attribute:
                        if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                            arr = numpy_helper.to_array(attr.t).astype(np.float16)
                            attr.t.CopyFrom(numpy_helper.from_array(arr))
            elif node.op_type == "ConstantOfShape":
                for attr in node.attribute:
                    if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                        arr = numpy_helper.to_array(attr.t).astype(np.float16)
                        attr.t.CopyFrom(numpy_helper.from_array(arr))
            elif node.op_type == "Cast":
                if not any(out in resize_f32_names for out in node.output):
                    for attr in node.attribute:
                        if attr.name == "to" and attr.i == TensorProto.FLOAT:
                            attr.i = TensorProto.FLOAT16
            elif node.op_type == "If":
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        convert(attr.g)
            new_nodes.append(node)

        del graph.node[:]
        graph.node.extend(new_nodes)

    convert(model_proto.graph)


def export_ben3_trt_onnx(
    output_path: str | Path,
    *,
    comfy_root: str | Path = DEFAULT_COMFY_ROOT,
    ben3_weights: str | Path = DEFAULT_BEN3_WEIGHTS,
    export_python: str | Path = DEFAULT_EXPORT_PYTHON,
    static_size: int | None = None,
) -> Path:
    dest = Path(output_path)
    try:
        import onnx
    except ImportError:
        args = [
            "--ben3-trt-onnx",
            str(dest),
            "--comfy-root",
            str(comfy_root),
            "--ben3-weights",
            str(ben3_weights),
        ]
        if static_size is not None:
            args.extend(["--ben3-static-size", str(static_size)])
        _run_export_python(export_python, args, timeout=600)
        return dest

    with import_runtime(resolve_comfy_root(comfy_root) / "custom_nodes/ComfyUI-BEN3"):
        from ben3_runtime import DPTSegmentation, load_state_dict_file, normalize_state_dict_keys

    ben3_model = DPTSegmentation(num_outputs=3)
    ben_state = normalize_state_dict_keys(load_state_dict_file(Path(ben3_weights)), ben3_model.state_dict().keys())
    ben3_model.load_state_dict(ben_state, strict=True)
    ben3_model.encoder.config._attn_implementation = "eager"
    ben3_model.float().eval().requires_grad_(False)
    extractor = BEN3FeatureExtractor(ben3_model).eval()

    trace_size = static_size if static_size is not None else 512
    dynamic_axes = None if static_size is not None else {
        "pixels_norm": {2: "height", 3: "width"},
        "hyp_logits": {2: "height", 3: "width"},
        "dpt_feat_half": {2: "half_height", 3: "half_width"},
        "dpt_path1": {2: "quarter_height", 3: "quarter_width"},
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".exporting.onnx")
    os.close(fd)
    partial = Path(tmp_name)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                extractor,
                (torch.zeros((1, 3, trace_size, trace_size), dtype=torch.float32),),
                str(partial),
                input_names=["pixels_norm"],
                output_names=["hyp_logits", "aux_logits", "dpt_feat_half", "dpt_path1"],
                dynamic_axes=dynamic_axes,
                opset_version=20,
                dynamo=False,
                external_data=False,
            )
        model_proto = onnx.load(str(partial))
        _convert_ben3_onnx_to_mixed_fp16(model_proto)
        onnx.save(model_proto, str(partial))
        onnx.checker.check_model(str(partial))
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export OmniSAM standalone ONNX models.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--comfy-root", type=Path, default=DEFAULT_COMFY_ROOT)
    parser.add_argument("--ben3-weights", type=Path, default=DEFAULT_BEN3_WEIGHTS)
    parser.add_argument("--fusion-weights", type=Path, default=DEFAULT_FUSION_WEIGHTS)
    parser.add_argument("--unified-checkpoint", type=Path, default=None)
    parser.add_argument("--models", type=str, default="still,fg,video,fusion_head")
    parser.add_argument("--ben3-trt-onnx", type=Path, default=None)
    parser.add_argument("--ben3-static-size", type=int, default=None)
    args = parser.parse_args(argv)

    if args.ben3_trt_onnx is not None:
        out = export_ben3_trt_onnx(
            args.ben3_trt_onnx,
            comfy_root=args.comfy_root,
            ben3_weights=args.ben3_weights,
            static_size=args.ben3_static_size,
        )
        print(json.dumps({"path": str(out), "bytes": out.stat().st_size}))
        return

    selected = tuple(part.strip() for part in args.models.split(",") if part.strip())
    summary = export_all_onnx_models(
        args.output_dir,
        comfy_root=args.comfy_root,
        ben3_weights=args.ben3_weights,
        fusion_weights=args.fusion_weights,
        unified_checkpoint=args.unified_checkpoint,
        models=selected,
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
