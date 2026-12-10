import hashlib
import inspect
import os
from pathlib import Path
import tempfile
import warnings

import numpy as np
from safetensors.torch import save_file
import torch
from torch import Tensor

from ..matting.alpha_fusion_net import OmniAlphaFusionHead
from ..types import BEN3Output, cuda_device_guard, select_best_device
from .compile_runner import BEN3FeatureExtractor
from .onnx_export import IMAGENET_MEAN, IMAGENET_STD, _convert_ben3_onnx_to_mixed_fp16, export_ben3_trt_onnx

DEFAULT_TRT_CACHE_DIR = Path(
    os.environ.get("OMNISAM_TRT_CACHE_DIR")
    or (Path(os.environ["OMNISAM_CACHE_DIR"]) / "trt" if os.environ.get("OMNISAM_CACHE_DIR") else None)
    or Path(__file__).resolve().parents[2] / "cache/trt"
).expanduser()
FUSION_TRT_ARCH_TAG = "v2_bn_aspp"
_TRT_LOGGER = None


def _code_digest(*objs, include_transformers: bool = False) -> str:
    digest = hashlib.sha256()
    digest.update(torch.__version__.encode("utf-8"))
    if include_transformers:
        import transformers

        digest.update(transformers.__version__.encode("utf-8"))
    for obj in objs:
        digest.update(inspect.getsource(obj).encode("utf-8"))
    return digest.hexdigest()[:8]


def _validate_input_shape(engine, name: str, shape: tuple[int, ...]) -> None:
    if engine.num_optimization_profiles > 0:
        lo, _opt, hi = engine.get_tensor_profile_shape(name, 0)
        lo_t, hi_t = tuple(lo), tuple(hi)
        if len(shape) != len(lo_t) or any(d < mn or d > mx for d, mn, mx in zip(shape, lo_t, hi_t)):
            raise ValueError(f"Input {name!r} shape {shape} is outside TensorRT profile range {lo_t}..{hi_t}")
    else:
        expected = tuple(engine.get_tensor_shape(name))
        if shape != expected:
            raise ValueError(f"Input {name!r} shape {shape} does not match static TensorRT shape {expected}")


def _get_trt_logger(trt):
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER


def _state_dict_sha256(state_dict: dict[str, Tensor], *, tag: str = "") -> str:
    digest = hashlib.sha256()
    if tag:
        digest.update(tag.encode("utf-8"))
    for key in sorted(state_dict):
        digest.update(key.encode("utf-8"))
        tensor = state_dict[key].detach().to(device="cpu")
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float16)
        arr = tensor.contiguous().numpy()
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _folded_fusion_state(model_or_state_dict: OmniAlphaFusionHead | dict[str, Tensor]) -> dict[str, Tensor]:
    if isinstance(model_or_state_dict, OmniAlphaFusionHead):
        if not any(isinstance(module, torch.nn.BatchNorm2d) for module in model_or_state_dict.modules()):
            return model_or_state_dict.state_dict()
        raw_state = model_or_state_dict.state_dict()
    elif any(key.endswith(".running_mean") for key in model_or_state_dict):
        raw_state = model_or_state_dict
    else:
        return model_or_state_dict

    # Fold Conv+BN on a detached FP32 CPU copy so BN statistics keep full precision.
    fp32_state = {
        key: tensor.detach().to(device="cpu", dtype=torch.float32 if tensor.is_floating_point() else tensor.dtype)
        for key, tensor in raw_state.items()
    }
    cpu_model = OmniAlphaFusionHead()
    cpu_model.load_state_dict(fp32_state, strict=True)
    return cpu_model.eval().fold_bn_eval().state_dict()


def _engine_cache_path(
    cache_dir: Path,
    device: torch.device,
    state_hash: str,
    min_size: int,
    opt_size: int,
    max_size: int,
    trt_version: str,
    *,
    prefix: str = f"alpha_fusion_{FUSION_TRT_ARCH_TAG}",
) -> Path:
    major, minor = torch.cuda.get_device_capability(device)
    tag = f"{prefix}_sm{major}{minor}_trt{trt_version}_{min_size}_{opt_size}_{max_size}_{state_hash[:12]}.engine"
    return cache_dir / tag


class _TRTFusionBuilder:
    """Direct TensorRT 11.2 pure-FP16 INetworkDefinition builder for BN-folded OmniAlphaFusionHead v2."""

    def __init__(self, trt, net, state: dict[str, Tensor]):
        self.trt = trt
        self.net = net
        self.state = state
        self._keep: list[np.ndarray] = []

    def _const(self, array: np.ndarray, shape: tuple[int, ...] | None = None):
        arr = np.ascontiguousarray(array)
        self._keep.append(arr)
        dims = shape if shape is not None else arr.shape
        return self.net.add_constant(dims, self.trt.Weights(arr)).get_output(0)

    def _conv(self, x, prefix: str, stride: int = 1, dilation: int = 1):
        w = self.state[f"{prefix}.weight"].detach().to("cpu", torch.float16).contiguous().numpy()
        b = self.state[f"{prefix}.bias"].detach().to("cpu", torch.float16).contiguous().numpy()
        self._keep.extend([w, b])
        out_ch, _, kh, kw = w.shape
        layer = self.net.add_convolution_nd(x, out_ch, (kh, kw), self.trt.Weights(w), self.trt.Weights(b))
        layer.stride_nd = (stride, stride)
        layer.dilation_nd = (dilation, dilation)
        layer.padding_nd = (dilation * (kh // 2), dilation * (kw // 2))
        return layer.get_output(0)

    def _silu(self, x):
        sig = self.net.add_activation(x, self.trt.ActivationType.SIGMOID).get_output(0)
        return self.net.add_elementwise(x, sig, self.trt.ElementWiseOperation.PROD).get_output(0)

    def _projection(self, x, prefix: str, stride: int = 1, dilation: int = 1):
        return self._silu(self._conv(x, f"{prefix}.0", stride=stride, dilation=dilation))

    def _mid_resblock(self, x, prefix: str):
        h = self._projection(x, f"{prefix}.expand", stride=1)
        h = self._conv(h, f"{prefix}.contract.0", stride=1)
        s = self.net.add_elementwise(x, h, self.trt.ElementWiseOperation.SUM).get_output(0)
        return self._silu(s)

    def _light_resblock(self, x, prefix: str):
        return self._mid_resblock(x, prefix)

    def _multiscale_context(self, x, prefix: str):
        pointwise = self._projection(x, f"{prefix}.pointwise", stride=1, dilation=1)
        dilated_near = self._projection(x, f"{prefix}.dilated_near", stride=1, dilation=2)
        dilated_far = self._projection(x, f"{prefix}.dilated_far", stride=1, dilation=4)
        fused = self._conv(self._concat_c([pointwise, dilated_near, dilated_far]), f"{prefix}.fuse.0", stride=1)
        s = self.net.add_elementwise(x, fused, self.trt.ElementWiseOperation.SUM).get_output(0)
        return self._silu(s)

    def _shape(self, x):
        return self.net.add_shape(x).get_output(0)

    def _slice_1d(self, vec, start: int, length: int):
        return self.net.add_slice(vec, (start,), (length,), (1,)).get_output(0)

    def _resize_to(self, src, ref_tensor):
        nc = self._slice_1d(self._shape(src), 0, 2)
        hw = self._slice_1d(self._shape(ref_tensor), 2, 2)
        cat = self.net.add_concatenation([nc, hw])
        cat.axis = 0
        resize = self.net.add_resize(src)
        resize.resize_mode = self.trt.InterpolationMode.LINEAR
        resize.coordinate_transformation = self.trt.ResizeCoordinateTransformation.HALF_PIXEL
        resize.set_input(1, cat.get_output(0))
        return resize.get_output(0)

    def _slice_channels(self, x, start_c: int, count_c: int):
        hw = self._slice_1d(self._shape(x), 2, 2)
        nc = self._const(np.array([1, count_c], dtype=np.int64))
        cat = self.net.add_concatenation([nc, hw])
        cat.axis = 0
        sl = self.net.add_slice(x, (0, start_c, 0, 0), (1, count_c, 1, 1), (1, 1, 1, 1))
        sl.set_input(2, cat.get_output(0))
        return sl.get_output(0)

    def _concat_c(self, tensors: list):
        layer = self.net.add_concatenation(tensors)
        layer.axis = 1
        return layer.get_output(0)

    def _conv_gru(self, x, h):
        gates_in = self._concat_c([x, h])
        gates = self.net.add_activation(self._conv(gates_in, "gru.gates"), self.trt.ActivationType.SIGMOID).get_output(0)
        update = self._slice_channels(gates, 0, 128)
        reset = self._slice_channels(gates, 128, 128)
        rh = self.net.add_elementwise(reset, h, self.trt.ElementWiseOperation.PROD).get_output(0)
        cand = self.net.add_activation(
            self._conv(self._concat_c([x, rh]), "gru.candidate"),
            self.trt.ActivationType.TANH,
        ).get_output(0)
        one_h = self._const(np.array([[[[1.0]]]], dtype=np.float16))
        one_minus_u = self.net.add_elementwise(one_h, update, self.trt.ElementWiseOperation.SUB).get_output(0)
        term1 = self.net.add_elementwise(one_minus_u, h, self.trt.ElementWiseOperation.PROD).get_output(0)
        term2 = self.net.add_elementwise(update, cand, self.trt.ElementWiseOperation.PROD).get_output(0)
        return self.net.add_elementwise(term1, term2, self.trt.ElementWiseOperation.SUM).get_output(0)

    def build(self):
        trt = self.trt
        x_spatial = self.net.add_input("x_spatial", trt.DataType.HALF, (1, 15, -1, -1))
        ben3_half = self.net.add_input("ben3_feat_half", trt.DataType.HALF, (1, 64, -1, -1))
        ben3_path1 = self.net.add_input("ben3_path1", trt.DataType.HALF, (1, 256, -1, -1))
        h_prev = self.net.add_input("h_prev", trt.DataType.HALF, (1, 128, -1, -1))

        enc_1 = self._light_resblock(self._projection(x_spatial, "enc_1.0", stride=1), "enc_1.1")
        down_2 = self._resize_to(self._projection(enc_1, "down_2", stride=2), ben3_half)
        enc_2 = self._mid_resblock(
            self._mid_resblock(self._projection(self._concat_c([down_2, ben3_half]), "enc_2.0"), "enc_2.1"),
            "enc_2.2",
        )
        down_4 = self._resize_to(self._projection(enc_2, "down_4", stride=2), ben3_path1)
        path_proj = self._projection(ben3_path1, "path_proj", stride=1)
        enc_4 = self._mid_resblock(
            self._mid_resblock(self._projection(self._concat_c([down_4, path_proj]), "enc_4.0"), "enc_4.1"),
            "enc_4.2",
        )

        valid_full = self._slice_channels(x_spatial, 11, 1)
        valid_q = self._resize_to(valid_full, ben3_path1)
        h_masked = self.net.add_elementwise(h_prev, valid_q, trt.ElementWiseOperation.PROD).get_output(0)
        h_next = self._conv_gru(enc_4, h_masked)

        enc_4 = self._projection(self._concat_c([enc_4, h_next]), "state_proj", stride=1)
        enc_8 = self._multiscale_context(
            self._mid_resblock(self._projection(enc_4, "enc_8.0", stride=2), "enc_8.1"),
            "enc_8.2",
        )
        dec_4 = self._mid_resblock(
            self._mid_resblock(
                self._projection(self._concat_c([self._resize_to(enc_8, ben3_path1), enc_4]), "dec_4.0"),
                "dec_4.1",
            ),
            "dec_4.2",
        )
        dec_2 = self._mid_resblock(
            self._projection(self._concat_c([self._resize_to(dec_4, ben3_half), enc_2]), "dec_2.0"),
            "dec_2.1",
        )
        dec_1 = self._light_resblock(
            self._projection(self._concat_c([self._resize_to(dec_2, enc_1), enc_1]), "dec_1.0"),
            "dec_1.1",
        )

        # Keep final logit residual and foreground color synthesis in FP32 to prevent banding.
        base = self.net.add_cast(self._slice_channels(x_spatial, 9, 1), trt.DataType.FLOAT).get_output(0)
        c_lo = self._const(np.array([[[[1e-3]]]], dtype=np.float32))
        c_hi = self._const(np.array([[[[1.0 - 1e-3]]]], dtype=np.float32))
        c_zero = self._const(np.array([[[[0.0]]]], dtype=np.float32))
        c_one = self._const(np.array([[[[1.0]]]], dtype=np.float32))

        base_clamped = self.net.add_elementwise(
            self.net.add_elementwise(base, c_lo, trt.ElementWiseOperation.MAX).get_output(0),
            c_hi,
            trt.ElementWiseOperation.MIN,
        ).get_output(0)
        one_minus_bc = self.net.add_elementwise(c_one, base_clamped, trt.ElementWiseOperation.SUB).get_output(0)
        odds = self.net.add_elementwise(base_clamped, one_minus_bc, trt.ElementWiseOperation.DIV).get_output(0)
        base_logit = self.net.add_unary(odds, trt.UnaryOperation.LOG).get_output(0)

        delta_alpha = self.net.add_cast(self._conv(dec_1, "delta_alpha_head"), trt.DataType.FLOAT).get_output(0)
        shifted = self.net.add_activation(
            self.net.add_elementwise(base_logit, delta_alpha, trt.ElementWiseOperation.SUM).get_output(0),
            trt.ActivationType.SIGMOID,
        ).get_output(0)
        base_sig = self.net.add_activation(base_logit, trt.ActivationType.SIGMOID).get_output(0)
        diff = self.net.add_elementwise(shifted, base_sig, trt.ElementWiseOperation.SUB).get_output(0)
        alpha_raw = self.net.add_elementwise(base, diff, trt.ElementWiseOperation.SUM).get_output(0)
        alpha = self.net.add_elementwise(
            self.net.add_elementwise(alpha_raw, c_zero, trt.ElementWiseOperation.MAX).get_output(0),
            c_one,
            trt.ElementWiseOperation.MIN,
        ).get_output(0)

        rgb = self.net.add_cast(self._slice_channels(x_spatial, 0, 3), trt.DataType.FLOAT).get_output(0)
        fg_delta = self.net.add_activation(
            self.net.add_cast(self._conv(dec_1, "fg_delta_head"), trt.DataType.FLOAT).get_output(0),
            trt.ActivationType.TANH,
        ).get_output(0)
        inv_alpha = self.net.add_elementwise(c_one, alpha, trt.ElementWiseOperation.SUB).get_output(0)
        fg_shift = self.net.add_elementwise(inv_alpha, fg_delta, trt.ElementWiseOperation.PROD).get_output(0)
        fg_raw = self.net.add_elementwise(rgb, fg_shift, trt.ElementWiseOperation.SUM).get_output(0)
        fg_rgb = self.net.add_elementwise(
            self.net.add_elementwise(fg_raw, c_zero, trt.ElementWiseOperation.MAX).get_output(0),
            c_one,
            trt.ElementWiseOperation.MIN,
        ).get_output(0)

        alpha.name = "alpha"
        fg_rgb.name = "fg_rgb"
        h_next.name = "h_next"
        self.net.mark_output(alpha)
        self.net.mark_output(fg_rgb)
        self.net.mark_output(h_next)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def build_alpha_fusion_trt_engine(
    model_or_state_dict: OmniAlphaFusionHead | dict[str, Tensor],
    *,
    cache_dir: str | Path = DEFAULT_TRT_CACHE_DIR,
    device: str | torch.device = "auto",
    min_size: int = 512,
    opt_size: int = 768,
    max_size: int = 1024,
    force_rebuild: bool = False,
) -> Path:
    import tensorrt as trt

    target_device = select_best_device(str(device))
    with cuda_device_guard(target_device):
        if target_device.type != "cuda":
            raise RuntimeError("TensorRT engine build requires a CUDA device")

        state = _folded_fusion_state(model_or_state_dict)
        fusion_tag = f"{FUSION_TRT_ARCH_TAG}_{_code_digest(_TRTFusionBuilder)}"
        state_hash = _state_dict_sha256(state, tag=fusion_tag)
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        engine_path = _engine_cache_path(
            cache_root, target_device, state_hash, min_size, opt_size, max_size, trt.__version__
        )
        if engine_path.is_file() and not force_rebuild:
            return engine_path

        logger = _get_trt_logger(trt)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        graph_builder = _TRTFusionBuilder(trt, network, state)
        graph_builder.build()

        config = builder.create_builder_config()
        profile = builder.create_optimization_profile()
        profile.set_shape("x_spatial", (1, 15, min_size, min_size), (1, 15, opt_size, opt_size), (1, 15, max_size, max_size))
        profile.set_shape(
            "ben3_feat_half",
            (1, 64, min_size // 2, min_size // 2),
            (1, 64, opt_size // 2, opt_size // 2),
            (1, 64, max_size // 2, max_size // 2),
        )
        profile.set_shape(
            "ben3_path1",
            (1, 256, min_size // 4, min_size // 4),
            (1, 256, opt_size // 4, opt_size // 4),
            (1, 256, max_size // 4, max_size // 4),
        )
        profile.set_shape(
            "h_prev",
            (1, 128, min_size // 4, min_size // 4),
            (1, 128, opt_size // 4, opt_size // 4),
            (1, 128, max_size // 4, max_size // 4),
        )
        config.add_optimization_profile(profile)

        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT 11.2 failed to build serialized engine for OmniAlphaFusionHead")

        _atomic_write_bytes(engine_path, bytes(plan))
        return engine_path


class TRTAlphaFusionRunner:
    """TensorRT 11.2 FP16 stream runner for the alpha fusion head."""

    def __init__(self, engine_path: str | Path, *, device: str | torch.device = "auto"):
        import tensorrt as trt

        self.device = select_best_device(str(device))
        with cuda_device_guard(self.device):
            if self.device.type != "cuda":
                raise RuntimeError("TRTAlphaFusionRunner requires a CUDA device")
            self.engine_path = Path(engine_path)
            self._logger = _get_trt_logger(trt)
            self._runtime = trt.Runtime(self._logger)
            self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if self._engine is None:
                raise RuntimeError(f"Failed to deserialize TensorRT engine from {self.engine_path}")
            self._context = self._engine.create_execution_context()
            self._stream = torch.cuda.Stream(device=self.device)

    @torch.inference_mode()
    def __call__(
        self,
        x_spatial: Tensor,
        ben3_feat_half: Tensor,
        ben3_path1: Tensor,
        h_prev: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with cuda_device_guard(self.device):
            if x_spatial.ndim != 4 or x_spatial.shape[0] != 1:
                raise ValueError("TRTAlphaFusionRunner expects BCHW input with batch size 1")
            h, w = x_spatial.shape[-2:]
            h4, w4 = ben3_path1.shape[-2:]
            if h % 4 or w % 4 or ben3_feat_half.shape != (1, 64, h // 2, w // 2) or ben3_path1.shape != (1, 256, h // 4, w // 4):
                raise ValueError("Mismatch among fusion spatial/feature input shapes")
            h_prev_shape = (1, 128, h4, w4)
            if h_prev is not None and h_prev.shape != h_prev_shape:
                raise ValueError(f"Expected h_prev shape {h_prev_shape}, got {tuple(h_prev.shape)}")

            input_shapes = {
                "x_spatial": (1, 15, h, w),
                "ben3_feat_half": tuple(ben3_feat_half.shape),
                "ben3_path1": tuple(ben3_path1.shape),
                "h_prev": h_prev_shape,
            }
            ctx = self._context
            for name, shape in input_shapes.items():
                _validate_input_shape(self._engine, name, shape)
                if not ctx.set_input_shape(name, shape):
                    raise ValueError(f"TensorRT rejected input shape {shape} for {name!r}")

            alpha_shape = tuple(ctx.get_tensor_shape("alpha"))
            fg_shape = tuple(ctx.get_tensor_shape("fg_rgb"))
            h_shape = tuple(ctx.get_tensor_shape("h_next"))
            if alpha_shape != (1, 1, h, w) or fg_shape != (1, 3, h, w) or h_shape != h_prev_shape:
                raise ValueError(f"Unexpected TensorRT inferred output shapes: {alpha_shape}, {fg_shape}, {h_shape}")

            x_fp16 = x_spatial.to(device=self.device, dtype=torch.float16).contiguous()
            half_fp16 = ben3_feat_half.to(device=self.device, dtype=torch.float16).contiguous()
            path_fp16 = ben3_path1.to(device=self.device, dtype=torch.float16).contiguous()
            if h_prev is None:
                h_fp16 = torch.zeros(h_prev_shape, device=self.device, dtype=torch.float16)
            else:
                h_fp16 = h_prev.to(device=self.device, dtype=torch.float16).contiguous()

            alpha = torch.empty(alpha_shape, device=self.device, dtype=torch.float32)
            fg_rgb = torch.empty(fg_shape, device=self.device, dtype=torch.float32)
            h_next = torch.empty(h_shape, device=self.device, dtype=torch.float16)

            ctx.set_tensor_address("x_spatial", x_fp16.data_ptr())
            ctx.set_tensor_address("ben3_feat_half", half_fp16.data_ptr())
            ctx.set_tensor_address("ben3_path1", path_fp16.data_ptr())
            ctx.set_tensor_address("h_prev", h_fp16.data_ptr())
            ctx.set_tensor_address("alpha", alpha.data_ptr())
            ctx.set_tensor_address("fg_rgb", fg_rgb.data_ptr())
            ctx.set_tensor_address("h_next", h_next.data_ptr())

            caller_stream = torch.cuda.current_stream(self.device)
            self._stream.wait_stream(caller_stream)
            ok = ctx.execute_async_v3(self._stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 returned False")
            caller_stream.wait_stream(self._stream)
            return alpha, fg_rgb, h_next


def load_or_fallback_trt_fusion(
    model: OmniAlphaFusionHead,
    *,
    device: str | torch.device = "auto",
    cache_dir: str | Path = DEFAULT_TRT_CACHE_DIR,
    enable_trt: bool = True,
    min_size: int = 512,
    opt_size: int = 768,
    max_size: int = 1024,
):
    if enable_trt:
        try:
            engine = build_alpha_fusion_trt_engine(
                model,
                cache_dir=cache_dir,
                device=device,
                min_size=min_size,
                opt_size=opt_size,
                max_size=max_size,
            )
            return TRTAlphaFusionRunner(engine, device=device), "tensorrt"
        except Exception as exc:
            warnings.warn(f"TensorRT unavailable or failed, falling back to PyTorch eager: {exc}", RuntimeWarning)
    return model, "eager"


def build_ben3_trt_engine(
    ben3_or_model,
    *,
    cache_dir: str | Path = DEFAULT_TRT_CACHE_DIR,
    device: str | torch.device = "auto",
    min_size: int = 512,
    opt_size: int = 1024,
    max_size: int = 1024,
    force_rebuild: bool = False,
) -> Path:
    import tensorrt as trt

    dpt_model = getattr(ben3_or_model, "model", ben3_or_model)
    if not (hasattr(dpt_model, "extract_intermediate_features") and hasattr(dpt_model, "seg_head")):
        raise TypeError("Expected a BEN3Backend or DPTSegmentation module")

    target_device = select_best_device(str(device))
    with cuda_device_guard(target_device):
        if target_device.type != "cuda":
            raise RuntimeError("TensorRT BEN3 engine build requires a CUDA device")

        state = dpt_model.state_dict()
        ben3_tag = (
            f"ben3_mixed_fp16_{_code_digest(BEN3FeatureExtractor, _convert_ben3_onnx_to_mixed_fp16, export_ben3_trt_onnx, include_transformers=True)}"
        )
        state_hash = _state_dict_sha256(state, tag=ben3_tag)
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        engine_path = _engine_cache_path(
            cache_root,
            target_device,
            state_hash,
            min_size,
            opt_size,
            max_size,
            trt.__version__,
            prefix="ben3_fp16",
        )
        if engine_path.is_file() and not force_rebuild:
            return engine_path

        with tempfile.TemporaryDirectory(dir=cache_root, prefix=".ben3_trt_build_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_weights = tmp_root / "ben3_state.safetensors"
            tmp_onnx = tmp_root / "ben3_mixed_fp16.onnx"
            save_file(
                {k: v.detach().to(device="cpu").contiguous() for k, v in state.items()},
                str(tmp_weights),
            )
            static_size = opt_size if min_size == opt_size == max_size else None
            export_ben3_trt_onnx(tmp_onnx, ben3_weights=tmp_weights, static_size=static_size)

            logger = _get_trt_logger(trt)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(tmp_onnx)):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError(f"TensorRT ONNX parse failed for BEN3FeatureExtractor: {errors}")

            config = builder.create_builder_config()
            if static_size is None:
                profile = builder.create_optimization_profile()
                profile.set_shape(
                    "pixels_norm",
                    (1, 3, min_size, min_size),
                    (1, 3, opt_size, opt_size),
                    (1, 3, max_size, max_size),
                )
                config.add_optimization_profile(profile)

            plan = builder.build_serialized_network(network, config)
            if plan is None:
                raise RuntimeError("TensorRT 11.2 failed to build serialized engine for BEN3FeatureExtractor")

            _atomic_write_bytes(engine_path, bytes(plan))
        return engine_path


class TRTBEN3Runner:
    """TensorRT 11.2 FP16 stream runner for BEN3FeatureExtractor."""

    def __init__(self, engine_path: str | Path, *, device: str | torch.device = "auto"):
        import tensorrt as trt

        self.device = select_best_device(str(device))
        with cuda_device_guard(self.device):
            if self.device.type != "cuda":
                raise RuntimeError("TRTBEN3Runner requires a CUDA device")
            self.engine_path = Path(engine_path)
            self._logger = _get_trt_logger(trt)
            self._runtime = trt.Runtime(self._logger)
            self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if self._engine is None:
                raise RuntimeError(f"Failed to deserialize TensorRT BEN3 engine from {self.engine_path}")
            self._context = self._engine.create_execution_context()
            self._stream = torch.cuda.Stream(device=self.device)
            self.mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self.std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self._last_shape: tuple[int, ...] | None = None

    @torch.inference_mode()
    def __call__(self, images_b3hw: Tensor, *, normalized: bool = False) -> BEN3Output:
        with cuda_device_guard(self.device):
            if images_b3hw.ndim != 4 or images_b3hw.shape[1] != 3:
                raise ValueError("Expected BCHW RGB images")
            if images_b3hw.shape[0] != 1:
                raise ValueError("TRTBEN3Runner expects batch size 1")
            if any(size < 16 or size % 16 for size in images_b3hw.shape[-2:]):
                raise ValueError("BEN3 height and width must be positive multiples of 16")

            shape = tuple(images_b3hw.shape)
            _validate_input_shape(self._engine, "pixels_norm", shape)

            images = images_b3hw.to(device=self.device, dtype=torch.float32)
            if not normalized:
                images = (images - self.mean) / self.std
            px_fp16 = images.to(dtype=torch.float16).contiguous()

            ctx = self._context
            if shape != self._last_shape:
                if not ctx.set_input_shape("pixels_norm", shape):
                    raise ValueError(f"TensorRT rejected BEN3 input shape {shape}")
                self._last_shape = shape

            hyp_logits = torch.empty(tuple(ctx.get_tensor_shape("hyp_logits")), device=self.device, dtype=torch.float16)
            aux_logits = torch.empty(tuple(ctx.get_tensor_shape("aux_logits")), device=self.device, dtype=torch.float16)
            dpt_feat_half = torch.empty(
                tuple(ctx.get_tensor_shape("dpt_feat_half")), device=self.device, dtype=torch.float16
            )
            dpt_path1 = torch.empty(tuple(ctx.get_tensor_shape("dpt_path1")), device=self.device, dtype=torch.float16)

            ctx.set_tensor_address("pixels_norm", px_fp16.data_ptr())
            ctx.set_tensor_address("hyp_logits", hyp_logits.data_ptr())
            ctx.set_tensor_address("aux_logits", aux_logits.data_ptr())
            ctx.set_tensor_address("dpt_feat_half", dpt_feat_half.data_ptr())
            ctx.set_tensor_address("dpt_path1", dpt_path1.data_ptr())

            caller_stream = torch.cuda.current_stream(self.device)
            self._stream.wait_stream(caller_stream)
            ok = ctx.execute_async_v3(self._stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT BEN3 execute_async_v3 returned False")
            caller_stream.wait_stream(self._stream)
            return BEN3Output(hyp_logits, aux_logits, dpt_feat_half, dpt_path1)


def load_or_fallback_trt_ben3(
    ben3,
    *,
    device: str | torch.device = "auto",
    cache_dir: str | Path = DEFAULT_TRT_CACHE_DIR,
    enable_trt: bool = True,
    min_size: int = 512,
    opt_size: int = 1024,
    max_size: int = 1024,
):
    if enable_trt:
        try:
            engine = build_ben3_trt_engine(
                ben3,
                cache_dir=cache_dir,
                device=device,
                min_size=min_size,
                opt_size=opt_size,
                max_size=max_size,
            )
            return TRTBEN3Runner(engine, device=device), "tensorrt"
        except Exception as exc:
            warnings.warn(f"TensorRT BEN3 unavailable or failed, falling back to PyTorch eager: {exc}", RuntimeWarning)
    return ben3, "eager"
