import argparse
from math import isfinite
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from .matting.postprocess import BG_OPTIONS, composite_background, parse_background_color
from .pipeline import BUCKETS, OmniSAMPipeline
from .quant.packer import DEFAULT_UNIFIED_PATH, load_unified_checkpoint, pack_unified_checkpoint
from .types import AccelMode, MatteConfig, RouteMode, SegmentRequest, _bounded_float, select_best_device

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _read_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).float().div_(255)


def _read_input(path: Path, default_fps: float) -> tuple[torch.Tensor, float | None]:
    if path.is_dir():
        files = sorted(file for file in path.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise ValueError(f"No image frames found in {path}")
        frames = [_read_image(file) for file in files]
        if any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError("All images in a frame directory must have the same dimensions")
        return torch.stack(frames), default_fps
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return _read_image(path), None
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No video frames could be read from {path}")
    return torch.from_numpy(np.stack(frames)).float().div_(255), fps if fps > 0 else default_fps


def _pixels(frame: torch.Tensor) -> np.ndarray:
    return frame.mul(255).round().clamp(0, 255).byte().cpu().numpy()


def _write_video(path: Path, frames: torch.Tensor, fps: float) -> None:
    height, width = frames.shape[1:3]
    pad_y, pad_x = height % 2, width % 2
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width + pad_x, height + pad_y),
    )
    try:
        if not writer.isOpened():
            raise OSError(f"Could not open MP4 writer for {path}")
        for frame in frames:
            if frame.ndim == 3 and frame.shape[-1] == 4:
                frame = frame[..., :3] * frame[..., 3:]
            pixels = _pixels(frame)
            conversion = cv2.COLOR_GRAY2BGR if pixels.ndim == 2 else cv2.COLOR_RGB2BGR
            bgr = cv2.cvtColor(pixels, conversion)
            if pad_y or pad_x:
                bgr = cv2.copyMakeBorder(bgr, 0, pad_y, 0, pad_x, cv2.BORDER_REPLICATE)
            writer.write(bgr)
    finally:
        writer.release()


def _save_outputs(output, result, composite, fps, png_sequence) -> None:
    output.mkdir(parents=True, exist_ok=True)
    tensors = {"rgba": result.rgba, "alpha": result.alpha, "fg": result.fg_rgb, "composite": composite}
    if fps is None:
        for name, tensor in tensors.items():
            Image.fromarray(_pixels(tensor[0])).save(output / f"{name}.png")
        return
    for name in ("alpha", "composite"):
        _write_video(output / f"{name}.mp4", tensors[name], fps)
    if png_sequence:
        for name, tensor in tensors.items():
            directory = output / name
            directory.mkdir(exist_ok=True)
            for i, frame in enumerate(tensor):
                Image.fromarray(_pixels(frame)).save(directory / f"{i:06d}.png")


def _geometry(value, size):
    try:
        coords = tuple(float(item) for item in value.split(","))
    except ValueError:
        coords = ()
    if len(coords) != size or not all(isfinite(item) and item >= 0 for item in coords):
        raise argparse.ArgumentTypeError(
            "Expected x,y,label with nonnegative coordinates" if size == 3 else
            "Expected x0,y0,x1,y1 with nonnegative coordinates"
        )
    return coords


def _point(value):
    x, y, label = _geometry(value, 3)
    if label not in (0, 1):
        raise argparse.ArgumentTypeError("Point label must be 0 or 1")
    return x, y, int(label)


def _box(value):
    x0, y0, x1, y1 = _geometry(value, 4)
    if x0 >= x1 or y0 >= y1:
        raise argparse.ArgumentTypeError("Box must have positive area")
    return x0, y0, x1, y1


def _inference(args) -> None:
    frames, fps = _read_input(args.input, args.fps)
    if args.command == "remove-bg":
        pipeline = OmniSAMPipeline.from_unified(
            args.checkpoint, device=args.device, accel=args.accel, load_molmo=False,
            load_sam=args.mode == "sam_confirmed_bg",
        )
        result, composite = pipeline.remove_background_fast(
            frames, mode=args.mode, resolution=args.resolution, background=args.background,
            custom_color_hex=args.custom_color_hex, invert_mask=args.invert_mask, batch_size=args.batch_size,
            decontaminate_fg=args.decontaminate_fg, cut_threshold=args.cut_threshold,
            batch_is_video=args.batch_is_video, matte=args.matte,
        )
    else:
        from .router import choose_route

        height, width = frames.shape[-3:-1]
        if any(x >= width or y >= height for x, y, _ in args.point):
            raise ValueError("Points must be inside the source image")
        if any(x1 > width or y1 > height for _, _, x1, y1 in args.box):
            raise ValueError("Boxes must be inside the source image")
        req = SegmentRequest(
            image=frames if fps is None else None, frames=frames if fps is not None else None,
            prompt=args.prompt, negative_prompt=args.neg_prompt,
            reference_images=tuple(map(_read_image, args.ref)),
            negative_reference_images=tuple(map(_read_image, args.neg_ref)),
            roi_bucket_sizes=tuple(size for size in BUCKETS if size <= args.resolution),
            target_max_size=args.resolution,
            points=tuple(args.point), boxes=tuple(args.box),
            detection_threshold=args.detection_threshold, new_det_thresh=args.new_det_thresh,
            detect_interval=args.detect_interval, isolate_top=args.isolate_top, mask_threshold=args.mask_threshold,
            ref_priority=args.ref_priority, ref_presence_threshold=args.ref_presence_threshold,
            use_latent_fallback=args.latent_fallback, batch_is_video=args.batch_is_video,
            decontaminate_fg=args.decontaminate_fg, invert_mask=args.invert_mask, matte=args.matte,
        )
        route = choose_route(req) if args.route == "auto" else RouteMode(args.route)
        pipeline = OmniSAMPipeline.from_unified(
            args.checkpoint, device=args.device, accel=args.accel, load_molmo=route == RouteMode.FULL_SEMANTIC,
        )
        result = pipeline.segment(req, route_override=route, cut_threshold=args.cut_threshold)
        composite = composite_background(result.fg_rgb, result.alpha, args.background, args.custom_color_hex)
    _save_outputs(args.output, result, composite, fps, args.png_sequence)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train-fusion":
        from .train.train_fusion_head import main as train_main

        return train_main(argv[1:])
    if argv and argv[0] == "export-onnx":
        from .optimize.onnx_export import main as export_main

        return export_main(argv[1:])

    parser = argparse.ArgumentParser(prog="omnisam")
    commands = parser.add_subparsers(dest="command", required=True)
    bg = commands.add_parser("remove-bg", help="Remove the background from an image or clip")
    seg = commands.add_parser("segment", help="Segment an image or clip using prompts and references")
    matte_defaults = MatteConfig()
    for command in (bg, seg):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_UNIFIED_PATH)
        command.add_argument("--accel", choices=list(AccelMode), default=AccelMode.COMPILE)
        command.add_argument("--resolution", choices=BUCKETS, type=int, default=1024)
        command.add_argument("--device", default="auto")
        command.add_argument("--cut-threshold", type=float, default=0.45)
        command.add_argument("--fps", type=float, default=24, help="Frame-directory or fallback video frame rate")
        command.add_argument("--png-sequence", action="store_true")
        for flag, field_name, value_type in (
            ("alpha-min", "alpha_min", float), ("alpha-max", "alpha_max", float),
            ("alpha-gamma", "alpha_gamma", float), ("mask-grow", "mask_grow_px", int),
            ("edge-feather", "edge_feather_px", float), ("temporal-smooth", "temporal_smooth", float),
            ("temporal-motion-threshold", "temporal_motion_threshold", float),
            ("trimap-band", "trimap_band_px", int), ("decontaminate-strength", "decontaminate_strength", float),
        ):
            command.add_argument(f"--{flag}", dest=field_name, type=value_type, default=getattr(matte_defaults, field_name))
        command.add_argument("--background", choices=BG_OPTIONS, default="transparent" if command is bg else "black")
        command.add_argument("--custom-color-hex", default="#00FF00")
        command.add_argument("--invert-mask", action="store_true")
        command.add_argument("--decontaminate-fg", action=argparse.BooleanOptionalAction, default=True)
        command.add_argument("--batch-is-video", action=argparse.BooleanOptionalAction, default=True)
    bg.add_argument("--mode", choices=("ultra_fast_bg", "sam_confirmed_bg"), default="ultra_fast_bg")
    bg.add_argument("--batch-size", type=int, default=4)
    seg.add_argument("--prompt")
    seg.add_argument("--neg-prompt")
    seg.add_argument("--ref", action="append", type=Path, default=[])
    seg.add_argument("--neg-ref", action="append", type=Path, default=[])
    seg.add_argument("--route", choices=["auto", *RouteMode], default="auto")
    seg.add_argument("--detection-threshold", type=float, default=0.35)
    seg.add_argument("--new-det-thresh", type=float, default=0.45)
    seg.add_argument("--detect-interval", type=int, default=1)
    seg.add_argument("--isolate-top", action=argparse.BooleanOptionalAction, default=True)
    seg.add_argument("--mask-threshold", type=float, default=0.50)
    seg.add_argument("--ref-priority", type=float, default=0.80)
    seg.add_argument("--ref-presence-threshold", type=float, default=0.40)
    seg.add_argument("--latent-fallback", action=argparse.BooleanOptionalAction, default=True)
    seg.add_argument("--roi-pad-ratio", type=float, default=matte_defaults.roi_pad_ratio)
    seg.add_argument("--roi-feather", dest="roi_feather_px", type=int, default=matte_defaults.roi_feather_px)
    seg.add_argument("--point", action="append", type=_point, default=[])
    seg.add_argument("--box", action="append", type=_box, default=[])

    pack = commands.add_parser("pack", help="Pack the source model checkpoints")
    pack.add_argument("--output", type=Path, default=DEFAULT_UNIFIED_PATH)
    for name in ("molmo-donor", "platos-key", "sam31", "ben3", "alpha-fusion"):
        pack.add_argument(f"--{name}-path", type=Path)
    pack.add_argument("--fp8-per-row", action="store_true")
    pack.add_argument("--overwrite", action="store_true")
    trt = commands.add_parser("export-trt", help="Build the TensorRT alpha fusion engine")
    trt.add_argument("--checkpoint", type=Path, default=DEFAULT_UNIFIED_PATH)
    trt.add_argument("--device", default="auto")
    trt.add_argument("--cache-dir", type=Path)
    commands.add_parser("train-fusion", help="Train the alpha fusion head")
    commands.add_parser("export-onnx", help="Export the standalone ONNX models")
    commands.add_parser("bench", help="Run the OmniSAM GPU benchmark")
    args = parser.parse_args(argv)

    if args.command in ("remove-bg", "segment"):
        if not isfinite(args.fps) or args.fps <= 0:
            parser.error("--fps must be positive")
        try:
            args.matte = MatteConfig(**{name: getattr(args, name) for name in vars(args) if hasattr(matte_defaults, name)})
            parse_background_color(args.background, args.custom_color_hex)
            _bounded_float("cut_threshold", args.cut_threshold, 0.0, 1.0)
            _inference(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.command == "pack":
        paths = {key: value for key, value in vars(args).items() if key.endswith("_path") and value is not None}
        print(pack_unified_checkpoint(args.output, fp8_per_row=args.fp8_per_row, overwrite=args.overwrite, **paths))
    elif args.command == "export-trt":
        from .optimize.trt_export import build_alpha_fusion_trt_engine

        device = select_best_device(args.device)
        components = load_unified_checkpoint(
            args.checkpoint, device=device, load_molmo=False, load_sam=False, load_ben3=False,
        )
        options = {} if args.cache_dir is None else {"cache_dir": args.cache_dir}
        print(build_alpha_fusion_trt_engine(components.alpha_fusion, device=device, **options))
    elif args.command == "bench":
        from scripts.benchmark_omnisam import main as benchmark_main

        benchmark_main()


if __name__ == "__main__":
    main()
