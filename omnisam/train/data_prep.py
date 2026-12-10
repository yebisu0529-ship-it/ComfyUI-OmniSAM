import argparse
import hashlib
import io
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ..matting.color_decontam import estimate_foreground_rgb


ROOT = Path(__file__).resolve().parents[2]
SHARDS = (
    ("aim", "AIM-500/data/test-00000-of-00001.parquet", 100),
    ("p3m_np", "P3M-10K/data/P3M_500_NP-00000-of-00001.parquet", 80),
    ("p3m_train", "P3M-10K/data/train-00000-of-00011.parquet", 0),
    ("am2k", "am2k-rgba/data/train-00000-of-00018.parquet", 20),
)


def decode(cell: dict, mode: str) -> Image.Image:
    with Image.open(io.BytesIO(cell["bytes"])) as image:
        return image.convert(mode)


def background_crop(rgb: np.ndarray, alpha: np.ndarray) -> Image.Image | None:
    integral = cv2.integral((alpha != 0).astype(np.uint8))
    for size in (256, 128, 64):
        if size > min(alpha.shape):
            continue
        foreground = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
        positions = np.argwhere(foreground[::16, ::16] == 0)
        if len(positions):
            y, x = positions[len(positions) // 2] * 16
            return Image.fromarray(rgb[y:y + size, x:x + size])
    return None


def prepare_row(source: str, index: int, row: dict, val_count: int, destination: Path) -> dict:
    rgb = decode(row["image"], "RGB")
    alpha = decode(row["mask"], "L")
    if rgb.size != alpha.size:
        raise ValueError(f"{source} row {index} has mismatched image and mask sizes: {rgb.size}, {alpha.size}")
    scale = min(1, 1024 / max(rgb.size))
    size = tuple(max(1, round(length * scale)) for length in rgb.size)
    rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    alpha = alpha.resize(size, Image.Resampling.BILINEAR)
    rgb_array = np.array(rgb)
    alpha_array = np.array(alpha)
    if row.get("rgba"):
        rgba = decode(row["rgba"], "RGBA")
        straight = rgba.resize(size, Image.Resampling.LANCZOS).convert("RGB")
    else:
        with torch.inference_mode():
            rgb_tensor = torch.from_numpy(rgb_array).permute(2, 0, 1)[None].float() / 255
            alpha_tensor = torch.from_numpy(alpha_array)[None, None].float() / 255
            fg = estimate_foreground_rgb(rgb_tensor, alpha_tensor)[0].permute(1, 2, 0)
            straight = Image.fromarray((fg * 255).round().byte().numpy())
    split = "val" if index < val_count else "train"
    sample = f"{source}_{index:05d}"
    prefix = destination / split / sample
    for name, image in (("rgb", rgb), ("alpha", alpha), ("fg", straight)):
        image.save(prefix.with_name(f"{sample}_{name}.png"), compress_level=2)
    background = background_crop(rgb_array, alpha_array)
    if background is not None:
        background.save(prefix.with_name(f"{sample}_bg.png"), compress_level=2)
    return {
        "id": sample, "split": split, "source": source, "size": list(size),
        "source_id": row.get("image_name", row.get("id", row["image"].get("path"))),
        "category": row.get("category"), "has_background": background is not None,
        "digest": hashlib.sha256(rgb.tobytes() + alpha.tobytes()).hexdigest(),
    }


def prepare(raw: Path, destination: Path, workers: int) -> None:
    if os.name == "nt":
        # Polars 1.43.1 can reject SSE3 by name in its Windows feature lookup.
        os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
    import polars as pl

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for split in ("train", "val"):
        (destination / split).mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    samples = []
    for source, filename, val_count in SHARDS:
        free = shutil.disk_usage(destination).free
        if free < 25 * 10**9:
            raise RuntimeError(f"Insufficient disk space before extracting {source}: {free / 10**9:.2f} GB")
        table = pl.read_parquet(raw / filename)
        if source == "aim":
            table = table.sort("image_name", maintain_order=True)
        print(f"Extracting {len(table)} {source} rows", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(table), 16):
                results = pool.map(
                    lambda item: prepare_row(source, start + item[0], item[1], val_count, destination),
                    enumerate(table.slice(start, 16).iter_rows(named=True)),
                )
                samples.extend(results)
                if shutil.disk_usage(destination).free < 21 * 10**9:
                    raise RuntimeError("Disk space reached the preparation floor")
        del table

    val_digests = {sample["digest"] for sample in samples if sample["split"] == "val"}
    accepted = [sample for sample in samples if sample["split"] == "val" or sample["digest"] not in val_digests]
    counts = {split: sum(sample["split"] == split for sample in accepted) for split in ("train", "val")}
    if counts["val"] != 200 or not counts["train"]:
        raise ValueError(f"Unexpected split counts: {counts}")
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"counts": counts, "samples": accepted}, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"{counts} | {shutil.disk_usage(destination).free / 10**9:.2f} GB free", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw_parquet")
    parser.add_argument("--destination", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.raw, args.destination, args.workers)


if __name__ == "__main__":
    main()
