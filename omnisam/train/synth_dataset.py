import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image, dtype=np.float32) / 255


def resize(image: np.ndarray, size: int) -> np.ndarray:
    interpolation = cv2.INTER_AREA if size < min(image.shape[:2]) else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interpolation)


def premultiply(fg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.concatenate((fg * alpha[..., None], alpha[..., None]), axis=2)


def straight_rgb(layer: np.ndarray) -> np.ndarray:
    return np.clip(layer[..., :3] / np.maximum(layer[..., 3:], 1e-6), 0, 1)


def pose(size: int, scale: float, angle: float, x: float, y: float) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float32)
    matrix[:2] = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2), angle, scale)
    matrix[:2, 2] += (x, y)
    return matrix


def warp(image: np.ndarray, matrix: np.ndarray, size: int, border: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    return cv2.warpAffine(image, matrix[:2], (size, size), flags=cv2.INTER_LINEAR, borderMode=border)


def coarse_parameters(rng: np.random.Generator) -> tuple[float, int, int, float]:
    threshold = rng.uniform(0.28, 0.7)
    radius = int(rng.integers(-9, 10))
    resolution = int(rng.integers(48, 130))
    leak = rng.uniform(0.25, 0.8) if rng.random() < 0.25 else 0.0
    return threshold, radius, resolution, leak


def approximate_sam(
    alpha: np.ndarray, other: np.ndarray, parameters: tuple[float, int, int, float],
    jitter: np.random.Generator | None,
) -> np.ndarray:
    size = alpha.shape[0]
    threshold, radius, resolution, leak = parameters
    if jitter is not None:
        threshold += jitter.uniform(-0.06, 0.06)
        radius += int(jitter.integers(-2, 3))
        resolution += int(jitter.integers(-12, 13))
    coarse = (alpha > threshold).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(radius) + 1,) * 2)
    coarse = (cv2.erode if radius < 0 else cv2.dilate)(coarse, kernel)
    coarse = cv2.resize(cv2.resize(coarse, (resolution, resolution), interpolation=cv2.INTER_AREA), (size, size))
    if leak:
        reach = cv2.dilate(coarse, np.ones((25, 25), np.uint8))
        coarse = np.maximum(coarse, (other > 0.4) * reach * leak)
    return np.clip((coarse - 0.5) * 1.7 + 0.5, 0.002, 0.998).astype(np.float32)


def oversegment_sam(target: np.ndarray, alpha: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = int(rng.integers(10, 23)) * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    soft = ((alpha > 0.02) & (alpha < 0.98)).astype(np.uint8)
    near_soft = cv2.dilate(soft, kernel).astype(bool)
    hard = (target >= 0.5).astype(np.uint8)
    added = cv2.morphologyEx(hard, cv2.MORPH_CLOSE, kernel) & near_soft
    border = hard != cv2.erode(hard, np.ones((3, 3), np.uint8))
    points = np.argwhere(border & near_soft)
    if not len(points):
        points = np.argwhere(border)
    if len(points):
        lobes = np.zeros_like(hard)
        for index in rng.integers(len(points), size=int(rng.integers(1, 4))):
            y, x = map(int, points[index])
            radius = int(rng.integers(10, 31))
            cv2.ellipse(lobes, (x, y), (radius, int(rng.integers(10, radius + 1))),
                        float(rng.uniform(0, 180)), 0, 360, 1, -1)
        added |= lobes & (alpha < 0.05)
    fg_level = float(np.median(target[hard > 0])) if (hard > 0).any() else 0.95
    added_only = (added & (hard == 0)).astype(np.float32)
    soft_added = cv2.GaussianBlur(added_only, (7, 7), 1.5)
    return np.maximum(target, soft_added * fg_level).astype(np.float32)


class MattingDataset(Dataset):
    def __init__(
        self, prepared: Path, split: str, kind: str, size: int = 512, length: int | None = None,
        seed: int = 1206,
    ):
        if split not in ("train", "dev", "val") or kind not in ("real", "still", "multi", "video"):
            raise ValueError(f"Unknown matting dataset split or kind: {split}, {kind}")
        manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
        directory = "train" if split == "dev" else split
        self.samples = [row for row in manifest["samples"] if row["split"] == directory]
        if directory == "train":
            self.samples = [row for i, row in enumerate(self.samples) if (i % 17 == 0) == (split == "dev")]
        if not self.samples:
            raise ValueError(f"No prepared {split} samples")
        if split == "train":
            rng = np.random.default_rng(np.random.SeedSequence((seed, kind == "video")))
            rng.shuffle(self.samples)
        self.directory = prepared / directory
        self.background_ids = [row["id"] for row in self.samples if row["has_background"]]
        self.split, self.kind, self.size, self.seed = split, kind, size, seed
        self.length = len(self.samples) if length is None else length

    def __len__(self) -> int:
        return self.length

    @lru_cache(maxsize=12)
    def load_layer(self, sample: str) -> np.ndarray:
        alpha = read_png(self.directory / f"{sample}_alpha.png")
        fg = read_png(self.directory / f"{sample}_fg.png")
        return premultiply(fg, alpha)

    def background(self, rng: np.random.Generator) -> np.ndarray:
        if self.background_ids and rng.random() < 0.8:
            sample = rng.choice(self.background_ids)
            crop = read_png(self.directory / f"{sample}_bg.png")
            return resize(np.rot90(crop, int(rng.integers(4))), self.size)
        base = rng.uniform(0.05, 0.95, (1, 1, 3)).astype(np.float32)
        for scale, amplitude in ((3, 0.24), (12, 0.10), (48, 0.04)):
            noise = rng.normal(0, amplitude, (scale, scale, 3)).astype(np.float32)
            base = base + cv2.resize(noise, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        noise = rng.normal(0, 0.012, (self.size, self.size, 1)).astype(np.float32)
        return np.clip(base + noise, 0, 1)

    def object_view(self, sample: str, rng: np.random.Generator, edge_crop: bool = False) -> np.ndarray:
        layer = self.load_layer(sample)
        height, width = layer.shape[:2]
        y, x = np.nonzero(layer[..., 3] > 0.02)
        if not len(x):
            return np.zeros((self.size, self.size, 4), dtype=np.float32)
        if edge_crop:
            soft = np.argwhere((layer[..., 3] > 0.08) & (layer[..., 3] < 0.92))
            if len(soft):
                cy, cx = soft[rng.integers(len(soft))]
                half = max(16, round(min(height, width) * rng.uniform(0.16, 0.34)))
                return resize(layer[max(0, cy-half):cy+half, max(0, cx-half):cx+half], self.size)
        x0, x1, y0, y1 = max(0, x.min() - 12), x.max() + 13, max(0, y.min() - 12), y.max() + 13
        crop = layer[y0:y1, x0:x1]
        scale = rng.uniform(0.64, 0.94) * self.size / max(crop.shape[:2])
        offset = (self.size - np.array(crop.shape[:2][::-1]) * scale) / 2
        offset += rng.uniform(-0.06, 0.06, 2) * self.size
        matrix = np.array(((scale, 0, offset[0]), (0, scale, offset[1])), dtype=np.float32)
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        return warp(crop, matrix, self.size)

    def distractor(self, sample: str, target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        layer = self.object_view(sample, rng)
        target_hard = target[..., 3] > 0.15
        best, best_score = layer, float("inf")
        for _ in range(10):
            x, y = rng.uniform(-0.37, 0.37, 2) * self.size
            placed = warp(layer, pose(self.size, rng.uniform(0.6, 1.0), 0, x, y), self.size)
            hard = placed[..., 3] > 0.5
            overlap = (hard & target_hard).sum() / max(hard.sum(), 1)
            visible = (hard & ~target_hard).mean()
            score = abs(overlap - 0.35) + max(0, 0.045 - visible) * 25
            if score < best_score:
                best, best_score = placed, score
            if 0.12 <= overlap <= 0.65 and visible >= 0.045:
                return placed
        return best

    def real(self, sample: str) -> tuple[np.ndarray, ...]:
        rgb = resize(read_png(self.directory / f"{sample}_rgb.png"), self.size)
        layer = resize(self.load_layer(sample), self.size)
        alpha = np.clip(layer[..., 3:], 0, 1)
        fg = straight_rgb(layer)
        fg = np.clip(fg, np.maximum(0, (rgb + alpha - 1) / np.maximum(alpha, 1e-6)),
                     np.minimum(1, rgb / np.maximum(alpha, 1e-6)))
        bg = np.clip((rgb - alpha * fg) / np.maximum(1 - alpha, 1e-6), 0, 1)
        return rgb, alpha, fg, bg, np.zeros_like(alpha)

    def scene(self, sample: str, rng: np.random.Generator, count: int, edge: bool) -> tuple:
        target = self.object_view(sample, rng, edge)
        candidates = [row["id"] for row in self.samples if row["id"] != sample]
        distractors = [self.distractor(other, target, rng) for other in rng.choice(candidates, count, replace=False)]
        motion = rng.uniform(-1, 1, (len(distractors) + 2, 4)).astype(np.float32)
        return target, distractors, self.background(rng), motion

    def compose(self, scene: tuple, time: int, rng: np.random.Generator) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        target, distractors, background, motion = scene

        def matrix(row: int) -> np.ndarray:
            x, y, scale, angle = motion[row] * time
            return pose(self.size, 1 + 0.035 * scale, 2 * angle, 0.022 * x * self.size, 0.022 * y * self.size)

        camera = matrix(0)
        target_pose = camera @ matrix(1)
        target = warp(target, target_pose, self.size)
        background = warp(background, camera, self.size, cv2.BORDER_REFLECT_101)
        other_alpha = np.zeros_like(target[..., 3:])
        for index, distractor in enumerate(distractors):
            layer = warp(distractor, camera @ matrix(index + 2), self.size)
            background = layer[..., :3] + (1 - layer[..., 3:]) * background
            other_alpha = layer[..., 3:] + (1 - layer[..., 3:]) * other_alpha
        if time and rng.random() < 0.45:
            gain = rng.uniform(0.94, 1.06)
            target[..., :3] = np.minimum(target[..., :3] * gain, target[..., 3:])
            background = np.clip(background * gain, 0, 1)
            if rng.random() < 0.35:
                background = cv2.GaussianBlur(background, (3, 3), 0.6)
        alpha = np.clip(target[..., 3:], 0, 1)
        fg = straight_rgb(target)
        rgb = np.clip(alpha * fg + (1 - alpha) * background, 0, 1)
        return (rgb, alpha, fg, background, other_alpha * (alpha <= 0.02)), target_pose

    @lru_cache(maxsize=1)
    def pixel_coordinates(self) -> np.ndarray:
        y, x = np.mgrid[:self.size, :self.size]
        return np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        rng = np.random.default_rng(np.random.SeedSequence((self.seed, index, self.kind == "video")))
        sample = self.samples[index % len(self.samples)]["id"]
        real = self.kind == "real" or (self.kind == "still" and rng.random() < 0.5)
        frames = 3 if self.kind == "video" else 1
        cut = frames == 3 and (index % 8 == 0 if self.split == "val" else rng.random() < 0.12)
        count = int(rng.integers(1 if self.kind == "multi" else 0, 3))
        edge = self.split == "train" and self.kind in ("still", "video") and rng.random() < 0.35
        scene = None if real else self.scene(sample, rng, count, edge)
        keys = ("comp_rgb", "gt_alpha", "gt_fg", "bg_rgb", "gt_distractor_mask", "sam_target", "sam_other")
        data = {key: [] for key in keys}
        grids, validity = [], []
        prior_pose = np.eye(3, dtype=np.float32)
        coarse_rng = np.random.default_rng(int(rng.integers(2**31)))
        target_parameters, other_parameters = coarse_parameters(coarse_rng), coarse_parameters(coarse_rng)
        pocket_seed = -1
        if self.split == "train" and rng.random() < 0.25:
            pocket_seed = int(rng.integers(2**31))
        binary_masks = self.split == "train" and self.kind == "video" and rng.random() < 0.5
        for time in range(frames):
            if time == 1 and cut:
                other = self.samples[(index + 1) % len(self.samples)]["id"]
                scene = self.scene(other, rng, count, edge)
                coarse_rng = np.random.default_rng(int(rng.integers(2**31)))
                target_parameters, other_parameters = coarse_parameters(coarse_rng), coarse_parameters(coarse_rng)
            if real:
                frame, current_pose = self.real(sample), prior_pose
            else:
                frame, current_pose = self.compose(scene, time - int(cut and time > 0), rng)
            _, alpha, _, _, distractor = frame
            jitter = coarse_rng if self.split == "train" and frames > 1 and time and not (time == 1 and cut) else None
            target_sam = approximate_sam(alpha[..., 0], distractor[..., 0], target_parameters, jitter)
            if pocket_seed >= 0:
                target_sam = oversegment_sam(target_sam, alpha[..., 0], pocket_seed + int(cut and time > 0))
            other_sam = approximate_sam(distractor[..., 0], np.zeros_like(alpha[..., 0]), other_parameters, jitter)
            if binary_masks:
                target_sam = (target_sam >= 0.5).astype(np.float32)
                other_sam = (other_sam >= 0.5).astype(np.float32)
            for key, image in zip(keys, (*frame, target_sam[..., None], other_sam[..., None]), strict=True):
                data[key].append(image.transpose(2, 0, 1))
            valid = time > 0 and not (time == 1 and cut)
            transform = prior_pose @ np.linalg.inv(current_pose) if valid else np.eye(3, dtype=np.float32)
            source = self.pixel_coordinates() @ transform[:2].T
            grids.append((source + 0.5) * (2 / self.size) - 1)
            validity.append(float(valid))
            prior_pose = current_pose
        outputs = {key: torch.from_numpy(np.stack(images)) for key, images in data.items()}
        if self.split == "train":
            outputs["pocket_seed"] = torch.tensor(pocket_seed)
        return {**outputs, "warp_grids": torch.from_numpy(np.stack(grids)),
                "prev_valid": torch.tensor(validity), "sample_id": sample, "is_original": real}
