from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import default_collate

from ..backends.ben3 import BEN3Backend
from ..backends.sam31 import SAM31Backend
from ..matting.alpha_fusion_net import OmniAlphaFusionHead, build_fusion_inputs, resize
from ..types import BEN3Output
from .losses import gradient_magnitude, sobel, temporal_delta_error
from .synth_dataset import MattingDataset, oversegment_sam


METHODS = ("sam31", "ben3", "guided", "omni")
SPLITS = {"single": "real", "multi": "multi", "video": "video"}
SPATIAL = ("SAD", "MSE", "Grad")


@contextmanager
def isolate_bn_recomputation(model: nn.Module):
    # Checkpoint replay needs batch statistics but must not update the EMA's source buffers twice.
    buffers = [
        (module, name, getattr(module, name))
        for module in model.modules() if isinstance(module, nn.BatchNorm2d)
        for name in ("running_mean", "running_var", "num_batches_tracked")
    ]
    try:
        for module, name, value in buffers:
            setattr(module, name, value.clone())
        yield
    finally:
        for module, name, value in buffers:
            setattr(module, name, value)


def apply_self_seed(batch: dict, raw: Tensor) -> None:
    best = raw >= 0.5
    gt = batch["gt_alpha"] >= 0.5
    intersection = (best & gt).flatten(2).sum(dim=2)
    union = (best | gt).flatten(2).sum(dim=2)
    qualifies = ((intersection / union.clamp_min(1)) >= 0.65).all(dim=1)
    selected = ((torch.rand(len(raw), device=raw.device) < 0.25) & qualifies).view(-1, 1, 1, 1, 1)
    smoothed = F.avg_pool2d(raw.flatten(0, 1), 7, stride=1, padding=3).reshape_as(raw)
    batch["sam_target"] = torch.where(selected, smoothed, batch["sam_target"])
    batch["sam_other"] = torch.where(selected, 0.0, batch["sam_other"])


def run_fusion(
    model: OmniAlphaFusionHead, ben3: BEN3Backend, batch: dict, ben_batch: int,
    *, sam: SAM31Backend | None = None, original_indices: list[int] | None = None,
    sam_cache: dict[str, Tensor] | None = None, use_self_seed: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    rgb = batch["comp_rgb"]
    count, frames, _, height, width = rgb.shape
    groups = [ben3.forward_with_features(group) for group in rgb.flatten(0, 1).split(ben_batch)]

    def collect(name: str) -> Tensor:
        merged = torch.cat([getattr(group, name) for group in groups])
        return merged.reshape(count, frames, *merged.shape[1:])

    logits, aux = collect("hyp_logits"), collect("aux_logits")
    half, quarter = collect("dpt_feat_half"), collect("dpt_path1")
    best = aux.argmax(dim=-1)[..., None, None, None].expand(-1, -1, 1, *logits.shape[-2:])
    best_logits = logits.gather(2, best)
    if sam is not None and original_indices:
        real_sam_masks(batch, sam, best_logits[:, 0, 0], original_indices, sam_cache)
    raw = resize(best_logits.flatten(0, 1).float(), (height, width)).sigmoid().reshape(count, frames, 1, height, width)
    if model.training and use_self_seed:
        apply_self_seed(batch, raw)
    previous, state = None, None
    alpha, fg, band, guided = [], [], [], []
    for frame in range(frames):
        ben = BEN3Output(logits[:, frame], aux[:, frame], half[:, frame], quarter[:, frame])
        inputs = build_fusion_inputs(
            rgb[:, frame], batch["sam_target"][:, frame], batch["sam_other"][:, frame], ben,
            prev_alpha=previous, prev_valid=batch["prev_valid"][:, frame],
            prev_rgb=rgb[:, frame - 1] if frame else None,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = (inputs.contiguous(memory_format=torch.channels_last), ben.dpt_feat_half, ben.dpt_path1, state)
            if model.training:
                previous, color, state = checkpoint(
                    model, *features, use_reentrant=False,
                    context_fn=lambda: (nullcontext(), isolate_bn_recomputation(model)),
                )
            else:
                previous, color, state = model(*features)
        alpha.append(previous)
        fg.append(color)
        band.append(inputs[:, 5:6])
        guided.append(inputs[:, 9:10])
    return (torch.stack(alpha, dim=1), torch.stack(fg, dim=1), torch.stack(band, dim=1),
            torch.stack(guided, dim=1), raw)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if isinstance(value, Tensor) and key != "pocket_seed" else value
            for key, value in batch.items()}


def measure(pred: Tensor, batch: dict, split: str) -> dict[str, Tensor]:
    gt = batch["gt_alpha"]
    error = pred - gt
    magnitude = gradient_magnitude(sobel(pred.flatten(0, 1)))
    gt_magnitude = gradient_magnitude(sobel(gt.flatten(0, 1)))
    result = {
        "SAD": error.abs().flatten(2).sum(dim=2).flatten() / 1000,
        "MSE": error.square().flatten(2).mean(dim=2).flatten(),
        "Grad": (magnitude - gt_magnitude).abs().flatten(1).mean(dim=1),
    }
    if split != "single":
        distractor = batch["gt_distractor_mask"]
        applies = distractor.flatten(2).any(dim=2)
        result["DistractorLeak"] = (pred * distractor).flatten(2).mean(dim=2)[applies]
    if split == "video":
        delta, valid = temporal_delta_error(pred, gt, batch["warp_grids"], batch["prev_valid"])
        pixels = valid.flatten(2).sum(dim=2)
        result["dtSSD"] = ((delta.square() * valid).flatten(2).sum(dim=2) / pixels.clamp_min(1)).sqrt()[pixels > 0]
    return result


def strict_checks(metrics: dict) -> dict:
    return {
        split: {metric: values["omni"][metric] < min(values[baseline][metric] for baseline in METHODS[:-1])
                for metric in values["omni"]}
        for split, values in metrics.items()
    }


def checkpoint_score(metrics: dict) -> tuple[int, float]:
    checks = strict_checks(metrics)
    misses = sum(not passed for values in checks.values() for passed in values.values())
    score = sum(
        values["omni"][metric] / max(min(values[name][metric] for name in METHODS[:-1]), 1e-8)
        for values in metrics.values() for metric in values["omni"]
    )
    return misses, score


def real_sam_masks(
    batch: dict, sam: SAM31Backend, best_logits: Tensor, indices: list[int],
    cache: dict[str, Tensor] | None,
) -> None:
    for index in indices:
        sample = batch["sample_id"][index]
        target = cache.get(sample) if cache is not None else None
        if target is None:
            rgb_hwc = batch["comp_rgb"][index, 0].movedim(0, -1)
            target = sam.confirm_foreground_mask(rgb_hwc, best_logits[index])
            if cache is not None:
                cache[sample] = target.to(device="cpu", dtype=torch.float16)
        if "pocket_seed" in batch and (seed := int(batch["pocket_seed"][index])) >= 0:
            alpha = batch["gt_alpha"][index, 0, 0].cpu().numpy()
            target = torch.from_numpy(oversegment_sam(target.float().cpu().numpy(), alpha, seed))
        batch["sam_target"][index, 0, 0].copy_(target)
        batch["sam_other"][index, 0, 0].zero_()


def tracked_sam_masks(batch: dict, sam: SAM31Backend) -> None:
    validity = batch["prev_valid"].cpu()
    for index, frames in enumerate(batch["comp_rgb"]):
        target = batch["sam_target"][index, :, 0] > 0.5
        other = batch["sam_other"][index, :, 0] > 0.5
        cuts = (validity[index, 1:] == 0).nonzero().flatten().add(1).tolist()

        def reidentify(_frame: Tensor, frame_index: int) -> tuple[Tensor, Tensor]:
            return target[frame_index], other[frame_index]

        tracked = sam.track_video_multiplex(
            frames.movedim(1, -1), target[0], other[0], cut_frames=cuts,
            reid_fn=reidentify if cuts else None,
        )
        batch["sam_target"][index, :, 0].copy_(tracked.target_masks)
        if tracked.distractor_masks is None:
            batch["sam_other"][index].zero_()
        else:
            batch["sam_other"][index, :, 0].copy_(tracked.distractor_masks)


def tile(image: Tensor, size: int) -> Image.Image:
    array = (image.movedim(0, -1).squeeze(-1).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def comparison_panel(rows: dict, path: Path) -> None:
    size, gap, pad, header, label = 256, 12, 24, 86, 27
    headings = ("Input", "GT Alpha", "Raw SAM 3.1*", "Raw BEN3", "Guided Fusion", "OmniAlphaFusionHead")
    width = 2 * pad + len(headings) * size + (len(headings) - 1) * gap
    height = header + len(rows) * (size + label + gap) + pad
    panel = Image.new("RGB", (width, height), "#141922")
    draw = ImageDraw.Draw(panel)
    title_font = ImageFont.load_default(size=28)
    font = ImageFont.load_default(size=17)
    draw.text((pad, 13), "OmniSAM matting on held-out images", fill="#f0f4fa", font=title_font)
    draw.text((pad, 49), "*SAM 3.1 foreground confirmation on original photos. Simulated coarse masks on composites.",
              fill="#b9c8dd", font=font)
    for i, (name, (sample, images)) in enumerate(rows.items()):
        y = header + i * (size + label + gap)
        draw.text((pad, y), f"{name}   {sample}", font=font, fill="#b9c8dd")
        for j, (heading, image) in enumerate(zip(headings, images, strict=True)):
            x = pad + j * (size + gap)
            panel.paste(tile(image, size), (x, y + label))
            draw.rectangle((x, y + label, x + size, y + label + 23), fill="#141922")
            draw.text((x + 6, y + label + 2), heading, font=font, fill="#f0f4fa")
    temporary = path.with_suffix(".tmp")
    panel.save(temporary, format="PNG")
    temporary.replace(path)


@torch.inference_mode()
def evaluate(
    model: OmniAlphaFusionHead, ben3: BEN3Backend, sam: SAM31Backend, prepared: Path, *,
    dataset_split: str, size: int, batch_size: int, limit: int | None = None, panel: Path | None = None,
) -> tuple[dict, dict]:
    results, counts, rows = {}, {}, {}
    for split, kind in SPLITS.items():
        dataset = MattingDataset(prepared, dataset_split, kind, size, seed=1307)
        available = len(dataset)
        indices = np.linspace(0, available - 1, min(limit, available) if limit else available, dtype=int).tolist()
        samples = {method: {} for method in METHODS}
        for start in range(0, len(indices), batch_size):
            batch = move_batch(default_collate([dataset[i] for i in indices[start:start + batch_size]]), ben3.device)
            if split == "video":
                tracked_sam_masks(batch, sam)
            originals = list(range(len(batch["sample_id"]))) if split == "single" else []
            omni, _, _, guided, raw_ben = run_fusion(
                model, ben3, batch, batch_size, sam=sam, original_indices=originals,
            )
            predictions = dict(zip(METHODS, (batch["sam_target"], raw_ben, guided, omni), strict=True))
            for method, pred in predictions.items():
                for metric, values in measure(pred, batch, split).items():
                    samples[method].setdefault(metric, []).append(values.cpu())
            if panel is not None and split != "video":
                for i, sample in enumerate(batch["sample_id"]):
                    name = ("Multi-object" if split == "multi" else
                            "Portrait hair" if sample.startswith("p3m_np_") else
                            "Animal fur" if sample.startswith("am2k_") else "AIM-500")
                    if name not in rows:
                        images = (batch["comp_rgb"], batch["gt_alpha"], *predictions.values())
                        rows[name] = (sample, [image[i, 0].cpu() for image in images])
        results[split] = {
            method: {metric: float(torch.cat(values).mean()) for metric, values in scores.items()}
            for method, scores in samples.items()
        }
        counts[split] = {metric: sum(len(chunk) for chunk in values) for metric, values in samples["omni"].items()}
        if any(not n for n in counts[split].values()):
            raise ValueError(f"Missing observations for validation split {split}: {counts[split]}")
        print(f"{dataset_split}/{split} | {len(indices)} samples | {results[split]}", flush=True)
    if panel is not None:
        comparison_panel(rows, panel)
    return results, counts
