import argparse
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import cv2
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from ..backends.ben3 import BEN3Backend
from ..backends.sam31 import SAM31Backend
from ..matting.alpha_fusion_net import OmniAlphaFusionHead
from ..types import select_best_device
from .data_prep import ROOT
from .fusion_validation import checkpoint_score, evaluate, move_batch, run_fusion, strict_checks
from .losses import MattingCompositeLoss, masked_mean
from .synth_dataset import MattingDataset


class TrainingSamples(Dataset):
    def __init__(self, prepared: Path, sizes: tuple[int, ...], seed: int):
        self.samples = {(size, kind): MattingDataset(prepared, "train", kind, size, seed=seed)
                        for size in sizes for kind in ("still", "video")}

    def __getitem__(self, key):
        size, kind, index = key
        return self.samples[size, kind][index]


class AlternatingBatches:
    def __init__(self, steps: int, still_batch: int, clip_batch: int, sizes: tuple[int, ...]):
        self.steps = steps
        self.batches = tuple((size, kind, batch) for size in sizes
                             for kind, batch in (("still", still_batch), ("video", clip_batch)))

    def __iter__(self):
        for step in range(self.steps):
            size, kind, batch = self.batches[step % len(self.batches)]
            start = (step // 2) * batch
            yield [(size, kind, index) for index in range(start, start + batch)]

    def __len__(self):
        return self.steps


def worker_init(_: int) -> None:
    cv2.setNumThreads(1)


def save_weights(model: OmniAlphaFusionHead, path: Path, training: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file({key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()},
              str(temporary), metadata={"training": json.dumps(training)})
    temporary.replace(path)


def checkpoint_training(path: Path) -> dict:
    with safe_open(str(path), framework="pt") as checkpoint:
        metadata = checkpoint.metadata() or {}
    return json.loads(metadata.get("training", "{}"))


def train(args: argparse.Namespace) -> bool:
    device = select_best_device("auto")
    if device.type != "cuda":
        raise RuntimeError("Fusion training requires a CUDA GPU with BF16 support")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Fusion training requires a CUDA GPU with BF16 support")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    model = OmniAlphaFusionHead().to(device, memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters())
    print(f"{device} | {torch.cuda.get_device_name(device)} | {params:,} trainable parameters", flush=True)
    ben3 = BEN3Backend(device=device, dtype=torch.float16)
    ben3.model.requires_grad_(False)
    sam = SAM31Backend(device=device, dtype=torch.float16, image_norm="signed")
    sam.model.requires_grad_(False)
    sam.clip.requires_grad_(False)
    best_path = args.artifacts / "best_ema.safetensors"
    training_seconds = 0.0
    best_step = 0
    prior_steps = 0
    adjustment = None
    stages = []
    evaluation_size = 512 if args.mixed_sizes else args.size
    if args.init_from is not None:
        model.load_state_dict(load_file(str(args.init_from)))
        prior = checkpoint_training(args.init_from)
        prior_steps = prior.get("steps", 0)
        training_seconds = prior.get("training_seconds", 0.0)
        stages = prior.get("stages", [])
    if args.adjust_from is not None:
        prior = json.loads((args.adjust_from / "unit3_val_metrics.json").read_text(encoding="utf-8"))
        prior_steps = prior["steps"]
        if prior["passed"] or prior["validation_limit"] is not None or prior.get("adjustment") is not None:
            raise ValueError("The single adjustment requires an unadjusted run that failed full validation")
        if prior["resolution"] != args.size or not (2500 <= prior_steps + args.steps <= 3500):
            raise ValueError("The adjustment must keep the resolution and total training step budget")
        if args.adjust_from.resolve() == args.artifacts.resolve():
            raise ValueError("Use a separate artifact directory for the adjustment")
        model.load_state_dict(load_file(str(args.adjust_from / "best_ema.safetensors")))
        training_seconds = prior["training_seconds"]
        adjustment = {
            "initial_steps": prior_steps, "initialized_from_ema_step": prior["best_ema_step"],
            "real_sam_on_originals": True, "real_coarse_error_weight": 1.5,
            "distractor_weight": 4.0, "temporal_rmse_weight": 3.0,
        }
    if args.evaluate is None:
        real_sam_on_originals = args.real_sam_on_originals or adjustment is not None
        lr = args.lr if args.lr is not None else (8e-5 if args.init_from else 3e-4)
        coarse_error_weight = adjustment["real_coarse_error_weight"] if adjustment else 0.0
        model.train()
        ema = deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)

        def lr_scale(step: int) -> float:
            if step < 100:
                return (step + 1) / 100
            return 0.5 * (1 + math.cos(math.pi * (step - 100) / max(1, args.steps - 100)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        sizes = (512, args.size) if args.mixed_sizes else (args.size,)
        batches = AlternatingBatches(args.steps, args.still_batch, args.clip_batch, sizes)
        loader = DataLoader(
            TrainingSamples(args.prepared, sizes, args.seed), batch_sampler=batches,
            num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=args.workers > 0,
            worker_init_fn=worker_init,
        )
        criterion = MattingCompositeLoss(
            distractor_weight=4.0 if args.init_from or adjustment else 3.0,
            temporal_rmse_weight=3.0 if args.init_from or adjustment else 2.0,
            mse_weight=4.0 if args.init_from else (0.0 if adjustment else 2.0),
            carve_weight=2.5 if adjustment else 1.5,
            bg_clean_weight=4.0 if adjustment else 2.5,
        )
        buffers = tuple(zip(ema.buffers(), model.buffers(), strict=True))
        sam_caches = {size: {} for size in sizes}
        loss_average = torch.zeros((), device=device)
        last_logged = 0
        best = (float("inf"), float("inf"))
        start = perf_counter()
        with (args.artifacts / "unit3_train.jsonl").open("w", encoding="utf-8") as log:
            for step, batch in enumerate(loader, start=1):
                original_indices = batch["is_original"].nonzero().flatten().tolist() if real_sam_on_originals else []
                batch = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                alpha, fg, band, guided, _ = run_fusion(
                    model, ben3, batch, args.ben_batch, sam=sam, original_indices=original_indices,
                    sam_cache=sam_caches[batch["comp_rgb"].shape[-1]], use_self_seed=args.use_self_seed,
                )
                loss = criterion(
                    alpha, fg, gt_alpha=batch["gt_alpha"], gt_fg=batch["gt_fg"], bg_rgb=batch["bg_rgb"],
                    comp_rgb=batch["comp_rgb"], trimap_band=band, gt_distractor_mask=batch["gt_distractor_mask"],
                    warp_grids=batch["warp_grids"], prev_valid=batch["prev_valid"], sam_target=batch["sam_target"],
                )
                if original_indices and coarse_error_weight:
                    error = (alpha[original_indices] - batch["gt_alpha"][original_indices]).abs()
                    baseline_error = (guided[original_indices] - batch["gt_alpha"][original_indices]).abs()
                    loss = loss + coarse_error_weight * masked_mean(error, baseline_error > 0.40)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                with torch.no_grad():
                    torch._foreach_lerp_(tuple(ema.parameters()), tuple(model.parameters()), 0.005)
                    for ema_buffer, model_buffer in buffers:
                        if ema_buffer.is_floating_point():
                            ema_buffer.lerp_(model_buffer, 0.02)
                        else:
                            ema_buffer.copy_(model_buffer)
                    loss_average += loss.detach()
                if step <= 2 or step % args.log_every == 0 or step == args.steps:
                    average = float(loss_average) / (step - last_logged)
                    elapsed = perf_counter() - start
                    status = {"step": step, "loss": average, "seconds": elapsed, "lr": scheduler.get_last_lr()[0],
                              "eta_seconds": elapsed / step * (args.steps - step),
                              "peak_gpu_gb": torch.cuda.max_memory_allocated(device) / 10**9}
                    if not math.isfinite(status["loss"]):
                        raise RuntimeError(f"Non-finite training loss at step {step}")
                    print(json.dumps(status), flush=True)
                    log.write(json.dumps(status) + "\n")
                    log.flush()
                    loss_average.zero_()
                    last_logged = step
                if step % args.validate_every == 0 or step == args.steps:
                    development, _ = evaluate(
                        ema, ben3, sam, args.prepared, dataset_split="dev", size=evaluation_size,
                        batch_size=args.val_batch, limit=args.dev_limit,
                    )
                    score = checkpoint_score(development)
                    log.write(json.dumps({"step": step, "dev_score": score, "dev_metrics": development}) + "\n")
                    log.flush()
                    if score < best:
                        best, best_step = score, step
                        save_weights(ema, best_path, {
                            "steps": prior_steps + step, "best_ema_step": prior_steps + step,
                            "stages": stages + [{"steps": step, "best_ema_step": step,
                                                "resolution": args.size, "lr": lr}],
                        })
                        print(f"Best EMA at step {step} (development score {score})", flush=True)
        training_seconds += perf_counter() - start
        training = {
            "steps": prior_steps + args.steps, "best_ema_step": prior_steps + best_step,
            "adjustment": adjustment, "training_seconds": training_seconds,
            "init_from": str(args.init_from) if args.init_from else None,
            "real_sam_on_originals": real_sam_on_originals, "seed": args.seed,
            "stages": stages + [{
                "steps": args.steps, "best_ema_step": best_step, "resolution": args.size, "lr": lr,
                "real_sam_on_originals": real_sam_on_originals, "use_self_seed": args.use_self_seed,
                "training_sizes": sizes,
            }],
        }
        model.load_state_dict(load_file(str(best_path)))
        save_weights(model, best_path, training)
        if args.skip_held_out:
            save_weights(model, args.weights, training)
            return True
    else:
        best_path = args.evaluate
        training = checkpoint_training(best_path)
        model.load_state_dict(load_file(str(best_path)))

    model.eval()
    validation_start = perf_counter()
    metrics, counts = evaluate(
        model, ben3, sam, args.prepared, dataset_split="val", size=evaluation_size, batch_size=args.val_batch,
        limit=args.val_limit, panel=args.artifacts / "val_comparison.png",
    )
    checks = strict_checks(metrics)
    passed = all(all(groups.values()) for groups in checks.values())
    manifest = json.loads((args.prepared / "manifest.json").read_text(encoding="utf-8"))
    report = {
        "steps": None, "best_ema_step": None, "adjustment": None,
        "training_seconds": 0.0, "init_from": None, "real_sam_on_originals": False, "seed": args.seed,
        **training,
        "passed": passed, "metrics": metrics, "strict_checks": checks, "metric_counts": counts,
        "data_counts": manifest["counts"], "parameters": params, "resolution": evaluation_size,
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "validation_seconds": perf_counter() - validation_start,
        "validation_limit": args.val_limit,
        "protocol": {
            "single": "Original photos, SAM 3.1 foreground confirmation prompted by the top-ranked BEN3 mask logits",
            "multi": "Composites with overlapping distractors, perturbed target and distractor SAM masks",
            "video": "Three-frame affine clips tracked by SAM 3.1 Multiplex using coarse seeds at clip starts and cuts",
            "Grad": "Mean absolute Sobel gradient magnitude error",
            "DistractorLeak": "Full-frame mean of predicted alpha times visible distractor alpha, with distractors present",
            "dtSSD": "Temporal RMSE of motion-compensated alpha delta error, continuous transitions only",
        },
    }
    report_path = args.artifacts / "unit3_val_metrics.json"
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(report_path)
    if args.evaluate is None and (passed or args.init_from is None):
        save_weights(model, args.weights, training)
    print(f"Strict validation {'passed' if passed else 'failed'}: {checks}", flush=True)
    return passed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/omni_alpha_fusion_v1.safetensors")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--mixed-sizes", action="store_true", help="Alternate 512px and --size training batches")
    parser.add_argument("--still-batch", type=int, default=8)
    parser.add_argument("--clip-batch", type=int, default=4)
    parser.add_argument("--ben-batch", type=int, default=4)
    parser.add_argument("--val-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 4)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--dev-limit", type=int, default=18)
    parser.add_argument("--val-limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--adjust-from", type=Path, help="Continue once from a failed full run's artifact directory")
    mode.add_argument("--init-from", type=Path, help="Fine-tune from an existing fusion checkpoint")
    parser.add_argument("--real-sam-on-originals", action="store_true")
    parser.add_argument("--use-self-seed", action="store_true")
    parser.add_argument("--skip-held-out", action="store_true", help="Save the development-selected EMA for a later held-out run")
    args = parser.parse_args(argv)
    if args.size < 32 or args.size % 16:
        parser.error("--size must be a multiple of 16 and at least 32")
    if args.mixed_sizes and (args.size == 512 or args.evaluate or args.adjust_from):
        parser.error("--mixed-sizes requires scratch training or fine-tuning with --size other than 512")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if args.evaluate and args.skip_held_out:
        parser.error("--skip-held-out applies only to training")
    if min(args.steps, args.still_batch, args.clip_batch, args.ben_batch, args.val_batch,
           args.log_every, args.validate_every, args.dev_limit) < 1 or args.workers < 0:
        parser.error("expected positive step, batch, and interval values and nonnegative workers")
    raise SystemExit(0 if train(args) else 1)


if __name__ == "__main__":
    main()
