import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import SurfaceDefectDataset, load_all_datasets, split_samples
from src.model_factory import build_model
from src.utils import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_METRICS_FILENAMES,
    DEFAULT_WEIGHTS_FILENAMES,
    MODEL_DISPLAY_NAMES,
    SegmentationMetricTracker,
    save_json,
    seed_everything,
)


# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────
class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=6.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        pos_weight = torch.tensor([self.pos_weight], device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)

        probs = torch.sigmoid(logits)
        dims = tuple(range(1, logits.ndim))
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)

        dice = 1.0 - ((2.0 * inter + 1e-6) / (denom + 1e-6))
        return 0.5 * bce + 0.5 * dice.mean()


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def parse_categories(raw):
    if not raw:
        return None
    return [c.strip() for c in raw.split(",") if c.strip()]


def create_grad_scaler(device):
    return GradScaler(enabled=device.type == "cuda")


def get_autocast_context(device):
    return autocast() if device.type == "cuda" else nullcontext()


# ─────────────────────────────────────────────
# TRAIN LOOP
# ─────────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion, device, scaler=None, scheduler=None, threshold=0.5, training=False):
    model.train(training)
    tracker = SegmentationMetricTracker(threshold=threshold)
    total_loss = 0.0

    loop = tqdm(loader, desc="Train" if training else "Val", leave=False)

    for images, masks in loop:
        images, masks = images.to(device), masks.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with get_autocast_context(device):
            logits = model(images)
            loss = criterion(logits, masks)

        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()

        total_loss += loss.item()
        tracker.update(logits.detach(), masks)

    metrics = tracker.compute()
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, threshold=0.5):
    return run_epoch(model, loader, None, criterion, device, threshold=threshold, training=False)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="unet", choices=["vit", "unet", "transunet"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--pos_weight", type=float, default=4.0)
    parser.add_argument("--output_metrics", type=str, default="")
    parser.add_argument("--save_name", type=str, default="")
    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metrics_path = args.output_metrics or DEFAULT_METRICS_FILENAMES[args.model]
    save_name = args.save_name or DEFAULT_WEIGHTS_FILENAMES[args.model]

    weights_path = Path("trained_models") / save_name         # BEST
    last_weights_path = Path("trained_models") / f"{args.model}_last.pt"  # LAST

    weights_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")

    # ───── DATA ─────
    samples = load_all_datasets("./data/mvtec_ad", "./data/dagm2007", "./data/NEU-DET")
    train_s, val_s, test_s = split_samples(samples)

    train_loader = DataLoader(SurfaceDefectDataset(train_s), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SurfaceDefectDataset(val_s, "val"), batch_size=args.batch_size)
    test_loader = DataLoader(SurfaceDefectDataset(test_s, "test"), batch_size=args.batch_size)

    # ───── MODEL ─────
    model = build_model(args.model, image_size=args.image_size).to(device)
    criterion = BCEDiceLoss(args.pos_weight)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(train_loader) * args.epochs)
    scaler = create_grad_scaler(device)

    # 🔁 RESUME FROM LAST CHECKPOINT
    if last_weights_path.exists():
        checkpoint = torch.load(last_weights_path, map_location=device)

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])

        start_epoch = checkpoint["epoch"] + 1
        print(f"✅ Resuming from epoch {start_epoch}")
    else:
        start_epoch = 0

    history = []
    best_val_dice = -1
    best_epoch = 0

    # ───── RESUME FROM CHECKPOINT ─────
    if last_weights_path.exists():
        ckpt_path = last_weights_path
        print("🔁 Loading LAST checkpoint")
    elif weights_path.exists():
        ckpt_path = weights_path
        print("⚠️ LAST not found, loading BEST checkpoint")
    else:
        ckpt_path = None

    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location=device)

        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])

        start_epoch = ckpt["epoch"] + 1
        print(f"✅ Resuming from epoch {start_epoch}")
    else:
        start_epoch = 0

    # ───── TRAIN ─────
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        train_m = run_epoch(model, train_loader, optimizer, criterion, device, scaler, scheduler, training=True)
        val_m = evaluate_model(model, val_loader, criterion, device)

        print(f"Train Dice: {train_m['dice']:.4f} | Val Dice: {val_m['dice']:.4f}")

        history.append({
            "epoch": epoch+1,
            "train_dice": train_m["dice"],
            "val_dice": val_m["dice"]
        })

        # ✅ SAVE LAST EVERY EPOCH
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
        }, last_weights_path)

        # ✅ SAVE BEST
        if val_m["dice"] > best_val_dice:
            best_val_dice = val_m["dice"]
            best_epoch = epoch+1

            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
            }, weights_path)

            print(f"💾 Best model saved at epoch {best_epoch}")

    # ───── TEST ─────
    if weights_path.exists():
        ckpt = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate_model(model, test_loader, criterion, device)

    payload = {
        "model": args.model,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "test_metrics": test_metrics,
        "history": history,
    }

    save_json(metrics_path, payload)

    print(f"\n✅ Done | Test Dice: {test_metrics['dice']:.4f}")


if __name__ == "__main__":
    main()