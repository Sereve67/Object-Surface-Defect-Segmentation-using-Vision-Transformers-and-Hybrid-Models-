import json
import os
import random
from pathlib import Path

import numpy as np
import torch

MODEL_ORDER = ["vit", "unet", "transunet"]
MODEL_DISPLAY_NAMES = {
    "vit": "Vision Transformer",
    "unet": "CNN U-Net",
    "transunet": "TransUNet",
}
MAIN_MODEL_KEY = "vit"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_METRICS_FILENAMES = {model_key: f"metrics_{model_key}.json" for model_key in MODEL_ORDER}
DEFAULT_WEIGHTS_FILENAMES = {model_key: f"{model_key}_best.pt" for model_key in MODEL_ORDER}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EPS = 1e-6


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_parent_dir(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_json(path, payload):
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class SegmentationMetricTracker:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self._dice_total = 0.0
        self._miou_total = 0.0
        self._iou_total = 0.0
        self._samples = 0

    def update(self, logits, masks):
        predictions = (torch.sigmoid(logits) > self.threshold).float()
        self.update_from_predictions(predictions, masks)

    def update_from_predictions(self, predictions, masks):
        dims = tuple(range(1, predictions.ndim))

        foreground_intersection = (predictions * masks).sum(dim=dims)
        foreground_union = predictions.sum(dim=dims) + masks.sum(dim=dims) - foreground_intersection
        foreground_dice = (2.0 * foreground_intersection + EPS) / (
            predictions.sum(dim=dims) + masks.sum(dim=dims) + EPS
        )
        foreground_iou = (foreground_intersection + EPS) / (foreground_union + EPS)

        background_predictions = 1.0 - predictions
        background_masks = 1.0 - masks
        background_intersection = (background_predictions * background_masks).sum(dim=dims)
        background_union = (
            background_predictions.sum(dim=dims) + background_masks.sum(dim=dims) - background_intersection
        )
        background_iou = (background_intersection + EPS) / (background_union + EPS)

        batch_size = predictions.shape[0]
        self._dice_total += foreground_dice.sum().item()
        self._iou_total += foreground_iou.sum().item()
        self._miou_total += (0.5 * (foreground_iou + background_iou)).sum().item()
        self._samples += batch_size

    def compute(self):
        if self._samples == 0:
            return {"dice": 0.0, "miou": 0.0, "iou": 0.0}
        return {
            "dice": self._dice_total / self._samples,
            "miou": self._miou_total / self._samples,
            "iou": self._iou_total / self._samples,
        }


def get_history_from_payload(payload):
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    return payload.get("history", [])


def load_metrics_payload(path):
    payload = load_json(path)
    if not payload:
        return None

    if isinstance(payload, list):
        history = payload
        best_entry = max(history, key=lambda item: item.get("val_dice", 0.0), default={})
        model_key = Path(path).stem.replace("metrics_", "")
        return {
            "model": model_key,
            "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key.upper()),
            "dataset": "Legacy",
            "history": history,
            "best_epoch": best_entry.get("epoch", 0),
            "best_val_dice": best_entry.get("val_dice", 0.0),
            "best_val_miou": best_entry.get("val_miou", 0.0),
            "best_val_loss": best_entry.get("val_loss", 0.0),
            "test_metrics": {},
        }

    return payload


def build_comparison_rows(payloads):
    rows = []
    for model_key in MODEL_ORDER:
        payload = payloads.get(model_key)
        if not payload:
            continue

        history = get_history_from_payload(payload)
        best_entry = max(history, key=lambda item: item.get("val_dice", 0.0), default={})
        test_metrics = payload.get("test_metrics", {})

        rows.append(
            {
                "model": model_key,
                "display_name": payload.get("display_name", MODEL_DISPLAY_NAMES[model_key]),
                "best_epoch": payload.get("best_epoch", best_entry.get("epoch", 0)),
                "best_val_dice": payload.get("best_val_dice", best_entry.get("val_dice", 0.0)),
                "best_val_miou": payload.get("best_val_miou", best_entry.get("val_miou", 0.0)),
                "best_val_loss": payload.get("best_val_loss", best_entry.get("val_loss", 0.0)),
                "test_dice": test_metrics.get("dice", 0.0),
                "test_miou": test_metrics.get("miou", 0.0),
                "test_iou": test_metrics.get("iou", 0.0),
                "epochs": len(history),
            }
        )
    return rows
