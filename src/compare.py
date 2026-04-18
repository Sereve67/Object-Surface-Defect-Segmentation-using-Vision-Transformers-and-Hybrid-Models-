from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils import (
    DEFAULT_METRICS_FILENAMES,
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    build_comparison_rows,
    load_metrics_payload,
    save_json,
)


def load_all_payloads(base_dir="."):
    base_path = Path(base_dir)
    payloads = {}
    for model_key in MODEL_ORDER:
        metrics_path = base_path / DEFAULT_METRICS_FILENAMES[model_key]
        payloads[model_key] = load_metrics_payload(metrics_path)
    return payloads


def plot_metric(ax, payloads, metric_key, title):
    for model_key in MODEL_ORDER:
        payload = payloads.get(model_key)
        if not payload:
            continue
        history = payload.get("history", [])
        if not history:
            continue
        ax.plot(
            [entry["epoch"] for entry in history],
            [entry.get(metric_key, 0.0) for entry in history],
            label=MODEL_DISPLAY_NAMES[model_key],
            linewidth=2.2,
        )
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)
    ax.legend()


def main():
    payloads = load_all_payloads()
    comparison_rows = build_comparison_rows(payloads)
    if not comparison_rows:
        print("No model metrics found. Train the models first.")
        return

    comparison_frame = pd.DataFrame(comparison_rows)
    print("\nModel Comparison:")
    print(comparison_frame)

    comparison_frame.to_csv("model_comparison.csv", index=False)
    save_json("comparison_summary.json", comparison_rows)

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    plot_metric(axes[0], payloads, "val_dice", "Validation Dice")
    plot_metric(axes[1], payloads, "val_miou", "Validation mIoU")
    plot_metric(axes[2], payloads, "val_loss", "Validation Loss")
    figure.tight_layout()
    figure.savefig("comparison_plot.png", dpi=180)
    print("Saved comparison_plot.png and comparison_summary.json")


if __name__ == "__main__":
    main()
