import argparse
import subprocess
import sys

from src.utils import DEFAULT_METRICS_FILENAMES, DEFAULT_WEIGHTS_FILENAMES, MODEL_ORDER


def main():
    parser = argparse.ArgumentParser(description="Train ViT, U-Net, and TransUNet sequentially.")
    parser.add_argument("--data_dir", type=str, default="./data/mvtec_ad")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for model_key in MODEL_ORDER:
        command = [
            sys.executable,
            "-m",
            "src.train",
            "--model",
            model_key,
            "--data_dir",
            args.data_dir,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--image_size",
            str(args.image_size),
            "--num_workers",
            str(args.num_workers),
            "--seed",
            str(args.seed),
            "--output_metrics",
            DEFAULT_METRICS_FILENAMES[model_key],
            "--save_name",
            DEFAULT_WEIGHTS_FILENAMES[model_key],
        ]
        print(f"\nTraining {model_key}...")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
