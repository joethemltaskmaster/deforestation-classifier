"""Standalone training script for the EuroSAT land-cover classifier.

Run this once — ideally on a machine with a GPU — to produce the
checkpoint that ``app.py`` serves for inference:

    python train.py --epochs 10 --batch-size 32 --lr 0.001

Training is deliberately kept OUT of the Streamlit app. Fine-tuning a
ResNet-50 over multiple epochs on ~27,000 images is too slow and too
resource-heavy for Streamlit Community Cloud's CPU-only, session-limited
environment. Train here (locally, in Colab, or on any GPU box), then either
commit the resulting ``artifacts/`` checkpoint (via Git LFS if it exceeds
GitHub's file-size limits) or let users supply their own checkpoint through
the app's sidebar uploader.
"""

from __future__ import annotations

import argparse

import models
import preprocessing
import utils
from config import BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the EuroSAT land-cover classifier.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--no-download", action="store_true", help="Skip downloading EuroSAT (use an already-cached copy)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    utils.set_global_seed()

    print("Loading EuroSAT dataset...")
    dataset = preprocessing.load_eurosat_dataset(download=not args.no_download)
    class_names = dataset.classes
    print(f"{len(dataset)} samples, {len(class_names)} classes: {class_names}")

    train_data, val_data, test_data = preprocessing.split_dataset(dataset)
    train_loader, val_loader, test_loader = preprocessing.build_dataloaders(
        train_data, val_data, test_data, batch_size=args.batch_size
    )
    print(
        f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)} "
        f"(total {len(train_data) + len(val_data) + len(test_data)})"
    )

    device = models.get_device()
    print(f"Training on device: {device}")

    model = models.build_model(num_classes=len(class_names))
    model.to(device)

    def report_progress(metrics: models.EpochMetrics) -> None:
        print(
            f"Epoch {metrics.epoch}/{args.epochs} | "
            f"train_loss={metrics.train_loss:.4f} train_acc={metrics.train_accuracy:.2f}% | "
            f"val_loss={metrics.val_loss:.4f} val_acc={metrics.val_accuracy:.2f}%"
        )

    history = models.train_model(
        model,
        train_loader,
        val_loader,
        device,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        on_epoch_end=report_progress,
    )

    print("Evaluating on the held-out test set...")
    evaluation = models.evaluate_model(model, test_loader, device, class_names)
    print(f"Test accuracy: {evaluation.accuracy:.4f}")
    print(
        f"Weighted precision/recall/F1: "
        f"{evaluation.precision:.4f}/{evaluation.recall:.4f}/{evaluation.f1:.4f}"
    )
    for row in evaluation.per_class:
        print(
            f"  {row['class']:20s} precision={row['precision']:.4f} "
            f"recall={row['recall']:.4f} f1={row['f1']:.4f}"
        )

    models.save_checkpoint(model, class_names)
    models.save_training_history(history)
    models.save_evaluation(evaluation)
    print("Saved checkpoint, training history, and evaluation results to artifacts/.")


if __name__ == "__main__":
    main()
