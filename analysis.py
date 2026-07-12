"""Domain-level statistics: dataset class balance and batch-prediction summaries.

Single responsibility: turn raw dataset labels or a batch of predictions
into the aggregate tables the UI displays (class distribution, confusion
matrix, land-cover breakdown). No model training, no PyTorch model code —
inputs here are already plain Python/numpy/pandas.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
from sklearn.metrics import confusion_matrix

from config import FOREST_CLASSES


def class_distribution(dataset, class_names: list[str]) -> pd.DataFrame:
    """Count of samples per class in a torchvision-style dataset."""
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = [label for _, label in dataset]
    counts = Counter(targets)
    return pd.DataFrame(
        {
            "class": [class_names[i] for i in range(len(class_names))],
            "count": [counts.get(i, 0) for i in range(len(class_names))],
        }
    )


def confusion_matrix_table(
    all_labels: list[int], all_predictions: list[int], class_names: list[str]
) -> pd.DataFrame:
    """Confusion matrix as a labeled dataframe, ready for display or plotting."""
    cm = confusion_matrix(all_labels, all_predictions, labels=range(len(class_names)))
    return pd.DataFrame(cm, index=class_names, columns=class_names)


def per_class_metrics_table(per_class: list[dict]) -> pd.DataFrame:
    """Tidy dataframe of per-class precision/recall/F1 (from TestEvaluation)."""
    return pd.DataFrame(per_class)


def land_cover_breakdown(predicted_classes: list[str]) -> pd.DataFrame:
    """Share of each predicted class across a batch of classified tiles.

    Useful as a lightweight "how much of this batch is forest vs. cleared
    land" summary when a user uploads several tiles from the same region.
    """
    counts = Counter(predicted_classes)
    total = sum(counts.values()) or 1
    rows = [{"class": cls, "count": n, "share": n / total} for cls, n in counts.items()]
    return pd.DataFrame(rows).sort_values("share", ascending=False).reset_index(drop=True)


def forest_coverage_ratio(predicted_classes: list[str]) -> float:
    """Fraction of a batch predicted as a forest class — a simple coverage proxy."""
    if not predicted_classes:
        return 0.0
    forest_count = sum(1 for c in predicted_classes if c in FOREST_CLASSES)
    return forest_count / len(predicted_classes)
