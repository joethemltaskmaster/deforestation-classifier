"""Model architecture, training, evaluation, checkpointing, and inference.

Single responsibility: everything that touches the PyTorch model itself.
No plotting, no Streamlit widgets, no dataset downloading (that's
``preprocessing.py``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from config import EVALUATION_PATH, LEARNING_RATE, MODEL_SAVE_PATH, NUM_EPOCHS, TRAINING_HISTORY_PATH
from preprocessing import build_transform


def get_device() -> torch.device:
    """Pick CUDA if available, else fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ResNet-50 with its final fully-connected layer replaced.

    ``pretrained=True`` loads ImageNet weights for transfer learning (used
    when training from scratch); ``pretrained=False`` is used for inference,
    where weights are about to be overwritten by a saved checkpoint anyway.
    """
    weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet50(weights=weights)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


@dataclass
class EpochMetrics:
    """Train/validation loss and accuracy for a single epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


def _run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    """One pass over ``loader``. Trains if ``optimizer`` is given, else evaluates."""
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    grad_context = torch.enable_grad() if is_training else torch.no_grad()
    with grad_context:
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)

            if is_training:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return running_loss / total, (correct / total) * 100


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    on_epoch_end: Optional[Callable[[EpochMetrics], None]] = None,
) -> list[EpochMetrics]:
    """Full training loop with per-epoch train/val loss and accuracy.

    ``on_epoch_end`` is an optional progress callback (e.g. to print, log,
    or update a Streamlit progress bar) — this module stays UI-agnostic.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: list[EpochMetrics] = []
    for epoch in range(num_epochs):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device, optimizer=None)

        metrics = EpochMetrics(epoch + 1, train_loss, train_acc, val_loss, val_acc)
        history.append(metrics)

        if on_epoch_end:
            on_epoch_end(metrics)

    return history


@dataclass
class TestEvaluation:
    """Overall + per-class test-set metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    per_class: list[dict]


def evaluate_model(model: nn.Module, test_loader, device: torch.device, class_names: list[str]) -> TestEvaluation:
    """Weighted + per-class precision/recall/F1 on a held-out test loader."""
    model.eval()
    all_labels: list[int] = []
    all_predictions: list[int] = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average="weighted", zero_division=0
    )

    per_class_p, per_class_r, per_class_f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average=None, labels=range(len(class_names)), zero_division=0
    )
    per_class = [
        {"class": name, "precision": float(p), "recall": float(r), "f1": float(f)}
        for name, p, r, f in zip(class_names, per_class_p, per_class_r, per_class_f1)
    ]

    return TestEvaluation(
        accuracy=float(accuracy), precision=float(precision), recall=float(recall),
        f1=float(f1), per_class=per_class,
    )


def save_checkpoint(model: nn.Module, class_names: list[str], path=MODEL_SAVE_PATH) -> None:
    """Save weights + class names together so inference is self-contained."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "class_names": class_names}, path)


def load_checkpoint(path=MODEL_SAVE_PATH, map_location: str = "cpu") -> tuple[nn.Module, list[str]]:
    """Load a saved model + its class names, ready for inference.

    Raises ``FileNotFoundError`` if no checkpoint exists at ``path``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model checkpoint found at {path}.")

    checkpoint = torch.load(path, map_location=map_location)
    class_names = checkpoint["class_names"]
    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names


def save_training_history(history: list[EpochMetrics], path=TRAINING_HISTORY_PATH) -> None:
    """Persist per-epoch metrics as JSON so the app can plot them later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(m) for m in history], f, indent=2)


def load_training_history(path=TRAINING_HISTORY_PATH) -> Optional[list[dict]]:
    """Load previously saved training history, or None if it doesn't exist."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def save_evaluation(evaluation: TestEvaluation, path=EVALUATION_PATH) -> None:
    """Persist test-set evaluation results as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(asdict(evaluation), f, indent=2)


def load_evaluation(path=EVALUATION_PATH) -> Optional[dict]:
    """Load previously saved test-set evaluation, or None if it doesn't exist."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def predict_image(
    model: nn.Module, image: Image.Image, class_names: list[str], device: torch.device
) -> tuple[str, float, dict[str, float]]:
    """Run inference on a single PIL image.

    Returns ``(predicted_class, confidence, all_class_probabilities)``.
    """
    transform = build_transform()
    input_batch = transform(image.convert("RGB")).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        output = model(input_batch)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    predicted_index = int(torch.argmax(probabilities).item())
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index].item())
    all_probs = {name: float(p) for name, p in zip(class_names, probabilities.cpu().numpy())}

    return predicted_class, confidence, all_probs
