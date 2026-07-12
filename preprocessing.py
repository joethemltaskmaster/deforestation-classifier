"""Dataset loading, image transforms, and train/val/test splitting.

Single responsibility: turn the EuroSAT dataset (or a single uploaded
image) into tensors ready for the model. No training loop, no Streamlit
widgets, no model architecture code — that lives in ``models.py``.
"""

from __future__ import annotations

import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.datasets import EuroSAT

from config import (
    BATCH_SIZE,
    DATA_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
    TRAIN_SPLIT,
    VAL_SPLIT,
)


def build_transform() -> transforms.Compose:
    """The single transform pipeline used everywhere.

    Training and inference MUST use identical preprocessing, so this is the
    only place image resizing/normalization is defined.
    """
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_eurosat_dataset(data_dir=DATA_DIR, download: bool = True) -> EuroSAT:
    """Download (if needed) and load the full EuroSAT dataset.

    Note: this pulls ~2GB of satellite imagery. Intended for use in
    ``train.py`` on a machine with disk space and (ideally) a GPU — not
    inside a live Streamlit session.
    """
    return EuroSAT(root=str(data_dir), transform=build_transform(), download=download)


def split_dataset(
    dataset: Dataset,
    train_split: float = TRAIN_SPLIT,
    val_split: float = VAL_SPLIT,
    seed: int = RANDOM_SEED,
) -> tuple[Dataset, Dataset, Dataset]:
    """Split a dataset into train/val/test subsets with a fixed seed.

    The test split is whatever remains after train + val, so the three
    sizes always sum exactly to ``len(dataset)``.
    """
    total = len(dataset)
    train_size = int(train_split * total)
    val_size = int(val_split * total)
    test_size = total - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size, test_size], generator=generator)


def build_dataloaders(
    train_data: Dataset,
    val_data: Dataset,
    test_data: Dataset,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Wrap the three splits in DataLoaders (train shuffled, val/test not)."""
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def preprocess_image(image: Image.Image, transform: transforms.Compose | None = None) -> torch.Tensor:
    """Apply the inference transform to a single PIL image.

    Returns a batch-shaped tensor (``1 x C x H x W``) ready to feed a model.
    """
    transform = transform or build_transform()
    tensor = transform(image.convert("RGB"))
    return tensor.unsqueeze(0)
