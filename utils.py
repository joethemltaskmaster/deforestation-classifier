"""Small, generic helpers shared across modules.

Anything here should have no dependency on Streamlit, model internals, or
domain logic — just plain reusable utility functions.
"""

from __future__ import annotations

import io
import random

import numpy as np
import torch
from PIL import Image


def set_global_seed(seed: int = 42) -> None:
    """Seed Python's, NumPy's, and PyTorch's RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bytes_to_image(file_bytes: bytes) -> Image.Image:
    """Decode uploaded file bytes into a PIL image."""
    return Image.open(io.BytesIO(file_bytes))


def bytes_to_mb(num_bytes: int) -> float:
    """Convert a byte count to megabytes, rounded to 2 decimals."""
    return round(num_bytes / (1024**2), 2)
