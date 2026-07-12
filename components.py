"""Reusable Streamlit UI components.

Single responsibility: layout and widgets shared across the app (header,
sidebar status, uploaders, prediction cards). Keeps ``app.py`` focused on
orchestration rather than widget plumbing.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import APP_ICON, APP_TITLE


def render_header() -> None:
    """Set page config and render the app title/caption. Call once, first."""
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption(
        "Classify Sentinel-2 satellite tiles by land-cover type (EuroSAT / ResNet-50) "
        "to help spot forest loss and land-use change."
    )


def model_status_banner(model_loaded: bool, model_path: Path) -> None:
    """Sidebar banner showing whether a trained checkpoint is available."""
    if model_loaded:
        st.sidebar.success(f"Model loaded from `{model_path.name}`")
    else:
        st.sidebar.warning(
            "No trained model found in `artifacts/`. Run `train.py` first, "
            "or upload a checkpoint below."
        )


def checkpoint_uploader():
    """Sidebar widget letting a user supply their own `.pth` checkpoint."""
    return st.sidebar.file_uploader("Or upload a .pth checkpoint", type="pth")


def image_upload_section(multiple: bool = True):
    """Main-panel widget for uploading one or more tile images."""
    label = "Upload satellite tile image(s)"
    return st.file_uploader(label, type=["jpg", "jpeg", "png", "tif", "tiff"], accept_multiple_files=multiple)


def prediction_card(predicted_class: str, confidence: float, description: str) -> None:
    """Compact predicted-class + confidence + description display."""
    col1, col2 = st.columns([1, 2])
    col1.metric("Predicted class", predicted_class, f"{confidence * 100:.1f}% confidence")
    col2.info(description)


def metric_row(metrics: dict) -> None:
    """Render a row of st.metric cards from a {label: value} dict."""
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        display_value = f"{value:.3f}" if isinstance(value, float) else value
        col.metric(label, display_value)
