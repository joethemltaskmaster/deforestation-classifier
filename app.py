"""Streamlit entry point — inference and performance dashboard for the
EuroSAT land-cover / deforestation classifier.

Responsibility: orchestrate the UI (Predict / Model Performance / About
tabs) and hold cross-tab state in ``st.session_state``. This app only
*serves* predictions from an already-trained checkpoint — see ``train.py``
for how that checkpoint is produced.
"""

from __future__ import annotations

import streamlit as st

import analysis
import components
import models
import visualization
from config import ARTIFACTS_DIR, EUROSAT_CLASS_DESCRIPTIONS, MODEL_SAVE_PATH
from utils import bytes_to_image


@st.cache_resource(show_spinner="Loading model...")
def get_cached_model(checkpoint_path: str):
    """Load and cache the model so it isn't re-read from disk on every rerun."""
    return models.load_checkpoint(checkpoint_path)


def load_model_for_session():
    """Resolve which checkpoint to use (uploaded vs. default artifact) and load it.

    Returns (model, class_names, checkpoint_path) or (None, None, path) if
    no checkpoint is available yet.
    """
    checkpoint_file = components.checkpoint_uploader()
    checkpoint_path = MODEL_SAVE_PATH

    if checkpoint_file is not None:
        uploaded_path = ARTIFACTS_DIR / "uploaded_checkpoint.pth"
        uploaded_path.write_bytes(checkpoint_file.getvalue())
        checkpoint_path = uploaded_path

    try:
        model, class_names = get_cached_model(str(checkpoint_path))
        components.model_status_banner(True, checkpoint_path)
        return model, class_names, checkpoint_path
    except FileNotFoundError:
        components.model_status_banner(False, checkpoint_path)
        return None, None, checkpoint_path


def render_predict_tab(model, class_names) -> None:
    st.subheader("Classify Satellite Tiles")
    files = components.image_upload_section(multiple=True)
    if not files:
        st.info("Upload one or more satellite tile images (JPG/PNG/TIFF).")
        return

    device = models.get_device()
    predictions = []

    for file in files:
        image = bytes_to_image(file.getvalue())
        predicted_class, confidence, all_probs = models.predict_image(model, image, class_names, device)
        predictions.append(predicted_class)

        st.markdown(f"**{file.name}**")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(image, use_container_width=True)
        with col2:
            components.prediction_card(
                predicted_class, confidence, EUROSAT_CLASS_DESCRIPTIONS.get(predicted_class, "")
            )
            st.plotly_chart(visualization.prediction_probability_figure(all_probs), use_container_width=True)
        st.divider()

    if len(predictions) > 1:
        st.subheader("Batch Land-Cover Breakdown")
        breakdown = analysis.land_cover_breakdown(predictions)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(visualization.land_cover_breakdown_figure(breakdown), use_container_width=True)
        with col2:
            forest_ratio = analysis.forest_coverage_ratio(predictions)
            st.metric("Forest share of this batch", f"{forest_ratio * 100:.1f}%")
            st.dataframe(breakdown, use_container_width=True, hide_index=True)


def render_performance_tab() -> None:
    history = models.load_training_history()
    if not history:
        st.info("No training history found. Run `train.py` to generate one.")
        return

    st.subheader("Training Curves")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(visualization.training_curves_figure(history), use_container_width=True)
    with col2:
        st.plotly_chart(visualization.accuracy_curves_figure(history), use_container_width=True)

    evaluation = models.load_evaluation()
    if evaluation:
        st.subheader("Test Set Performance")
        components.metric_row(
            {
                "Accuracy": evaluation["accuracy"],
                "Precision": evaluation["precision"],
                "Recall": evaluation["recall"],
                "F1-Score": evaluation["f1"],
            }
        )
        per_class_df = analysis.per_class_metrics_table(evaluation["per_class"])
        st.plotly_chart(visualization.per_class_metrics_figure(per_class_df), use_container_width=True)
        st.dataframe(per_class_df, use_container_width=True, hide_index=True)
    else:
        st.info("No test-set evaluation found. Run `train.py` to generate one.")


def render_about_tab(class_names) -> None:
    st.subheader("About this model")
    st.write(
        "A ResNet-50 fine-tuned on the EuroSAT Sentinel-2 dataset to classify "
        "10 land-use / land-cover types — a lightweight building block for "
        "monitoring forest cover change from satellite imagery."
    )
    st.subheader("Classes")
    for name in class_names:
        st.markdown(f"- **{name}** — {EUROSAT_CLASS_DESCRIPTIONS.get(name, '')}")


def main() -> None:
    components.render_header()
    model, class_names, _ = load_model_for_session()

    if model is None:
        st.stop()

    tab_predict, tab_performance, tab_about = st.tabs(["🔍 Predict", "📈 Model Performance", "ℹ️ About"])
    with tab_predict:
        render_predict_tab(model, class_names)
    with tab_performance:
        render_performance_tab()
    with tab_about:
        render_about_tab(class_names)


if __name__ == "__main__":
    main()
