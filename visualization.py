"""Chart builders for the Streamlit UI.

Single responsibility: take already-computed data (dataframes, dicts,
lists) and return a Plotly figure. No computation, no data loading, no
Streamlit widget calls — this module only builds figures for ``app.py`` to
render with ``st.plotly_chart``.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def training_curves_figure(history: list[dict]) -> go.Figure:
    """Train vs. validation loss across epochs."""
    df = pd.DataFrame(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_loss"], name="Train Loss", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_loss"], name="Validation Loss", mode="lines+markers"))
    fig.update_layout(title="Loss per Epoch", xaxis_title="Epoch", yaxis_title="Loss", xaxis=dict(dtick=1))
    return fig


def accuracy_curves_figure(history: list[dict]) -> go.Figure:
    """Train vs. validation accuracy across epochs."""
    df = pd.DataFrame(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_accuracy"], name="Train Accuracy", mode="lines+markers"))
    fig.add_trace(
        go.Scatter(x=df["epoch"], y=df["val_accuracy"], name="Validation Accuracy", mode="lines+markers")
    )
    fig.update_layout(
        title="Accuracy per Epoch", xaxis_title="Epoch", yaxis_title="Accuracy (%)", xaxis=dict(dtick=1)
    )
    return fig


def confusion_matrix_figure(cm_df: pd.DataFrame) -> go.Figure:
    """Heatmap for a labeled confusion-matrix dataframe."""
    fig = px.imshow(
        cm_df,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    fig.update_layout(title="Confusion Matrix")
    return fig


def per_class_metrics_figure(metrics_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of precision/recall/F1 per class."""
    melted = metrics_df.melt(
        id_vars="class", value_vars=["precision", "recall", "f1"], var_name="metric", value_name="score"
    )
    fig = px.bar(
        melted, x="class", y="score", color="metric", barmode="group", title="Per-Class Precision / Recall / F1"
    )
    fig.update_xaxes(tickangle=-30)
    return fig


def class_distribution_figure(dist_df: pd.DataFrame) -> go.Figure:
    """Bar chart of sample counts per class."""
    fig = px.bar(dist_df, x="class", y="count", title="Dataset Class Distribution")
    fig.update_xaxes(tickangle=-30)
    return fig


def prediction_probability_figure(all_probs: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of a single image's class probabilities."""
    df = pd.DataFrame(sorted(all_probs.items(), key=lambda kv: kv[1], reverse=True), columns=["class", "probability"])
    fig = px.bar(
        df, x="probability", y="class", orientation="h", title="Class Probabilities", range_x=[0, 1]
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def land_cover_breakdown_figure(breakdown_df: pd.DataFrame) -> go.Figure:
    """Pie chart of predicted land-cover share across a batch."""
    fig = px.pie(breakdown_df, names="class", values="share", title="Predicted Land-Cover Breakdown")
    return fig
