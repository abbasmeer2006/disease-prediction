"""Interactive Plotly visualizations for Streamlit and static Matplotlib report exports."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import FIGURES_DIR

MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#2563eb",
    "random_forest": "#16a34a",
    "svm_rbf": "#9333ea",
    "xgboost": "#ea580c",
}


def build_risk_gauge_figure(
    probability: float,
    risk_band: str,
    risk_color: str,
) -> go.Figure:
    """Create a Plotly probability gauge for a single patient prediction."""
    pct = round(probability * 100.0, 1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 38}},
            title={"text": f"Estimated Risk ({risk_band})", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": risk_color, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(22, 163, 74, 0.16)"},
                    {"range": [30, 60], "color": "rgba(217, 119, 6, 0.18)"},
                    {"range": [60, 100], "color": "rgba(220, 38, 38, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def build_model_comparison_chart(report: dict[str, Any]) -> go.Figure:
    """Create a grouped bar chart comparing held-out test metrics across algorithms."""
    rows: list[dict[str, Any]] = []
    metric_map = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
    }
    for model_key, model_data in report["models"].items():
        tm = model_data["test_metrics"]
        for raw_metric, label in metric_map.items():
            rows.append(
                {
                    "Algorithm": model_data["model_name"],
                    "Metric": label,
                    "Score": tm[raw_metric],
                    "ModelKey": model_key,
                }
            )

    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Metric",
        y="Score",
        color="Algorithm",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=list(MODEL_COLORS.values()),
        title=f"{report['display_name']} — Held-Out Test Performance Comparison",
    )
    fig.update_layout(
        yaxis=dict(range=[0, 1.08], title="Score"),
        xaxis_title="",
        legend_title="Algorithm",
        height=400,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def build_roc_curves_figure(report: dict[str, Any]) -> go.Figure:
    """Create overlaid ROC curves for all candidate models."""
    fig = go.Figure()
    for model_key, model_data in report["models"].items():
        tm = model_data["test_metrics"]
        roc = tm["roc_curve"]
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{model_data['model_name']} (AUC = {tm['roc_auc']:.3f})",
                line=dict(color=MODEL_COLORS.get(model_key, "#334155"), width=2.5),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(color="#94a3b8", dash="dash", width=1.5),
        )
    )
    fig.update_layout(
        title="ROC Curves (Held-Out Test Set)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02]),
        height=390,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_calibration_figure(report: dict[str, Any]) -> go.Figure:
    """Create a probability calibration reliability diagram with Brier scores."""
    fig = go.Figure()
    for model_key, model_data in report["models"].items():
        tm = model_data["test_metrics"]
        cal = tm["calibration_curve"]
        fig.add_trace(
            go.Scatter(
                x=cal["prob_pred"],
                y=cal["prob_true"],
                mode="lines+markers",
                name=f"{model_data['model_name']} (Brier = {tm['brier_score']:.3f})",
                line=dict(color=MODEL_COLORS.get(model_key, "#334155"), width=2.2),
                marker=dict(size=7),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color="#94a3b8", dash="dash", width=1.5),
        )
    )
    fig.update_layout(
        title="Probability Calibration Reliability Curve (Lower Brier is Better)",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Positive Fraction",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02]),
        height=390,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_confusion_matrix_figure(model_report: dict[str, Any]) -> go.Figure:
    """Create an annotated 2x2 confusion matrix heatmap for a single model."""
    cm = model_report["test_metrics"]["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    labels = [
        [f"TN: {cm['tn']}", f"FP: {cm['fp']}"],
        [f"FN: {cm['fn']}", f"TP: {cm['tp']}"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted Negative (0)", "Predicted Positive (1)"],
            y=["Actual Negative (0)", "Actual Positive (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {model_report['model_name']}",
        yaxis=dict(autorange="reversed"),
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_feature_importance_figure(
    model_report: dict[str, Any],
    top_n: int = 12,
) -> go.Figure:
    """Create a horizontal bar chart of permutation ROC-AUC feature importances."""
    items = model_report["test_metrics"]["feature_importance"][:top_n]
    items_rev = list(reversed(items))

    features = [item["feature"] for item in items_rev]
    means = [item["importance_mean"] for item in items_rev]
    stds = [item["importance_std"] for item in items_rev]

    fig = go.Figure(
        go.Bar(
            x=means,
            y=features,
            orientation="h",
            error_x=dict(type="data", array=stds, visible=True),
            marker_color="#2563eb",
        )
    )
    fig.update_layout(
        title=f"Top {len(items)} Feature Importances (Permutation ROC-AUC Drop) — {model_report['model_name']}",
        xaxis_title="Mean ROC-AUC Drop on Permutation",
        yaxis_title="",
        height=max(340, 28 * len(items) + 90),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def save_evaluation_figures(
    report: dict[str, Any],
    output_dir: Path | None = None,
) -> list[Path]:
    """Save static Matplotlib evaluation charts to reports/figures/<disease_key>/."""
    disease_key = report["disease_key"]
    target_dir = (output_dir or FIGURES_DIR) / disease_key
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. ROC + Calibration side-by-side figure
    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(12, 5))
    for model_key, model_data in report["models"].items():
        tm = model_data["test_metrics"]
        color = MODEL_COLORS.get(model_key, "#334155")
        ax_roc.plot(
            tm["roc_curve"]["fpr"],
            tm["roc_curve"]["tpr"],
            label=f"{model_data['model_name']} (AUC={tm['roc_auc']:.3f})",
            color=color,
            linewidth=2,
        )
        ax_cal.plot(
            tm["calibration_curve"]["prob_pred"],
            tm["calibration_curve"]["prob_true"],
            marker="o",
            label=f"{model_data['model_name']} (Brier={tm['brier_score']:.3f})",
            color=color,
            linewidth=1.8,
        )

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_title(f"{report['display_name']} — ROC Curves")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)

    ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_cal.set_title(f"{report['display_name']} — Calibration Curves")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Positive Fraction")
    ax_cal.legend(loc="upper left", fontsize=8)
    ax_cal.grid(alpha=0.25)

    fig.tight_layout()
    roc_cal_path = target_dir / "roc_and_calibration.png"
    fig.savefig(roc_cal_path, dpi=150)
    plt.close(fig)
    saved_paths.append(roc_cal_path)

    # 2. Best model Confusion Matrix & Top Features
    best_key = report["best_model_key"]
    best_data = report["models"][best_key]
    cm = best_data["test_metrics"]["confusion_matrix"]
    cm_arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])

    fig2, (ax_cm, ax_fi) = plt.subplots(1, 2, figsize=(12, 5))
    im = ax_cm.imshow(cm_arr, cmap="Blues")
    fig2.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax_cm.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
    ax_cm.set_title(f"Confusion Matrix ({best_data['model_name']})")
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black", fontsize=12)

    top_fi = list(reversed(best_data["test_metrics"]["feature_importance"][:10]))
    ax_fi.barh(
        [item["feature"] for item in top_fi],
        [item["importance_mean"] for item in top_fi],
        xerr=[item["importance_std"] for item in top_fi],
        color="#2563eb",
        alpha=0.88,
    )
    ax_fi.set_title(f"Top Features ({best_data['model_name']})")
    ax_fi.set_xlabel("Permutation ROC-AUC Drop")
    ax_fi.grid(axis="x", alpha=0.25)

    fig2.tight_layout()
    best_summary_path = target_dir / "best_model_diagnostics.png"
    fig2.savefig(best_summary_path, dpi=150)
    plt.close(fig2)
    saved_paths.append(best_summary_path)

    return saved_paths
