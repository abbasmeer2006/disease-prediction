"""Modern Streamlit dashboard for the AI-Based Disease Risk Prediction System."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DISEASE_CONFIGS, MEDICAL_DISCLAIMER, DiseaseConfig, FeatureSpec  # noqa: E402
from src.data_loader import load_and_split_dataset  # noqa: E402
from src.modeling import CANDIDATE_SPECS  # noqa: E402
from src.predictor import load_evaluation_report, predict_disease_risk  # noqa: E402
from src.visualization import (  # noqa: E402
    build_calibration_figure,
    build_confusion_matrix_figure,
    build_feature_importance_figure,
    build_model_comparison_chart,
    build_risk_gauge_figure,
    build_roc_curves_figure,
)

st.set_page_config(
    page_title="AI-Based Disease Risk Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_evaluation_report(disease_key: str) -> dict[str, Any]:
    return load_evaluation_report(disease_key)


@st.cache_data(show_spinner=False)
def _cached_test_examples(disease_key: str) -> dict[str, dict[str, float]]:
    """Retrieve one real negative and one real positive row from the held-out test set."""
    bundle = load_and_split_dataset(disease_key, auto_download=False)
    neg_idx = bundle.y_test[bundle.y_test == 0].index[0]
    pos_idx = bundle.y_test[bundle.y_test == 1].index[0]

    def _row_to_dict(row: pd.Series) -> dict[str, float]:
        return {
            col: (None if pd.isna(val) else float(val))
            for col, val in row.items()
        }

    return {
        "negative": _row_to_dict(bundle.X_test.loc[neg_idx]),
        "positive": _row_to_dict(bundle.X_test.loc[pos_idx]),
    }


def _default_inputs(config: DiseaseConfig) -> dict[str, Any]:
    return {f.name: f.default_value for f in config.features}


def _init_form_state(config: DiseaseConfig) -> None:
    state_key = f"inputs_{config.key}"
    if state_key not in st.session_state:
        st.session_state[state_key] = _default_inputs(config)


def _apply_preset(config: DiseaseConfig, values: dict[str, Any]) -> None:
    state_key = f"inputs_{config.key}"
    merged = _default_inputs(config)
    for feat in config.features:
        val = values.get(feat.name)
        if val is not None:
            if feat.options is not None:
                int_val = int(round(float(val)))
                merged[feat.name] = int_val if int_val in feat.options else feat.default_value
            else:
                merged[feat.name] = float(val)
    st.session_state[state_key] = merged
    for feat in config.features:
        widget_key = f"widget_{config.key}_{feat.name}"
        st.session_state[widget_key] = merged[feat.name]


def _render_feature_input(config: DiseaseConfig, feat: FeatureSpec, current_val: Any) -> Any:
    widget_key = f"widget_{config.key}_{feat.name}"
    label = f"{feat.label} ({feat.unit})" if feat.unit else feat.label

    if feat.options is not None:
        option_keys = list(feat.options.keys())
        default_opt = int(current_val) if int(current_val) in option_keys else option_keys[0]
        if widget_key not in st.session_state:
            st.session_state[widget_key] = default_opt
        return st.selectbox(
            label=label,
            options=option_keys,
            format_func=lambda k: feat.options[k],
            help=feat.description,
            key=widget_key,
        )

    is_int_step = float(feat.step).is_integer() and float(feat.default_value).is_integer()
    if is_int_step:
        min_v = int(feat.min_value) if feat.min_value is not None else None
        max_v = int(feat.max_value) if feat.max_value is not None else None
        val_int = int(round(float(current_val)))
        if min_v is not None:
            val_int = max(min_v, val_int)
        if max_v is not None:
            val_int = min(max_v, val_int)
        if widget_key not in st.session_state:
            st.session_state[widget_key] = val_int
        return st.number_input(
            label=label,
            min_value=min_v,
            max_value=max_v,
            step=int(feat.step),
            help=feat.description,
            key=widget_key,
        )

    min_f = float(feat.min_value) if feat.min_value is not None else None
    max_f = float(feat.max_value) if feat.max_value is not None else None
    val_f = float(current_val)
    if min_f is not None:
        val_f = max(min_f, val_f)
    if max_f is not None:
        val_f = min(max_f, val_f)
    if widget_key not in st.session_state:
        st.session_state[widget_key] = val_f
    return st.number_input(
        label=label,
        min_value=min_f,
        max_value=max_f,
        step=float(feat.step),
        format="%.4f" if feat.step < 0.01 else "%.2f",
        help=feat.description,
        key=widget_key,
    )


def _render_comparison_table(report: dict[str, Any]) -> None:
    best_key = report["best_model_key"]
    rows = []
    for model_key, data in report["models"].items():
        cv = data["cv_metrics"]
        tm = data["test_metrics"]
        rows.append(
            {
                "Algorithm": f"{data['model_name']} (Best)" if model_key == best_key else data["model_name"],
                "Calibration": data["calibration_method"],
                "CV ROC-AUC": f"{cv['cv_roc_auc_mean']:.3f} ± {cv['cv_roc_auc_std']:.3f}",
                "Test Accuracy": round(tm["accuracy"], 4),
                "Test Precision": round(tm["precision"], 4),
                "Test Recall": round(tm["recall"], 4),
                "Test F1": round(tm["f1_score"], 4),
                "Test ROC-AUC": round(tm["roc_auc"], 4),
                "Test PR-AUC": round(tm["pr_auc"], 4),
                "Test Brier": round(tm["brier_score"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def main() -> None:
    st.title("AI-Based Disease Risk Prediction System")
    st.caption(
        "Educational machine learning research platform for structured clinical risk estimation "
        "(Heart Disease, Type 2 Diabetes, Breast Cancer)."
    )
    st.warning(MEDICAL_DISCLAIMER, icon="⚠️")

    with st.sidebar:
        st.header("Configuration")
        disease_key = st.selectbox(
            "Disease Module",
            options=list(DISEASE_CONFIGS.keys()),
            format_func=lambda k: DISEASE_CONFIGS[k].display_name,
        )
        config = DISEASE_CONFIGS[disease_key]

        try:
            report = _cached_evaluation_report(disease_key)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.info("Run `python scripts/download_datasets.py` and `python scripts/train_all.py` first.")
            st.stop()

        model_options = {
            "best_model": f"Best Model ({report['best_model_name']})",
            **{spec.key: spec.display_name for spec in CANDIDATE_SPECS},
        }
        selected_model_key = st.selectbox(
            "Model Algorithm",
            options=list(model_options.keys()),
            format_func=lambda k: model_options[k],
        )

        ds = report["dataset_summary"]
        st.divider()
        st.subheader("Cohort Snapshot")
        st.metric("Total Records", ds["total_samples"])
        col_a, col_b = st.columns(2)
        col_a.metric("Train Split", ds["train_samples"])
        col_b.metric("Test Split", ds["test_samples"])
        st.metric("Cohort Positive Rate", f"{ds['positive_rate']:.1%}")
        st.caption(f"Source: {config.dataset_name}")

    _init_form_state(config)

    tab_predict, tab_eval, tab_about = st.tabs(
        ["Risk Assessment", "Model Comparison & Diagnostics", "Dataset & Limitations"]
    )

    with tab_predict:
        st.subheader(f"{config.display_name} — Patient Parameter Input")
        st.write(config.description)

        preset_col1, preset_col2, preset_col3, _ = st.columns([1, 1.3, 1.3, 2])
        if preset_col1.button("Reset Defaults", width="stretch"):
            _apply_preset(config, _default_inputs(config))
            st.rerun()

        try:
            examples = _cached_test_examples(disease_key)
            if preset_col2.button("Load Test Example (Negative)", width="stretch"):
                _apply_preset(config, examples["negative"])
                st.rerun()
            if preset_col3.button("Load Test Example (Positive)", width="stretch"):
                _apply_preset(config, examples["positive"])
                st.rerun()
        except Exception:
            pass

        with st.form(key=f"prediction_form_{disease_key}"):
            n_cols = 3 if len(config.features) > 12 else 2
            cols = st.columns(n_cols)
            submitted_inputs: dict[str, Any] = {}
            current_state = st.session_state[f"inputs_{config.key}"]

            for idx, feat in enumerate(config.features):
                with cols[idx % n_cols]:
                    submitted_inputs[feat.name] = _render_feature_input(
                        config,
                        feat,
                        current_state.get(feat.name, feat.default_value),
                    )

            submitted = st.form_submit_button(
                "Estimate Calibrated Risk",
                type="primary",
                width="stretch",
            )

        if submitted:
            st.session_state[f"inputs_{config.key}"] = submitted_inputs
            result = predict_disease_risk(
                disease_key=disease_key,
                inputs=submitted_inputs,
                model_key=selected_model_key,
            )

            st.divider()
            res_left, res_right = st.columns([1.15, 1.0])

            with res_left:
                st.markdown(f"### Prediction: **{result.predicted_label}**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Calibrated Risk", f"{result.calibrated_probability:.1%}")
                m2.metric("Risk Tier", result.risk_band)
                m3.metric("Model", result.model_name)
                st.caption(f"Probability Calibration: {result.calibration_method}")

                for warn in result.warnings:
                    st.info(warn)

                st.markdown("#### Top Global Model Drivers (Permutation ROC-AUC)")
                fi_df = pd.DataFrame(result.top_features)
                if not fi_df.empty:
                    fi_df = fi_df.rename(
                        columns={
                            "feature": "Feature",
                            "importance_mean": "Mean ROC-AUC Drop",
                            "importance_std": "Std Dev",
                        }
                    )
                    st.dataframe(fi_df, width="stretch", hide_index=True)

            with res_right:
                st.plotly_chart(
                    build_risk_gauge_figure(
                        result.calibrated_probability,
                        result.risk_band,
                        result.risk_color,
                    ),
                    width="stretch",
                )

            st.caption(
                "Reminder: This probability reflects statistical calibration on a historical "
                "research cohort, not an individualized clinical diagnosis."
            )

    with tab_eval:
        st.subheader("Algorithm Benchmark Comparison (Zero Data Leakage)")
        st.caption(report["selection_criterion"])
        _render_comparison_table(report)

        st.plotly_chart(build_model_comparison_chart(report), width="stretch")

        c_roc, c_cal = st.columns(2)
        with c_roc:
            st.plotly_chart(build_roc_curves_figure(report), width="stretch")
        with c_cal:
            st.plotly_chart(build_calibration_figure(report), width="stretch")

        st.divider()
        st.subheader("Per-Model Confusion Matrix & Feature Importance")
        diag_model_key = st.selectbox(
            "Inspect Diagnostics for Algorithm",
            options=[spec.key for spec in CANDIDATE_SPECS],
            index=[spec.key for spec in CANDIDATE_SPECS].index(report["best_model_key"]),
            format_func=lambda k: report["models"][k]["model_name"],
        )
        diag_report = report["models"][diag_model_key]
        d1, d2 = st.columns([1, 1.35])
        with d1:
            st.plotly_chart(build_confusion_matrix_figure(diag_report), width="stretch")
        with d2:
            st.plotly_chart(build_feature_importance_figure(diag_report), width="stretch")

    with tab_about:
        st.subheader("Dataset Cohort & Engineering Methodology")
        st.markdown(
            f"""
            - **Dataset:** {config.dataset_name}
            - **Source URL:** {config.source_url}
            - **Positive Target (`1`):** {config.positive_label}
            - **Negative Target (`0`):** {config.negative_label}
            - **Leakage Prevention:** Stratified 80/20 train/test split is performed *before* any
              imputation, scaling, or one-hot encoding. All stateful preprocessing steps live inside
              `sklearn.pipeline.Pipeline` and `CalibratedClassifierCV`.
            - **Probability Calibration:** Non-linear classifiers (Random Forest, RBF-SVM, XGBoost)
              are calibrated via 5-fold cross-validated Platt scaling (`CalibratedClassifierCV(method="sigmoid")`);
              Logistic Regression optimizes log-loss natively.
            """
        )
        missing_before = ds.get("missing_values_before_imputation", {})
        if missing_before:
            st.markdown("**Missing Values Handled Inside Training Folds:**")
            st.json(missing_before)
        else:
            st.markdown("**Missing Values:** None detected in raw cohort.")

        st.subheader("Known Limitations & Ethical Scope")
        st.warning(config.limitations)
        st.info(MEDICAL_DISCLAIMER)


if __name__ == "__main__":
    main()
