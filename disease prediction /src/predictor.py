"""Inference service for loading Joblib model bundles and generating calibrated risk predictions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DISEASE_CONFIGS, MODELS_DIR, RISK_BANDS, DiseaseConfig


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output from a trained disease risk model."""

    disease_key: str
    model_key: str
    model_name: str
    calibration_method: str
    predicted_class: int
    predicted_label: str
    calibrated_probability: float
    risk_band: str
    risk_color: str
    top_features: list[dict[str, Any]]
    warnings: list[str]


def _classify_risk_band(probability: float) -> tuple[str, str]:
    for threshold, label, color in RISK_BANDS:
        if probability < threshold:
            return label, color
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2]


@lru_cache(maxsize=16)
def load_model_bundle(
    disease_key: str,
    model_key: str = "best_model",
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Load a persisted Joblib model artifact bundle."""
    if disease_key not in DISEASE_CONFIGS:
        raise ValueError(f"Unknown disease key: {disease_key!r}")

    artifact_path = models_dir / disease_key / f"{model_key}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {artifact_path}. "
            f"Run 'python scripts/train_all.py' first."
        )
    return joblib.load(artifact_path)


def load_evaluation_report(
    disease_key: str,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Load the saved JSON evaluation report for a disease module."""
    report_path = models_dir / disease_key / "evaluation_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found at {report_path}. "
            f"Run 'python scripts/train_all.py' first."
        )
    return json.loads(report_path.read_text(encoding="utf-8"))


def _prepare_input_dataframe(
    inputs: dict[str, Any],
    config: DiseaseConfig,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and format a single patient's input dictionary into a 1-row DataFrame."""
    row: dict[str, float] = {}
    warnings: list[str] = []

    for feat in config.features:
        raw_val = inputs.get(feat.name, np.nan)
        if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
            row[feat.name] = np.nan
            warnings.append(
                f"Missing value for '{feat.label}' will be imputed from training distribution."
            )
            continue

        val = float(raw_val)
        if feat.zero_as_missing and val == 0.0:
            row[feat.name] = np.nan
            warnings.append(
                f"Zero value for '{feat.label}' is treated as unrecorded and imputed."
            )
            continue

        if feat.options is not None and int(val) not in feat.options:
            valid_opts = sorted(feat.options.keys())
            raise ValueError(
                f"Invalid option {val!r} for '{feat.name}'. Expected one of {valid_opts}."
            )

        if feat.min_value is not None and val < feat.min_value:
            warnings.append(
                f"'{feat.label}' ({val}) is below typical clinical range [{feat.min_value}, {feat.max_value}]."
            )
        if feat.max_value is not None and val > feat.max_value:
            warnings.append(
                f"'{feat.label}' ({val}) is above typical clinical range [{feat.min_value}, {feat.max_value}]."
            )

        row[feat.name] = val

    return pd.DataFrame([row], columns=config.feature_names), warnings


def predict_disease_risk(
    disease_key: str,
    inputs: dict[str, Any],
    model_key: str = "best_model",
    models_dir: Path = MODELS_DIR,
) -> PredictionResult:
    """Run inference using a saved Joblib pipeline and return a calibrated prediction."""
    config = DISEASE_CONFIGS[disease_key]
    bundle = load_model_bundle(disease_key, model_key=model_key, models_dir=models_dir)
    input_df, warnings = _prepare_input_dataframe(inputs, config)

    estimator = bundle["model"]
    proba = float(estimator.predict_proba(input_df)[0, 1])
    proba = float(np.clip(proba, 0.0, 1.0))
    pred_class = int(proba >= 0.5)
    pred_label = config.positive_label if pred_class == 1 else config.negative_label
    risk_band, risk_color = _classify_risk_band(proba)

    top_features = bundle.get("test_metrics", {}).get("feature_importance", [])[:8]

    return PredictionResult(
        disease_key=disease_key,
        model_key=bundle["model_key"],
        model_name=bundle["model_name"],
        calibration_method=bundle["calibration_method"],
        predicted_class=pred_class,
        predicted_label=pred_label,
        calibrated_probability=proba,
        risk_band=risk_band,
        risk_color=risk_color,
        top_features=top_features,
        warnings=warnings,
    )
