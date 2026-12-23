"""Tests for persisted Joblib model inference and input validation."""

from __future__ import annotations

import pytest

from src.config import DISEASE_CONFIGS, MODELS_DIR
from src.data_loader import load_and_split_dataset
from src.predictor import load_evaluation_report, predict_disease_risk


@pytest.mark.parametrize("disease_key", list(DISEASE_CONFIGS.keys()))
def test_persisted_models_predict_valid_calibrated_probabilities(disease_key: str) -> None:
    report = load_evaluation_report(disease_key, models_dir=MODELS_DIR)
    assert report["best_model_key"] in report["models"]

    bundle = load_and_split_dataset(disease_key, auto_download=False)
    sample_row = bundle.X_test.iloc[0].to_dict()
    result = predict_disease_risk(disease_key, sample_row, model_key="best_model")

    assert 0.0 <= result.calibrated_probability <= 1.0
    assert result.predicted_class in (0, 1)
    assert result.risk_band in ("Low Risk", "Moderate Risk", "Elevated Risk")
    assert len(result.top_features) > 0


def test_predictor_handles_missing_and_invalid_inputs() -> None:
    bundle = load_and_split_dataset("diabetes", auto_download=False)
    sample_with_missing = bundle.X_test.iloc[0].to_dict()
    sample_with_missing["Insulin"] = None

    result = predict_disease_risk("diabetes", sample_with_missing, model_key="best_model")
    assert 0.0 <= result.calibrated_probability <= 1.0
    assert any("imputed" in w.lower() for w in result.warnings)

    heart_bundle = load_and_split_dataset("heart_disease", auto_download=False)
    bad_heart = heart_bundle.X_test.iloc[0].to_dict()
    bad_heart["cp"] = 99
    with pytest.raises(ValueError, match="Invalid option"):
        predict_disease_risk("heart_disease", bad_heart, model_key="best_model")
