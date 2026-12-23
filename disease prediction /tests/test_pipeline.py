"""Tests for leakage-free preprocessing, model training, calibration, and Joblib round-trip."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from src.config import DISEASE_CONFIGS
from src.data_loader import load_and_split_dataset
from src.modeling import CANDIDATE_SPECS, train_and_evaluate_disease
from src.preprocessing import build_preprocessor


@pytest.mark.parametrize("disease_key", list(DISEASE_CONFIGS.keys()))
def test_preprocessor_handles_missing_and_categoricals(disease_key: str) -> None:
    bundle = load_and_split_dataset(disease_key, auto_download=False)
    preprocessor = build_preprocessor(bundle.config)

    X_train_t = preprocessor.fit_transform(bundle.X_train, bundle.y_train)
    X_test_t = preprocessor.transform(bundle.X_test)

    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    assert X_train_t.shape[0] == len(bundle.X_train)
    assert X_test_t.shape[0] == len(bundle.X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]


def test_train_and_persist_heart_disease_to_tmp(tmp_path: Path) -> None:
    report = train_and_evaluate_disease("heart_disease", models_dir=tmp_path)

    assert report["best_model_key"] in {s.key for s in CANDIDATE_SPECS}
    disease_dir = tmp_path / "heart_disease"
    assert (disease_dir / "best_model.joblib").exists()
    assert (disease_dir / "evaluation_report.json").exists()

    for spec in CANDIDATE_SPECS:
        model_path = disease_dir / f"{spec.key}.joblib"
        assert model_path.exists()
        loaded = joblib.load(model_path)
        probs = loaded["model"].predict_proba(
            load_and_split_dataset("heart_disease", auto_download=False).X_test
        )[:, 1]
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert report["models"][spec.key]["test_metrics"]["roc_auc"] > 0.75
