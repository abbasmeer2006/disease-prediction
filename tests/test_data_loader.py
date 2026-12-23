"""Tests for public dataset loading, deterministic cleaning, and leakage-free splitting."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import DISEASE_CONFIGS
from src.data_loader import load_and_split_dataset


@pytest.mark.parametrize("disease_key", list(DISEASE_CONFIGS.keys()))
def test_dataset_split_is_disjoint_and_stratified(disease_key: str) -> None:
    bundle = load_and_split_dataset(disease_key, auto_download=False)

    assert len(bundle.X_train) > 0
    assert len(bundle.X_test) > 0
    assert set(bundle.X_train.index).isdisjoint(set(bundle.X_test.index))
    assert list(bundle.X_train.columns) == bundle.config.feature_names
    assert set(bundle.y_train.unique()) == {0, 1}
    assert set(bundle.y_test.unique()) == {0, 1}

    # Stratified split should preserve class prevalence within ~2%.
    assert abs(bundle.y_train.mean() - bundle.y_test.mean()) < 0.02


def test_diabetes_zero_as_missing_recoding_preserves_pregnancies() -> None:
    bundle = load_and_split_dataset("diabetes", auto_download=False)
    combined = bundle.X_train.copy()

    for col in bundle.config.zero_as_missing_features:
        assert (combined[col] == 0).sum() == 0, f"{col} should recode 0 to NaN"
        assert combined[col].isna().sum() > 0, f"{col} should contain NaN before pipeline imputation"

    assert (combined["Pregnancies"] == 0).sum() > 0


def test_heart_disease_retains_missing_for_in_pipeline_imputation() -> None:
    bundle = load_and_split_dataset("heart_disease", auto_download=False)
    total_missing = bundle.summary["missing_values_before_imputation"]
    assert total_missing.get("ca", 0) > 0 or total_missing.get("thal", 0) > 0


def test_breast_cancer_positive_label_is_malignant() -> None:
    bundle = load_and_split_dataset("breast_cancer", auto_download=False)
    pos_radius = bundle.X_train.loc[bundle.y_train == 1, "mean radius"].mean()
    neg_radius = bundle.X_train.loc[bundle.y_train == 0, "mean radius"].mean()
    assert pos_radius > neg_radius
