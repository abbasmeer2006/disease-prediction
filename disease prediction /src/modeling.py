"""Model training, probability calibration, cross-validation, evaluation, and Joblib persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import DISEASE_CONFIGS, MODELS_DIR, DiseaseConfig
from src.data_loader import DatasetBundle, load_and_split_dataset
from src.preprocessing import build_preprocessor


@dataclass(frozen=True)
class CandidateSpec:
    """Specification for a candidate ML algorithm."""

    key: str
    display_name: str
    calibration_method: str


CANDIDATE_SPECS: tuple[CandidateSpec, ...] = (
    CandidateSpec("logistic_regression", "Logistic Regression", "Native Log-Odds"),
    CandidateSpec("random_forest", "Random Forest", "Platt Sigmoid (5-Fold CV)"),
    CandidateSpec("svm_rbf", "Support Vector Machine (RBF)", "Platt Sigmoid (5-Fold CV)"),
    CandidateSpec("xgboost", "XGBoost", "Platt Sigmoid (5-Fold CV)"),
)


def build_candidate_estimator(
    model_key: str,
    config: DiseaseConfig,
    random_state: int = 42,
) -> tuple[Any, str]:
    """Construct a leakage-free Pipeline (and calibration wrapper where appropriate)."""
    preprocessor = build_preprocessor(config)

    if model_key == "logistic_regression":
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        return pipeline, "Native Log-Odds"

    if model_key == "random_forest":
        base_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        min_samples_leaf=3,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        calibrated = CalibratedClassifierCV(
            estimator=base_pipeline,
            method="sigmoid",
            cv=5,
        )
        return calibrated, "Platt Sigmoid (5-Fold CV)"

    if model_key == "svm_rbf":
        base_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        calibrated = CalibratedClassifierCV(
            estimator=base_pipeline,
            method="sigmoid",
            cv=5,
        )
        return calibrated, "Platt Sigmoid (5-Fold CV)"

    if model_key == "xgboost":
        base_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.5,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        calibrated = CalibratedClassifierCV(
            estimator=base_pipeline,
            method="sigmoid",
            cv=5,
        )
        return calibrated, "Platt Sigmoid (5-Fold CV)"

    raise ValueError(f"Unknown model_key: {model_key!r}")


def _compute_cross_validation_metrics(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, float]:
    """Run 5-fold stratified CV on the training split only (zero test leakage)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "neg_brier": "neg_brier_score",
    }
    results = cross_validate(
        clone(estimator),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )
    return {
        "cv_accuracy_mean": float(np.mean(results["test_accuracy"])),
        "cv_accuracy_std": float(np.std(results["test_accuracy"])),
        "cv_precision_mean": float(np.mean(results["test_precision"])),
        "cv_recall_mean": float(np.mean(results["test_recall"])),
        "cv_f1_mean": float(np.mean(results["test_f1"])),
        "cv_roc_auc_mean": float(np.mean(results["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(results["test_roc_auc"])),
        "cv_brier_mean": float(-np.mean(results["test_neg_brier"])),
    }


def _evaluate_on_test(
    fitted_model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute held-out test metrics, curves, calibration stats, and permutation importance."""
    y_prob = fitted_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_prob)

    n_bins = min(8, max(4, len(y_test) // 15))
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=n_bins, strategy="quantile")

    perm = permutation_importance(
        fitted_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=random_state,
        n_jobs=1,
    )
    importances = [
        {
            "feature": feature,
            "importance_mean": float(mean_val),
            "importance_std": float(std_val),
        }
        for feature, mean_val, std_val in zip(
            feature_names, perm.importances_mean, perm.importances_std
        )
    ]
    importances.sort(key=lambda item: item["importance_mean"], reverse=True)

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "brier_score": float(brier_score_loss(y_test, y_prob)),
        "log_loss": float(log_loss(y_test, y_prob)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
        },
        "pr_curve": {
            "precision": [float(v) for v in pr_precision],
            "recall": [float(v) for v in pr_recall],
        },
        "calibration_curve": {
            "prob_true": [float(v) for v in prob_true],
            "prob_pred": [float(v) for v in prob_pred],
        },
        "feature_importance": importances,
    }


def train_and_evaluate_disease(
    disease_key: str,
    bundle: DatasetBundle | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Train, calibrate, evaluate, compare, and persist all 4 models for one disease module."""
    if disease_key not in DISEASE_CONFIGS:
        raise ValueError(f"Unknown disease key: {disease_key!r}")

    if bundle is None:
        bundle = load_and_split_dataset(disease_key)

    config = bundle.config
    target_dir = (models_dir or MODELS_DIR) / disease_key
    target_dir.mkdir(parents=True, exist_ok=True)

    model_reports: dict[str, dict[str, Any]] = {}
    trained_bundles: dict[str, dict[str, Any]] = {}
    trained_at = datetime.now(timezone.utc).isoformat()

    for spec in CANDIDATE_SPECS:
        estimator, calibration_method = build_candidate_estimator(
            spec.key,
            config=config,
            random_state=config.random_state,
        )
        cv_metrics = _compute_cross_validation_metrics(
            estimator,
            bundle.X_train,
            bundle.y_train,
            random_state=config.random_state,
        )

        fitted_model = clone(estimator)
        fitted_model.fit(bundle.X_train, bundle.y_train)

        test_metrics = _evaluate_on_test(
            fitted_model,
            bundle.X_test,
            bundle.y_test,
            feature_names=config.feature_names,
            random_state=config.random_state,
        )

        artifact_bundle = {
            "disease_key": disease_key,
            "model_key": spec.key,
            "model_name": spec.display_name,
            "calibration_method": calibration_method,
            "feature_names": config.feature_names,
            "positive_label": config.positive_label,
            "negative_label": config.negative_label,
            "trained_at_utc": trained_at,
            "sklearn_version": sklearn.__version__,
            "model": fitted_model,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
        }
        joblib.dump(artifact_bundle, target_dir / f"{spec.key}.joblib")

        trained_bundles[spec.key] = artifact_bundle
        model_reports[spec.key] = {
            "model_key": spec.key,
            "model_name": spec.display_name,
            "calibration_method": calibration_method,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
        }

    # Select best model strictly via training-set CV ROC-AUC (tie-break: lowest CV Brier score)
    # so held-out X_test never influences model selection.
    best_model_key = max(
        model_reports.keys(),
        key=lambda k: (
            round(model_reports[k]["cv_metrics"]["cv_roc_auc_mean"], 6),
            -model_reports[k]["cv_metrics"]["cv_brier_mean"],
        ),
    )

    joblib.dump(trained_bundles[best_model_key], target_dir / "best_model.joblib")

    evaluation_report = {
        "disease_key": disease_key,
        "display_name": config.display_name,
        "dataset_summary": bundle.summary,
        "trained_at_utc": trained_at,
        "best_model_key": best_model_key,
        "best_model_name": model_reports[best_model_key]["model_name"],
        "selection_criterion": "Highest 5-fold Stratified CV ROC-AUC on training split (tie-breaker: lowest CV Brier score).",
        "models": model_reports,
    }

    report_path = target_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")
    return evaluation_report


def train_all_diseases(models_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Train and persist models for Heart Disease, Diabetes, and Breast Cancer."""
    reports: dict[str, dict[str, Any]] = {}
    for disease_key in DISEASE_CONFIGS:
        reports[disease_key] = train_and_evaluate_disease(
            disease_key,
            models_dir=models_dir,
        )
    return reports
