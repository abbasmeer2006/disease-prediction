"""Dataset download, deterministic cleaning, and leakage-free train/test splitting."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import DATA_RAW_DIR, DISEASE_CONFIGS, DiseaseConfig


@dataclass
class DatasetBundle:
    """Cleaned dataset split into leakage-free train and test sets."""

    config: DiseaseConfig
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    summary: dict[str, Any]


def _download_url(url: str, timeout: int = 30) -> bytes:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def download_dataset(disease_key: str, force: bool = False) -> Path:
    """Download the raw public dataset for a disease module to data/raw/."""
    if disease_key not in DISEASE_CONFIGS:
        raise ValueError(f"Unknown disease key: {disease_key!r}")

    config = DISEASE_CONFIGS[disease_key]
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    target_path = DATA_RAW_DIR / config.raw_filename

    if target_path.exists() and target_path.stat().st_size > 0 and not force:
        return target_path

    errors: list[str] = []
    for url in (config.source_url, *config.backup_urls):
        if url.endswith(".zip"):
            continue
        try:
            content = _download_url(url)
            if content and len(content.splitlines()) > 50:
                target_path.write_bytes(content)
                return target_path
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc}")

    # Trusted library fallbacks backed by the exact same UCI / OpenML datasets.
    if disease_key == "diabetes":
        try:
            bunch = fetch_openml(data_id=37, as_frame=True, parser="auto")
            df = bunch.frame.copy()
            df.to_csv(target_path, index=False)
            return target_path
        except Exception as exc:  # noqa: BLE001
            errors.append(f"OpenML #37 fallback: {exc}")

    if disease_key == "breast_cancer":
        try:
            df = _load_sklearn_wdbc_frame()
            df.to_csv(target_path, index=False)
            return target_path
        except Exception as exc:  # noqa: BLE001
            errors.append(f"sklearn WDBC fallback: {exc}")

    raise RuntimeError(
        f"Failed to download dataset for {disease_key!r}. "
        f"Verify internet connectivity or place {config.raw_filename} in {DATA_RAW_DIR}. "
        f"Errors: {'; '.join(errors)}"
    )


def download_all_datasets(force: bool = False) -> dict[str, Path]:
    """Download raw datasets for all configured disease modules."""
    return {key: download_dataset(key, force=force) for key in DISEASE_CONFIGS}


def _load_sklearn_wdbc_frame() -> pd.DataFrame:
    """Load the UCI WDBC dataset from scikit-learn with clinical positive=malignant polarity."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()

    # Rename '<attr> error' columns to 'se <attr>' to match config.feature_names.
    rename_map: dict[str, str] = {}
    for col in bunch.feature_names:
        if col.endswith(" error"):
            base = col[: -len(" error")]
            rename_map[col] = f"se {base}"
    df = df.rename(columns=rename_map)

    # In sklearn's WDBC loader: 0 = malignant, 1 = benign.
    # Clinical risk prediction convention: 1 = malignant (positive), 0 = benign.
    df["diagnosis"] = (df["target"] == 0).astype(int)
    df = df.drop(columns=["target"])
    return df


def _parse_heart_disease(raw_path: Path, config: DiseaseConfig) -> pd.DataFrame:
    columns = [*config.feature_names, "num"]
    df = pd.read_csv(
        raw_path,
        header=None,
        names=columns,
        na_values=["?", " ?", "NA", ""],
        skipinitialspace=True,
    )
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["num"]).copy()
    df[config.target_column] = (df["num"] > 0).astype(int)
    return df[[*config.feature_names, config.target_column]]


def _parse_diabetes(raw_path: Path, config: DiseaseConfig) -> pd.DataFrame:
    text = raw_path.read_text(encoding="utf-8", errors="replace").strip()
    first_line = text.splitlines()[0] if text else ""

    if "Pregnancies" in first_line or "preg" in first_line or "class" in first_line:
        df = pd.read_csv(io.StringIO(text))
        openml_rename = {
            "preg": "Pregnancies",
            "plas": "Glucose",
            "pres": "BloodPressure",
            "skin": "SkinThickness",
            "insu": "Insulin",
            "mass": "BMI",
            "pedi": "DiabetesPedigreeFunction",
            "age": "Age",
            "class": config.target_column,
        }
        df = df.rename(columns=openml_rename)
        if df[config.target_column].dtype == object or str(df[config.target_column].dtype) == "category":
            df[config.target_column] = (
                df[config.target_column]
                .astype(str)
                .str.strip()
                .map({"tested_positive": 1, "tested_negative": 0, "1": 1, "0": 0})
            )
    else:
        columns = [*config.feature_names, config.target_column]
        df = pd.read_csv(io.StringIO(text), header=None, names=columns)

    for col in [*config.feature_names, config.target_column]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[config.target_column]).copy()
    df[config.target_column] = df[config.target_column].astype(int)
    return df[[*config.feature_names, config.target_column]]


def _parse_breast_cancer(raw_path: Path, config: DiseaseConfig) -> pd.DataFrame:
    text = raw_path.read_text(encoding="utf-8", errors="replace").strip()
    first_line = text.splitlines()[0] if text else ""

    if "mean radius" in first_line and "diagnosis" in first_line:
        df = pd.read_csv(io.StringIO(text))
    else:
        columns = ["id", "diagnosis", *config.feature_names]
        df = pd.read_csv(io.StringIO(text), header=None, names=columns)
        df = df.drop(columns=["id"])
        df["diagnosis"] = (
            df["diagnosis"].astype(str).str.strip().map({"M": 1, "B": 0})
        )

    for col in config.feature_names:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[config.target_column]).copy()
    df[config.target_column] = df[config.target_column].astype(int)
    return df[[*config.feature_names, config.target_column]]


def load_raw_dataframe(disease_key: str, auto_download: bool = True) -> pd.DataFrame:
    """Load and deterministically normalize schema for a given disease dataset."""
    if disease_key not in DISEASE_CONFIGS:
        raise ValueError(f"Unknown disease key: {disease_key!r}")

    config = DISEASE_CONFIGS[disease_key]
    raw_path = DATA_RAW_DIR / config.raw_filename

    if not raw_path.exists() or raw_path.stat().st_size == 0:
        if auto_download:
            download_dataset(disease_key)
        elif disease_key == "breast_cancer":
            return _load_sklearn_wdbc_frame()
        else:
            raise FileNotFoundError(
                f"Raw dataset not found at {raw_path}. Run scripts/download_datasets.py first."
            )

    if disease_key == "heart_disease":
        return _parse_heart_disease(raw_path, config)
    if disease_key == "diabetes":
        return _parse_diabetes(raw_path, config)
    if disease_key == "breast_cancer":
        return _parse_breast_cancer(raw_path, config)

    raise ValueError(f"Unsupported disease key: {disease_key!r}")


def clean_dataframe(df: pd.DataFrame, config: DiseaseConfig) -> pd.DataFrame:
    """Apply deterministic, row-level cleaning without fitting any dataset statistics.

    - Enforces column order and numeric types.
    - Recodes biologically invalid zeros to NaN (e.g., Glucose == 0 in Pima Diabetes).
    - Leaves imputation to the scikit-learn Pipeline so no test statistics leak.
    """
    cleaned = df[[*config.feature_names, config.target_column]].copy()

    for col in config.zero_as_missing_features:
        cleaned.loc[cleaned[col] == 0, col] = np.nan

    # Drop rows with missing target only.
    cleaned = cleaned.dropna(subset=[config.target_column]).copy()
    cleaned[config.target_column] = cleaned[config.target_column].astype(int)
    return cleaned


def load_and_split_dataset(
    disease_key: str,
    auto_download: bool = True,
) -> DatasetBundle:
    """Load, clean, and stratify-split dataset into train/test sets without data leakage."""
    config = DISEASE_CONFIGS[disease_key]
    raw_df = load_raw_dataframe(disease_key, auto_download=auto_download)
    cleaned_df = clean_dataframe(raw_df, config)

    X = cleaned_df[config.feature_names].copy()
    y = cleaned_df[config.target_column].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )

    missing_counts = {
        col: int(cleaned_df[col].isna().sum())
        for col in config.feature_names
        if cleaned_df[col].isna().any()
    }

    summary = {
        "disease_key": disease_key,
        "dataset_name": config.dataset_name,
        "total_samples": int(len(cleaned_df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_features": int(len(config.feature_names)),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
        "positive_rate": float(y.mean()),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "missing_values_before_imputation": missing_counts,
        "duplicate_rows_count": int(cleaned_df.duplicated().sum()),
    }

    return DatasetBundle(
        config=config,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        summary=summary,
    )
