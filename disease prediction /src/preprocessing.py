"""Leakage-free Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DiseaseConfig


def build_preprocessor(config: DiseaseConfig) -> ColumnTransformer:
    """Build a ColumnTransformer tailored to a disease dataset's schema.

    All stateful steps (imputation, scaling, one-hot encoding) are fit strictly
    on training folds/splits to eliminate data leakage.
    """
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if config.numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, config.numeric_features))

    if config.categorical_features:
        cat_specs = [f for f in config.features if f.kind in ("categorical", "binary")]
        categories = (
            [sorted(float(k) for k in spec.options.keys()) for spec in cat_specs]
            if all(spec.options is not None for spec in cat_specs)
            else "auto"
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        categories=categories,
                        drop="if_binary",
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, config.categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
