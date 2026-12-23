# AI-Based Disease Risk Prediction System

An end-to-end educational machine learning research platform for estimating disease risk across three structured clinical domains using publicly available datasets, leakage-free Scikit-learn pipelines, calibrated probability estimation, and an interactive Streamlit dashboard.

> **EDUCATIONAL RESEARCH DISCLAIMER:** This application is strictly an educational and research demonstration using historical public datasets. It is **not** a certified medical device and **must not** be used for clinical diagnosis, screening, prognosis, or treatment decisions. Always consult a qualified healthcare professional.

---

## Project Modules

1. **Heart Disease Risk (`heart_disease`)** — UCI Heart Disease (Cleveland cohort, $n=303$, 13 clinical/ECG/stress-test features).
2. **Type 2 Diabetes Risk (`diabetes`)** — NIDDK Pima Indians Diabetes Dataset (OpenML #37 / UCI mirror, $n=768$, 8 metabolic/demographic features).
3. **Breast Cancer Malignancy Risk (`breast_cancer`)** — UCI Breast Cancer Wisconsin Diagnostic (`wdbc.data`, $n=569$, 30 digitized fine-needle aspirate nuclear features).

---

## Project Folder Structure

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── app/
│   └── streamlit_app.py        # Interactive Streamlit dashboard
├── data/
│   └── raw/                    # Downloaded public datasets (via scripts/download_datasets.py)
├── models/
│   ├── heart_disease/          # Joblib bundles (.joblib) & evaluation_report.json
│   ├── diabetes/
│   └── breast_cancer/
├── reports/
│   └── figures/                # Saved ROC, calibration, confusion matrix, and feature importance PNGs
├── scripts/
│   ├── download_datasets.py    # Public dataset downloader
│   ├── train_all.py            # Training, CV, Platt calibration, evaluation, and Joblib export
│   └── evaluate_models.py      # Metrics summary & figure regeneration CLI
├── src/
│   ├── __init__.py
│   ├── config.py               # Typed schemas, feature bounds, UI metadata, disclaimers
│   ├── data_loader.py          # Deterministic cleaning & stratified train/test splitting
│   ├── preprocessing.py        # Leakage-free ColumnTransformer (imputation, scaling, OHE)
│   ├── modeling.py             # LR, Random Forest, RBF-SVM, XGBoost + CalibratedClassifierCV
│   ├── predictor.py            # Joblib inference service & input validation
│   └── visualization.py        # Interactive Plotly charts & Matplotlib report exports
└── tests/
    ├── test_data_loader.py
    ├── test_pipeline.py
    └── test_predictor.py
```

---

## ML Engineering Highlights

- **Zero Data Leakage:** Stratified 80/20 train/test split happens *before* any imputation, scaling, or encoding. All stateful transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) live inside `sklearn.pipeline.Pipeline`.
- **Domain-Aware Cleaning:**
  - *Heart Disease:* Parses `?` missing indicators in `ca` and `thal`; one-hot encodes nominal categories (`cp`, `restecg`, `slope`, `thal`) inside training folds.
  - *Diabetes:* Recodes biologically impossible `0` entries in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` to `NaN` (preserving valid `0`s in `Pregnancies`), then imputes medians strictly on training folds.
  - *Breast Cancer:* Drops patient ID column and aligns target polarity so `1 = Malignant` and `0 = Benign`.
- **Algorithms & Calibration:** Evaluates **Logistic Regression** (native log-odds), **Random Forest**, **Support Vector Machine (RBF)**, and **XGBoost**, calibrating non-linear models via 5-fold cross-validated Platt scaling (`CalibratedClassifierCV(method="sigmoid", cv=5)`).
- **Model Selection & Metrics:** Selects the best model per disease strictly via 5-fold Stratified CV ROC-AUC on the training split (tie-breaker: lowest CV Brier score) and reports held-out test Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Brier Score, Log Loss, Confusion Matrix, Calibration Curve, and Permutation ROC-AUC Feature Importance.

---

## Step-by-Step Setup Guide

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. System Dependency for XGBoost (macOS only)

On macOS, `xgboost` requires the OpenMP runtime:

```bash
brew install libomp
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download Public Datasets

```bash
python scripts/download_datasets.py
```

Downloaded raw files are saved under `data/raw/`:
- `data/raw/heart_cleveland.data`
- `data/raw/pima_diabetes.csv`
- `data/raw/wdbc.data`

### 5. Train, Calibrate, Evaluate, and Save Models

```bash
python scripts/train_all.py
```

To train a single module:

```bash
python scripts/train_all.py --disease heart_disease
```

This persists `.joblib` artifacts and `evaluation_report.json` under `models/<disease_key>/` and diagnostic PNG figures under `reports/figures/<disease_key>/`.

### 6. Inspect Evaluation Reports (Optional)

```bash
python scripts/evaluate_models.py
```

### 7. Run Automated Tests

```bash
pytest -v
```

### 8. Launch the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## Limitations of Model Predictions

1. **Historical & Narrow Cohorts:** Public benchmark cohorts (e.g., 1988 Cleveland angiography referrals, NIDDK Pima Indian women $\ge 21$ years, 1995 Wisconsin FNA cytopathology cases) have prevalence rates and demographic distributions that do not represent general clinical populations.
2. **Missingness & Imputation Uncertainty:** High missingness in specific fields (such as `Insulin` and `SkinThickness` in Pima Diabetes) introduces variance when imputed values are used.
3. **Observational Correlations vs. Causation:** Feature importances reflect predictive associations within the cohort, not causal clinical mechanisms.
4. **No Longitudinal or Multi-Modal Context:** Tabular snapshots exclude medication history, clinical notes, imaging, and longitudinal biomarker trajectories.
