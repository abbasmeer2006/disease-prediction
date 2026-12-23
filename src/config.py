"""Centralized configuration, paths, and schema metadata for all disease modules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MEDICAL_DISCLAIMER = (
    "EDUCATIONAL RESEARCH DISCLAIMER: This AI-Based Disease Risk Prediction System is "
    "strictly an educational and research demonstration using public historical datasets. "
    "It is NOT a certified medical device and MUST NOT be used for clinical diagnosis, "
    "screening, prognosis, or treatment decisions. Statistical risk estimates reflect "
    "patterns within specific study cohorts and may not generalize to other populations. "
    "Always consult a qualified healthcare professional for medical evaluation."
)

RISK_BANDS: tuple[tuple[float, str, str], ...] = (
    (0.30, "Low Risk", "#16a34a"),
    (0.60, "Moderate Risk", "#d97706"),
    (1.01, "Elevated Risk", "#dc2626"),
)


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata and validation specification for a single input feature."""

    name: str
    label: str
    kind: Literal["numeric", "categorical", "binary"]
    unit: str
    description: str
    min_value: float | None = None
    max_value: float | None = None
    default_value: float | int = 0.0
    step: float = 1.0
    options: dict[int, str] | None = None
    zero_as_missing: bool = False


@dataclass(frozen=True)
class DiseaseConfig:
    """Configuration for a single disease prediction module."""

    key: str
    display_name: str
    dataset_name: str
    source_url: str
    backup_urls: tuple[str, ...]
    raw_filename: str
    target_column: str
    positive_label: str
    negative_label: str
    description: str
    limitations: str
    features: tuple[FeatureSpec, ...]
    test_size: float = 0.2
    random_state: int = 42

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def numeric_features(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "numeric"]

    @property
    def categorical_features(self) -> list[str]:
        return [f.name for f in self.features if f.kind in ("categorical", "binary")]

    @property
    def zero_as_missing_features(self) -> list[str]:
        return [f.name for f in self.features if f.zero_as_missing]


HEART_DISEASE_CONFIG = DiseaseConfig(
    key="heart_disease",
    display_name="Heart Disease Risk",
    dataset_name="UCI Heart Disease (Cleveland Cohort)",
    source_url="https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    backup_urls=(
        "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
    ),
    raw_filename="heart_cleveland.data",
    target_column="target",
    positive_label="Angiographic Heart Disease Present (>50% vessel narrowing)",
    negative_label="No Significant Heart Disease",
    description=(
        "Estimates the probability of angiographically significant coronary artery disease "
        "from 13 demographic, clinical, ECG, and exercise stress-test measurements "
        "(UCI Cleveland cohort, n=303)."
    ),
    limitations=(
        "Trained on a 1988 Cleveland Clinic referral cohort (n=303) undergoing angiography; "
        "cohort prevalence (~46%) is substantially higher than the general population, "
        "and missing values exist in 'ca' and 'thal'."
    ),
    features=(
        FeatureSpec("age", "Age", "numeric", "years", "Patient age in years.", 20, 100, 54, 1.0),
        FeatureSpec(
            "sex",
            "Biological Sex",
            "binary",
            "",
            "Biological sex recorded in the clinical dataset.",
            options={1: "Male (1)", 0: "Female (0)"},
            default_value=1,
        ),
        FeatureSpec(
            "cp",
            "Chest Pain Type",
            "categorical",
            "",
            "Chest pain classification at presentation.",
            options={
                1: "Typical Angina (1)",
                2: "Atypical Angina (2)",
                3: "Non-anginal Pain (3)",
                4: "Asymptomatic (4)",
            },
            default_value=3,
        ),
        FeatureSpec(
            "trestbps",
            "Resting Blood Pressure",
            "numeric",
            "mm Hg",
            "Resting systolic blood pressure on hospital admission.",
            80,
            220,
            130,
            1.0,
        ),
        FeatureSpec(
            "chol",
            "Serum Cholesterol",
            "numeric",
            "mg/dL",
            "Total serum cholesterol concentration.",
            100,
            600,
            240,
            1.0,
        ),
        FeatureSpec(
            "fbs",
            "Fasting Blood Sugar > 120 mg/dL",
            "binary",
            "",
            "Whether fasting blood sugar exceeds 120 mg/dL.",
            options={0: "No (<= 120 mg/dL)", 1: "Yes (> 120 mg/dL)"},
            default_value=0,
        ),
        FeatureSpec(
            "restecg",
            "Resting ECG Result",
            "categorical",
            "",
            "Resting electrocardiographic findings.",
            options={
                0: "Normal (0)",
                1: "ST-T Wave Abnormality (1)",
                2: "Probable/Definite LV Hypertrophy (2)",
            },
            default_value=0,
        ),
        FeatureSpec(
            "thalach",
            "Maximum Heart Rate Achieved",
            "numeric",
            "bpm",
            "Peak heart rate achieved during exercise stress testing.",
            60,
            220,
            150,
            1.0,
        ),
        FeatureSpec(
            "exang",
            "Exercise-Induced Angina",
            "binary",
            "",
            "Whether angina occurred during exercise testing.",
            options={0: "No (0)", 1: "Yes (1)"},
            default_value=0,
        ),
        FeatureSpec(
            "oldpeak",
            "ST Depression (Oldpeak)",
            "numeric",
            "mm",
            "ST depression induced by exercise relative to rest.",
            0.0,
            7.0,
            1.0,
            0.1,
        ),
        FeatureSpec(
            "slope",
            "Peak Exercise ST Slope",
            "categorical",
            "",
            "Slope of the peak exercise ST segment.",
            options={1: "Upsloping (1)", 2: "Flat (2)", 3: "Downsloping (3)"},
            default_value=2,
        ),
        FeatureSpec(
            "ca",
            "Major Vessels Colored (Fluoroscopy)",
            "numeric",
            "vessels",
            "Number of major vessels (0-3) colored by fluoroscopy.",
            0,
            3,
            0,
            1.0,
        ),
        FeatureSpec(
            "thal",
            "Thallium Stress Test",
            "categorical",
            "",
            "Thallium myocardial perfusion scan defect classification.",
            options={
                3: "Normal (3)",
                6: "Fixed Defect (6)",
                7: "Reversible Defect (7)",
            },
            default_value=3,
        ),
    ),
)

DIABETES_CONFIG = DiseaseConfig(
    key="diabetes",
    display_name="Type 2 Diabetes Risk",
    dataset_name="Pima Indians Diabetes Dataset (NIDDK / OpenML #37)",
    source_url="https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    backup_urls=(
        "https://www.openml.org/data/get_csv/37/dataset_37_diabetes.arff",
    ),
    raw_filename="pima_diabetes.csv",
    target_column="Outcome",
    positive_label="Diabetes Positive (5-year onset)",
    negative_label="Diabetes Negative",
    description=(
        "Estimates the probability of diabetes onset within 5 years from 8 clinical and "
        "metabolic measurements (NIDDK Pima Indian female cohort, n=768)."
    ),
    limitations=(
        "All participants in the NIDDK cohort are females aged >= 21 of Pima Indian heritage "
        "(n=768). Zero entries in Glucose, BloodPressure, SkinThickness, Insulin, and BMI "
        "represent unrecorded clinical measurements and are treated as missing values."
    ),
    features=(
        FeatureSpec("Pregnancies", "Pregnancies", "numeric", "count", "Number of pregnancies.", 0, 20, 2, 1.0),
        FeatureSpec(
            "Glucose",
            "Plasma Glucose (2h OGTT)",
            "numeric",
            "mg/dL",
            "2-hour oral glucose tolerance test plasma glucose concentration.",
            40,
            250,
            115,
            1.0,
            zero_as_missing=True,
        ),
        FeatureSpec(
            "BloodPressure",
            "Diastolic Blood Pressure",
            "numeric",
            "mm Hg",
            "Diastolic arterial blood pressure.",
            20,
            140,
            72,
            1.0,
            zero_as_missing=True,
        ),
        FeatureSpec(
            "SkinThickness",
            "Triceps Skin Fold Thickness",
            "numeric",
            "mm",
            "Triceps skin fold thickness measurement.",
            5,
            100,
            29,
            1.0,
            zero_as_missing=True,
        ),
        FeatureSpec(
            "Insulin",
            "2-Hour Serum Insulin",
            "numeric",
            "mu U/mL",
            "2-hour serum insulin concentration.",
            10,
            900,
            125,
            1.0,
            zero_as_missing=True,
        ),
        FeatureSpec(
            "BMI",
            "Body Mass Index (BMI)",
            "numeric",
            "kg/m^2",
            "Weight in kg divided by height in meters squared.",
            15.0,
            70.0,
            32.0,
            0.1,
            zero_as_missing=True,
        ),
        FeatureSpec(
            "DiabetesPedigreeFunction",
            "Diabetes Pedigree Function",
            "numeric",
            "score",
            "Genetic risk score summarizing family history of diabetes.",
            0.05,
            2.50,
            0.37,
            0.01,
        ),
        FeatureSpec("Age", "Age", "numeric", "years", "Patient age in years.", 21, 90, 33, 1.0),
    ),
)

_WDBC_BASE_ATTRIBUTES: tuple[tuple[str, str, float, float, float, float], ...] = (
    ("radius", "Radius (mean distance from center to perimeter)", 5.0, 40.0, 14.1, 0.1),
    ("texture", "Texture (std dev of gray-scale values)", 5.0, 50.0, 19.3, 0.1),
    ("perimeter", "Perimeter", 30.0, 260.0, 92.0, 0.5),
    ("area", "Area", 100.0, 4500.0, 655.0, 5.0),
    ("smoothness", "Smoothness (local variation in radius lengths)", 0.03, 0.25, 0.096, 0.002),
    ("compactness", "Compactness (perimeter^2 / area - 1.0)", 0.01, 1.2, 0.104, 0.005),
    ("concavity", "Concavity (severity of concave portions of contour)", 0.0, 1.3, 0.089, 0.005),
    ("concave points", "Concave Points (number of concave contour portions)", 0.0, 0.35, 0.049, 0.002),
    ("symmetry", "Symmetry", 0.05, 0.70, 0.181, 0.005),
    ("fractal dimension", "Fractal Dimension ('coastline approximation' - 1)", 0.01, 0.25, 0.063, 0.002),
)

_WDBC_STAT_GROUPS: tuple[tuple[str, str, float], ...] = (
    ("mean", "Mean", 1.0),
    ("se", "Standard Error", 0.25),
    ("worst", "Worst (Largest Mean)", 1.3),
)


def _build_breast_cancer_features() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    # Match exact column order of UCI wdbc.data / sklearn load_breast_cancer:
    # 10 'mean' features, then 10 'se' ('error') features, then 10 'worst' features.
    for stat_prefix, stat_label, scale in _WDBC_STAT_GROUPS:
        for attr_key, attr_desc, min_v, max_v, default_v, step_v in _WDBC_BASE_ATTRIBUTES:
            col_name = f"{stat_prefix} {attr_key}"
            scaled_min = round(min_v * (0.05 if stat_prefix == "se" else 1.0), 4)
            scaled_max = round(max_v * (1.6 if stat_prefix == "worst" else 1.0), 4)
            scaled_default = round(default_v * scale, 4)
            scaled_step = round(step_v * (0.5 if stat_prefix == "se" else 1.0), 4)
            specs.append(
                FeatureSpec(
                    name=col_name,
                    label=f"{stat_label} {attr_key.title()}",
                    kind="numeric",
                    unit="cell-nucleus metric",
                    description=f"{stat_label} of {attr_desc.lower()} across digitized FNA cell nuclei.",
                    min_value=scaled_min,
                    max_value=scaled_max,
                    default_value=scaled_default,
                    step=max(scaled_step, 0.0001),
                )
            )
    return tuple(specs)


BREAST_CANCER_CONFIG = DiseaseConfig(
    key="breast_cancer",
    display_name="Breast Cancer Malignancy Risk",
    dataset_name="UCI Breast Cancer Wisconsin (Diagnostic) Dataset",
    source_url="https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
    backup_urls=(),
    raw_filename="wdbc.data",
    target_column="diagnosis",
    positive_label="Malignant Mass Characteristics",
    negative_label="Benign Mass Characteristics",
    description=(
        "Estimates malignancy probability from 30 quantitative morphological features "
        "extracted from digitized fine-needle aspirate (FNA) images of breast masses (n=569)."
    ),
    limitations=(
        "Features represent specialized cytopathology image measurements from digitized FNA "
        "slides (University of Wisconsin, 1995, n=569), not general screening demographics "
        "or mammography images."
    ),
    features=_build_breast_cancer_features(),
)

DISEASE_CONFIGS: dict[str, DiseaseConfig] = {
    HEART_DISEASE_CONFIG.key: HEART_DISEASE_CONFIG,
    DIABETES_CONFIG.key: DIABETES_CONFIG,
    BREAST_CANCER_CONFIG.key: BREAST_CANCER_CONFIG,
}
