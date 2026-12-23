"""CLI script to train, calibrate, evaluate, and save all disease prediction models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DISEASE_CONFIGS  # noqa: E402
from src.modeling import train_and_evaluate_disease  # noqa: E402
from src.visualization import save_evaluation_figures  # noqa: E402


def _format_comparison_table(report: dict) -> pd.DataFrame:
    rows = []
    best_key = report["best_model_key"]
    for model_key, data in report["models"].items():
        cv = data["cv_metrics"]
        tm = data["test_metrics"]
        rows.append(
            {
                "Algorithm": data["model_name"] + (" *" if model_key == best_key else ""),
                "Calibration": data["calibration_method"],
                "CV ROC-AUC": f"{cv['cv_roc_auc_mean']:.3f} +/- {cv['cv_roc_auc_std']:.3f}",
                "Test Acc": f"{tm['accuracy']:.3f}",
                "Test Prec": f"{tm['precision']:.3f}",
                "Test Rec": f"{tm['recall']:.3f}",
                "Test F1": f"{tm['f1_score']:.3f}",
                "Test ROC-AUC": f"{tm['roc_auc']:.3f}",
                "Test Brier": f"{tm['brier_score']:.3f}",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and persist calibrated ML models for all disease modules."
    )
    parser.add_argument(
        "--disease",
        choices=["all", *DISEASE_CONFIGS.keys()],
        default="all",
        help="Train a specific disease module or all modules.",
    )
    args = parser.parse_args()

    keys = list(DISEASE_CONFIGS.keys()) if args.disease == "all" else [args.disease]
    for disease_key in keys:
        config = DISEASE_CONFIGS[disease_key]
        print(f"\n=== Training {config.display_name} ({config.dataset_name}) ===")
        report = train_and_evaluate_disease(disease_key)
        saved_figs = save_evaluation_figures(report)
        table = _format_comparison_table(report)
        print(table.to_string(index=False))
        print(f"Selected best model (*): {report['best_model_name']} [{report['best_model_key']}]")
        print(f"Saved evaluation figures: {[str(p) for p in saved_figs]}")


if __name__ == "__main__":
    main()
