"""CLI script to summarize saved evaluation reports and regenerate diagnostic plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_all import _format_comparison_table  # noqa: E402
from src.config import DISEASE_CONFIGS  # noqa: E402
from src.predictor import load_evaluation_report  # noqa: E402
from src.visualization import save_evaluation_figures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display saved evaluation metrics and regenerate diagnostic plots."
    )
    parser.add_argument(
        "--disease",
        choices=["all", *DISEASE_CONFIGS.keys()],
        default="all",
        help="Evaluate a specific disease module or all modules.",
    )
    args = parser.parse_args()

    keys = list(DISEASE_CONFIGS.keys()) if args.disease == "all" else [args.disease]
    for disease_key in keys:
        report = load_evaluation_report(disease_key)
        print(f"\n=== Evaluation Summary: {report['display_name']} ===")
        print(f"Best Model: {report['best_model_name']} ({report['selection_criterion']})")
        print(_format_comparison_table(report).to_string(index=False))
        saved_figs = save_evaluation_figures(report)
        print(f"Regenerated figures: {[str(p) for p in saved_figs]}")


if __name__ == "__main__":
    main()
