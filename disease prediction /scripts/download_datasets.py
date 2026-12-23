"""CLI script to download public medical datasets into data/raw/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DISEASE_CONFIGS  # noqa: E402
from src.data_loader import download_dataset, load_and_split_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public UCI/NIDDK medical datasets into data/raw/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download datasets even if local files already exist.",
    )
    args = parser.parse_args()

    for disease_key, config in DISEASE_CONFIGS.items():
        print(f"Downloading {config.display_name} ({config.dataset_name})...")
        path = download_dataset(disease_key, force=args.force)
        bundle = load_and_split_dataset(disease_key, auto_download=False)
        summary = bundle.summary
        print(
            f"  Saved to: {path}\n"
            f"  Samples: {summary['total_samples']} "
            f"(train={summary['train_samples']}, test={summary['test_samples']}), "
            f"Features: {summary['num_features']}, "
            f"Positive Rate: {summary['positive_rate']:.1%}\n"
            f"  Missing before pipeline imputation: {summary['missing_values_before_imputation']}"
        )


if __name__ == "__main__":
    main()
