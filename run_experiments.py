from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from seizure_lr.datasets import demo_dataset_catalog, load_bundles, load_dataset_catalog
from seizure_lr.experiments_full import ExperimentSettings, run_all_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run epileptic seizure logistic-regression experiments.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "datasets.example.json"),
        help="Path to the dataset config JSON."
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs"),
        help="Directory for tables and figures."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on synthetic demo datasets instead of local files."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.demo:
        dataset_configs = demo_dataset_catalog()
        base_dir = PROJECT_ROOT
    else:
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(
                f"Dataset config not found: {config_path}\n"
                "Either create the file or run with --demo first."
            )
        dataset_configs = load_dataset_catalog(config_path)
        base_dir = PROJECT_ROOT

    bundles = load_bundles(dataset_configs, base_dir=base_dir)
    settings = ExperimentSettings(random_state=args.seed)
    run_all_experiments(bundles=bundles, output_dir=args.output_dir, settings=settings)
    print(f"Experiment run complete. Outputs written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
