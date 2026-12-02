"""CLI entry point to run strictly isolated external validation (IDRiD, Messidor-2, etc.)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.netrarakshak.config import MODELS_DIR
from src.netrarakshak.external_validation import (
    EXTERNAL_VALIDATION_DIR,
    evaluate_external_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated external validation on IDRiD, Messidor-2, or custom labelled DR datasets."
    )
    parser.add_argument("--dataset", required=True, help="Dataset label, e.g. 'IDRiD' or 'Messidor-2'.")
    parser.add_argument("--csv", required=True, type=Path, help="Path to ground-truth label CSV.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Root folder containing dataset images.")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best_model.pt", help="5-class checkpoint.")
    parser.add_argument("--stage1-checkpoint", type=Path, default=None, help="Optional binary Stage-1 checkpoint.")
    parser.add_argument("--id-col", default=None, help="Explicit image ID column name.")
    parser.add_argument("--label-col", default=None, help="Explicit DR grade (0-4) column name.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=EXTERNAL_VALIDATION_DIR)
    args = parser.parse_args()

    report = evaluate_external_dataset(
        csv_path=args.csv,
        images_dir=args.images_dir,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        stage1_checkpoint_path=args.stage1_checkpoint,
        id_col=args.id_col,
        label_col=args.label_col,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
