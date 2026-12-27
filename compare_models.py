from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two image-classification models on the same labeled dataset."
    )
    parser.add_argument("dataset_dir", type=Path, help="Folder containing real/ and fake/ subfolders.")
    parser.add_argument("--model-a", required=True, help="First Hugging Face model ID.")
    parser.add_argument("--model-b", required=True, help="Second Hugging Face model ID.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Fake-score cutoff from 0 to 1.")
    parser.add_argument("--output", type=Path, help="Optional path for a JSON comparison report.")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    rows = []
    for model_id in (args.model_a, args.model_b):
        print(f"\nEvaluating {model_id}")
        result = evaluate(args.dataset_dir, model_id, args.threshold)
        fake_metrics = result["per_class"]["Fake"]
        rows.append(
            {
                "model": model_id,
                "accuracy": result["accuracy"],
                "balanced_accuracy": result["balanced_accuracy"],
                "fake_precision": fake_metrics["precision"],
                "fake_recall": fake_metrics["recall"],
                "fake_f1": fake_metrics["f1-score"],
            }
        )

    print("\nModel comparison")
    print(f"{'Model':48} {'Accuracy':>9} {'Balanced':>9} {'Fake F1':>9}")
    for row in rows:
        print(
            f"{row['model'][:48]:48} "
            f"{row['accuracy']:>9.3f} "
            f"{row['balanced_accuracy']:>9.3f} "
            f"{row['fake_f1']:>9.3f}"
        )

    if args.output:
        args.output.write_text(
            json.dumps({"threshold": args.threshold, "models": rows}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
