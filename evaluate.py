from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

from app import DEFAULT_MODEL, class_scores, find_faces

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def collect_images(dataset_dir: Path) -> list[tuple[Path, int]]:
    """Read labeled images from dataset_dir/real and dataset_dir/fake."""
    items = []
    for folder_name, label in (("real", 0), ("fake", 1)):
        class_dir = dataset_dir / folder_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected a folder named '{folder_name}' in {dataset_dir}")

        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_TYPES:
                items.append((path, label))
    return items


def evaluate(dataset_dir: Path, model_id: str, threshold: float = 0.5) -> dict:
    items = collect_images(dataset_dir)
    if not items:
        raise ValueError("No supported images found in the real/ and fake/ folders.")

    actual = []
    predicted = []
    skipped = []
    image_results = []

    for number, (path, true_label) in enumerate(items, start=1):
        print(f"[{number}/{len(items)}] {path.name}")
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")

            faces = find_faces(image, max_faces=1)
            if not faces:
                skipped.append({
                    "file": str(path),
                    "error": "No face detected; image was not scored."
                })
                continue

            scores = class_scores(faces[0], model_id)
            prediction = 1 if scores["fake"] >= threshold else 0

            actual.append(true_label)
            predicted.append(prediction)
            image_results.append({"file": str(path), "actual": true_label, "predicted": prediction, "real_score": scores["real"], "fake_score": scores["fake"], "threshold": threshold})
        except Exception as error:
            skipped.append({"file": str(path), "error": str(error)})

    if not actual:
        raise ValueError(
            "No images could be scored. Confirm both folders contain clear faces "
            "supported by the detector."
        )

    if set(actual) != {0, 1}:
        raise ValueError(
            "The scored dataset must contain at least one image from both real/ and fake/. "
            "Check skipped files and face detection."
        )

    return {
        "model": model_id,
        "fake_threshold": threshold,
        "dataset": str(dataset_dir),
        "images_found": len(items),
        "images_scored": len(actual),
        "images_skipped": len(skipped),
        "class_counts": {"Real": actual.count(0), "Fake": actual.count(1)},
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "per_class": classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            zero_division=0,
            output_dict=True,
        ),
        "skipped_files": skipped,
        "image_results": image_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the detector on labeled real/ and fake/ image folders."
    )
    parser.add_argument("dataset_dir", type=Path, help="Folder containing real/ and fake/ subfolders.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face image-classification model ID.")
    parser.add_argument("--output", type=Path, help="Optional path for a JSON results file.")
    parser.add_argument("--csv-output", type=Path, help="Optional path for per-image predictions as CSV.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Minimum fake score to label an image fake (0 to 1).")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    try:
        results = evaluate(args.dataset_dir, args.model, args.threshold)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print("\nEvaluation summary")
    print(f"Model: {results['model']}")
    print(f"Images scored: {results['images_scored']} / {results['images_found']}")
    print(f"Accuracy: {results['accuracy']:.3f}")
    print(f"Balanced accuracy: {results['balanced_accuracy']:.3f}")
    print(f"Class counts: {results['class_counts']}")
    print("Confusion matrix (rows=true, columns=predicted; Real, Fake):")
    for row in results["confusion_matrix"]:
        print(row)
    print("\nPer-class precision, recall, and F1:")
    for label in ("Real", "Fake"):
        metrics = results["per_class"][label]
        print(
            f"{label}: precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, f1={metrics['f1-score']:.3f}"
        )

    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {args.output}")

    if args.csv_output:
        with args.csv_output.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=["file", "actual", "predicted", "real_score", "fake_score", "threshold"],
            )
            writer.writeheader()
            writer.writerows(results["image_results"])
        print(f"Saved per-image scores to {args.csv_output}")


if __name__ == "__main__":
    main()
