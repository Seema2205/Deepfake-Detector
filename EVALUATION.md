# Evaluating the detector

The evaluation script compares the pretrained model's predictions with labels in a local image dataset. It uses one face detected per image, matching the web app. Images without a detected face are listed as skipped and are not scored.

The checked-in benchmark archive is the Kaggle **Real and Fake Face Detection** dataset, containing 1,081 real and 960 manipulated face images. Its `training_real` and `training_fake` directories were renamed to `real` and `fake` for this evaluator. The dataset labels describe the source dataset and do not establish general performance on current AI-generated faces or videos. See [DATASET.md](DATASET.md) for attribution and license details.

## Folder layout

After extracting `datasets/real-fake-face-detection.zip`, the evaluator expects exactly two class folders:

```text
dataset/
├── real/
│   ├── image-001.jpg
│   └── image-002.png
└── fake/
    ├── image-101.jpg
    └── image-102.png
```

Supported formats are JPG, JPEG, PNG, and WEBP. At least one scored image from both classes is required to calculate metrics.

## Run

```bash
python -m pip install -r requirements.txt
python evaluate.py path/to/dataset --output results.json --threshold 0.5
```

The project report is saved in `reports/benchmark-results.json` and the per-image predictions in `reports/benchmark-predictions.csv`. Re-run the command above to reproduce them.

## Recorded run

Model: `prithivMLmods/Deep-Fake-Detector-v2-Model`, fake threshold `0.5`.

- Images found: 2,041 (1,081 real, 960 fake)
- Images scored: 1,768 (897 real, 871 fake)
- Images skipped because no face was detected: 273 (184 real, 89 fake)
- Accuracy: 0.506
- Balanced accuracy: 0.504
- Confusion matrix (true rows Real/Fake, predicted columns Real/Fake): `[[559, 338], [536, 335]]`
- Fake precision: 0.498; recall: 0.385; F1: 0.434

The scores are close to chance on the scored subset. The dataset is not a held-out evaluation set for this model, and its fake class contains manipulated images rather than a comprehensive sample of current AI-generated media. This run is an accuracy note for this project exercise, not proof of real-world performance.

The first run downloads the selected Hugging Face model. You can choose another compatible model with `--model MODEL_ID`.

## Reading the metrics

- **Accuracy:** share of all images classified correctly.
- **Balanced accuracy:** average recall across the Real and Fake classes; useful when class counts differ.
- **Fake threshold:** minimum fake score needed to label an image fake; it defaults to 0.5.
- **Precision:** among images called fake, share that are labeled fake.
- **Recall:** among images labeled fake, share the model found.
- **F1:** a combined measure of precision and recall.
- **Confusion matrix:** rows are true labels and columns are predictions, ordered Real then Fake.

This dataset was not created as a held-out test set for the selected model, and may overlap with model training data. Treat these metrics as a reproducible project exercise on this dataset, not an unbiased estimate of real-world accuracy. Keep the dataset source, class counts, model ID, and skipped files with results. This image benchmark does not test video accuracy.

## Compare two models

Run both models against the same held-out folders and threshold:

```bash
python compare_models.py path/to/dataset --model-a MODEL_A --model-b MODEL_B --threshold 0.5 --output comparison.json
```

The comparison shows accuracy, balanced accuracy, and Fake precision, recall, and F1 for each model. Keep the dataset and threshold identical when comparing models.
