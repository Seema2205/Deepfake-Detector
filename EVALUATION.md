# Evaluating the detector

The evaluation script compares model predictions with labels in a local image dataset.

## Folder layout

Use exactly two class folders:

```text
dataset/
├── real/
│   ├── image-001.jpg
│   └── image-002.png
└── fake/
    ├── image-101.jpg
    └── image-102.png
```

Supported formats are JPG, JPEG, PNG, and WEBP. The script checks one detected face per image, or uses the full image when no face is detected.

## Run

```bash
python -m pip install -r requirements.txt
python evaluate.py path/to/dataset --output results.json --threshold 0.5
```

The first run downloads the selected Hugging Face model. You can choose another compatible model with `--model MODEL_ID`.

## Reading the metrics

- **Accuracy:** share of all images classified correctly.
- **Balanced accuracy:** average recall across the Real and Fake classes; useful when class counts differ.
- **Fake threshold:** minimum fake score needed to label an image fake; it defaults to 0.5.
- **Precision:** among images called fake, share that are labeled fake.
- **Recall:** among images labeled fake, share the model found.
- **F1:** a combined measure of precision and recall.
- **Confusion matrix:** rows are true labels and columns are predictions, ordered Real then Fake.

Run the script on a held-out test set that the model did not train on. Keep the dataset source, class counts, model ID, and any skipped files with your results. A small benchmark does not establish performance on new deepfakes or everyday media.

## Compare two models

Run both models against the same held-out folders and threshold:

```bash
python compare_models.py path/to/dataset --model-a MODEL_A --model-b MODEL_B --threshold 0.5 --output comparison.json
```

The comparison shows accuracy, balanced accuracy, and Fake precision, recall, and F1 for each model. Keep the dataset and threshold identical when comparing models.
