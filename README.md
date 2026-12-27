# Deepfake Detector

A Streamlit app that analyzes images and short videos with a pretrained Hugging Face classifier.

## Features

- Preview face crops before viewing image scores.
- Analyze videos up to 60 seconds and 100 MB by sampling frames.
- Track analysis progress and inspect frame timestamps and highest-scoring moments.
- Download per-frame video scores as JSON.
- Evaluate a labeled image set and report accuracy, balanced accuracy, precision, recall, F1, and a confusion matrix.
- Compare two model IDs on the same labeled set.

## Run the app

Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Evaluate a dataset

Arrange images in `real/` and `fake/` folders, then run:

```bash
python evaluate.py path/to/dataset --output results.json --csv-output predictions.csv --threshold 0.5
```

The JSON file contains summary metrics. The CSV file contains one prediction and both class scores per image. Set `--threshold` from 0 to 1 to change the fake-score cutoff (default: 0.5). Use a held-out test set that was not used to train the model; the report describes performance on that dataset only. Compare two models on the same set with `python compare_models.py path/to/dataset --model-a MODEL_A --model-b MODEL_B`.

## Default model

[prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)

## Limitation

Scores are estimates, not proof that media is real or manipulated. This demo has not been validated for consequential decisions.
