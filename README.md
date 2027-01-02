# Deepfake Detector

A Streamlit app that analyzes images and short videos with a pretrained Hugging Face classifier.

## Features

- Preview face crops before viewing image scores.
- Analyze videos up to 60 seconds and 100 MB by sampling frames.
- Track analysis progress and inspect frame timestamps and highest-scoring moments.
- Download per-frame video scores as JSON.
- Evaluate a labeled image set and report accuracy, balanced accuracy, precision, recall, F1, and a confusion matrix.
- Compare two model IDs on the same labeled set.
- Use a pretrained Hugging Face classifier; the project does not train a large model from scratch.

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

## Benchmark

The Kaggle Real and Fake Face Detection dataset is included as a normalized archive in `datasets/real-fake-face-detection.zip`. On this dataset, the pretrained model scored 1,768 of 2,041 images and skipped 273 without a detected face. Accuracy was **50.6%** and balanced accuracy was **50.4%**, which is close to chance. Results are saved in `reports/benchmark-results.json` with per-image predictions in `reports/benchmark-predictions.csv`. These figures describe this dataset only; its `fake` images are manipulated samples and the results do not establish performance on current AI-generated media. See [EVALUATION.md](EVALUATION.md) for details and [DATASET.md](DATASET.md) for attribution and license terms.

## Demo

The app is deployed at <https://deepfake-detector-bktyfperhm4dy9slyfrain.streamlit.app/>. A two-minute recording outline is in [DEMO_SCRIPT.md](DEMO_SCRIPT.md).

## Limitation

Scores are estimates, not proof that media is real or manipulated. This demo has not been validated for consequential decisions.
