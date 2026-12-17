# Deepfake Detector

A Streamlit app that analyzes images and short videos with a pretrained Hugging Face classifier.

## Features

- Detect faces in images and show Real and AI-manipulated scores.
- Analyze videos up to 60 seconds and 100 MB by sampling frames.
- Show a score chart, frame timestamps, and the highest-scoring moments.
- Evaluate a labeled image set and report accuracy, precision, recall, F1, and a confusion matrix.

## Run the app

Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Evaluate a dataset

Arrange images in `real/` and `fake/` folders, then run:

```bash
python evaluate.py path/to/dataset --output results.json
```

Use a held-out test set that was not used to train the model. The report describes performance on that dataset only.

## Default model

[prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)

## Limitation

Scores are estimates, not proof that media is real or manipulated. This demo has not been validated for consequential decisions.
