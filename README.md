# Deepfake Detector

A Streamlit app that analyzes images and short videos with a pretrained Hugging Face classifier.

## Features

- Detect faces in images and show Real and AI-manipulated scores.
- Sample video frames, score them, and show an average with a chart.
- Evaluate a labeled image set and report accuracy, precision, recall, F1, and a confusion matrix.
- Change the Hugging Face model in the app sidebar or with the evaluator's --model option.

## Run the app

Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Evaluate a dataset

Arrange images in two folders:

```text
dataset/
├── real/
└── fake/
```

Then run:

```bash
python evaluate.py dataset --output results.json
```

Use a held-out test set that was not used to train the model. The report describes this model's performance on that dataset; it does not guarantee accuracy on other media.

## Default model

[prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)

## Limitation

Scores are estimates, not proof that media is real or manipulated. This demo has not been validated for consequential decisions.
