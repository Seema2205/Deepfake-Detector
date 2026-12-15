# Deepfake Detector

A Streamlit app that analyzes images and short videos with a pretrained Hugging Face classifier.

## Features

- Detect faces in images and show Real and AI-manipulated scores.
- Sample video frames, score them, and display an average.
- Use a configurable Hugging Face image-classification model.

## Run locally

Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Model

The default model is [prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model). You can change it in the app sidebar.

## Limitation

Scores are estimates, not proof that media is real or manipulated. This demo has no validated accuracy benchmark.
