# Deepfake Detector

A Streamlit app that analyzes uploaded images and short videos with a pretrained Hugging Face classifier.

## Features

- Detect faces in images and show Real and AI-manipulated scores.
- Sample video frames, score them, and show an average with a simple chart.
- Change the Hugging Face model in the app sidebar.

## Run locally

Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Default model

[prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)

## Limitation

Scores are estimates, not proof that media is real or manipulated. This demo has not been validated for consequential decisions.
