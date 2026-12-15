# Deepfake Detector

A Streamlit app that analyzes uploaded images with a pretrained Hugging Face classifier.

## Current milestone: image analysis

- Detects up to six faces in an image with OpenCV.
- Shows Real and AI-manipulated scores for each face.
- Analyzes the full image if no face is detected.

## Run locally

Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Model

The default is [prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model). Change the model in the app sidebar.

## Limitation

Scores are estimates, not proof that media is real or manipulated. The model and this demo have not been validated for consequential decisions.
