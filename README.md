# Deepfake Lens

An educational Streamlit demo for exploring pretrained image-classification signals on images and short videos. It detects faces with OpenCV, scores face crops with a Hugging Face model, and averages sampled-frame scores for video.

> **Important:** Scores are not proof of authenticity. This prototype has no published or independently validated accuracy evaluation. It can produce false positives and false negatives, especially on unfamiliar generators, compressed media, and real-world footage. Do not use it to make consequential decisions about a person.

## Run locally

Python 3.10 or newer is recommended. A first run downloads model weights from Hugging Face and may take several minutes.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a JPG, PNG, or WEBP image, or a short MP4, MOV, or AVI video (up to 100 MB). Video sampling is capped at 24 frames.

## Model

The default is [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model). Change the model in the sidebar or set `DEEPFAKE_MODEL`. The model must be a Transformers image-classification checkpoint whose labels identify both Real and Fake classes.

## Current scope

- Image: detect up to six faces and show per-face class scores. When no face is detected, analyze the whole image and label that fallback clearly.
- Video: sample frames across the clip, score the largest detected face (or full frame if no face is found), average the scores, and chart the sampled scores.
- Face detection uses OpenCV's built-in Haar cascade to keep setup simple; it is not a state-of-the-art face detector.

## Accuracy and evaluation

No accuracy or benchmark result is claimed by this demo. To make a meaningful evaluation, use a documented test split not used for model training, report class balance, accuracy, precision, recall, F1, and a confusion matrix, and document the video/frame aggregation policy. Avoid tuning against the test set. Follow each dataset's terms and consent requirements; do not commit private or restricted media.

## Deployment

This is ready to run locally. For Streamlit Community Cloud, publish this repository, select `app.py`, and use `requirements.txt` for dependencies. Model download size and CPU memory can affect free-tier startup. The model provider and Streamlit hosting may process uploaded content; use non-sensitive test media and review their current terms before deploying.

## Learning roadmap

1. Learn image tensors, CNNs, and vision transformers; try the app on varied sample images.
2. Inspect face crops and compare the model's scores with its model card.
3. Build a carefully documented, small benchmark evaluation and confusion matrix.
4. Compare models or improve face detection, then deploy and record a short demo.

