from __future__ import annotations

import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from transformers import pipeline

DEFAULT_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"


@st.cache_resource(show_spinner="Loading the model for the first time…")
def load_classifier(model_id: str):
    """Download the selected model once, then reuse it across Streamlit reruns."""
    return pipeline("image-classification", model=model_id)


@st.cache_resource
def load_face_detector():
    """Load OpenCV's built-in face detector."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(path)
    if detector.empty():
        raise RuntimeError("OpenCV could not load its face detector.")
    return detector


def find_faces(image: Image.Image, max_faces: int = 6) -> list[Image.Image]:
    """Find face regions and return them as separate PIL images."""
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    boxes = load_face_detector().detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48),
    )
    # Show the largest faces first.
    boxes = sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)

    crops = []
    for x, y, width, height in boxes[:max_faces]:
        # Add a little padding around each detected face.
        pad_x, pad_y = int(width * 0.15), int(height * 0.15)
        left = max(0, x - pad_x)
        top = max(0, y - pad_y)
        right = min(rgb.shape[1], x + width + pad_x)
        bottom = min(rgb.shape[0], y + height + pad_y)
        crops.append(Image.fromarray(rgb[top:bottom, left:right]))

    return crops


def class_scores(image: Image.Image, model_id: str) -> dict[str, float]:
    """Return normalized Real and Fake scores from the selected model."""
    classifier = load_classifier(model_id)
    predictions = classifier(image.convert("RGB"), top_k=None)
    id2label = classifier.model.config.id2label

    real_score = None
    fake_score = None

    for prediction in predictions:
        label = str(prediction["label"])
        normalized = label.strip().lower()

        # Some Transformers models return LABEL_0 instead of the class name.
        if normalized.startswith("label_"):
            try:
                class_id = int(normalized.split("_")[-1])
                normalized = str(id2label[class_id]).lower()
            except (ValueError, KeyError):
                pass

        score = float(prediction["score"])
        if any(word in normalized for word in ("fake", "manipulated", "synthetic", "ai-generated")):
            fake_score = score
        elif any(word in normalized for word in ("real", "authentic", "original")):
            real_score = score

    if real_score is None or fake_score is None:
        raise ValueError("This model must have Real and Fake class labels.")

    total = real_score + fake_score
    if total == 0:
        return {"real": 0.5, "fake": 0.5}
    return {"real": real_score / total, "fake": fake_score / total}


def main():
    st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️")
    st.title("🕵️ Deepfake Detector")
    st.write("Upload an image to inspect model scores for detected faces.")

    model_id = st.sidebar.text_input(
        "Hugging Face model ID",
        value=os.getenv("DEEPFAKE_MODEL", DEFAULT_MODEL),
    )

    st.sidebar.caption(
        "Scores are estimates, not proof. This demo has not been validated for consequential decisions."
    )

    upload = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if upload is None:
        st.info("Choose an image file to begin.")
        return

    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Analyze image", type="primary"):
        with st.spinner("Finding faces and analyzing…"):
            try:
                faces = find_faces(image)
                if not faces:
                    st.info("No face was detected, so the whole image will be analyzed.")
                    faces = [image]

                for number, face in enumerate(faces, start=1):
                    result = class_scores(face, model_id)
                    st.subheader("Face " + str(number) if len(faces) > 1 else "Result")
                    left, right = st.columns(2)
                    left.metric("Real score", f"{result['real']:.1%}")
                    right.metric("AI-manipulated score", f"{result['fake']:.1%}")
                    st.progress(result["fake"], text="AI-manipulated score")

            except Exception as error:
                st.error(f"Analysis failed: {error}")


if __name__ == "__main__":
    main()
