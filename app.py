from __future__ import annotations

import json
import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from transformers import pipeline

DEFAULT_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"
MAX_IMAGE_MB = 20
MAX_VIDEO_MB = 100
MAX_VIDEO_SECONDS = 60
MAX_VIDEO_FRAMES = 24
UNCERTAINTY_BAND = 0.10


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
    """Return normalized Real and Fake scores."""

    classifier = load_classifier(model_id)

    predictions = classifier(
        image.convert("RGB"),
        top_k=None
    )

    id2label = classifier.model.config.id2label

    real_score = None
    fake_score = None

    for prediction in predictions:

        label = str(prediction["label"]).strip().lower()

        if label.startswith("label_"):
            try:
                class_id = int(label.split("_")[-1])
                label = str(id2label[class_id]).strip().lower()
            except (ValueError, KeyError):
                continue

        score = float(prediction["score"])

        if label in ("real", "realism", "authentic", "original"):
            real_score = score

        elif label in ("fake", "deepfake", "manipulated", "synthetic"):
            fake_score = score

    if real_score is None or fake_score is None:
        raise ValueError(
            f"Could not identify Real and Fake labels. "
            f"Model labels: {id2label}"
        )

    total = real_score + fake_score

    if total <= 0:
        raise ValueError("Invalid model scores.")

    return {
        "real": real_score / total,
        "fake": fake_score / total
    }


def is_inconclusive(fake_score: float) -> bool:
    """Treat scores close to an even split as inconclusive."""
    return abs(fake_score - 0.5) <= UNCERTAINTY_BAND


def sample_video_frames(video_bytes: bytes, sample_count: int = 12) -> list[tuple[float, Image.Image]]:
    """Read a video and return evenly spaced frames as RGB images."""
    # Close the temporary file before OpenCV opens it (needed on Windows).
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video.write(video_bytes)
        video_path = temp_video.name

    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            raise ValueError("Could not open this video. Try MP4, MOV, or AVI.")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise ValueError("The video has no readable frames.")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise ValueError("Could not read the video's frame rate.")
        duration_seconds = frame_count / fps
        if duration_seconds > MAX_VIDEO_SECONDS:
            raise ValueError(
                f"Please choose a video shorter than {MAX_VIDEO_SECONDS} seconds."
            )

        amount = max(1, min(sample_count, frame_count))
        frame_indexes = np.linspace(0, frame_count - 1, amount, dtype=int)
        frames = []

        for frame_index in frame_indexes:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if ok:
                # OpenCV reads BGR; PIL expects RGB.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append((float(frame_index / fps), Image.fromarray(rgb_frame)))

        if not frames:
            raise ValueError("No frames could be read from this video.")
        return frames
    finally:
        capture.release()
        os.unlink(video_path)


def analyze_video_frames(
    frames: list[tuple[float, Image.Image]],
    model_id: str,
    progress_callback=None,
) -> dict[str, object]:
    """Score detected faces and leave frames without a face unscored."""
    scores = []
    timestamps_seconds = []
    frames_with_face = 0

    for index, (timestamp, frame) in enumerate(frames, start=1):
        faces = find_faces(frame, max_faces=1)
        if faces:
            frames_with_face += 1
            timestamps_seconds.append(timestamp)
            scores.append(class_scores(faces[0], model_id)["fake"])
        if progress_callback:
            progress_callback(index, len(frames))

    return {
        "scores": scores,
        "timestamps_seconds": timestamps_seconds,
        "average_fake_score": float(np.mean(scores)) if scores else None,
        "frames_analyzed": len(scores),
        "frames_sampled": len(frames),
        "frames_with_face": frames_with_face,
    }


def main():
    st.set_page_config(page_title="Deepfake Detector")
    st.title(" Deepfake Detector")
    st.write("Analyze an image or a short video with a pretrained classifier.")

    model_id = st.sidebar.text_input(
        "Hugging Face model ID",
        value=os.getenv("DEEPFAKE_MODEL", DEFAULT_MODEL),
    )
    st.sidebar.caption(
        "Scores are estimates, not proof. This demo has not been validated for consequential decisions."
    )

    image_tab, video_tab = st.tabs(["Image", "Video"])

    with image_tab:
        upload = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_upload",
        )

        if upload is None:
            st.info("Choose an image file to begin.")
        elif upload.size > MAX_IMAGE_MB * 1024 * 1024:
            st.error(f"Please choose an image smaller than {MAX_IMAGE_MB} MB.")
        else:
            image = Image.open(upload).convert("RGB")
            st.image(image, caption="Uploaded image", use_container_width=True)

            if st.button("Analyze image", type="primary"):
                with st.spinner("Finding faces and analyzing…"):
                    try:
                        faces = find_faces(image)
                        if not faces:
                            st.warning(
                                "No face was detected, so no prediction was made. "
                                "Try a clear image with a visible, front-facing face."
                            )
                        else:
                            st.caption("These are the face crops sent to the classifier.")
                            columns = st.columns(min(len(faces), 3))
                            for index, face in enumerate(faces):
                                with columns[index % len(columns)]:
                                    st.image(face, caption=f"Face {index + 1}")

                        for number, face in enumerate(faces, start=1):
                            result = class_scores(face, model_id)
                            title = "Face " + str(number) if len(faces) > 1 else "Result"
                            st.subheader(title)
                            left, right = st.columns(2)
                            left.metric("Real score", f"{result['real']:.1%}")
                            right.metric("AI-manipulated score", f"{result['fake']:.1%}")
                            st.progress(result["fake"], text="AI-manipulated score")
                            if is_inconclusive(result["fake"]):
                                st.warning(
                                    "Inconclusive: the Real and AI-manipulated scores are "
                                    "close, so this model did not make a clear prediction."
                                )

                    except Exception as error:
                        st.error(f"Image analysis failed: {error}")

    with video_tab:
        video_upload = st.file_uploader(
            "Choose a short video",
            type=["mp4", "mov", "avi"],
            key="video_upload",
        )
        sample_count = st.slider(
            "Frames to sample",
            min_value=4,
            max_value=MAX_VIDEO_FRAMES,
            value=12,
        )

        if video_upload is not None:
            video_bytes = video_upload.getvalue()
            if len(video_bytes) > MAX_VIDEO_MB * 1024 * 1024:
                st.error(f"Please choose a video smaller than {MAX_VIDEO_MB} MB.")
            else:
                st.video(video_bytes)

                if st.button("Analyze video", type="primary"):
                    with st.spinner("Sampling frames and analyzing…"):
                        try:
                            frames = sample_video_frames(video_bytes, sample_count)
                            progress = st.progress(0, text="Analyzing sampled frames…")

                            def update_progress(completed, total):
                                progress.progress(
                                    completed / total,
                                    text=f"Analyzed frame {completed} of {total}",
                                )

                            result = analyze_video_frames(
                                frames, model_id, update_progress
                            )
                            if not result["scores"]:
                                st.warning(
                                    "No faces were detected in the sampled frames, so no "
                                    "prediction was made. Try a video with a clear, visible face."
                                )
                                return

                            st.metric(
                                "Average AI-manipulated score",
                                f"{result['average_fake_score']:.1%}",
                            )
                            st.caption(
                                f"Scored {result['frames_analyzed']} face-containing frames "
                                f"out of {result['frames_sampled']} sampled frames."
                            )
                            st.caption(
                                "Average of AI-manipulated scores across sampled frames. "
                                "This is an estimate, not a video-level probability."
                            )
                            if is_inconclusive(result["average_fake_score"]):
                                st.warning(
                                    "Inconclusive: the average score is close to an even split."
                                )
                            st.line_chart(
                                {"AI-manipulated score": result["scores"]}
                            )
                            st.dataframe(
                                [
                                    {"Time (seconds)": time, "AI-manipulated score": score}
                                    for time, score in zip(
                                        result["timestamps_seconds"], result["scores"]
                                    )
                                ],
                                use_container_width=True,
                            )
                            top_moments = sorted(
                                zip(result["timestamps_seconds"], result["scores"]),
                                key=lambda item: item[1],
                                reverse=True,
                            )[:3]
                            st.subheader("Highest-scoring moments")
                            for time, score in top_moments:
                                st.write(f"{time:.1f} seconds — {score:.1%}")

                            report = {
                                "model": model_id,
                                "average_ai_manipulated_score": result["average_fake_score"],
                                "frames": [
                                    {
                                        "time_seconds": time,
                                        "ai_manipulated_score": score,
                                    }
                                    for time, score in zip(
                                        result["timestamps_seconds"], result["scores"]
                                    )
                                ],
                            }
                            st.download_button(
                                "Download video scores (JSON)",
                                data=json.dumps(report, indent=2),
                                file_name="deepfake-video-scores.json",
                                mime="application/json",
                            )
                        except Exception as error:
                            st.error(f"Video analysis failed: {error}")


if __name__ == "__main__":
    main()
