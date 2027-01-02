# Two-minute demo outline

Use the live Streamlit app at <https://deepfake-detector-bktyfperhm4dy9slyfrain.streamlit.app/>.

1. **0:00–0:15 — Intro:** “This is a first-year-friendly deepfake detector. It uses pretrained Hugging Face weights and OpenCV face detection; I did not train a large model from scratch.”
2. **0:15–0:45 — Image:** Upload a clear face image, run analysis, point out the detected crop and Real / AI-manipulated scores. Explain that near-even scores are marked inconclusive.
3. **0:45–1:15 — Video:** Upload a short video with a clearly visible face, sample frames, and show the per-frame chart and highest-scoring timestamps. Mention that frames without detected faces are not scored.
4. **1:15–1:45 — Evaluation:** Show `reports/benchmark-results.json` and explain that the model was evaluated on the Kaggle Real and Fake Face Detection dataset, using the source `training_real` and `training_fake` folders renamed to `real` and `fake`. State the actual scored/skipped counts and metrics from the report.
5. **1:45–2:00 — Limits:** “These results describe this dataset only; they do not prove how the model performs on new AI generators or every video. Scores are estimates, not proof.”

Replace this outline with a recorded demo video before presenting the project as having completed that deliverable.
