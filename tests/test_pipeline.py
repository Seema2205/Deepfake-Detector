import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import app
import evaluate


class PipelineTests(unittest.TestCase):
    def test_inconclusive_band_marks_even_split(self):
        self.assertTrue(app.is_inconclusive(0.50))
        self.assertTrue(app.is_inconclusive(0.59))
        self.assertFalse(app.is_inconclusive(0.61))

    def test_video_skips_frames_without_faces(self):
        frame = Image.new("RGB", (32, 32))
        progress = []
        with patch("app.find_faces", side_effect=[[], [frame]]), patch(
            "app.class_scores", return_value={"real": 0.2, "fake": 0.8}
        ):
            result = app.analyze_video_frames(
                [(0.0, frame), (1.0, frame)], "test-model", lambda done, total: progress.append((done, total))
            )

        self.assertEqual(result["frames_sampled"], 2)
        self.assertEqual(result["frames_analyzed"], 1)
        self.assertEqual(result["timestamps_seconds"], [1.0])
        self.assertEqual(result["average_fake_score"], 0.8)
        self.assertEqual(progress, [(1, 2), (2, 2)])

    def test_evaluation_does_not_score_images_without_faces(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for label in ("real", "fake"):
                folder = root / label
                folder.mkdir()
                Image.new("RGB", (32, 32)).save(folder / "sample.png")

            with patch("evaluate.find_faces", return_value=[]), patch(
                "evaluate.class_scores"
            ) as classifier:
                with self.assertRaisesRegex(ValueError, "No images could be scored"):
                    evaluate.evaluate(root, "test-model")
            classifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
