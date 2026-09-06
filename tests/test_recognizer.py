"""Tests for the recognition decision (app/plugins/face_recognition/recognizer.py).

Needs only numpy — no camera, no InsightFace, no onnxruntime, no FastAPI.
Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app" / "plugins" / "face_recognition"))

import numpy as np  # noqa: E402

from gallery import FaceGallery  # noqa: E402
from recognizer import FaceRecognizer  # noqa: E402


def unit_vector(index: int, dimension: int = 512) -> list[float]:
    vector = np.zeros(dimension, dtype=np.float32)
    vector[index] = 1.0
    return vector.tolist()


class FaceRecognizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.gallery = FaceGallery(Path(self.tmpdir.name) / "gallery.json")
        self.recognizer = FaceRecognizer(self.gallery, threshold=0.5, candidate_limit=20)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_unknown_when_gallery_is_empty(self):
        result = self.recognizer.recognize(unit_vector(0))
        self.assertEqual(result.status, "unknown")
        self.assertIsNone(result.similarity)

    def test_matched_when_similarity_above_threshold(self):
        self.gallery.enroll("Alice", unit_vector(0))
        result = self.recognizer.recognize(unit_vector(0))
        self.assertEqual(result.status, "matched")
        self.assertEqual(result.display_name, "Alice")
        self.assertAlmostEqual(result.similarity, 1.0, places=4)

    def test_unknown_when_similarity_below_threshold(self):
        self.gallery.enroll("Alice", unit_vector(0))
        result = self.recognizer.recognize(unit_vector(1))  # orthogonal -> similarity 0.0
        self.assertEqual(result.status, "unknown")
        self.assertAlmostEqual(result.similarity, 0.0, places=4)

    def test_picks_best_of_several_candidates(self):
        self.gallery.enroll("Alice", unit_vector(0))
        self.gallery.enroll("Bob", unit_vector(1))
        result = self.recognizer.recognize(unit_vector(1))
        self.assertEqual(result.display_name, "Bob")

    def test_threshold_is_live_tunable(self):
        self.gallery.enroll("Alice", unit_vector(0))
        near_miss = np.zeros(512, dtype=np.float32)
        near_miss[0] = 0.6
        near_miss[1] = 0.8  # unit vector, similarity to Alice = 0.6
        self.recognizer.threshold = 0.9
        self.assertEqual(self.recognizer.recognize(near_miss.tolist()).status, "unknown")
        self.recognizer.threshold = 0.5
        self.assertEqual(self.recognizer.recognize(near_miss.tolist()).status, "matched")


if __name__ == "__main__":
    unittest.main()
