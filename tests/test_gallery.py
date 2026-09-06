"""Tests for the local face gallery (app/plugins/face_recognition/gallery.py).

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


def unit_vector(index: int, dimension: int = 512) -> list[float]:
    vector = np.zeros(dimension, dtype=np.float32)
    vector[index] = 1.0
    return vector.tolist()


class FaceGalleryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.gallery_path = Path(self.tmpdir.name) / "gallery.json"
        self.gallery = FaceGallery(self.gallery_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_enroll_and_list(self):
        self.gallery.enroll("Alice", unit_vector(0), quality_score=0.9)
        self.gallery.enroll("Bob", unit_vector(1), quality_score=0.8)
        people = self.gallery.list_people()
        names = {p["display_name"] for p in people}
        self.assertEqual(names, {"Alice", "Bob"})
        self.assertTrue(all(p["template_count"] == 1 for p in people))

    def test_enroll_same_name_adds_template_not_duplicate_person(self):
        self.gallery.enroll("Alice", unit_vector(0))
        self.gallery.enroll("alice", unit_vector(2))  # case-insensitive match
        people = self.gallery.list_people()
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["template_count"], 2)

    def test_enroll_rejects_missing_name(self):
        with self.assertRaises(ValueError):
            self.gallery.enroll("   ", unit_vector(0))

    def test_delete_person(self):
        result = self.gallery.enroll("Alice", unit_vector(0))
        self.assertTrue(self.gallery.delete_person(result["person_id"]))
        self.assertEqual(self.gallery.list_people(), [])

    def test_delete_unknown_person_returns_false(self):
        self.assertFalse(self.gallery.delete_person("does-not-exist"))

    def test_persists_across_reload(self):
        self.gallery.enroll("Alice", unit_vector(0))
        reloaded = FaceGallery(self.gallery_path)
        self.assertEqual(len(reloaded.list_people()), 1)

    def test_all_templates_flat_shape(self):
        self.gallery.enroll("Alice", unit_vector(0))
        flat = self.gallery.all_templates()
        self.assertEqual(len(flat), 1)
        person_id, display_name, embedding = flat[0]
        self.assertEqual(display_name, "Alice")
        self.assertEqual(len(embedding), 512)


if __name__ == "__main__":
    unittest.main()
