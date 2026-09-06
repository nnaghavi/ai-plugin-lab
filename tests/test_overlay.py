"""Tests for the plugin-agnostic drawing code (app/overlay.py).

Needs numpy + opencv-python-headless — no InsightFace, no onnxruntime, no
FastAPI, no camera.
Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.overlay import draw_overlay  # noqa: E402
from app.plugin_base import Detection  # noqa: E402


class OverlayTests(unittest.TestCase):
    def test_preserves_frame_shape_and_dtype(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [
            Detection(bbox=(10, 10, 100, 100), track_id="abc123def", label="unknown", color=(0, 0, 255)),
        ]
        annotated = draw_overlay(
            frame,
            detections,
            {"detections": 1, "active_tracks": 1, "fps": 12.3},
            "face-recognition",
        )
        self.assertEqual(annotated.shape, frame.shape)
        self.assertEqual(annotated.dtype, frame.dtype)

    def test_does_not_mutate_input_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        original = frame.copy()
        detections = [
            Detection(bbox=(5, 5, 50, 50), track_id="xyz", label="Alice 0.81", color=(0, 200, 0)),
        ]
        draw_overlay(frame, detections, {}, "face-recognition")
        self.assertTrue(np.array_equal(frame, original))

    def test_handles_no_detections(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        annotated = draw_overlay(frame, [], {}, "face-recognition")
        self.assertEqual(annotated.shape, frame.shape)

    def test_handles_missing_stats_keys_gracefully(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        # No KeyError even with an empty stats dict.
        draw_overlay(frame, [], {}, "face-recognition")


if __name__ == "__main__":
    unittest.main()
