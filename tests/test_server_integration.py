"""HTTP-level integration test for app/server.py's routes.

Uses a stub AIPlugin (no InsightFace/camera involved) so this only needs
fastapi + httpx installed — see requirements-dev.txt. Run with:
    python -m unittest discover -s tests -v

This deliberately does not exercise /stream.mjpg (an infinite generator that
needs a real running pipeline to terminate meaningfully) — the JPEG-encoding
logic it depends on is covered by tests/test_overlay.py instead.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.server as server_module  # noqa: E402
from app.server import create_app  # noqa: E402


class StubRunner:
    """Minimal stand-in for PipelineRunner — server.py only needs these methods."""

    def __init__(self):
        self.stats = {"fps": 12.3, "detections": 1, "active_tracks": 1, "connected": True}
        self._source_running = False
        self._source_type = None
        self._source_value = None

    def get_latest_jpeg(self, timeout: float = 2.0):
        return b"\xff\xd8\xff\xd9"  # minimal (invalid but non-empty) JPEG bytes

    def get_source_status(self):
        return {
            "type": self._source_type,
            "value": self._source_value,
            "running": self._source_running,
            "connected": self._source_running,
            "last_error": None,
        }

    def start_source(self, source_type, source_value):
        if source_type not in {"rtsp", "webcam", "file"}:
            raise ValueError(f"unknown source_type: {source_type!r}")
        if not str(source_value or "").strip():
            raise ValueError("value is required")
        self._source_running = True
        self._source_type = source_type
        self._source_value = source_value
        return self.get_source_status()

    def stop_source(self):
        self._source_running = False
        self._source_type = None
        self._source_value = None
        return self.get_source_status()

    def get_stats(self):
        return dict(self.stats)


class StubPlugin:
    """Minimal stand-in for FaceRecognitionPlugin, exercising the same
    AIPlugin.handle_command / get_runtime_params / set_runtime_params
    contract that server.py's routes are written against."""

    name = "stub-plugin"

    def __init__(self):
        self.params = {"recognition_threshold": 0.48, "min_quality": 0.45}
        self.people = [{"person_id": "p1", "display_name": "Alice", "template_count": 1}]

    def get_runtime_params(self):
        return dict(self.params)

    def set_runtime_params(self, values):
        self.params.update(values)

    def handle_command(self, command, payload):
        if command == "list_people":
            return {"people": self.people}
        if command == "delete_person":
            before = len(self.people)
            self.people = [p for p in self.people if p["person_id"] != payload["person_id"]]
            return {"deleted": len(self.people) != before}
        if command == "enroll_image":
            if not payload.get("image_bytes"):
                raise ValueError("no face found in the uploaded image")
            return {"person_id": "p2", "template_id": "t1", "display_name": payload["display_name"]}
        if command == "enroll_track":
            if payload.get("track_id") != "known-track":
                raise ValueError("no recognizable face captured yet for this track_id")
            return {"person_id": "p3", "template_id": "t2", "display_name": payload["display_name"]}
        raise NotImplementedError(command)


class ServerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.runner = StubRunner()
        self.plugin = StubPlugin()
        self.app = create_app(self.runner, self.plugin)
        self.client = TestClient(self.app)

    def test_index_page_serves_html(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("DouranEye", response.text)

    def test_stats_endpoint(self):
        response = self.client.get("/api/stats")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["detections"], 1)

    def test_source_starts_stopped(self):
        response = self.client.get("/api/source")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["running"])

    def test_source_start_and_stop(self):
        response = self.client.post(
            "/api/source/start", json={"type": "file", "value": "/tmp/sample.mp4"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["running"])
        self.assertEqual(body["type"], "file")

        response = self.client.get("/api/source")
        self.assertTrue(response.json()["running"])

        response = self.client.post("/api/source/stop")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["running"])

    def test_source_start_rejects_bad_type(self):
        response = self.client.post(
            "/api/source/start", json={"type": "not-a-type", "value": "x"}
        )
        self.assertEqual(response.status_code, 400)

    def test_source_start_rejects_empty_value(self):
        response = self.client.post("/api/source/start", json={"type": "rtsp", "value": ""})
        self.assertEqual(response.status_code, 400)

    def test_upload_video_success_returns_a_usable_path(self):
        content = b"fake video bytes for upload test"
        response = self.client.post(
            "/api/upload-video",
            files={"file": ("clip.mp4", content, "video/mp4")},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        saved_path = Path(body["path"])
        try:
            self.assertTrue(saved_path.is_file())
            self.assertEqual(body["size_bytes"], len(content))
            self.assertEqual(saved_path.read_bytes(), content)
        finally:
            saved_path.unlink(missing_ok=True)

    def test_upload_video_rejects_empty_file(self):
        response = self.client.post(
            "/api/upload-video",
            files={"file": ("clip.mp4", b"", "video/mp4")},
        )
        self.assertEqual(response.status_code, 400)

    def test_upload_video_enforces_size_limit(self):
        original_limit = server_module._MAX_UPLOAD_VIDEO_BYTES
        server_module._MAX_UPLOAD_VIDEO_BYTES = 10
        try:
            response = self.client.post(
                "/api/upload-video",
                files={"file": ("clip.mp4", b"x" * 100, "video/mp4")},
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn("upload limit", response.json()["detail"])
        finally:
            server_module._MAX_UPLOAD_VIDEO_BYTES = original_limit

    def test_upload_video_unknown_extension_falls_back_to_mp4(self):
        response = self.client.post(
            "/api/upload-video",
            files={"file": ("clip.weirdext", b"some bytes", "application/octet-stream")},
        )
        self.assertEqual(response.status_code, 200)
        saved_path = Path(response.json()["path"])
        try:
            self.assertEqual(saved_path.suffix, ".mp4")
        finally:
            saved_path.unlink(missing_ok=True)

    def test_get_and_set_params(self):
        response = self.client.get("/api/params")
        self.assertEqual(response.json()["recognition_threshold"], 0.48)

        response = self.client.post("/api/params", json={"recognition_threshold": 0.6})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["recognition_threshold"], 0.6)

    def test_list_and_delete_people(self):
        response = self.client.get("/api/people")
        self.assertEqual(len(response.json()["people"]), 1)

        response = self.client.delete("/api/people/p1")
        self.assertTrue(response.json()["deleted"])

        response = self.client.get("/api/people")
        self.assertEqual(len(response.json()["people"]), 0)

    def test_enroll_image_success(self):
        ok, buffer = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertTrue(ok)
        response = self.client.post(
            "/api/enroll/image",
            data={"display_name": "Bob"},
            files={"image": ("bob.jpg", buffer.tobytes(), "image/jpeg")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["display_name"], "Bob")

    def test_enroll_track_unknown_returns_400(self):
        response = self.client.post(
            "/api/enroll/track",
            json={"display_name": "Carol", "track_id": "not-a-real-track"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("no recognizable face", response.json()["detail"])

    def test_enroll_track_known_succeeds(self):
        response = self.client.post(
            "/api/enroll/track",
            json={"display_name": "Carol", "track_id": "known-track"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["display_name"], "Carol")

    def test_enroll_track_missing_fields_returns_400(self):
        response = self.client.post("/api/enroll/track", json={"display_name": "Carol"})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
