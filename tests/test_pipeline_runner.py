"""End-to-end test of app/pipeline_runner.py driving a fake capture + a
stub plugin through real background threads, real JPEG encoding, and the
real get_latest_jpeg()/get_stats() condition-variable handoff.

No camera, no InsightFace — a FakeCapture stands in for RtspCapture (same
public interface: start/stop/read/connected/last_error) so this test
exercises the actual threading/encoding code for real, just not against a
real RTSP source.
Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline_runner import PipelineRunner  # noqa: E402
from app.plugin_base import AIPlugin, Detection, PluginResult  # noqa: E402


class FakeCapture:
    """Same public shape as app.capture.RtspCapture, no real camera."""

    def __init__(self, frame: np.ndarray):
        self.frame = frame
        self.connected = True
        self.last_error = None
        self._stopped = False

    def start(self):
        pass

    def stop(self):
        self._stopped = True

    def read(self, timeout: float = 1.0):
        if self._stopped:
            return None
        return self.frame, time.monotonic()


class CountingPlugin(AIPlugin):
    """Draws one fixed box and counts how many frames it has seen."""

    name = "counting-plugin"

    def __init__(self):
        self.frames_seen = 0

    def process(self, frame, frame_index, monotonic_time) -> PluginResult:
        self.frames_seen += 1
        detection = Detection(
            bbox=(5, 5, 40, 40),
            track_id="track-1",
            label="test",
            color=(0, 255, 0),
        )
        return PluginResult(
            detections=[detection],
            stats={"detections": 1, "active_tracks": 1, "frames_seen": self.frames_seen},
        )


class PipelineRunnerTests(unittest.TestCase):
    def test_runner_produces_jpeg_and_merged_stats(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        capture = FakeCapture(frame)
        plugin = CountingPlugin()
        runner = PipelineRunner(capture, plugin, jpeg_quality=80)

        runner.start()
        try:
            jpeg_bytes = runner.get_latest_jpeg(timeout=3.0)
            self.assertIsNotNone(jpeg_bytes, "pipeline never produced a frame")
            # A real JPEG starts with the SOI marker 0xFFD8.
            self.assertEqual(jpeg_bytes[:2], b"\xff\xd8")

            # Let a few more frames go through so stats reflect real activity.
            time.sleep(0.3)
            stats = runner.get_stats()
            self.assertEqual(stats["detections"], 1)
            self.assertEqual(stats["active_tracks"], 1)
            self.assertGreater(stats["frames_seen"], 0)
            self.assertTrue(stats["connected"])
            self.assertIn("fps", stats)
        finally:
            runner.stop()

        # After stop(), the background thread must have actually exited.
        self.assertFalse(runner._thread.is_alive())

    def test_plugin_exception_does_not_kill_the_loop(self):
        """A single bad frame must not take down the whole pipeline thread."""

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        capture = FakeCapture(frame)

        class FlakyPlugin(AIPlugin):
            name = "flaky"

            def __init__(self):
                self.calls = 0

            def process(self, frame, frame_index, monotonic_time):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("simulated failure on the first frame")
                return PluginResult(detections=[], stats={"calls": self.calls})

        plugin = FlakyPlugin()
        runner = PipelineRunner(capture, plugin)
        runner.start()
        try:
            jpeg_bytes = runner.get_latest_jpeg(timeout=3.0)
            self.assertIsNotNone(jpeg_bytes, "pipeline thread died after the first frame raised")
            self.assertGreaterEqual(plugin.calls, 2)
        finally:
            runner.stop()


if __name__ == "__main__":
    unittest.main()
