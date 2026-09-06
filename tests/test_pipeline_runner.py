"""End-to-end test of app/pipeline_runner.py driving a fake capture + a
stub plugin through real background threads, real JPEG encoding, and the
real get_latest_jpeg()/get_stats() condition-variable handoff.

No camera, no InsightFace — a FakeCapture stands in for
app.capture.VideoSourceCapture (same public interface: start/stop/read/
connected/last_error) so this test exercises the actual threading/encoding
code for real, just not against a real video source. It is injected via
PipelineRunner._install_capture(), the same internal seam start_source()
uses, so start_source()'s own logic (building a real VideoSourceCapture) is
exercised separately in test_start_source_builds_a_real_capture below.
Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline_runner import PipelineRunner  # noqa: E402
from app.plugin_base import AIPlugin, Detection, PluginResult  # noqa: E402


def _wait_until(predicate, timeout=3.0, interval=0.05):
    """Poll predicate() until it's truthy or timeout elapses.

    Needed because get_latest_jpeg() now returns the "stopped" placeholder
    JPEG immediately (non-blocking) whenever nothing real has been produced
    yet — correct behavior for the live view, but it means tests can no
    longer assume get_latest_jpeg() itself waits for the background thread
    to actually run the plugin.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class FakeCapture:
    """Same public shape as app.capture.VideoSourceCapture, no real camera."""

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
    def test_idle_by_default_no_source_running(self):
        runner = PipelineRunner(CountingPlugin())
        runner.start()
        try:
            status = runner.get_source_status()
            self.assertFalse(status["running"])
            self.assertFalse(status["connected"])
            # A placeholder frame is served immediately, not None — the
            # live view should show "stopped", not hang/freeze.
            jpeg_bytes = runner.get_latest_jpeg(timeout=1.0)
            self.assertIsNotNone(jpeg_bytes)
            self.assertEqual(jpeg_bytes[:2], b"\xff\xd8")
        finally:
            runner.stop()

    def test_installed_capture_produces_jpeg_and_merged_stats(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        capture = FakeCapture(frame)
        plugin = CountingPlugin()
        runner = PipelineRunner(plugin, jpeg_quality=80)

        runner.start()
        try:
            runner._install_capture(capture, "fake", "fake-source")
            produced = _wait_until(lambda: "detections" in runner.get_stats())
            self.assertTrue(produced, "pipeline never produced a real (non-placeholder) frame")

            jpeg_bytes = runner.get_latest_jpeg(timeout=3.0)
            self.assertIsNotNone(jpeg_bytes)
            # A real JPEG starts with the SOI marker 0xFFD8.
            self.assertEqual(jpeg_bytes[:2], b"\xff\xd8")

            stats = runner.get_stats()
            self.assertEqual(stats["detections"], 1)
            self.assertEqual(stats["active_tracks"], 1)
            self.assertGreater(stats["frames_seen"], 0)
            self.assertTrue(stats["connected"])
            self.assertIn("fps", stats)

            source = runner.get_source_status()
            self.assertTrue(source["running"])
            self.assertEqual(source["type"], "fake")
        finally:
            runner.stop()

        # After stop(), the background thread must have actually exited.
        self.assertFalse(runner._thread.is_alive())

    def test_stop_source_shows_placeholder_and_clears_status(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        capture = FakeCapture(frame)
        runner = PipelineRunner(CountingPlugin())
        runner.start()
        try:
            runner._install_capture(capture, "fake", "fake-source")

            status = runner.stop_source()
            self.assertFalse(status["running"])
            self.assertTrue(capture._stopped, "stop_source() must stop the underlying capture")

            jpeg_bytes = runner.get_latest_jpeg(timeout=1.0)
            self.assertIsNotNone(jpeg_bytes)
        finally:
            runner.stop()

    def test_switching_source_stops_the_previous_one(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        first = FakeCapture(frame)
        second = FakeCapture(frame)
        runner = PipelineRunner(CountingPlugin())
        runner.start()
        try:
            runner._install_capture(first, "fake", "first")
            runner._install_capture(second, "fake", "second")

            self.assertTrue(first._stopped, "starting a new source must stop the previous one")
            self.assertFalse(second._stopped)
            self.assertEqual(runner.get_source_status()["value"], "second")
        finally:
            runner.stop()

    def test_start_source_builds_a_real_video_source_capture(self):
        """start_source() itself (not the _install_capture test seam) must
        reject a bad value before ever touching cv2, via the real
        VideoSourceCapture constructor."""
        runner = PipelineRunner(CountingPlugin())
        runner.start()
        try:
            with self.assertRaises(ValueError):
                runner.start_source("rtsp", "")  # empty value is rejected
            with self.assertRaises(ValueError):
                runner.start_source("webcam", "not-an-integer")
            with self.assertRaises(ValueError):
                runner.start_source("not-a-real-type", "whatever")
        finally:
            runner.stop()

    def test_wait_for_next_jpeg_does_not_busy_loop_when_nothing_changes(self):
        """Regression test for a real bug: found by clicking Stop in an
        actual browser and watching the live view freeze on the last frame
        forever instead of switching to the "stopped" placeholder, because
        get_latest_jpeg() alone can never block again once _latest_jpeg is
        permanently non-None. wait_for_next_jpeg() must still genuinely
        block for close to the full timeout when nothing new is published,
        proving it isn't just spinning and returning stale data instantly."""
        runner = PipelineRunner(CountingPlugin())
        runner.start()
        try:
            _jpeg, version = runner.wait_for_next_jpeg(None, timeout=0.5)
            started = time.monotonic()
            frame_bytes, same_version = runner.wait_for_next_jpeg(version, timeout=0.5)
            elapsed = time.monotonic() - started
            self.assertEqual(same_version, version, "nothing published a new frame")
            self.assertIsNotNone(frame_bytes)
            self.assertGreaterEqual(
                elapsed, 0.4, "returned almost instantly instead of blocking for the timeout"
            )
        finally:
            runner.stop()

    def test_wait_for_next_jpeg_wakes_up_promptly_on_stop(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        capture = FakeCapture(frame)
        runner = PipelineRunner(CountingPlugin())
        runner.start()
        try:
            runner._install_capture(capture, "fake", "fake-source")
            _wait_until(lambda: "detections" in runner.get_stats())
            _jpeg, version = runner.wait_for_next_jpeg(None, timeout=0.1)

            def stop_soon():
                time.sleep(0.3)
                runner.stop_source()

            stopper = threading.Thread(target=stop_soon, daemon=True)
            stopper.start()
            started = time.monotonic()
            frame_bytes, new_version = runner.wait_for_next_jpeg(version, timeout=5.0)
            elapsed = time.monotonic() - started
            stopper.join()

            self.assertNotEqual(new_version, version)
            self.assertEqual(frame_bytes[:2], b"\xff\xd8")
            self.assertLess(
                elapsed, 2.0, "should wake up promptly when stopped, not wait out the full timeout"
            )
        finally:
            runner.stop()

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
        runner = PipelineRunner(plugin)
        runner.start()
        try:
            runner._install_capture(capture, "fake", "fake-source")
            reached_second_call = _wait_until(lambda: plugin.calls >= 2)
            self.assertTrue(
                reached_second_call,
                "pipeline thread died after the first frame raised "
                f"(plugin.calls={plugin.calls})",
            )
        finally:
            runner.stop()


if __name__ == "__main__":
    unittest.main()
