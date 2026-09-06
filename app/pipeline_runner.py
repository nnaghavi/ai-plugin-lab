"""Wires Stage 6 (capture) -> AI Plugin (Stage 7-9) -> overlay drawing into
one background loop, and exposes thread-safe accessors for server.py.

This file, like overlay.py, is deliberately plugin-agnostic: it only calls
`plugin.process(frame, ...)` from the AIPlugin interface and draws whatever
Detections come back.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import cv2

from app.capture import RtspCapture
from app.overlay import draw_overlay
from app.plugin_base import AIPlugin

LOG = logging.getLogger("pipeline")


class PipelineRunner:
    def __init__(
        self,
        capture: RtspCapture,
        plugin: AIPlugin,
        jpeg_quality: int = 85,
    ):
        self.capture = capture
        self.plugin = plugin
        self.jpeg_quality = int(jpeg_quality)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # One condition variable guards both the latest encoded frame and
        # the latest stats snapshot. server.py's MJPEG endpoint blocks on it
        # instead of polling, so idle browser tabs cost ~nothing.
        self._condition = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._latest_stats: dict[str, Any] = {}

        self._fps_window: list[float] = []
        self._frame_index = 0

    def start(self) -> None:
        self.capture.start()
        self._thread = threading.Thread(target=self._run, name="pipeline-runner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.capture.stop()

    def get_latest_jpeg(self, timeout: float = 2.0) -> bytes | None:
        with self._condition:
            if self._latest_jpeg is None:
                self._condition.wait(timeout=timeout)
            return self._latest_jpeg

    def get_stats(self) -> dict[str, Any]:
        with self._condition:
            return dict(self._latest_stats)

    # -- internals -----------------------------------------------------

    def _run(self) -> None:
        while not self._stop_event.is_set():
            item = self.capture.read(timeout=1.0)
            if item is None:
                # No frame yet (camera still connecting/reconnecting) — let
                # the stats panel reflect that instead of going stale/silent.
                self._publish_idle_stats()
                continue

            frame, captured_at = item
            # Everything below is one try/except on purpose: an unhandled
            # exception here runs inside this background thread, which has
            # no supervisor — if it escapes, the thread dies *silently*
            # (Python only prints "Exception in thread ..." to stderr) and
            # the web UI is left showing the last frame forever with no
            # obvious indication that processing has actually stopped.
            # Catching broadly here and continuing to the next frame is
            # deliberately safer than a narrower catch that might miss a
            # failure mode in overlay drawing/JPEG encoding/stats merging.
            try:
                result = self.plugin.process(frame, self._frame_index, captured_at)
                self._frame_index += 1

                stats: dict[str, Any] = {
                    **result.stats,
                    "fps": self._update_fps(),
                    "connected": self.capture.connected,
                    "last_capture_error": self.capture.last_error,
                }

                annotated = draw_overlay(frame, result.detections, stats, self.plugin.name)
                ok, buffer = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if not ok:
                    LOG.warning("JPEG encoding failed for frame %d", self._frame_index)
                    continue

                with self._condition:
                    self._latest_jpeg = buffer.tobytes()
                    self._latest_stats = stats
                    self._condition.notify_all()
            except Exception:
                LOG.exception("pipeline iteration failed; dropping this frame and continuing")
                continue

    def _publish_idle_stats(self) -> None:
        with self._condition:
            self._latest_stats = {
                **self._latest_stats,
                "fps": 0.0,
                "connected": self.capture.connected,
                "last_capture_error": self.capture.last_error,
            }
            self._condition.notify_all()

    def _update_fps(self) -> float:
        now = time.monotonic()
        self._fps_window.append(now)
        cutoff = now - 5.0
        self._fps_window = [moment for moment in self._fps_window if moment >= cutoff]
        if len(self._fps_window) < 2:
            return 0.0
        span = self._fps_window[-1] - self._fps_window[0]
        if span <= 0:
            # Two frames landed on the same time.monotonic() tick (its
            # resolution is coarser than you'd expect on some platforms,
            # and this can genuinely happen at high frame rates) — confirmed
            # by hitting a real ZeroDivisionError here while testing against
            # a synthetic capture with no throttling.
            return 0.0
        return (len(self._fps_window) - 1) / span
