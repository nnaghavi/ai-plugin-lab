"""Wires Stage 6 (capture) -> AI Plugin (Stage 7-9) -> overlay drawing into
one background loop, and exposes thread-safe accessors for server.py.

This file, like overlay.py, is deliberately plugin-agnostic: it only calls
`plugin.process(frame, ...)` from the AIPlugin interface and draws whatever
Detections come back.

Unlike the lab's first version, the video source is no longer fixed for the
process's whole lifetime: the background thread here starts immediately and
runs idle until the web UI's "Video Source" panel calls start_source() (or
run.py does, if a default source is configured) — see stop_source()/
start_source() below. This is what lets you switch between an RTSP camera,
a local webcam, and a video file without restarting the app.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import cv2
import numpy as np

from app.capture import VideoSourceCapture
from app.overlay import draw_overlay
from app.plugin_base import AIPlugin

LOG = logging.getLogger("pipeline")


def _placeholder_jpeg(text: str, width: int = 640, height: int = 360) -> bytes:
    """A simple static frame shown while no video source is running, so the
    live view visibly reflects "stopped" instead of freezing on whatever the
    last real frame happened to be."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    cv2.putText(
        frame, text, (24, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 150, 150), 2, cv2.LINE_AA
    )
    ok, buffer = cv2.imencode(".jpg", frame)
    return buffer.tobytes() if ok else b""


_STOPPED_JPEG = _placeholder_jpeg("video source stopped")


class PipelineRunner:
    def __init__(
        self,
        plugin: AIPlugin,
        capture_defaults: dict[str, Any] | None = None,
        jpeg_quality: int = 85,
    ):
        self.plugin = plugin
        self.jpeg_quality = int(jpeg_quality)
        # Applied to every capture this runner starts, regardless of which
        # source type the researcher picks (target_fps, frame size, ...) —
        # the web UI's Video Source panel only chooses type + value, not
        # these, to keep that control small and focused.
        self.capture_defaults = dict(capture_defaults or {})

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # One condition variable guards both the latest encoded frame and
        # the latest stats snapshot. server.py's MJPEG endpoint blocks on it
        # (via wait_for_next_jpeg below) instead of polling, so idle browser
        # tabs cost ~nothing.
        self._condition = threading.Condition()
        self._latest_jpeg: bytes | None = _STOPPED_JPEG
        # Incremented every time _latest_jpeg changes. Needed because
        # _latest_jpeg is never None after construction (there's always at
        # least the "stopped" placeholder) — without a version counter,
        # a naive "wait only if None" check would never block again once
        # the placeholder was set, turning the MJPEG stream into a busy
        # loop re-sending a stale frame. Confirmed this exact bug by
        # actually clicking Stop in a browser and watching the video freeze
        # on the last live frame instead of switching to the placeholder.
        self._frame_version = 0
        self._latest_stats: dict[str, Any] = {}

        # Guards self.capture and self._source_meta, which start_source()/
        # stop_source() (called from the FastAPI request thread) write and
        # _run() (the background pipeline thread) reads every iteration.
        self._capture_lock = threading.Lock()
        self.capture: VideoSourceCapture | None = None
        self._source_meta: dict[str, Any] = {"type": None, "value": None}

        self._fps_window: list[float] = []
        self._frame_index = 0

    def start(self) -> None:
        """Start the background processing thread. Idle until start_source()."""
        self._thread = threading.Thread(target=self._run, name="pipeline-runner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Full shutdown for process exit — stops the source too."""
        self._stop_event.set()
        self.stop_source()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # -- video source control (called from server.py's /api/source/*) ----

    def start_source(self, source_type: str, source_value: str) -> dict[str, Any]:
        """Stop whatever source is currently running (if any) and start a new one."""
        capture = VideoSourceCapture(source_type, source_value, **self.capture_defaults)
        self._install_capture(capture, source_type, capture.display_value())
        capture.start()
        return self.get_source_status()

    def stop_source(self) -> dict[str, Any]:
        self._install_capture(None, None, None)
        with self._condition:
            self._latest_jpeg = _STOPPED_JPEG
            self._frame_version += 1
            self._latest_stats = {"connected": False, "fps": 0.0}
            self._condition.notify_all()
        return self.get_source_status()

    def get_source_status(self) -> dict[str, Any]:
        with self._capture_lock:
            capture = self.capture
            meta = dict(self._source_meta)
        if capture is None:
            return {**meta, "running": False, "connected": False, "last_error": None}
        return {
            **meta,
            "running": True,
            "connected": capture.connected,
            "last_error": capture.last_error,
        }

    def _install_capture(
        self,
        capture: VideoSourceCapture | None,
        source_type: str | None,
        display_value: str | None,
    ) -> None:
        with self._capture_lock:
            previous = self.capture
            self.capture = capture
            self._source_meta = {"type": source_type, "value": display_value}
        if previous is not None:
            try:
                previous.stop()
            except Exception:
                LOG.exception("error stopping previous video source")

    def get_latest_jpeg(self, timeout: float = 2.0) -> bytes | None:
        """Return whatever the latest encoded frame is right now — the
        "stopped" placeholder if no source has ever produced a real frame
        yet. There is always *something* to return from construction
        onward, so this effectively never actually blocks; use
        wait_for_next_jpeg() instead if you specifically need to wait for
        the frame to change (e.g. streaming to a browser without busy-looping)."""
        with self._condition:
            if self._latest_jpeg is None:
                self._condition.wait(timeout=timeout)
            return self._latest_jpeg

    def wait_for_next_jpeg(
        self, after_version: int | None, timeout: float = 2.0
    ) -> tuple[bytes | None, int]:
        """Block (up to timeout) until a frame newer than `after_version` is
        published, then return (jpeg_bytes, version_of_that_jpeg).

        Pass `after_version=None` the first time to get the current frame
        immediately without waiting; pass back the version you got each
        time after that. This is what /stream.mjpg uses so it blocks
        between real updates instead of busy-looping re-sending an
        unchanged frame — get_latest_jpeg() alone cannot do this once
        _latest_jpeg is permanently non-None (see the comment on
        self._frame_version above; a real bug here was caught by actually
        clicking Stop in a browser and watching the stream freeze instead
        of switching to the placeholder)."""
        with self._condition:
            if after_version is not None and self._frame_version <= after_version:
                self._condition.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_version

    def get_stats(self) -> dict[str, Any]:
        with self._condition:
            stats = dict(self._latest_stats)
        stats["source"] = self.get_source_status()
        return stats

    # -- internals -----------------------------------------------------

    def _run(self) -> None:
        while not self._stop_event.is_set():
            with self._capture_lock:
                capture = self.capture
            if capture is None:
                time.sleep(0.2)
                continue

            item = capture.read(timeout=1.0)
            if item is None:
                # Source still connecting/reconnecting, or was stopped in
                # between — either way, nothing new to draw this tick.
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
                    "connected": capture.connected,
                    "last_capture_error": capture.last_error,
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
                    self._frame_version += 1
                    self._latest_stats = stats
                    self._condition.notify_all()
            except Exception:
                LOG.exception("pipeline iteration failed; dropping this frame and continuing")
                continue

    def _publish_idle_stats(self) -> None:
        with self._capture_lock:
            capture = self.capture
        with self._condition:
            self._latest_stats = {
                **self._latest_stats,
                "fps": 0.0,
                "connected": capture.connected if capture else False,
                "last_capture_error": capture.last_error if capture else None,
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
