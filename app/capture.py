"""Stage 6 — turn a live video source into decoded BGR frames.

In production DouranEye this stage is actually split across two hops:
  * On the Edge box, `deye-media` (edge/services/media) runs ffmpeg to push
    the camera's RTSP stream up into Cloud MediaMTX.
  * In the Cloud, face-worker (cloud/services/face-worker/face_worker.py)
    runs a *second* ffmpeg that pulls the MediaMTX path back out as raw
    frames, because the camera itself is only reachable from the Edge LAN.

This lab has no such hop to reproduce, and — unlike production — the
researcher using it may not always have a real IP camera in front of them.
So this file supports three interchangeable source types, all read the same
way via OpenCV's VideoCapture:

  - "rtsp":   a camera's RTSP URL (the production-equivalent case; camera
              and this machine must be reachable on the same LAN)
  - "file":   a local video file path on the machine running this lab —
              handy for testing without a live camera at all
  - "webcam": a local camera device attached to this machine (by index,
              e.g. 0), for a quick live test with no network camera needed

The web UI's "Video Source" panel picks one of these and calls
PipelineRunner.start_source(source_type, source_value).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

LOG = logging.getLogger("capture")

SOURCE_TYPES = ("rtsp", "file", "webcam")


def redact_rtsp_url(url: str) -> str:
    """Camera RTSP URLs commonly embed `user:password@host` — never log/show that."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if parsed.port:
            host = f"{host}:{parsed.port}"
        return f"{parsed.scheme}://{host}{parsed.path}"
    except Exception:
        return "<unparseable-rtsp-url>"


class VideoSourceCapture:
    """Background thread that keeps exactly one — the newest — frame ready.

    Older frames are dropped on purpose. For a live "what does the AI see
    right now" lab, a slightly stale frame is useless; it is much more
    useful to always hand the plugin the most recent frame and let it fall
    behind on frame *count* than to fall behind on *time* by processing a
    backlog.
    """

    def __init__(
        self,
        source_type: str,
        source_value: str,
        target_fps: float = 5.0,
        frame_width: int = 1280,
        frame_height: int = 720,
        reconnect_seconds: int = 3,
    ):
        self.source_type = str(source_type or "rtsp").strip().lower()
        if self.source_type not in SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {SOURCE_TYPES}, got {source_type!r}")

        if self.source_type == "webcam":
            try:
                self.source_value: str | int = int(source_value)
            except (TypeError, ValueError):
                raise ValueError("webcam source must be a device index, e.g. 0") from None
        else:
            self.source_value = str(source_value or "").strip()
            if not self.source_value:
                raise ValueError(f"{self.source_type} source requires a non-empty value")

        self.target_fps = max(0.1, float(target_fps))
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.reconnect_seconds = max(1, int(reconnect_seconds))

        # maxsize=1: only ever hold the newest frame (see class docstring).
        self._queue: "queue.Queue[tuple[np.ndarray, float]]" = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Exposed for the stats panel so the researcher can tell "no faces
        # detected" apart from "the source connection is actually down".
        self.connected = False
        self.last_error: str | None = None

    def display_value(self) -> str:
        """Value safe to show in the UI/logs — redacts RTSP credentials."""
        if self.source_type == "rtsp":
            return redact_rtsp_url(str(self.source_value))
        return str(self.source_value)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="video-source-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def read(self, timeout: float = 1.0) -> tuple[np.ndarray, float] | None:
        """Return (frame, monotonic_time) for the newest frame, or None on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # -- internals -----------------------------------------------------

    def _open(self) -> cv2.VideoCapture:
        if self.source_type == "webcam":
            # FFmpeg is the wrong backend for a local capture device; use
            # the platform's native one. Confirmed only against "no webcam
            # present" on this development machine (which correctly reports
            # not-opened, see below) — not against a real camera.
            preferred_backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
            capture = cv2.VideoCapture(int(self.source_value), preferred_backend)
            if not capture.isOpened():
                capture.release()
                # Fall back to OpenCV's auto-selected backend in case the
                # platform-preferred one above isn't actually available.
                capture = cv2.VideoCapture(int(self.source_value))
        else:
            # Works for both a network RTSP URL and a local file path —
            # confirmed directly for both.
            capture = cv2.VideoCapture(str(self.source_value), cv2.CAP_FFMPEG)
        # Keep OpenCV's internal buffer as small as possible so "newest
        # frame" stays close to "what the source is showing right now".
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _run(self) -> None:
        min_interval = 1.0 / self.target_fps
        label = self.display_value()
        while not self._stop_event.is_set():
            capture = self._open()

            if not capture.isOpened():
                self.connected = False
                self.last_error = f"could not open {self.source_type} source"
                LOG.warning(
                    "could not open %s source %r; retrying in %ss",
                    self.source_type,
                    label,
                    self.reconnect_seconds,
                )
                capture.release()
                self._wait(self.reconnect_seconds)
                continue

            LOG.info("connected to %s source %r", self.source_type, label)
            self.connected = True
            self.last_error = None
            next_process_at = time.monotonic()

            try:
                while not self._stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError("source stopped sending frames")

                    now = time.monotonic()
                    if now < next_process_at:
                        # Drain the stream at its native rate so OpenCV's
                        # decoder does not fall behind and accumulate
                        # latency, but only *publish* frames at target_fps.
                        continue
                    next_process_at = now + min_interval

                    if (
                        frame.shape[1] != self.frame_width
                        or frame.shape[0] != self.frame_height
                    ):
                        frame = cv2.resize(frame, (self.frame_width, self.frame_height))

                    self._publish(frame, now)
            except Exception as exc:
                self.connected = False
                self.last_error = str(exc)
                LOG.warning("%s source %r error: %s; reconnecting", self.source_type, label, exc)
            finally:
                capture.release()

            self._wait(self.reconnect_seconds)

    def _publish(self, frame: np.ndarray, when: float) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait((frame, when))
        except queue.Full:
            pass

    def _wait(self, seconds: int) -> None:
        deadline = time.monotonic() + seconds
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.2)
