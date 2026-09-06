"""Stage 6 — turn a live RTSP camera stream into decoded BGR frames.

In production DouranEye this stage is actually split across two hops:
  * On the Edge box, `deye-media` (edge/services/media) runs ffmpeg to push
    the camera's RTSP stream up into Cloud MediaMTX.
  * In the Cloud, face-worker (cloud/services/face-worker/face_worker.py)
    runs a *second* ffmpeg that pulls the MediaMTX path back out as raw
    frames, because the camera itself is only reachable from the Edge LAN.

This lab has no such hop to reproduce: the camera and this lab sit on the
same LAN (per your setup), so we open the camera's RTSP URL directly. We
use OpenCV's VideoCapture with the FFmpeg backend, which is the same
underlying decoder production uses, just invoked in-process instead of as a
subprocess pipe — simpler to read and debug for this kind of exploratory
work.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

LOG = logging.getLogger("capture")


def redact_rtsp_url(url: str) -> str:
    """Camera RTSP URLs commonly embed `user:password@host` — never log that."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if parsed.port:
            host = f"{host}:{parsed.port}"
        return f"{parsed.scheme}://{host}{parsed.path}"
    except Exception:
        return "<unparseable-rtsp-url>"


class RtspCapture:
    """Background thread that keeps exactly one — the newest — frame ready.

    Older frames are dropped on purpose. For a live "what does the AI see
    right now" lab, a slightly stale frame is useless; it is much more
    useful to always hand the plugin the most recent frame and let it fall
    behind on frame *count* than to fall behind on *time* by processing a
    backlog.
    """

    def __init__(
        self,
        rtsp_url: str,
        target_fps: float = 5.0,
        frame_width: int = 1280,
        frame_height: int = 720,
        reconnect_seconds: int = 3,
    ):
        self.rtsp_url = rtsp_url
        self.target_fps = max(0.1, float(target_fps))
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.reconnect_seconds = max(1, int(reconnect_seconds))

        # maxsize=1: only ever hold the newest frame (see class docstring).
        self._queue: "queue.Queue[tuple[np.ndarray, float]]" = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Exposed for the stats panel so the researcher can tell "no faces
        # detected" apart from "the camera connection is actually down".
        self.connected = False
        self.last_error: str | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="rtsp-capture", daemon=True)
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

    def _run(self) -> None:
        min_interval = 1.0 / self.target_fps
        redacted = redact_rtsp_url(self.rtsp_url)
        while not self._stop_event.is_set():
            capture = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            # Keep OpenCV's internal buffer as small as possible so "newest
            # frame" stays close to "what the camera is showing right now".
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not capture.isOpened():
                self.connected = False
                self.last_error = "could not open RTSP stream"
                LOG.warning(
                    "could not open %s; retrying in %ss (check the URL, "
                    "credentials, and that this machine can reach the "
                    "camera's LAN)",
                    redacted,
                    self.reconnect_seconds,
                )
                capture.release()
                self._wait(self.reconnect_seconds)
                continue

            LOG.info("connected to %s", redacted)
            self.connected = True
            self.last_error = None
            next_process_at = time.monotonic()

            try:
                while not self._stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError("camera stopped sending frames")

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
                LOG.warning("stream error on %s: %s; reconnecting", redacted, exc)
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
