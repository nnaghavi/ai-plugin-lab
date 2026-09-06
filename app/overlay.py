"""Draw plugin-produced Detections onto a frame.

Plugin-agnostic on purpose: this file must never import anything about
faces, groups, or objects. It only knows about the generic `Detection`/
`PluginResult` shapes from plugin_base.py, so a future plugin can reuse it
unchanged.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.plugin_base import Detection

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_overlay(
    frame: np.ndarray,
    detections: list[Detection],
    stats: dict[str, Any],
    plugin_name: str,
) -> np.ndarray:
    """Return a *new* annotated frame; never mutates the input frame.

    (pipeline_runner.py still holds the original frame after this call, in
    case a future feature wants to re-process or save the raw frame.)
    """
    annotated = frame.copy()

    for detection in detections:
        _draw_detection(annotated, detection)

    _draw_hud(annotated, stats, plugin_name)
    return annotated


def _draw_detection(frame: np.ndarray, detection: Detection) -> None:
    x1, y1, x2, y2 = (int(value) for value in detection.bbox)
    color = detection.color

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Short track id suffix so the researcher can visually correlate a box
    # across frames and with the "enroll from live view" track picker in the
    # web UI, without a 32-character UUID cluttering the frame.
    label = f"{detection.label} [{detection.track_id[:6]}]"
    (text_width, text_height), baseline = cv2.getTextSize(label, _FONT, 0.5, 1)

    label_top = max(0, y1 - text_height - baseline - 4)
    label_bottom = label_top + text_height + baseline + 4
    cv2.rectangle(
        frame,
        (x1, label_top),
        (x1 + text_width + 6, label_bottom),
        color,
        thickness=-1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 3, label_bottom - baseline // 2),
        _FONT,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _draw_hud(frame: np.ndarray, stats: dict[str, Any], plugin_name: str) -> None:
    """Small always-on performance readout in the corner.

    This is the part of the picture aimed squarely at the "optimize
    performance" half of the researcher's job: per-stage timings update
    live as parameters (or code) change, without needing to tail logs.
    """
    lines = [
        f"plugin={plugin_name}  connected={stats.get('connected', '?')}",
        f"fps={stats.get('fps', 0):.1f}  detections={stats.get('detections', 0)}"
        f"  tracks={stats.get('active_tracks', 0)}",
        f"detect+track={stats.get('detect_track_ms', 0):.1f}ms"
        f"  recognition={stats.get('recognition_ms', 0):.1f}ms",
    ]
    error = stats.get("last_capture_error")
    if error:
        lines.append(f"capture error: {error}"[:80])

    y = 20
    for line in lines:
        # Black outline + colored fill so the text stays legible over both
        # bright and dark parts of the video.
        cv2.putText(frame, line, (8, y), _FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (8, y), _FONT, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        y += 18
