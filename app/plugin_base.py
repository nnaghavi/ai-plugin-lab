"""The contract every AI Plugin in this lab must implement.

Read this file first. Everything else in this lab (capture.py, overlay.py,
pipeline_runner.py, server.py, web/index.html) is written ONLY against the
types defined here — none of them know what a "face" is, what a "group" is,
or what an "object" is.

That is deliberate. Today `face_recognition` (app/plugins/face_recognition/)
is the only plugin. The stated goal of this lab is that it will later be
joined or replaced by group-detection, object-detection, and other AI
plugins. As long as a new plugin is a class that implements `AIPlugin`
below and lives in its own folder under app/plugins/<name>/, the rest of
the lab (camera capture, live web view, drawing, stats panel) keeps working
completely unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detection:
    """One thing to draw on the current frame.

    `bbox` is (x1, y1, x2, y2) in the *current* frame's pixel coordinates
    (not normalized, not relative to a crop).

    `color` is a BGR tuple (OpenCV's convention, not RGB). Plugins are
    encouraged to use color meaningfully — e.g. the bundled face-recognition
    plugin draws green for a recognized person, red for an unknown face, and
    gray for a track that is still too new/small to judge yet.

    `extra` is a free-form dict for anything plugin-specific that should be
    visible in the debug/stats panel (e.g. similarity score, model name)
    without the generic drawing/serving code needing to know what it means.
    """

    bbox: tuple[int, int, int, int]
    track_id: str
    label: str
    color: tuple[int, int, int]
    confidence: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PluginResult:
    """What a plugin hands back for exactly one processed frame."""

    detections: list[Detection]
    # Free-form counters/timings the plugin wants surfaced in the web UI's
    # stats panel, e.g. {"detections": 2, "active_tracks": 2,
    # "recognition_ms": 4.1}. pipeline_runner.py merges "fps" into this dict
    # itself, so plugins do not need to compute their own fps.
    stats: dict[str, Any] = field(default_factory=dict)


class AIPlugin(ABC):
    """Base class for every pluggable AI component in this lab."""

    #: Short, human-readable identifier shown in the HUD overlay and stats
    #: panel. Override this in every concrete plugin.
    name: str = "unnamed-plugin"

    @abstractmethod
    def process(
        self,
        frame: np.ndarray,
        frame_index: int,
        monotonic_time: float,
    ) -> PluginResult:
        """Run one inference/tracking pass over a single decoded frame.

        Called once per frame delivered by capture.py, in the pipeline's own
        background thread (never concurrently). `frame` is a BGR uint8
        numpy array (OpenCV's usual layout). `monotonic_time` is the
        `time.monotonic()` value captured when the frame arrived — use it
        for anything that depends on elapsed time (track aging, throttling),
        never wall-clock time, since it cannot go backwards.
        """
        raise NotImplementedError

    def handle_command(self, command: str, payload: dict) -> dict:
        """Optional side-channel actions triggered from the web UI.

        The face-recognition plugin uses this for "enroll a new face",
        "list enrolled people", and "delete a person" — actions that are
        not part of the per-frame video pipeline. A future plugin that has
        no such actions can simply not override this.
        """
        raise NotImplementedError(f"{self.name} does not support command {command!r}")

    def get_runtime_params(self) -> dict:
        """Parameters the researcher can tune live from the web UI without
        restarting the process (e.g. detection/recognition thresholds).

        Return {} if the plugin has nothing worth exposing this way. Note
        that anything baked into an ONNX Runtime session at construction
        time (model file, execution provider, input resolution) generally
        cannot be changed here — those require a restart via config.yaml.
        """
        return {}

    def set_runtime_params(self, values: dict) -> None:
        """Apply a partial update to the values from get_runtime_params()."""
        return None
