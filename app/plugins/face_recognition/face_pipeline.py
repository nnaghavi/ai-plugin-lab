# Copied verbatim from cloud/services/face-worker/face_pipeline.py in the
# main DouranEye repository. See the header comment in face_detection.py in
# this same folder for why this file is kept byte-for-byte identical to
# production.
#
# Stage 7 (glue): runs detection + tracking every frame, then decides which
# tracked faces are actually worth spending a recognition call on this
# frame (big enough, sharp enough, and not emitted too recently) and
# produces a JPEG crop for each one. face_recognition_plugin.py in this
# folder is what calls this and feeds its output into Stage 8 (recognition).
"""Detection, tracking, quality filtering, and face crop generation."""

from __future__ import annotations

import json
import io
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from face_detection import BoundingBox, FaceDetection, FaceDetector
from face_tracking import FaceTrack, FaceTracker


@dataclass(frozen=True)
class FacePipelineConfig:
    detection_min_face_size: int = 24
    recognition_min_face_size: int = 40
    min_track_hits: int = 2
    min_quality: float = 0.45
    crop_margin: float = 0.25
    jpeg_quality: int = 90
    emit_interval_seconds: float = 2.0
    quality_improvement: float = 0.03


@dataclass
class FaceCropEvent:
    assignment_id: str
    edge_id: str
    camera_id: str
    profile_id: str
    track_id: str
    observed_at: str
    detection_confidence: float
    quality_score: float
    bounding_box: dict[str, int]
    recognition_landmarks: tuple[float, ...]
    frame_width: int
    frame_height: int
    detector_name: str
    detector_version: str
    recognition_eligible: bool
    recognition_min_face_size: int
    crop_jpeg: bytes
    temporary_path: str | None = None

    def metadata(self) -> dict:
        value = asdict(self)
        value.pop("crop_jpeg", None)
        return value


@dataclass(frozen=True)
class FrameResult:
    detections: int
    active_tracks: int
    crop_events: tuple[FaceCropEvent, ...]


class CropSink(Protocol):
    def write(self, event: FaceCropEvent) -> str | None: ...


class NoopCropSink:
    """Keep crop bytes in memory until the worker uploads them to MinIO."""

    def write(self, _event: FaceCropEvent) -> None:
        return None


class TemporaryCropSink:
    """Optional local inspection sink retained for tests and diagnostics."""

    def __init__(self, root: str, max_files: int = 500):
        self.root = Path(root)
        self.max_files = max(10, int(max_files))

    @staticmethod
    def _safe(value: str) -> str:
        cleaned = "".join(
            character if character.isalnum() or character in "-_" else "-"
            for character in str(value)
        )
        return cleaned.strip("-") or "unknown"

    def write(self, event: FaceCropEvent) -> str:
        assignment_dir = self.root / self._safe(event.assignment_id)
        assignment_dir.mkdir(parents=True, exist_ok=True)
        timestamp = (
            event.observed_at.replace(":", "").replace("-", "").replace("+", "_")
        )
        stem = f"{timestamp}_{self._safe(event.track_id)}"
        image_path = assignment_dir / f"{stem}.jpg"
        metadata_path = assignment_dir / f"{stem}.json"
        event.temporary_path = str(image_path)

        image_tmp = image_path.with_suffix(".jpg.tmp")
        metadata_tmp = metadata_path.with_suffix(".json.tmp")
        image_tmp.write_bytes(event.crop_jpeg)
        metadata_tmp.write_text(
            json.dumps(event.metadata(), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(image_tmp, image_path)
        os.replace(metadata_tmp, metadata_path)
        self._trim()
        return str(image_path)

    def _trim(self) -> None:
        images = sorted(
            self.root.glob("*/*.jpg"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for image_path in images[self.max_files :]:
            metadata_path = image_path.with_suffix(".json")
            image_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)


def _expanded_box(
    bbox: BoundingBox,
    frame_width: int,
    frame_height: int,
    margin: float,
) -> BoundingBox:
    horizontal = int(round(bbox.width * max(0.0, margin)))
    vertical = int(round(bbox.height * max(0.0, margin)))
    return BoundingBox(
        bbox.x - horizontal,
        bbox.y - vertical,
        bbox.width + horizontal * 2,
        bbox.height + vertical * 2,
    ).clamp(frame_width, frame_height)


def crop_quality(
    frame: Any,
    detection: FaceDetection,
    config: FacePipelineConfig,
) -> tuple[float, bytes, BoundingBox] | None:
    bbox = detection.bbox
    if min(bbox.width, bbox.height) < config.detection_min_face_size:
        return None
    frame_height, frame_width = frame.shape[:2]
    crop_box = _expanded_box(
        bbox,
        frame_width,
        frame_height,
        config.crop_margin,
    )
    crop = frame[
        crop_box.y : crop_box.bottom,
        crop_box.x : crop_box.right,
    ]
    if crop.size == 0:
        return None

    crop_float = crop.astype(np.float32)
    gray = (
        0.114 * crop_float[:, :, 0]
        + 0.587 * crop_float[:, :, 1]
        + 0.299 * crop_float[:, :, 2]
    )
    if min(gray.shape[:2]) >= 3:
        laplacian = (
            -4 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness = float(np.var(laplacian))
    else:
        sharpness = 0.0
    brightness = float(np.mean(gray))
    sharpness_score = min(1.0, sharpness / 200.0)
    size_score = min(1.0, min(bbox.width, bbox.height) / 160.0)
    brightness_score = max(0.0, 1.0 - abs(brightness - 127.5) / 127.5)
    quality = (
        0.40 * max(0.0, min(detection.confidence, 1.0))
        + 0.25 * sharpness_score
        + 0.20 * size_score
        + 0.15 * brightness_score
    )
    if quality < config.min_quality:
        return None
    try:
        from PIL import Image

        output = io.BytesIO()
        Image.fromarray(crop[:, :, ::-1], mode="RGB").save(
            output,
            format="JPEG",
            quality=max(50, min(config.jpeg_quality, 100)),
            optimize=True,
        )
        buffer = output.getvalue()
    except Exception:
        return None
    return quality, buffer, crop_box


class FacePipeline:
    def __init__(
        self,
        detector: FaceDetector,
        tracker: FaceTracker,
        sink: CropSink,
        config: FacePipelineConfig,
        assignment: dict,
    ):
        self.detector = detector
        self.tracker = tracker
        self.sink = sink
        self.config = config
        self.assignment = assignment

    @staticmethod
    def _observed_at() -> str:
        return datetime.now(timezone.utc).isoformat()

    def process(self, frame: Any, monotonic_time: float) -> FrameResult:
        detections = self.detector.detect(frame)
        assignments = self.tracker.update(detections, monotonic_time)
        frame_height, frame_width = frame.shape[:2]
        events: list[FaceCropEvent] = []
        for track, detection in assignments:
            if track.hits < self.config.min_track_hits:
                continue
            candidate = crop_quality(frame, detection, self.config)
            if not candidate:
                continue
            quality, jpeg, crop_box = candidate
            track.best_quality = max(track.best_quality, quality)
            recognition_eligible = (
                min(detection.bbox.width, detection.bbox.height)
                >= self.config.recognition_min_face_size
            )
            if not self._should_emit(
                track,
                quality,
                monotonic_time,
                recognition_eligible,
            ):
                continue
            event = FaceCropEvent(
                assignment_id=str(self.assignment["assignment_id"]),
                edge_id=str(self.assignment["edge_id"]),
                camera_id=str(self.assignment["camera_id"]),
                profile_id=str(self.assignment["profile_id"]),
                track_id=track.track_id,
                observed_at=self._observed_at(),
                detection_confidence=round(detection.confidence, 6),
                quality_score=round(quality, 6),
                bounding_box=asdict(detection.bbox),
                recognition_landmarks=tuple(
                    coordinate
                    for point in detection.landmarks
                    for coordinate in (
                        float(point[0] - crop_box.x),
                        float(point[1] - crop_box.y),
                    )
                ),
                frame_width=frame_width,
                frame_height=frame_height,
                detector_name=self.detector.name,
                detector_version=self.detector.version,
                recognition_eligible=recognition_eligible,
                recognition_min_face_size=self.config.recognition_min_face_size,
                crop_jpeg=jpeg,
            )
            self.sink.write(event)
            track.last_emitted_at = monotonic_time
            track.last_emitted_quality = quality
            if recognition_eligible:
                track.recognition_attempted = True
            events.append(event)
        return FrameResult(
            detections=len(detections),
            active_tracks=len(self.tracker.tracks),
            crop_events=tuple(events),
        )

    def _should_emit(
        self,
        track: FaceTrack,
        quality: float,
        monotonic_time: float,
        recognition_eligible: bool,
    ) -> bool:
        # The first frame that makes a track large enough for recognition must
        # not be hidden by the normal crop rate/quality-improvement limiter.
        if recognition_eligible and not track.recognition_attempted:
            return True
        if track.last_emitted_at is None:
            return True
        if (
            monotonic_time - track.last_emitted_at
            < self.config.emit_interval_seconds
        ):
            return False
        return quality >= (
            track.last_emitted_quality + self.config.quality_improvement
        )

    def close(self) -> None:
        self.tracker.clear()
