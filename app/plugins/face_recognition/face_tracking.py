# Copied verbatim from cloud/services/face-worker/face_tracking.py in the
# main DouranEye repository. See the header comment in face_detection.py in
# this same folder for why this file is kept byte-for-byte identical to
# production.
#
# Stage 7 (part 2/2): tracking. Assigns a stable track_id to each detected
# face across frames (by bounding-box overlap/center distance), so the same
# person keeps the same box+label instead of flickering between a new
# random id every frame.
"""Small dependency-free face tracker for sampled camera frames."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

from face_detection import BoundingBox, FaceDetection


@dataclass
class FaceTrack:
    track_id: str
    bbox: BoundingBox
    created_at: float
    last_seen_at: float
    hits: int = 1
    missed: int = 0
    best_quality: float = 0.0
    last_emitted_quality: float = 0.0
    last_emitted_at: float | None = None
    recognition_attempted: bool = False


class FaceTracker:
    def __init__(
        self,
        iou_threshold: float = 0.2,
        center_distance_threshold: float = 1.25,
        max_missed: int = 5,
    ):
        self.iou_threshold = max(0.0, min(float(iou_threshold), 1.0))
        self.center_distance_threshold = max(
            0.1,
            float(center_distance_threshold),
        )
        self.max_missed = max(1, int(max_missed))
        self.tracks: dict[str, FaceTrack] = {}

    @staticmethod
    def _center_distance(first: BoundingBox, second: BoundingBox) -> float:
        first_x, first_y = first.center
        second_x, second_y = second.center
        scale = max(
            first.width,
            first.height,
            second.width,
            second.height,
            1,
        )
        return math.hypot(first_x - second_x, first_y - second_y) / scale

    def _score(self, track: FaceTrack, detection: FaceDetection) -> float | None:
        overlap = track.bbox.iou(detection.bbox)
        distance = self._center_distance(track.bbox, detection.bbox)
        if overlap < self.iou_threshold and distance > self.center_distance_threshold:
            return None
        return overlap + max(0.0, 1.0 - distance) * 0.35

    def update(
        self,
        detections: list[FaceDetection],
        observed_at: float,
    ) -> list[tuple[FaceTrack, FaceDetection]]:
        candidates: list[tuple[float, str, int]] = []
        for track_id, track in self.tracks.items():
            for detection_index, detection in enumerate(detections):
                score = self._score(track, detection)
                if score is not None:
                    candidates.append((score, track_id, detection_index))
        candidates.sort(reverse=True)

        matched_tracks: set[str] = set()
        matched_detections: set[int] = set()
        assignments: list[tuple[FaceTrack, FaceDetection]] = []
        for _score, track_id, detection_index in candidates:
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            track = self.tracks[track_id]
            detection = detections[detection_index]
            track.bbox = detection.bbox
            track.last_seen_at = observed_at
            track.hits += 1
            track.missed = 0
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)
            assignments.append((track, detection))

        for track_id, track in list(self.tracks.items()):
            if track_id in matched_tracks:
                continue
            track.missed += 1
            if track.missed > self.max_missed:
                del self.tracks[track_id]

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            track = FaceTrack(
                track_id=uuid.uuid4().hex,
                bbox=detection.bbox,
                created_at=observed_at,
                last_seen_at=observed_at,
            )
            self.tracks[track.track_id] = track
            assignments.append((track, detection))
        return assignments

    def clear(self) -> None:
        self.tracks.clear()
