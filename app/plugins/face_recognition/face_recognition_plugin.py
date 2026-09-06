"""FaceRecognitionPlugin — the AIPlugin implementation for face recognition.

This is the file that turns the pieces in this folder into one working AI
Plugin: production's own face_detection.py / face_tracking.py /
face_pipeline.py / face_embedding.py (copied verbatim, see their header
comments) for Stage 7 and part of Stage 8, plus this lab's own gallery.py /
recognizer.py for the rest of Stage 8, plus new logic below for Stage 9 and
face enrollment.

New code written for this lab (no direct production file to copy from —
production's equivalent of "process one frame" is spread across
cloud/services/face-worker/face_worker.py's FaceWorker.decode()/
recognize_event(), which also does RTSP decoding, Cloud API calls, and MinIO
uploads that do not apply here).

Everything below is commented stage-by-stage so you can see exactly where
your camera's video turns into a face detection, then a track, then an
embedding, then a name.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from face_detection import FaceDetector
from face_embedding import (
    FaceEmbedder,
    decode_image,
    enrollment_quality,
    expanded_face_crop,
)
from face_pipeline import FacePipeline, FacePipelineConfig, NoopCropSink
from face_tracking import FaceTracker
from gallery import FaceGallery
from recognizer import FaceRecognizer

from app.plugin_base import AIPlugin, Detection, PluginResult

LOG = logging.getLogger("face-recognition-plugin")

# Colors are BGR (OpenCV convention), not RGB.
_COLOR_MATCHED = (0, 200, 0)       # green  - recognized as a known person
_COLOR_UNKNOWN = (0, 0, 220)       # red    - a real face, but not recognized
_COLOR_TOO_SMALL = (0, 165, 255)   # orange - face detected, but below the
                                   #          recognition_min_face_size gate
_COLOR_WARMING_UP = (140, 140, 140)  # gray - track too new (min_track_hits
                                     #        not reached yet); this is the
                                     #        production tracker's own
                                     #        "don't act on a single noisy
                                     #        detection" debounce, visible
                                     #        here instead of hidden inside
                                     #        a backend queue.


class FaceRecognitionPlugin(AIPlugin):
    name = "face-recognition"

    def __init__(
        self,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        gallery: FaceGallery,
        recognizer: FaceRecognizer,
        pipeline_config: FacePipelineConfig,
        camera_label: str = "lab-camera",
        tracker_iou_threshold: float = 0.2,
        tracker_center_distance_threshold: float = 1.25,
        tracker_max_missed: int = 5,
    ):
        self.detector = detector
        self.embedder = embedder
        self.gallery = gallery
        self.recognizer = recognizer

        # Stage 7: one tracker instance persists across frames (it is the
        # thing that remembers "this box was the same person as last
        # frame"). A brand-new FacePipeline wraps it together with the
        # detector, the quality/crop config, and a no-op crop sink (nothing
        # in this lab needs the sink's local-disk-save option — recognized
        # crops are kept in memory in self._recent instead).
        self.tracker = FaceTracker(
            iou_threshold=tracker_iou_threshold,
            center_distance_threshold=tracker_center_distance_threshold,
            max_missed=tracker_max_missed,
        )
        self.pipeline = FacePipeline(
            detector=self.detector,
            tracker=self.tracker,
            sink=NoopCropSink(),
            config=pipeline_config,
            assignment={
                "assignment_id": "lab",
                "edge_id": "lab",
                "camera_id": camera_label,
                "profile_id": "lab",
            },
        )

        # Stage 9 stand-in: production writes one row per recognized face to
        # Postgres (face_observations) and republishes it over a Redis/
        # WebSocket feed for the live UI (see
        # cloud/backend/app/services/face_service.py: create_observation).
        # This lab does not need durable history — it only needs to
        # remember, per currently-tracked face, the *latest* recognition
        # result and the embedding/crop that produced it, so overlay.py can
        # keep drawing a label between recognition attempts and so "enroll
        # from the live view" (below) has something to enroll.
        self._recent: dict[str, dict[str, Any]] = {}
        self._recent_lock = threading.Lock()

    # -- AIPlugin interface ---------------------------------------------

    def process(self, frame: np.ndarray, frame_index: int, monotonic_time: float) -> PluginResult:
        # ------------------------------------------------------------------
        # Stage 7: detect every face in this frame, then match each
        # detection to an existing track (or start a new one). FacePipeline
        # also applies production's quality gate (blur/size/brightness) and
        # emit-rate throttle, and only returns a FaceCropEvent for a track
        # when it is actually worth spending a recognition call on it.
        # ------------------------------------------------------------------
        stage7_started = time.perf_counter()
        result = self.pipeline.process(frame, monotonic_time)
        detect_track_ms = (time.perf_counter() - stage7_started) * 1000.0

        # ------------------------------------------------------------------
        # Stage 8: for every crop event worth recognizing this frame,
        # compute its ArcFace embedding and search the local gallery for the
        # closest enrolled person. This is the expensive step — timed
        # separately from Stage 7 above so the stats panel shows you
        # exactly where your processing time is going.
        # ------------------------------------------------------------------
        recognition_ms = 0.0
        recognitions_this_frame = 0
        for event in result.crop_events:
            if not event.recognition_eligible:
                # Face was clear enough to *track* but still smaller than
                # recognition_min_face_size - production skips recognition
                # here too (see face_worker.py: recognize_event's
                # recognition_eligible branch) rather than spend a costly
                # embedding call on a face too small to embed reliably.
                continue

            recognition_started = time.perf_counter()
            try:
                # event.crop_jpeg + event.recognition_landmarks are already
                # crop-relative (see face_pipeline.py), exactly what
                # embedder.embed() expects - this is the same call
                # production's face_worker.py makes via embed_jpeg().
                crop_image = decode_image(event.crop_jpeg)
                embedding = self.embedder.embed(crop_image, event.recognition_landmarks)
                verdict = self.recognizer.recognize(embedding)
            except Exception:
                LOG.exception(
                    "recognition failed for track=%s; leaving previous label in place",
                    event.track_id,
                )
                continue
            recognition_ms += (time.perf_counter() - recognition_started) * 1000.0
            recognitions_this_frame += 1

            if verdict.status == "matched":
                label = f"{verdict.display_name} {verdict.similarity:.2f}"
                color = _COLOR_MATCHED
            else:
                similarity_text = (
                    f"{verdict.similarity:.2f}" if verdict.similarity is not None else "n/a"
                )
                label = f"unknown ({similarity_text})"
                color = _COLOR_UNKNOWN

            with self._recent_lock:
                self._recent[event.track_id] = {
                    "label": label,
                    "color": color,
                    "status": verdict.status,
                    "person_id": verdict.person_id,
                    "display_name": verdict.display_name,
                    "similarity": verdict.similarity,
                    "embedding": embedding,
                    "quality_score": event.quality_score,
                    "updated_at": monotonic_time,
                }

        # Forget cached recognition results for tracks the tracker has
        # already dropped (face left the frame / was occluded too long),
        # so "enroll from live view" never offers a stale/vanished track.
        with self._recent_lock:
            active_track_ids = set(self.pipeline.tracker.tracks.keys())
            for stale_track_id in [tid for tid in self._recent if tid not in active_track_ids]:
                del self._recent[stale_track_id]

        # ------------------------------------------------------------------
        # Build one Detection per currently active track so overlay.py has
        # something to draw for *every* visible face every frame, not only
        # the (throttled) subset that just ran recognition this frame.
        # ------------------------------------------------------------------
        detections: list[Detection] = []
        with self._recent_lock:
            recent_snapshot = dict(self._recent)
        for track_id, track in self.pipeline.tracker.tracks.items():
            bbox = track.bbox
            info = recent_snapshot.get(track_id)
            if track.hits < self.pipeline.config.min_track_hits:
                label, color = "warming up", _COLOR_WARMING_UP
            elif info is None:
                label, color = "too small / low quality", _COLOR_TOO_SMALL
            else:
                label, color = info["label"], info["color"]
            detections.append(
                Detection(
                    bbox=(bbox.x, bbox.y, bbox.right, bbox.bottom),
                    track_id=track_id,
                    label=label,
                    color=color,
                    confidence=info.get("similarity") if info else None,
                    extra={
                        "hits": track.hits,
                        "recognition_status": info.get("status") if info else None,
                    },
                )
            )

        stats = {
            "detections": result.detections,
            "active_tracks": result.active_tracks,
            "recognitions_this_frame": recognitions_this_frame,
            "detect_track_ms": round(detect_track_ms, 2),
            "recognition_ms": round(recognition_ms, 2),
            # Consumed by the web UI's "enroll from live view" track picker.
            "tracks": [
                {"track_id": d.track_id, "label": d.label, "has_embedding": d.track_id in recent_snapshot}
                for d in detections
            ],
        }
        return PluginResult(detections=detections, stats=stats)

    def handle_command(self, command: str, payload: dict) -> dict:
        if command == "enroll_image":
            return self._enroll_image(payload["display_name"], payload["image_bytes"])
        if command == "enroll_track":
            return self._enroll_track(payload["display_name"], payload["track_id"])
        if command == "list_people":
            return {"people": self.gallery.list_people()}
        if command == "delete_person":
            return {"deleted": self.gallery.delete_person(payload["person_id"])}
        raise NotImplementedError(f"{self.name} does not support command {command!r}")

    def get_runtime_params(self) -> dict:
        config = self.pipeline.config
        return {
            "recognition_threshold": self.recognizer.threshold,
            "recognition_candidate_limit": self.recognizer.candidate_limit,
            "detection_min_face_size": config.detection_min_face_size,
            "recognition_min_face_size": config.recognition_min_face_size,
            "min_quality": config.min_quality,
            "emit_interval_seconds": config.emit_interval_seconds,
        }

    def set_runtime_params(self, values: dict) -> None:
        config = self.pipeline.config
        # FacePipelineConfig is a frozen dataclass (see face_pipeline.py) —
        # by design, nothing can mutate it in place. Swapping the whole
        # object on self.pipeline.config is safe because FacePipeline reads
        # self.config fresh on every process() call rather than caching
        # values at construction time.
        self.pipeline.config = FacePipelineConfig(
            detection_min_face_size=int(
                values.get("detection_min_face_size", config.detection_min_face_size)
            ),
            recognition_min_face_size=int(
                values.get("recognition_min_face_size", config.recognition_min_face_size)
            ),
            min_track_hits=config.min_track_hits,
            min_quality=float(values.get("min_quality", config.min_quality)),
            crop_margin=config.crop_margin,
            jpeg_quality=config.jpeg_quality,
            emit_interval_seconds=float(
                values.get("emit_interval_seconds", config.emit_interval_seconds)
            ),
            quality_improvement=config.quality_improvement,
        )
        if "recognition_threshold" in values:
            self.recognizer.threshold = float(values["recognition_threshold"])
        if "recognition_candidate_limit" in values:
            self.recognizer.candidate_limit = int(values["recognition_candidate_limit"])

    # -- enrollment ------------------------------------------------------
    #
    # Two ways to add a new face to the system, both ending up in the same
    # gallery.enroll() call:
    #
    #   enroll_image - upload a photo file. Always available, does not
    #                  depend on the person currently standing in front of
    #                  the camera. Best for building a gallery ahead of time.
    #
    #   enroll_track - "this specific face I can see live right now is
    #                  <name>". Convenient while testing, but only works
    #                  once the pipeline has already computed a recognition
    #                  embedding for that track (i.e. the face was briefly
    #                  large/clear enough - recognition_eligible in Stage 7).

    def _enroll_image(self, display_name: str, image_bytes: bytes) -> dict:
        image = decode_image(image_bytes)
        detections = self.detector.detect(image)
        if not detections:
            raise ValueError("no face found in the uploaded image")
        # If more than one face is in the photo, assume the largest one is
        # the intended subject (e.g. a portrait with people in the background).
        detection = max(detections, key=lambda item: item.bbox.area)
        embedding = self.embedder.embed_detection(image, detection)
        crop = expanded_face_crop(image, detection, margin=0.25)
        quality = enrollment_quality(crop, detection.confidence)
        return self.gallery.enroll(display_name, embedding, quality)

    def _enroll_track(self, display_name: str, track_id: str) -> dict:
        with self._recent_lock:
            info = self._recent.get(track_id)
        if not info or not info.get("embedding"):
            raise ValueError(
                "no recognizable face captured yet for this track_id — wait "
                "until the face is closer to the camera (or better lit), or "
                "use the photo-upload enrollment instead"
            )
        return self.gallery.enroll(display_name, info["embedding"], info.get("quality_score") or 0.0)
