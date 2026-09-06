# Copied verbatim from cloud/services/face-worker/face_detection.py in the
# main DouranEye repository (production face-worker service), so that
# whatever you optimize here (thresholds, tiling, input size) is measuring
# the exact same code path production runs. Do not change the *behavior* of
# this file if you intend to port a change back — change config.yaml's
# parameters instead, or copy your edited version back over the production
# file once you are done experimenting.
#
# Stage 7 (part 1/2): face detection. Turns one BGR frame into a list of
# FaceDetection (bounding box + confidence + 5 landmark points) using
# InsightFace's SCRFD detector.
"""Detector interface and the InsightFace SCRFD-10G implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)

    def clamp(self, frame_width: int, frame_height: int) -> "BoundingBox":
        left = max(0, min(self.x, frame_width))
        top = max(0, min(self.y, frame_height))
        right = max(left, min(self.right, frame_width))
        bottom = max(top, min(self.bottom, frame_height))
        return BoundingBox(left, top, right - left, bottom - top)

    def iou(self, other: "BoundingBox") -> float:
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        intersection = max(0, right - left) * max(0, bottom - top)
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0


@dataclass(frozen=True)
class FaceDetection:
    bbox: BoundingBox
    confidence: float
    landmarks: tuple[tuple[float, float], ...] = ()


class FaceDetector(ABC):
    name = "abstract"
    version = "unknown"

    @abstractmethod
    def detect(self, frame: Any) -> list[FaceDetection]:
        raise NotImplementedError


class TiledFaceDetector(FaceDetector):
    """Run a detector over overlapping regions and merge results globally."""

    def __init__(
        self,
        detector: FaceDetector,
        rows: int = 2,
        columns: int = 2,
        overlap: float = 0.20,
        nms_threshold: float = 0.40,
    ):
        self.detector = detector
        self.rows = max(1, min(int(rows), 4))
        self.columns = max(1, min(int(columns), 4))
        self.overlap = max(0.0, min(float(overlap), 0.45))
        self.nms_threshold = max(0.0, min(float(nms_threshold), 1.0))
        self.name = f"tiled-{detector.name}"
        self.version = f"{detector.version}-{self.columns}x{self.rows}"
        self.active_providers = list(
            getattr(detector, "active_providers", [])
        )

    @staticmethod
    def _axis_regions(length: int, count: int, overlap: float) -> list[tuple[int, int]]:
        if count <= 1 or length <= 1:
            return [(0, length)]
        tile_size = min(
            length,
            max(1, int(ceil(length / (count - (count - 1) * overlap)))),
        )
        maximum_start = max(0, length - tile_size)
        starts = [
            int(round(index * maximum_start / (count - 1)))
            for index in range(count)
        ]
        return [(start, min(length, start + tile_size)) for start in starts]

    def _merge(self, detections: list[FaceDetection]) -> list[FaceDetection]:
        retained: list[FaceDetection] = []
        for candidate in sorted(
            detections,
            key=lambda item: (float(item.confidence), item.bbox.area),
            reverse=True,
        ):
            if any(
                candidate.bbox.iou(existing.bbox) > self.nms_threshold
                for existing in retained
            ):
                continue
            retained.append(candidate)
        return retained

    def detect(self, frame: Any) -> list[FaceDetection]:
        frame_height, frame_width = frame.shape[:2]
        x_regions = self._axis_regions(frame_width, self.columns, self.overlap)
        y_regions = self._axis_regions(frame_height, self.rows, self.overlap)
        detections: list[FaceDetection] = []
        for top, bottom in y_regions:
            for left, right in x_regions:
                tile = frame[top:bottom, left:right].copy()
                for detection in self.detector.detect(tile):
                    bbox = BoundingBox(
                        detection.bbox.x + left,
                        detection.bbox.y + top,
                        detection.bbox.width,
                        detection.bbox.height,
                    ).clamp(frame_width, frame_height)
                    landmarks = tuple(
                        (point[0] + left, point[1] + top)
                        for point in detection.landmarks
                    )
                    detections.append(
                        FaceDetection(
                            bbox=bbox,
                            confidence=detection.confidence,
                            landmarks=landmarks,
                        )
                    )
        return self._merge(detections)


def parse_providers(value: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(value, str):
        providers = [item.strip() for item in value.split(",") if item.strip()]
    else:
        providers = [str(item).strip() for item in value if str(item).strip()]
    return providers or ["CPUExecutionProvider"]


def active_model_providers(model: Any) -> list[str]:
    for attribute in ("session", "_session"):
        session = getattr(model, attribute, None)
        getter = getattr(session, "get_providers", None)
        if callable(getter):
            return [str(item) for item in getter()]
    raise RuntimeError("InsightFace model does not expose its ONNX Runtime providers")


def require_active_provider(model: Any, required_provider: str | None) -> list[str]:
    active = active_model_providers(model)
    required = str(required_provider or "").strip()
    if required and required not in active:
        raise RuntimeError(
            f"required ONNX Runtime provider {required} is not active; active={active}"
        )
    return active


class InsightFaceSCRFDDetector(FaceDetector):
    name = "insightface-scrfd"
    version = "10g"

    def __init__(
        self,
        model_path: str,
        score_threshold: float = 0.60,
        input_size: tuple[int, int] = (640, 640),
        providers: str | list[str] | tuple[str, ...] = "CPUExecutionProvider",
        required_provider: str | None = None,
    ):
        from insightface import model_zoo

        model = Path(model_path)
        if not model.is_file() or model.stat().st_size < 1024:
            raise FileNotFoundError(f"SCRFD model not found or invalid: {model}")
        self.providers = parse_providers(providers)
        self._detector = model_zoo.get_model(
            str(model),
            providers=self.providers,
        )
        ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
        self._detector.prepare(
            ctx_id=ctx_id,
            input_size=(int(input_size[0]), int(input_size[1])),
            det_thresh=float(score_threshold),
        )
        self.active_providers = require_active_provider(
            self._detector,
            required_provider,
        )

    def detect(self, frame: Any) -> list[FaceDetection]:
        height, width = frame.shape[:2]
        boxes, keypoints = self._detector.detect(
            frame,
            max_num=0,
            metric="default",
        )
        detections: list[FaceDetection] = []
        for index, face in enumerate(boxes):
            bbox = BoundingBox(
                int(round(float(face[0]))),
                int(round(float(face[1]))),
                int(round(float(face[2] - face[0]))),
                int(round(float(face[3] - face[1]))),
            ).clamp(width, height)
            if bbox.width <= 0 or bbox.height <= 0:
                continue
            landmarks: tuple[tuple[float, float], ...] = ()
            if keypoints is not None and index < len(keypoints):
                landmarks = tuple(
                    (float(point[0]), float(point[1]))
                    for point in keypoints[index]
                )
            if len(landmarks) != 5:
                continue
            detections.append(
                FaceDetection(
                    bbox=bbox,
                    confidence=float(face[4]),
                    landmarks=landmarks,
                )
            )
        return detections


def create_detector(
    detector_name: str,
    model_path: str,
    score_threshold: float,
    _nms_threshold: float = 0.4,
    providers: str | list[str] | tuple[str, ...] = "CPUExecutionProvider",
    input_size: tuple[int, int] = (640, 640),
    tile_rows: int = 1,
    tile_columns: int = 1,
    tile_overlap: float = 0.20,
    required_provider: str | None = None,
) -> FaceDetector:
    name = str(detector_name or "insightface-scrfd").strip().lower()
    if name in {"insightface", "insightface-scrfd", "scrfd", "scrfd-10g"}:
        detector = InsightFaceSCRFDDetector(
            model_path,
            score_threshold=score_threshold,
            input_size=input_size,
            providers=providers,
            required_provider=required_provider,
        )
        if int(tile_rows) > 1 or int(tile_columns) > 1:
            return TiledFaceDetector(
                detector,
                rows=tile_rows,
                columns=tile_columns,
                overlap=tile_overlap,
                nms_threshold=_nms_threshold,
            )
        return detector
    raise ValueError(f"unsupported face detector: {detector_name}")
