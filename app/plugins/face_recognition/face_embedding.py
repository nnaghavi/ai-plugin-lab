# Copied verbatim from cloud/services/face-worker/face_embedding.py in the
# main DouranEye repository. See the header comment in face_detection.py in
# this same folder for why this file is kept byte-for-byte identical to
# production.
#
# Stage 8 (part 1/2): alignment + ArcFace embedding extraction. Turns one
# detected face (crop + landmarks) into a normalized 512-dim vector that can
# be compared against the gallery (gallery.py) with cosine similarity.
"""InsightFace alignment and ArcFace embedding extraction."""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from face_detection import (
    FaceDetection,
    parse_providers,
    require_active_provider,
)


EMBEDDING_DIMENSION = 512


def normalize_embedding(value: Any) -> list[float]:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size != EMBEDDING_DIMENSION:
        raise ValueError(
            f"face embedding dimension must be {EMBEDDING_DIMENSION}"
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError("face embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("face embedding norm is zero")
    return [round(float(item), 9) for item in vector / norm]


def decode_image(image_bytes: bytes) -> Any:
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            rgb = np.asarray(
                ImageOps.exif_transpose(source).convert("RGB"),
                dtype=np.uint8,
            )
    except Exception as exc:
        raise ValueError("image could not be decoded") from exc
    if rgb.size == 0:
        raise ValueError("image could not be decoded")
    # FFmpeg and InsightFace use BGR channel order.
    return np.ascontiguousarray(rgb[:, :, ::-1])


def expanded_face_crop(
    image: Any,
    detection: FaceDetection,
    margin: float = 0.25,
) -> Any:
    height, width = image.shape[:2]
    bbox = detection.bbox
    horizontal = int(round(bbox.width * max(0, margin)))
    vertical = int(round(bbox.height * max(0, margin)))
    left = max(0, bbox.x - horizontal)
    top = max(0, bbox.y - vertical)
    right = min(width, bbox.right + horizontal)
    bottom = min(height, bbox.bottom + vertical)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("detected face crop is empty")
    return crop


def _gray(image: Any) -> Any:
    array = image.astype(np.float32)
    return (
        0.114 * array[:, :, 0]
        + 0.587 * array[:, :, 1]
        + 0.299 * array[:, :, 2]
    )


def enrollment_quality(face_crop: Any, confidence: float) -> float:
    gray = _gray(face_crop)
    if min(gray.shape[:2]) >= 3:
        laplacian = (
            -4 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness = min(1.0, float(np.var(laplacian)) / 200)
    else:
        sharpness = 0.0
    size = min(1.0, min(face_crop.shape[:2]) / 160)
    brightness = float(np.mean(gray))
    exposure = max(0.0, 1.0 - abs(brightness - 127.5) / 127.5)
    return round(
        0.45 * max(0.0, min(float(confidence), 1.0))
        + 0.25 * sharpness
        + 0.20 * size
        + 0.10 * exposure,
        6,
    )


class FaceEmbedder(ABC):
    name = "abstract"
    version = "unknown"

    @abstractmethod
    def embed(self, image: Any, landmarks: Any) -> list[float]:
        raise NotImplementedError


class InsightFaceArcFaceEmbedder(FaceEmbedder):
    name = "buffalo_l"
    version = "w600k_r50"

    def __init__(
        self,
        model_path: str,
        providers: str | list[str] | tuple[str, ...] = "CPUExecutionProvider",
        required_provider: str | None = None,
    ):
        from insightface import model_zoo
        from insightface.utils import face_align

        model = Path(model_path)
        if not model.is_file() or model.stat().st_size < 1024:
            raise FileNotFoundError(
                f"InsightFace recognition model not found or invalid: {model}"
            )
        self.providers = parse_providers(providers)
        self._recognizer = model_zoo.get_model(
            str(model),
            providers=self.providers,
        )
        ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
        self._recognizer.prepare(ctx_id=ctx_id)
        self.active_providers = require_active_provider(
            self._recognizer,
            required_provider,
        )
        self._align = face_align.norm_crop

    def embed(self, image: Any, landmarks: Any) -> list[float]:
        points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        if points.shape != (5, 2):
            raise ValueError("InsightFace alignment requires five landmarks")
        aligned = self._align(
            image,
            landmark=points,
            image_size=112,
        )
        feature = self._recognizer.get_feat(aligned)
        return normalize_embedding(feature)

    def embed_detection(
        self,
        image: Any,
        detection: FaceDetection,
    ) -> list[float]:
        return self.embed(image, detection.landmarks)

    def embed_jpeg(
        self,
        image_bytes: bytes,
        landmarks: Any,
    ) -> list[float]:
        return self.embed(decode_image(image_bytes), landmarks)
