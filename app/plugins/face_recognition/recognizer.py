"""Stage 8 (part 3/3) — the recognition decision.

Given one aligned face embedding (from face_embedding.InsightFaceArcFaceEmbedder),
decide whether it matches a known person in the local gallery (gallery.py)
or should be reported as "unknown". This mirrors the decision made by
`recognize_embedding` in production
(cloud/backend/app/services/face_service.py) — top-1 nearest neighbor above
a cosine-similarity threshold — but searches the local JSON gallery with
plain numpy instead of Milvus + Postgres.

New code written for this lab (no direct production file to copy from).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gallery import FaceGallery


@dataclass
class RecognitionResult:
    status: str  # "matched" or "unknown"
    person_id: str | None
    display_name: str | None
    similarity: float | None  # best similarity found, even if below threshold


class FaceRecognizer:
    def __init__(
        self,
        gallery: FaceGallery,
        threshold: float = 0.48,
        candidate_limit: int = 20,
    ):
        self.gallery = gallery
        self.threshold = float(threshold)
        # candidate_limit has no effect on a brute-force scan of a lab-scale
        # gallery; it is kept as a real, settable attribute purely so this
        # class's runtime parameters map 1:1 onto production's
        # recognize_embedding payload (threshold + candidate_limit), which
        # is what the web UI's "live parameters" panel edits.
        self.candidate_limit = int(candidate_limit)

    def recognize(self, embedding: list[float]) -> RecognitionResult:
        query = np.asarray(embedding, dtype=np.float32)
        templates = self.gallery.all_templates()
        if not templates:
            return RecognitionResult("unknown", None, None, None)

        best_similarity = -1.0
        best_person_id: str | None = None
        best_display_name: str | None = None
        for person_id, display_name, template_embedding in templates:
            vector = np.asarray(template_embedding, dtype=np.float32)
            # Both sides are already L2-normalized (see
            # face_embedding.normalize_embedding), so the dot product *is*
            # the cosine similarity - no extra division needed.
            similarity = float(np.dot(query, vector))
            if similarity > best_similarity:
                best_similarity = similarity
                best_person_id = person_id
                best_display_name = display_name

        rounded_similarity = round(best_similarity, 6)
        if best_similarity >= self.threshold:
            return RecognitionResult(
                "matched", best_person_id, best_display_name, rounded_similarity
            )
        return RecognitionResult("unknown", None, None, rounded_similarity)
