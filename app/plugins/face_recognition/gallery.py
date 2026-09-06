"""Stage 8 (part 2/2) — the local face gallery.

In production, "who does this embedding belong to" is answered by
face-recognition's Milvus vector search (cloud/services/face-recognition)
plus a Postgres check that the matched template/person are still enabled
(cloud/backend/app/services/face_service.py: recognize_embedding). This lab
has neither Postgres nor Milvus running, so it keeps the exact same
*decision shape* — enrolled people, each with one or more embedding
templates, searched by cosine similarity — but stores everything in one
local JSON file so you can open it in a text editor and see exactly what is
enrolled, or delete it to start over with an empty gallery.

This file is intentionally *not* a verbatim production copy (there is no
lab-local equivalent to copy from) — it is new code written for this lab.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FaceGallery:
    """Thread-safe, file-backed store of enrolled people and their embeddings.

    One JSON file on disk, written atomically (write to a .tmp file, then
    os.replace) so a crash mid-save cannot leave a truncated/corrupt file.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {"people": []}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self._lock:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else {}
            data.setdefault("people", [])
            self._data = data

    def _save_locked(self) -> None:
        """Caller must hold self._lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.path)

    def enroll(
        self,
        display_name: str,
        embedding: list[float],
        quality_score: float = 0.0,
    ) -> dict[str, Any]:
        """Add one embedding template.

        If a person with the same display_name (case-insensitive) already
        exists, the embedding is added as an *additional* template for that
        person instead of creating a confusing duplicate identity — this
        mirrors production's one-person/many-templates model and lets you
        improve a person's recognition accuracy over time by enrolling them
        again from a few different angles/frames.
        """
        display_name = str(display_name or "").strip()
        if not display_name:
            raise ValueError("display_name is required")
        embedding = [float(value) for value in embedding]
        if len(embedding) < 16:
            raise ValueError("embedding looks too short to be a real face embedding")

        template = {
            "template_id": str(uuid.uuid4()),
            "embedding": embedding,
            "quality_score": round(float(quality_score), 6),
            "created_at": _now_iso(),
        }
        with self._lock:
            existing = next(
                (
                    person
                    for person in self._data["people"]
                    if person["display_name"].strip().lower() == display_name.lower()
                ),
                None,
            )
            if existing is not None:
                existing["templates"].append(template)
                person_id = existing["person_id"]
            else:
                person_id = str(uuid.uuid4())
                self._data["people"].append(
                    {
                        "person_id": person_id,
                        "display_name": display_name,
                        "created_at": _now_iso(),
                        "templates": [template],
                    }
                )
            self._save_locked()
        return {
            "person_id": person_id,
            "template_id": template["template_id"],
            "display_name": display_name,
        }

    def list_people(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "person_id": person["person_id"],
                    "display_name": person["display_name"],
                    "created_at": person["created_at"],
                    "template_count": len(person["templates"]),
                }
                for person in self._data["people"]
            ]

    def delete_person(self, person_id: str) -> bool:
        with self._lock:
            before = len(self._data["people"])
            self._data["people"] = [
                person
                for person in self._data["people"]
                if person["person_id"] != person_id
            ]
            changed = len(self._data["people"]) != before
            if changed:
                self._save_locked()
            return changed

    def all_templates(self) -> list[tuple[str, str, list[float]]]:
        """Flat (person_id, display_name, embedding) list for a nearest-
        neighbor scan. A brute-force scan is fine at lab scale (this is not
        meant to hold thousands of people); production uses Milvus for that
        reason at fleet scale."""
        with self._lock:
            flat: list[tuple[str, str, list[float]]] = []
            for person in self._data["people"]:
                for template in person["templates"]:
                    flat.append(
                        (person["person_id"], person["display_name"], template["embedding"])
                    )
            return flat
