"""FastAPI app exposing the live annotated stream, enrollment endpoints, and
runtime parameter controls.

Deliberately plugin-agnostic: every route below only talks to the
`AIPlugin` interface (plugin_base.py) and the `PipelineRunner` — never to
anything face-specific. `payload: dict` (instead of a Pydantic model) is
used for request bodies on purpose, matching the style already used
throughout DouranEye's own Cloud backend (see e.g.
cloud/backend/app/api/cloud_ingest.py) so this reads like the rest of the
codebase.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from app.pipeline_runner import PipelineRunner
from app.plugin_base import AIPlugin

LOG = logging.getLogger("server")

WEB_DIR = Path(__file__).resolve().parent / "web"

_MJPEG_BOUNDARY = b"--frame"


def create_app(runner: PipelineRunner, plugin: AIPlugin) -> FastAPI:
    app = FastAPI(title="DouranEye AI Plugin Lab")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/stream.mjpg")
    def stream() -> StreamingResponse:
        def generate():
            while True:
                frame_bytes = runner.get_latest_jpeg(timeout=2.0)
                if frame_bytes is None:
                    # Nothing decoded yet (camera still connecting) — keep
                    # the connection open and try again rather than closing
                    # the stream on the browser.
                    continue
                yield (
                    _MJPEG_BOUNDARY
                    + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(frame_bytes)).encode("ascii")
                    + b"\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/stats")
    def stats() -> JSONResponse:
        return JSONResponse(runner.get_stats())

    @app.get("/api/params")
    def get_params() -> JSONResponse:
        return JSONResponse(plugin.get_runtime_params())

    @app.post("/api/params")
    def set_params(payload: dict) -> JSONResponse:
        try:
            plugin.set_runtime_params(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return JSONResponse(plugin.get_runtime_params())

    @app.get("/api/people")
    def list_people() -> JSONResponse:
        return JSONResponse(plugin.handle_command("list_people", {}))

    @app.delete("/api/people/{person_id}")
    def delete_person(person_id: str) -> JSONResponse:
        return JSONResponse(plugin.handle_command("delete_person", {"person_id": person_id}))

    @app.post("/api/enroll/image")
    async def enroll_image(
        display_name: str = Form(...),
        image: UploadFile = File(...),
    ) -> JSONResponse:
        image_bytes = await image.read()
        try:
            result = plugin.handle_command(
                "enroll_image",
                {"display_name": display_name, "image_bytes": image_bytes},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        finally:
            await image.close()
        return JSONResponse(result)

    @app.post("/api/enroll/track")
    def enroll_track(payload: dict) -> JSONResponse:
        display_name = str(payload.get("display_name") or "").strip()
        track_id = str(payload.get("track_id") or "").strip()
        if not display_name or not track_id:
            raise HTTPException(
                status_code=400,
                detail="display_name and track_id are required",
            )
        try:
            result = plugin.handle_command(
                "enroll_track",
                {"display_name": display_name, "track_id": track_id},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return JSONResponse(result)

    return app
