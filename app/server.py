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
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from app.pipeline_runner import PipelineRunner
from app.plugin_base import AIPlugin

LOG = logging.getLogger("server")

WEB_DIR = Path(__file__).resolve().parent / "web"
UPLOAD_DIR = Path("data/uploads")

_MJPEG_BOUNDARY = b"--frame"

# Generous but bounded — this is a researcher's own test clips, not a
# public upload form, but an unbounded upload could still fill the disk by
# accident (e.g. picking the wrong file).
_MAX_UPLOAD_VIDEO_BYTES = 500 * 1024 * 1024
_ALLOWED_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def create_app(runner: PipelineRunner, plugin: AIPlugin) -> FastAPI:
    app = FastAPI(title="DouranEye AI Plugin Lab")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/stream.mjpg")
    def stream() -> StreamingResponse:
        def generate():
            # wait_for_next_jpeg (not get_latest_jpeg) is what keeps this
            # from busy-looping: it actually blocks until the frame changes
            # (a real update, or the "stopped" placeholder after Stop),
            # instead of re-sending whatever's currently cached as fast as
            # possible. See pipeline_runner.py's _frame_version comment for
            # why get_latest_jpeg() alone can't do this once a frame always
            # exists — confirmed as a real bug by watching the live view
            # freeze on the last frame after clicking Stop before this fix.
            version = None
            while True:
                frame_bytes, version = runner.wait_for_next_jpeg(version, timeout=2.0)
                if frame_bytes is None:
                    # Nothing decoded yet at all — keep the connection open
                    # and try again rather than closing the stream.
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

    @app.get("/api/source")
    def get_source() -> JSONResponse:
        return JSONResponse(runner.get_source_status())

    @app.post("/api/source/start")
    def start_source(payload: dict) -> JSONResponse:
        source_type = str(payload.get("type") or "").strip().lower()
        source_value = payload.get("value")
        try:
            status = runner.start_source(source_type, source_value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return JSONResponse(status)

    @app.post("/api/source/stop")
    def stop_source() -> JSONResponse:
        return JSONResponse(runner.stop_source())

    @app.post("/api/upload-video")
    async def upload_video(file: UploadFile = File(...)) -> JSONResponse:
        """Save a video picked from the *browser's* device to disk on the
        machine running this lab, and return the path so it can be used as
        a "Video file" source — start_source() opens paths on this machine,
        and a browser file input can never hand over a real filesystem path
        (that's a deliberate browser security restriction, not a bug),
        so an upload is the only correct way to do this over HTTP.
        """
        original_name = Path(file.filename or "upload").name  # strip any path components
        suffix = Path(original_name).suffix.lower()
        if suffix not in _ALLOWED_VIDEO_SUFFIXES:
            suffix = ".mp4"
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"

        written = 0
        try:
            with dest_path.open("wb") as out:
                while True:
                    chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > _MAX_UPLOAD_VIDEO_BYTES:
                        raise ValueError(
                            f"video exceeds the {_MAX_UPLOAD_VIDEO_BYTES // (1024 * 1024)} MB upload limit"
                        )
                    out.write(chunk)
            if written == 0:
                raise ValueError("uploaded file is empty")
        except ValueError as exc:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            dest_path.unlink(missing_ok=True)
            LOG.exception("video upload failed")
            raise HTTPException(status_code=503, detail="could not save uploaded video")
        finally:
            await file.close()

        return JSONResponse({"path": str(dest_path.resolve()), "size_bytes": written})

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
