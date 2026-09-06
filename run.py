#!/usr/bin/env python3
"""Entry point for the DouranEye AI Plugin Lab.

Usage:
    python run.py [--config path/to/config.yaml]

See README.md for setup (dependencies, camera URL, InsightFace models).

What this does, in order:
  1. Load config.yaml.
  2. Build whichever AI Plugin is selected (today: face_recognition — see
     app/plugins/face_recognition/face_recognition_plugin.py).
  3. Start the pipeline loop in a background thread (app/pipeline_runner.py)
     — idle at first, with no video source running yet.
  4. Serve the live annotated view + control panel over HTTP (app/server.py)
     until Ctrl+C. Open the page and use its "Video Source" panel (RTSP URL
     / local webcam / video file) and Start button to begin Stage 6
     (capture) — see app/capture.py.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent

# The four face_* files under app/plugins/face_recognition/ are copied
# verbatim from cloud/services/face-worker in the main DouranEye repo, and
# they import each other with bare `from face_detection import ...` style
# statements (no package prefix) — exactly how they are laid out in
# production's Docker image. To keep them byte-for-byte identical (so a
# diff against production stays meaningful), this lab adds their folder to
# sys.path instead of rewriting their imports into a package-relative form.
FACE_RECOGNITION_DIR = PROJECT_ROOT / "app" / "plugins" / "face_recognition"
sys.path.insert(0, str(FACE_RECOGNITION_DIR))

from app.config import load_config  # noqa: E402
from app.pipeline_runner import PipelineRunner  # noqa: E402
from app.server import create_app  # noqa: E402
from app.plugin_base import AIPlugin  # noqa: E402

LOG = logging.getLogger("run")


def _gpu_provider(compute_device: str) -> str | None:
    return "CUDAExecutionProvider" if str(compute_device).strip().lower() == "gpu" else None


def build_face_recognition_plugin(config: dict) -> AIPlugin:
    # Imported here (not at module top) because these names only resolve
    # once FACE_RECOGNITION_DIR is on sys.path, and because insightface /
    # onnxruntime should only be imported when this plugin is actually
    # selected — a future plugin should not need InsightFace installed.
    from face_detection import create_detector
    from face_embedding import InsightFaceArcFaceEmbedder
    from face_pipeline import FacePipelineConfig
    from gallery import FaceGallery
    from recognizer import FaceRecognizer
    from face_recognition_plugin import FaceRecognitionPlugin

    plugin_config = config["plugin"].get("face_recognition", {})
    required_provider = _gpu_provider(plugin_config.get("compute_device", "cpu"))
    providers = plugin_config.get("onnxruntime_providers", "CPUExecutionProvider")

    detector = create_detector(
        "insightface-scrfd",
        plugin_config["detector_model"],
        float(plugin_config.get("detector_score_threshold", 0.60)),
        providers=providers,
        input_size=(
            int(plugin_config.get("detector_input_width", 640)),
            int(plugin_config.get("detector_input_height", 640)),
        ),
        tile_rows=int(plugin_config.get("detector_tile_rows", 1)),
        tile_columns=int(plugin_config.get("detector_tile_columns", 1)),
        tile_overlap=float(plugin_config.get("detector_tile_overlap", 0.20)),
        required_provider=required_provider,
    )
    embedder = InsightFaceArcFaceEmbedder(
        plugin_config["embedding_model"],
        providers=providers,
        required_provider=required_provider,
    )
    gallery = FaceGallery(plugin_config.get("gallery_path", "data/gallery.json"))
    recognizer = FaceRecognizer(
        gallery,
        threshold=float(plugin_config.get("recognition_threshold", 0.48)),
        candidate_limit=int(plugin_config.get("recognition_candidate_limit", 20)),
    )
    pipeline_config = FacePipelineConfig(
        detection_min_face_size=int(plugin_config.get("detection_min_face_size", 24)),
        recognition_min_face_size=int(plugin_config.get("recognition_min_face_size", 40)),
        min_quality=float(plugin_config.get("min_quality", 0.45)),
        emit_interval_seconds=float(plugin_config.get("emit_interval_seconds", 2.0)),
    )
    return FaceRecognitionPlugin(
        detector,
        embedder,
        gallery,
        recognizer,
        pipeline_config,
        camera_label="lab-camera",
    )


# To add a new AI Plugin later (group detection, object detection, ...):
#   1. Create app/plugins/<name>/ with your own files, implementing
#      app.plugin_base.AIPlugin.
#   2. Add a build_<name>_plugin(config) function here, following the same
#      shape as build_face_recognition_plugin above.
#   3. Add its name to _PLUGIN_BUILDERS below.
# Nothing else in this lab (capture, overlay, server, web UI) needs to
# change — they only depend on the AIPlugin interface.
_PLUGIN_BUILDERS = {
    "face_recognition": build_face_recognition_plugin,
}


def build_plugin(config: dict) -> AIPlugin:
    plugin_name = config["plugin"].get("name", "face_recognition")
    builder = _PLUGIN_BUILDERS.get(plugin_name)
    if builder is None:
        raise SystemExit(
            f"unknown plugin {plugin_name!r}; available: {sorted(_PLUGIN_BUILDERS)}"
        )
    return builder(config)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="DouranEye AI Plugin Lab")
    parser.add_argument(
        "--config",
        default=None,
        help="path to a config.yaml (default: ./config.yaml next to this file)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    plugin = build_plugin(config)

    camera_config = config["camera"]
    # Applied to whichever source the web UI later starts (RTSP/webcam/
    # file) — these are capture *quality* settings, not the source itself.
    capture_defaults = {
        "target_fps": float(camera_config.get("target_fps", 5)),
        "frame_width": int(camera_config.get("frame_width", 1280)),
        "frame_height": int(camera_config.get("frame_height", 720)),
        "reconnect_seconds": int(camera_config.get("reconnect_seconds", 3)),
    }

    runner = PipelineRunner(plugin, capture_defaults)
    runner.start()
    LOG.info("pipeline runner started with plugin=%s (idle until a source is started)", plugin.name)

    default_rtsp_url = str(camera_config.get("default_rtsp_url") or "").strip()
    if default_rtsp_url:
        LOG.info("auto-starting configured default RTSP source")
        runner.start_source("rtsp", default_rtsp_url)

    app = create_app(runner, plugin)
    server_config = config["server"]
    host = server_config.get("host", "0.0.0.0")
    port = int(server_config.get("port", 8000))
    LOG.info("open http://<this-machine-ip>:%d in a browser on the same LAN", port)
    LOG.info("pick a video source and press Start in the web UI to begin")

    try:
        # Blocks until Ctrl+C (uvicorn installs its own SIGINT/SIGTERM
        # handlers for a graceful HTTP shutdown); the capture/pipeline
        # threads are stopped explicitly in `finally` below regardless of
        # how uvicorn.run() returns.
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        LOG.info("stopping capture and pipeline threads...")
        runner.stop()


if __name__ == "__main__":
    main()
