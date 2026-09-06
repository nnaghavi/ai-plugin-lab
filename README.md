# DouranEye AI Plugin Lab

A standalone sandbox for testing and optimizing the AI plugins DouranEye
uses — **independent of the running DouranEye Cloud/Edge system**. Point it
at a camera on your LAN, watch detections drawn live on the video, tune
parameters (or edit the code) and see the effect immediately, then port the
change back into production once you're happy with it.

Today the only plugin implemented is **face recognition**, ported from
`cloud/services/face-worker` in the main DouranEye repo. The lab is built so
that group-detection, object-detection, or other AI plugins can be added
later as siblings under `app/plugins/` without touching anything else — see
`app/plugins/README.md`.

## ⚠️ Read this before anything else — what's actually been tested

This lab was first written on a Windows machine with no Python interpreter
at all. Python 3.11 has since been installed on that same machine and used
to actually exercise this lab as thoroughly as possible **without a real
camera, real webcam, or Ubuntu/GPU** — including downloading the real
InsightFace `buffalo_l` weights and running the whole app for real in a
browser. Here's exactly what that covered, and what's genuinely still open:

- **The full test suite (36 tests, all passing)**, including the video
  source Start/Stop control (`test_pipeline_runner.py`,
  `test_server_integration.py`), the local gallery/recognizer decision
  logic, and the drawing code.
- **The full dependency install, from a clean venv, twice** — including
  finding and fixing a real conflict: `insightface==1.0.1`'s own package
  metadata unconditionally requires plain `opencv-python` (GUI build), which
  collides with the `opencv-python-headless` this lab (and production's own
  `cloud/services/face-worker/requirements.txt`) is pinned to. See the long
  comment at the top of `requirements.txt` and `install.sh` for the fix —
  **worth checking whether production's Docker image is actually affected
  too**, since its requirements.txt has the exact same latent conflict; I
  could not check that from here.
- **Real InsightFace models downloaded and run for real**: the actual
  `buffalo_l` `det_10g.onnx`/`w600k_r50.onnx` weights, loaded through this
  lab's exact code, ran a real `detect()` call successfully (correctly
  finding 0 faces in synthetic/non-face test input).
- **The whole app run end-to-end in a real browser**, with no camera
  available: a synthetic (non-face) test video stood in for a camera. Real
  MJPEG streaming, real stats/parameter panels, and the real
  `/api/enroll/image` path (uploading a face-less image correctly returned
  `400: no face found in the uploaded image`, proving the real detector
  path, not a stub) all confirmed working.
- **The new Video Source panel's Start/Stop control, driven through the
  actual browser UI against the actual running server**: switching input
  type, entering a value, Start, Stop, and Start again all confirmed
  working end-to-end, including a *real bug found this way*: after Stop,
  the live view kept showing the last frame forever instead of a "stopped"
  placeholder. Root cause: once `_latest_jpeg` is always non-`None` (so the
  placeholder shows immediately on load), the old `is None`-gated wait could
  never block again, turning the MJPEG stream into a busy loop re-sending
  stale bytes. Fixed with a frame-version counter
  (`PipelineRunner.wait_for_next_jpeg`) and re-verified both by automated
  test and by clicking Stop again in the browser.
- Two earlier bugs (a `ZeroDivisionError` in FPS calculation, and an
  exception silently killing the whole pipeline thread) and the
  ~30-second OpenCV/FFmpeg connect timeout on an unreachable host — see
  git history / ask if you want the details again.

**What is still genuinely untested and needs your machine**: a *real*
camera or webcam with a real face in front of it (this dev machine has
neither), the actual recognition/enrollment quality against real faces, and
the GPU/CUDA path. The local-webcam source type specifically has only been
confirmed to correctly report "no camera found" when none exists — not
against real webcam hardware; see the note in step 5 below. Please still
follow **Step-by-step first run** below in order.

If you hit an import error, a signature mismatch, or an obviously wrong
assumption about your environment, that's expected work for a first run —
please tell me what broke and I'll fix it.

## Architecture at a glance

```
config.yaml ──┐
              ▼
           run.py ── builds the selected AI Plugin, then:
              │
   ┌──────────┴───────────────────────────────────────────┐
   ▼                                                       ▼
app/capture.py                                     app/server.py (FastAPI)
Stage 6: RTSP → BGR frames                          /            live page
   │                                                 /stream.mjpg live view
   ▼                                                 /api/*       controls
app/pipeline_runner.py  ── calls plugin.process() per frame, then
   │                        draws the result with app/overlay.py,
   │                        and encodes it as JPEG for the MJPEG stream.
   ▼
app/plugins/face_recognition/face_recognition_plugin.py
   Stage 7: face_pipeline.FacePipeline (detect + track + quality gate)
             — uses face_detection.py + face_tracking.py verbatim
   Stage 8: face_embedding.py (embed) + recognizer.py (gallery search)
   Stage 9: gallery.py (local enroll/store, stands in for production's
             Postgres/Milvus observation write)
```

| Lab file | Production equivalent | Copied verbatim? |
|---|---|---|
| `app/plugins/face_recognition/face_detection.py` | `cloud/services/face-worker/face_detection.py` | Yes |
| `app/plugins/face_recognition/face_embedding.py` | `cloud/services/face-worker/face_embedding.py` | Yes |
| `app/plugins/face_recognition/face_tracking.py` | `cloud/services/face-worker/face_tracking.py` | Yes |
| `app/plugins/face_recognition/face_pipeline.py` | `cloud/services/face-worker/face_pipeline.py` | Yes |
| `app/plugins/face_recognition/gallery.py` | Postgres `face_templates` + Milvus (no single file) | No — new, lab-only |
| `app/plugins/face_recognition/recognizer.py` | `face_service.py: recognize_embedding()` | No — same decision, local search |
| `app/plugins/face_recognition/face_recognition_plugin.py` | `cloud/services/face-worker/face_worker.py` (decode/recognize glue) | No — new, no RTSP/Cloud-API/MinIO logic needed here |
| `app/capture.py`, `app/overlay.py`, `app/pipeline_runner.py`, `app/server.py` | (no equivalent — this lab's own scaffolding) | No |

Because the four "Yes" files are untouched, any parameter you'd tune in
`config.yaml` (thresholds, tile size, model paths) is exercising the exact
same code production runs. See **Porting a change back to DouranEye** below.

## Prerequisites (Ubuntu)

- Python 3.11 (matches production's `python:3.11-slim` base image)
- The two InsightFace `buffalo_l` model files — **not shipped**, licensed;
  see `models/README.md` for exactly how to obtain them
- A camera reachable on the same LAN as this machine, streaming RTSP
- (Optional, for GPU) a working CUDA install + NVIDIA driver — see the GPU
  section below

```bash
cd ai-plugin-lab
python3 -m venv .venv
source .venv/bin/activate
```

## Step-by-step first run

Do these **in order**. Step 1 has already passed once on the machine this
was developed on (see above) — running it again on your own Ubuntu box
mainly confirms your Python/OS combination doesn't change anything.

### 1. Install and run the full test suite

```bash
pip install -r requirements-dev.txt   # requirements.txt + httpx for tests
pip install insightface==1.0.1 --no-deps   # see requirements.txt's header comment for why
python -m unittest discover -s tests -v
```

(`./install.sh` does the requirements.txt + insightface --no-deps sequence
for you, plus a check that opencv-python didn't sneak back in — run
`pip install httpx` afterward to also get the test suite running.)

All 26 tests should pass, exactly as they did in development. If they
don't, something about your Python version, OS, or dependency versions
differs in a way that matters — worth telling me before going further.

### 2. Confirm your camera's RTSP URL works at all, in isolation

```bash
python3 -c "
import cv2
cap = cv2.VideoCapture('rtsp://user:password@192.168.1.50:554/Streaming/Channels/101', cv2.CAP_FFMPEG)
print('opened:', cap.isOpened())
ok, frame = cap.read()
print('got frame:', ok, None if frame is None else frame.shape)
"
```

If `opened: False`, the problem is the URL/credentials/network — fix that
before touching the rest of the app. Camera RTSP URLs and paths vary a lot
by brand; check your camera's documentation or ONVIF discovery output for
the exact path.

### 3. Place the model files

Dependencies are already installed from step 1. Follow `models/README.md`
to place `models/buffalo_l/det_10g.onnx` and `models/buffalo_l/w600k_r50.onnx`.
Without these, `python run.py` fails immediately with a clear
`FileNotFoundError: SCRFD model not found or invalid: ...` (confirmed) —
if you see anything else here, that's new information.

### 4. Run it

```bash
python run.py
```

`run.py` no longer needs a camera URL up front — it starts the web server
idle (the live view shows a "video source stopped" placeholder) and waits
for you to pick a source in the browser. Watch the terminal log for
InsightFace model load errors. Once it says
`open http://<this-machine-ip>:8000 in a browser`, open that URL (or
`http://localhost:8000` if you're on the same machine) from a browser on
the same LAN.

### 5. Pick a video source and press Start

The "Video source" panel (above Live view) has three input types:

| Type | Value | Notes |
|---|---|---|
| RTSP URL | `rtsp://user:pass@ip:554/...` | The real production case — camera and this machine on the same LAN. |
| Local webcam | a device index, e.g. `0` | A camera attached to the machine running this lab. Confirmed the *code path* is correct, but not tested against real webcam hardware — see below. |
| Video file | a path on the machine running this lab, **or** pick a file from your own device via the "...or choose a file from this device" button | No camera needed at all — good for a first smoke test, confirmed working end-to-end. |

The file-picker button uploads your chosen video to the lab's server (saved
under `data/uploads/`, capped at 500 MB) and fills in the path field for
you — a browser file input can never hand over a real filesystem path (a
deliberate browser security restriction, not a limitation of this lab), so
this upload step is the only correct way to use a file picker at all. If
the browser running your terminal/GUI is on a *different* machine than the
one running `python run.py`, this is also the only way to use a local file
as a source, since typing a path only works for paths that exist on the
server machine. Uploaded files are not cleaned up automatically — delete
`data/uploads/` yourself once you're done with a clip.

Pick a type, fill in the value, and press **Start**. The status line next
to the button shows `running — connecting…` then `running — connected` (or
an error) as `app/capture.py` opens the source; the live view switches from
the placeholder to the real annotated feed once the first frame arrives —
this can take a couple of seconds even on success (see the Troubleshooting
note on OpenCV's own connect timeout). Press **Stop** at any time to
release the source and return to idle without restarting the process; you
can then start a different source (or the same one again) without
restarting `run.py`. `config.yaml`'s optional `camera.default_rtsp_url`, if
set, is started automatically at boot instead of waiting for you to click
Start — you can still Stop and switch sources afterward either way.

You should see the live feed with face boxes, track IDs, and a recognition
label (initially "unknown" or "too small / low quality" for everyone,
since the gallery starts empty) drawn on top, plus an FPS/timing HUD in
the corner.

**Webcam note**: the local-webcam code path (`app/capture.py`'s
`VideoSourceCapture._open()`, using `cv2.CAP_DSHOW` on Windows /
`cv2.CAP_V4L2` on Linux) was written carefully but this development machine
has no webcam attached, so it could only be confirmed to correctly report
"not opened" when no camera exists — not against a real device. If it
doesn't work on your first try, check the device index (`0` is usually the
first/only camera; try `1`, `2`, ... if you have more than one) and tell me
what error you see.

## Adding a face

Two ways, both in the right-hand panel of the web page:

- **From a photo** — upload one clear, front-facing photo and a name. Works
  immediately, does not require the person to be in front of the camera.
- **From live view** — pick a currently-visible face (by its label/track id)
  from the dropdown and give it a name. Only faces the pipeline has already
  computed a recognition embedding for are listed (i.e. the face was
  large/clear enough at least once — governed by
  `recognition_min_face_size` and `min_quality`).

Enrolling the same name twice adds a second template to that person instead
of creating a duplicate — do this deliberately to improve recognition
accuracy from a few different angles.

The gallery lives at `data/gallery.json` — a plain JSON file you can open,
inspect, hand-edit, back up, or delete (delete it to start over empty; it
is recreated automatically).

## Tuning parameters live

The "Live parameters" panel edits, without restarting the process:

| Parameter | Meaning |
|---|---|
| `detection_min_face_size` | Smallest face box (px, shorter side) worth tracking at all. |
| `recognition_min_face_size` | Smallest face box worth spending a recognition (embedding) call on. Must stay ≥ `detection_min_face_size`. |
| `min_quality` | Crop quality gate (0–1): a blend of detector confidence, sharpness (Laplacian variance), size, and brightness. Lower = more (including blurrier/darker) crops get through. |
| `emit_interval_seconds` | Minimum seconds between two recognition attempts on the *same* track, unless quality improved enough or the face just became big enough for the first time. |
| `recognition_threshold` | Cosine similarity a candidate must reach to count as "matched" rather than "unknown". Lower = more matches, more false positives. |
| `recognition_candidate_limit` | Nearest-neighbor candidates considered. Cosmetic at lab scale (a brute-force scan doesn't need it) — kept only so this maps 1:1 onto production's `recognize_embedding` parameters. |

Everything **not** in that list — the detector model file, execution
provider (CPU/GPU), input resolution, tiling — is baked into the ONNX
Runtime session at startup and needs a `config.yaml` edit + restart
(`Ctrl+C`, then `python run.py` again) to change.

For deeper algorithm changes (not just parameters), edit the plugin's code
directly — e.g. `face_recognition_plugin.py`'s `process()` method, or the
copied `face_pipeline.py`/`face_detection.py` files — and just restart
`run.py` to see the effect. The stats HUD's `detect+track ms` /
`recognition ms` timings are there specifically to help you see whether a
change actually made things faster, not just different.

## GPU

Set in `config.yaml`:

```yaml
plugin:
  face_recognition:
    compute_device: "gpu"
    onnxruntime_providers: "CUDAExecutionProvider"
```

And swap the ONNX Runtime package (matches production's
`cloud/services/face-worker/Dockerfile.gpu`):

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.18.1
```

If the CUDA execution provider isn't actually active, both
`InsightFaceSCRFDDetector` and `InsightFaceArcFaceEmbedder` raise a clear
`RuntimeError` at startup (via `require_active_provider` in
`face_detection.py`) rather than silently falling back to CPU — this is
copied from production's own fail-closed behavior (see
`FACE_GPU_STARTUP_SMOKE_TEST` / `gpu_smoke_test.py` in
`cloud/services/face-worker`), so you'll know immediately if the GPU isn't
really being used.

## Porting a change back to DouranEye

Once you've found a better parameter set or algorithm change here:

- **Parameter-only change** (thresholds, model input size, tiling): apply
  the same values to the corresponding environment variables in
  `cloud/docker-compose.yml`'s `face-worker`/`face-worker-gpu` services
  (e.g. `FACE_RECOGNITION_COSINE_THRESHOLD`, `FACE_DETECTOR_SCORE_THRESHOLD`,
  `FACE_CROP_MIN_QUALITY`) — see that file in the main repo for the full
  list.
- **Code change to a verbatim file** (`face_detection.py`, `face_embedding.py`,
  `face_tracking.py`, `face_pipeline.py`): copy your edited file directly
  over the matching file in `cloud/services/face-worker/`, since they were
  identical to begin with. Diff them first (`diff` against the production
  copy) to review exactly what you're about to change in production.
- Always re-run production's own test suite after porting
  (`cloud/services/face-worker: python -m unittest test_face_worker.py`
  etc.) before deploying — this lab's tests only cover this lab's own glue
  code, not production's Cloud API / MinIO integration.

## Troubleshooting

- **"could not open RTSP stream"** — re-run the isolated check in step 2;
  double-check URL encoding of `@`/`:`/special characters in the password
  (see the `%40`/`%23`-style encoding used elsewhere in this repo's own
  RTSP URLs for an example). Note (confirmed directly): OpenCV's FFmpeg
  backend takes about **30 seconds** to give up on a host that never
  responds at all (as opposed to one that actively refuses the connection,
  which fails much faster) before logging this and retrying — a wrong IP
  address is the slow case, a wrong port/path on the right IP is usually
  the fast case. This is an OpenCV/FFmpeg-internal timeout that this lab's
  own `reconnect_seconds` setting cannot shorten.
- **`RuntimeError: required ONNX Runtime provider ... is not active`** —
  CUDA/driver mismatch, or you installed `onnxruntime` instead of
  `onnxruntime-gpu` (or vice versa for CPU). Only one of the two packages
  should be installed at a time.
- **Browser can't reach `http://<ip>:8000`** — check the Ubuntu firewall
  (`ufw status`) allows port 8000 from your LAN, and that `server.host` in
  `config.yaml` is `0.0.0.0`, not `127.0.0.1`, if you're viewing from a
  different machine than the one running `run.py`.
- **Video is choppy / detections lag behind** — lower `camera.target_fps`
  in `config.yaml`, or check the HUD's `detect+track ms`/`recognition ms`
  to see which stage is the bottleneck before changing anything else.
