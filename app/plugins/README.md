# AI Plugin convention

Each subfolder here is one self-contained AI Plugin. `face_recognition/` is
the only one that exists today; it is meant as the template for the ones
that will replace or join it later (group detection, object detection, ...).

## Why these folders are *not* Python packages

Files inside `face_recognition/` (in particular the four `face_*.py` files
copied verbatim from `cloud/services/face-worker` in the main DouranEye
repo) import each other with bare, top-level statements like
`from face_detection import ...` — no package prefix — because that is
exactly how they are laid out in production's Docker image (all copied
flat into `/app`). Rewriting those imports into `from .face_detection import`
would mean these files are no longer byte-for-byte identical to production,
defeating the point of being able to diff/port changes between the two.

Instead, `run.py` adds a plugin's folder directly to `sys.path` before
importing anything from it (see `FACE_RECOGNITION_DIR` near the top of
`run.py`). This keeps the verbatim files completely unmodified.

## Adding a new plugin

1. Create `app/plugins/<name>/` with whatever files your plugin needs.
2. Somewhere in there, write a class that implements `app.plugin_base.AIPlugin`
   (see that file for the required `process()` method and the optional
   `handle_command()` / `get_runtime_params()` / `set_runtime_params()`
   hooks used for things like face enrollment).
3. In `run.py`: add a `build_<name>_plugin(config)` function (copy the shape
   of `build_face_recognition_plugin`), and register it in `_PLUGIN_BUILDERS`.
4. Add a `plugin.<name>: {...}` section to `config.yaml` for its parameters,
   and point `plugin.name` at it to switch the lab over to it.

Nothing under `app/` outside `app/plugins/` (capture, overlay, the pipeline
runner, the web server/UI) needs to change — they are written only against
the `AIPlugin` interface.
