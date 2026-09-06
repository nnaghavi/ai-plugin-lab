# Model files go here

This lab needs the exact same two InsightFace `buffalo_l` ONNX files that
production's face-worker uses (see `cloud/services/face-worker/Dockerfile`
in the main DouranEye repo):

```
models/buffalo_l/det_10g.onnx        # SCRFD face detector
models/buffalo_l/w600k_r50.onnx      # ArcFace embedding model
```

These are **not shipped** with DouranEye or this lab — `buffalo_l` is a
licensed InsightFace model pack. Production's own Dockerfile comment says
the same thing: it must be "licensed, provisioned on the host, and mounted
read-only", never baked into an image or a git repo.

## How to get them

The InsightFace project distributes `buffalo_l` as a zip containing several
`.onnx` files, including `det_10g.onnx` and `w600k_r50.onnx`. The simplest
way to fetch it in a way `insightface` itself trusts:

```bash
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l').prepare(ctx_id=-1)"
```

This downloads and unpacks the pack into `~/.insightface/models/buffalo_l/`.
Copy (or symlink) the two files you need from there:

```bash
mkdir -p models/buffalo_l
cp ~/.insightface/models/buffalo_l/det_10g.onnx models/buffalo_l/
cp ~/.insightface/models/buffalo_l/w600k_r50.onnx models/buffalo_l/
```

If your production DouranEye deployment already has these files on the same
host or an accessible one (see `FACE_INSIGHTFACE_MODEL_ROOT` in
`cloud/docker-compose.yml`), you can copy them from there instead — they are
the same files, so results should match exactly between this lab and
production.

## Verifying the files landed correctly

```bash
ls -la models/buffalo_l/
# both files should be several megabytes, not near-zero bytes
```

`face_detection.py`/`face_embedding.py` in `app/plugins/face_recognition/`
both refuse to start with a clear error if a model file is missing or
looks truncated (< 1 KB), rather than failing confusingly deep inside
ONNX Runtime.
