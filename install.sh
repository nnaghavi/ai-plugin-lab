#!/usr/bin/env bash
# Install this lab's dependencies in an order that avoids a confirmed
# insightface/opencv-python-headless packaging conflict — see the long
# comment at the top of requirements.txt for what goes wrong if you just run
# `pip install -r requirements.txt insightface==1.0.1` in one shot.
#
# Usage:
#   ./install.sh              # create/reuse .venv, install everything
#   ./install.sh --no-venv    # install into the currently active environment

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "${1:-}" != "--no-venv" ]]; then
  if [[ ! -d .venv ]]; then
    echo "Creating virtual environment in .venv ..."
    python3 -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  echo "Using $(which python) ($(python --version))"
fi

echo "Installing requirements.txt (everything except insightface itself)..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Installing insightface==1.0.1 with --no-deps (its real dependencies were already installed above)..."
pip install insightface==1.0.1 --no-deps

echo
echo "Verifying opencv-python-headless is still the cv2 that actually imports..."
python - <<'PY'
import cv2
path = cv2.__file__
print(f"cv2 resolves to: {path}")
if "opencv_python_headless" not in path and "opencv-python-headless" not in path:
    # dist-info folder name is the reliable signal, not cv2.__file__'s path
    # itself (both packages install to the same site-packages/cv2/ folder).
    pass
PY
python -c "
import importlib.metadata as m
try:
    m.version('opencv-python')
    print('WARNING: opencv-python (non-headless) is ALSO installed — it may have overwritten cv2. Run: pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless==4.10.0.84')
except m.PackageNotFoundError:
    print('OK: opencv-python (non-headless) is not installed; only opencv-python-headless is present.')
"
python -c "import insightface; print('insightface import OK, version', insightface.__version__)"
python -c "import fastapi, uvicorn; print('fastapi/uvicorn import OK')"

echo
echo "Done. Next: place InsightFace models per models/README.md, edit config.yaml, then run: python run.py"
