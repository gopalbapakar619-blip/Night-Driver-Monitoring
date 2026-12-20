#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Night Driver Monitoring System — First-Time Setup Script (macOS & Linux)
# Creates a local Python virtual environment (.venv), installs dependencies,
# verifies offline assets (MediaPipe model + Chart.js), and runs smoke tests.
# Zero Antigravity, paid API, or cloud dependencies required after setup.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_PATH="models/face_landmarker.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
CHART_PATH="static/vendor/chart.umd.min.js"
CHART_URL="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"

echo "============================================================"
echo "  Night Driver Monitoring System — Local Setup"
echo "  Cambridge Institute of Technology | Dept. of CSE"
echo "============================================================"
echo ""

# 1. Pick a compatible Python 3 interpreter (3.10 - 3.12 preferred)
pick_python() {
  for candidate in \
    /opt/homebrew/bin/python3.12 \
    /opt/homebrew/bin/python3.11 \
    /opt/homebrew/bin/python3.10 \
    /usr/local/bin/python3.12 \
    /usr/local/bin/python3.11 \
    /usr/local/bin/python3.10 \
    python3.12 \
    python3.11 \
    python3.10 \
    python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' >/dev/null 2>&1; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

if ! PYTHON_BIN="$(pick_python)"; then
  echo "[ERROR] Compatible Python (3.10 - 3.12 recommended) was not found."
  echo ""
  echo "On macOS, install Python using Homebrew:"
  echo "  brew install python@3.12"
  echo "Or download from https://www.python.org/downloads/macos/"
  exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
ARCH="$(uname -m)"
echo "[OK] Using Python ${PY_VER} (${PYTHON_BIN}) on $(uname -s)/${ARCH}"

# 2. Ensure directories exist
mkdir -p models reports static/vendor

# 3. Create virtual environment
if [ ! -d ".venv" ]; then
  echo "[INFO] Creating local virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[OK] Existing .venv found."
fi

# 4. Install dependencies
source .venv/bin/activate
echo "[INFO] Upgrading pip and installing Python packages from requirements.txt..."
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Download MediaPipe Face Landmarker model only if missing
if [ ! -s "$MODEL_PATH" ]; then
  echo "[INFO] Downloading official MediaPipe Face Landmarker model..."
  curl -fsSL -o "$MODEL_PATH" "$MODEL_URL"
else
  echo "[OK] Local MediaPipe model ready: ${MODEL_PATH}"
fi

# 6. Download Chart.js bundle only if missing (for 100% offline dashboard graphs)
if [ ! -s "$CHART_PATH" ]; then
  echo "[INFO] Downloading local Chart.js bundle for offline use..."
  curl -fsSL -o "$CHART_PATH" "$CHART_URL"
else
  echo "[OK] Local Chart.js bundle ready: ${CHART_PATH}"
fi

# 7. Ensure scripts are executable
chmod +x setup.sh run.sh start.sh Launch_App.command 2>/dev/null || true

# 8. Run automated verification suite
echo ""
echo "[INFO] Running automated verification tests..."
pytest -v

echo ""
echo "============================================================"
echo "  Setup complete! Run the project anytime with:"
echo "    ./run.sh"
echo "  Or double-click Launch_App.command in macOS Finder."
echo "  Or press F5 inside VS Code."
echo "============================================================"
