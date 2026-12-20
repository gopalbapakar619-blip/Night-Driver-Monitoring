#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Night Driver Monitoring System — One-Click Launcher (macOS & Linux)
# Starts Flask locally on port 8000, opens the dashboard in your default browser,
# and cleanly releases the webcam when you press Ctrl+C.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
CAMERA_INDEX="${CAMERA_INDEX:-0}"
NO_BROWSER="${NO_BROWSER:-0}"
URL="http://${HOST}:${PORT}/dashboard"

# Run setup automatically if virtual environment or model is missing
if [ ! -d ".venv" ] || [ ! -s "models/face_landmarker.task" ] || [ ! -s "static/vendor/chart.umd.min.js" ]; then
  echo "[INFO] First-time environment setup needed. Running ./setup.sh..."
  ./setup.sh
fi

source .venv/bin/activate

# Quick sanity check for required imports
if ! python -c "import flask, cv2, mediapipe, numpy" >/dev/null 2>&1; then
  echo "[INFO] Missing Python packages detected. Re-running ./setup.sh..."
  ./setup.sh
  source .venv/bin/activate
fi

# Warn cleanly if the chosen port is already occupied
if command -v lsof >/dev/null 2>&1; then
  if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "[WARNING] Port ${PORT} is already in use."
    echo "          Try running with another port: PORT=8080 ./run.sh"
    echo "          Opening existing server at ${URL}..."
    if [ "$NO_BROWSER" != "1" ] && command -v open >/dev/null 2>&1; then
      open "$URL"
    fi
    exit 0
  fi
fi

echo "============================================================"
echo "  Night Driver Monitoring System (100% Local & Offline)"
echo "  Presentation Site : http://${HOST}:${PORT}/"
echo "  Live Dashboard    : ${URL}"
echo "  Webcam Index      : ${CAMERA_INDEX}"
echo "  Press Ctrl+C to stop and release your webcam."
echo "============================================================"
echo ""

export HOST PORT CAMERA_INDEX

# Start server in background so we can wait for health and open the browser once ready
python app.py --host "$HOST" --port "$PORT" --camera "$CAMERA_INDEX" &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    echo ""
    echo "[INFO] Shutting down server and releasing webcam..."
    kill -TERM "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup INT TERM EXIT

# Wait up to 12 seconds for Flask health endpoint, then launch browser
if [ "$NO_BROWSER" != "1" ]; then
  (
    for _ in $(seq 1 40); do
      if curl -fsS "http://${HOST}:${PORT}/api/health" >/dev/null 2>&1; then
        if command -v open >/dev/null 2>&1; then
          open "$URL"
        elif command -v xdg-open >/dev/null 2>&1; then
          xdg-open "$URL" >/dev/null 2>&1 || true
        fi
        break
      fi
      sleep 0.3
    done
  ) &
fi

wait "$SERVER_PID"
