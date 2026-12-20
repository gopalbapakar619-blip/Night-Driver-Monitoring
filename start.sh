#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper — delegates to the standalone one-click launcher (run.sh).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run.sh" "$@"
