#!/usr/bin/env bash
# macOS Finder Double-Click One-Click Launcher
# Double-click this file in Finder to start the Night Driver Monitoring System.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
chmod +x ./setup.sh ./run.sh ./start.sh 2>/dev/null || true
exec ./run.sh
