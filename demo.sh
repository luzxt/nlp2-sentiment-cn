#!/usr/bin/env bash
# Start the offline demo on macOS/Linux: ./demo.sh [--port 7861]
set -e
cd "$(dirname "$0")"
export TMPDIR="$PWD/_tmp"
export GRADIO_TEMP_DIR="$PWD/_tmp"
export MPLCONFIGDIR="$PWD/_tmp/mpl"
export HF_HOME="$PWD/_tmp/hf"
mkdir -p _tmp logs
exec python3 app.py "$@"