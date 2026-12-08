#!/usr/bin/env bash
# Recreate the tested Linux/Python 3.13 environment without touching other environments.
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CURATOR_PYTHON="${CURATOR_PYTHON:-python3.13}"
"$CURATOR_PYTHON" -c 'import sys, platform; assert sys.version_info[:2] == (3,13) and sys.platform == "linux" and platform.machine() == "x86_64", "This lock targets Linux x86_64 and Python 3.13"'
if [[ -e "$APP_DIR/.venv" ]]; then
    echo 'An environment already exists at .venv; keep it or rename it before recreating.' >&2
    exit 1
fi
"$CURATOR_PYTHON" -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/python" -m pip install -r "$APP_DIR/requirements-linux-py313.lock"
"$APP_DIR/.venv/bin/python" -m pip install --no-deps -e "$APP_DIR"
"$APP_DIR/.venv/bin/python" -m pip check
"$APP_DIR/run-curator.sh" validate "$APP_DIR/demo-project/project.json"
