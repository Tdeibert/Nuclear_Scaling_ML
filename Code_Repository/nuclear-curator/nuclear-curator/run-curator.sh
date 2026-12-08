#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
    echo 'App environment missing. Run ./setup-environment.sh first.' >&2
    exit 1
fi
export QT_API=pyqt6
if [[ $# -eq 0 ]]; then
    exec "$APP_DIR/.venv/bin/python" -m nuclear_curator.cli open "$APP_DIR/demo-project/project.json"
fi
exec "$APP_DIR/.venv/bin/python" -m nuclear_curator.cli "$@"
