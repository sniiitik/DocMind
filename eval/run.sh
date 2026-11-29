#!/usr/bin/env bash
set -euo pipefail
EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$EVAL_DIR")"
cd "$PROJECT_DIR"

if [[ ! -x "$EVAL_DIR/.venv/bin/python" ]]; then
  if [[ ! -x "$PROJECT_DIR/backend/venv/bin/python" ]]; then
    echo 'First install backend dependencies in backend/venv (see the project README).' >&2
    exit 1
  fi
  "$PROJECT_DIR/backend/venv/bin/python" -m venv "$EVAL_DIR/.venv"
  "$EVAL_DIR/.venv/bin/python" - "$PROJECT_DIR" <<'PY'
from pathlib import Path
import sys
import sysconfig
root = Path(sys.argv[1])
paths = list((root / 'backend' / 'venv' / 'lib').glob('python*/site-packages'))
if len(paths) != 1:
    raise RuntimeError('Cannot locate the backend virtualenv site-packages')
Path(sysconfig.get_paths()['purelib'], 'docmind_backend.pth').write_text(str(paths[0]) + '\n')
PY
fi
if ! "$EVAL_DIR/.venv/bin/python" -c 'from importlib.metadata import version; assert version("ragas") == "0.4.4"' 2>/dev/null; then
  "$EVAL_DIR/.venv/bin/python" -m pip install -r "$EVAL_DIR/requirements.txt"
fi
export PYTHONHASHSEED=42
export RAGAS_DO_NOT_TRACK=true
export ANONYMIZED_TELEMETRY=False
exec "$EVAL_DIR/.venv/bin/python" -u "$EVAL_DIR/benchmark.py" "$@"
