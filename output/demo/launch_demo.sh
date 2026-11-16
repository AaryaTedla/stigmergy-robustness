#!/usr/bin/env bash
# Launch the localhost viewer from any working directory. No training or installs.
# Prefer the user's explicit Python, then this machine's verified 3.12 runtime.
# Replay needs Pillow; the Live PPO button additionally needs the pinned stack.
set -euo pipefail
DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${DEMO_PYTHON:-}" ]]; then
  DEMO_RUNTIME="$DEMO_PYTHON"
elif [[ -x /tmp/capstone-push-check-venv/bin/python ]]; then
  DEMO_RUNTIME=/tmp/capstone-push-check-venv/bin/python
elif [[ -x "$DEMO_DIR/../../.venv/bin/python" ]]; then
  DEMO_RUNTIME="$DEMO_DIR/../../.venv/bin/python"
else
  DEMO_RUNTIME=python3
fi
exec "$DEMO_RUNTIME" "$DEMO_DIR/demo.py" serve "$@"
