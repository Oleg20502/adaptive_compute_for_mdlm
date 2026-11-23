#!/usr/bin/env bash
set -euo pipefail
# Continue the existing screen. No installation and no hard runtime limit.
PYTHON_BIN="${PYTHON_BIN:-outputs/text_backend_validation/venv/bin/python}"
OUTPUT="${OUTPUT:-outputs/text_owt_screen}"
EST="${EST:-128}"
EVAL_ROLLOUTS="${EVAL_ROLLOUTS:-64}"
DEVICES="${DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$PYTHON_BIN" -m adaptive_text.owt.followup --output "$OUTPUT" \
  --est "$EST" --eval "$EVAL_ROLLOUTS" --devices "$DEVICES" "$@"
