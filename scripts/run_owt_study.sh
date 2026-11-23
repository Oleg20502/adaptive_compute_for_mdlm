#!/usr/bin/env bash
set -euo pipefail
# Run from the project root; no environment installation and no automatic oracle.
PYTHON_BIN="${PYTHON_BIN:-outputs/text_backend_validation/venv/bin/python}"
STAGE="${STAGE:-screen}"
DEVICES="${DEVICES:-[0]}"
OUTPUT="${OUTPUT:-outputs/text_owt_${STAGE}}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$PYTHON_BIN" -m adaptive_text run-owt-study --config configs/text_owt.yaml \
  --stage "$STAGE" --output "$OUTPUT" --resume --set "execution.devices=$DEVICES" "$@"
