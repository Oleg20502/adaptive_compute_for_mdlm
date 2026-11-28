#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-outputs/text_backend_validation/venv/bin/python}"
OUTPUT="${OUTPUT:-outputs/text_owt_only}"
REFERENCE_ROOT="${REFERENCE_ROOT:-outputs/text_owt_screen}"
DEVICES="${DEVICES:-[0,1,2,3,4,5,6,7]}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$PYTHON_BIN" -m adaptive_text.owt.corpus_control --config configs/text_owt_only.yaml \
  --output "$OUTPUT" --reference-root "$REFERENCE_ROOT" --devices "$DEVICES" "$@"
