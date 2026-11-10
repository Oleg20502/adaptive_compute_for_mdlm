#!/usr/bin/env bash
set -euo pipefail
task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_repo_root"
task_python="${MDLM_PYTHON:-outputs/text_backend_validation/venv/bin/python}"
task_output="${1:-outputs/text_mdlm_greedy_router_sweep}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$task_output"
# Immutable configs are materialized once; don't overwrite a previous recipe.
"$task_python" - "$task_output" <<'PY'
import sys
from pathlib import Path
import yaml
from adaptive_text.mdlm_data import immutable_json
s=yaml.safe_load(Path('configs/text_mdlm_greedy_router.yaml').read_text())
for grid in ['k128','k256']:
    immutable_json(Path(sys.argv[1])/f'{grid}.json',{**s,'grid':grid})
PY
for task_grid in k128 k256; do
  "$task_python" -u -m adaptive_text.stochastic_router_study \
    --config "$task_output/$task_grid.json" --output "$task_output/$task_grid" \
    --resume "${@:2}" 2>&1 | tee -a "$task_output/$task_grid.log"
done
