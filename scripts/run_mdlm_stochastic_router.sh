#!/usr/bin/env bash
set -euo pipefail
task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_repo_root"
task_python="${MDLM_PYTHON:-outputs/text_backend_validation/venv/bin/python}"
task_output="${1:-outputs/text_mdlm_stochastic_router}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$task_output"
"$task_python" -u -m adaptive_text.stochastic_router_study \
  --config "${MDLM_ROUTER_CONFIG:-configs/text_mdlm_stochastic_router.yaml}" \
  --output "$task_output" --resume "${@:2}" 2>&1 | tee -a "$task_output/run.log"
