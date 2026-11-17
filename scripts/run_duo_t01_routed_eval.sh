#!/usr/bin/env bash
set -euo pipefail
task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_repo_root"
task_python="${MDLM_PYTHON:-outputs/text_backend_validation/venv/bin/python}"
task_output="${1:-outputs/text_duo_t01_routed_eval}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export MDLM_SCORING_LOCAL_RUNTIME="${MDLM_SCORING_LOCAL_RUNTIME:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$task_output"
"$task_python" -u -m adaptive_text.duo_routed_study \
  --config "${DUO_ROUTED_CONFIG:-configs/text_duo_t01_routed_eval.yaml}" \
  --output "$task_output" --resume "${@:2}" 2>&1 | tee -a "$task_output/run.log"
