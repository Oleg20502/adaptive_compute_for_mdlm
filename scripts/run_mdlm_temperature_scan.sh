#!/usr/bin/env bash
set -euo pipefail

task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_repo_root"
task_python="${MDLM_PYTHON:-outputs/text_backend_validation/venv/bin/python}"
task_config="${MDLM_CONFIG:-configs/text_mdlm_temperature.yaml}"
task_output="${1:-outputs/text_mdlm_temperature_scan}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

# Validate existing T1/greedy controls before starting any GPU work.
"$task_python" -u -m adaptive_text.mdlm_temperature_analysis \
  --config "$task_config" --output "$task_output" --check-only

for task_temperature in 0.3 0.5; do
  "$task_python" -u -m adaptive_text run-mdlm-stochastic-study \
    --stage oracle --config "$task_config" \
    --set "generation.temperature=$task_temperature" \
    --output "$task_output/T$task_temperature" --resume \
    2>&1 | tee -a "$task_output/T$task_temperature.log"
done

"$task_python" -u -m adaptive_text.mdlm_temperature_analysis \
  --config "$task_config" --output "$task_output"
