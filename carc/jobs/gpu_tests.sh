#!/bin/bash
# GPU correctness tests only (no benchmark), on an A40 in the debug partition.
# A quick check that every implementation still works after a library update,
# before spending an A100 on carc/jobs/full_bench.sh. The debug queue usually
# starts within minutes; A100-80GB nodes can take hours.
#
# Submit from the repo root (carc/run_on_carc.sh tests does this for you):
#
#   sbatch carc/jobs/gpu_tests.sh
#   INT4_TESTS="tests/test_marlin.py" sbatch carc/jobs/gpu_tests.sh   # a subset
#
# Correctness does not depend on the GPU model, so an A40 is fine here; speed
# numbers come only from the A100 (full_bench.sh). The log goes to
# results/gpu_tests_<jobid>.log.

#SBATCH --job-name=int4-tests
#SBATCH --account=prasanna_933
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --output=results/gpu_tests_%j.log

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
source carc/env_setup.sh
nvidia-smi --query-gpu=name,driver_version --format=csv

read -r -a TESTS <<< "${INT4_TESTS:-tests}"
echo "=== pytest ${TESTS[*]} ==="
# -rs lists every skip, so a GPU test that skipped unexpectedly is visible.
python -m pytest "${TESTS[@]}" -v -rs
echo "=== done at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
