#!/bin/bash
# Real-weight check, part B: every implementation's correctness on REAL
# Llama-3-8B weights (run_real_weight_check.py). No timing; speed tests keep
# using random weights (CLAUDE.md).
#
# Before submitting, the real layer weights must already be cached in models/
# (git-ignored, never committed). Make them on your own computer with part A,
#
#   python -m analysis.real_weight_error     # writes models/llama3-8b_layer<L>.safetensors
#
# then copy them into this repo's models/ folder on CARC, e.g. from your computer:
#
#   scp models/llama3-8b_layer*.safetensors <user>@discovery.usc.edu:<repo on CARC>/models/
#
# The job never downloads anything, so it needs no Hugging Face login.
#
# Submit from the repo root:
#
#   sbatch carc/jobs/real_weight_check.sh
#   INT4_IMPLS="marlin cuda_kernel" sbatch carc/jobs/real_weight_check.sh   # choose implementations
#
# The log goes to results/real_weight_check_<jobid>.log, the data to
# results/real_weight_check_<gpu>_<time>.csv. The job fails (non-zero exit) if
# any case fails the correctness rule.

#SBATCH --job-name=int4-realw
#SBATCH --account=prasanna_933
#SBATCH --partition=gpu
#SBATCH --constraint=a100-80gb
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a100:1    # one A100; the constraint picks the 80 GB variant
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/real_weight_check_%j.log

# -e: stop at the first failure. pipefail: a failure inside a pipe counts.
# (No -u: see env_setup.sh.)
set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1   # print progress to the log as it happens
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="

# Fail early, with a clear message, if the cached weights were not copied over.
shopt -s nullglob
CACHED=(models/llama3-8b_layer*.safetensors)
if [ ${#CACHED[@]} -eq 0 ]; then
    echo "ERROR: no models/llama3-8b_layer*.safetensors in $PWD/models." >&2
    echo "Run 'python -m analysis.real_weight_error' on your computer and copy the files here (see the top of this script)." >&2
    exit 1
fi
echo "cached real weights: ${CACHED[*]}"

source carc/env_setup.sh

echo
echo "=== nvidia-smi ==="
nvidia-smi

echo
if [ -n "${INT4_IMPLS:-}" ]; then
    read -r -a IMPLS <<< "$INT4_IMPLS"
    echo "=== real-weight check: ${IMPLS[*]} ==="
    python run_real_weight_check.py --impls "${IMPLS[@]}"
else
    echo "=== real-weight check: every implementation ==="
    python run_real_weight_check.py
fi

echo
echo "=== done at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
