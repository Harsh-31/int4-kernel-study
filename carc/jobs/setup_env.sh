#!/bin/bash
# Create / repair the conda environment ON A COMPUTE NODE (CPU only, no GPU).
#
# Why not the login node: vLLM needs llguidance, whose prebuilt Linux wheels
# require glibc 2.31 while CARC runs glibc 2.28, so pip compiles it from Rust
# source. Login nodes cap threads per user, and the Rust compiler/linker then
# crash with "failed to spawn work thread: Resource temporarily unavailable".
# A compute node has no such cap.
#
# Submit from the repo root (carc/run_on_carc.sh does this for you):
#
#   INT4_ENV_PREFIX=/scratch1/$USER/int4-env sbatch --account=<account> carc/jobs/setup_env.sh
#
# The log goes to results/setup_env_<jobid>.log. Re-running it is safe: pip
# skips what is already installed.

#SBATCH --job-name=int4-setup
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/setup_env_%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
# Parallel compile jobs for the Rust/C builds = the cores this job owns.
export CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-4}"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
echo "=== env: ${INT4_ENV_PREFIX:-default from carc/env_setup.sh} ==="
bash carc/env_setup.sh
echo "=== done at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
