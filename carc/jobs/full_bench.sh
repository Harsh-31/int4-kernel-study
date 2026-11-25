#!/bin/bash
# Full benchmark: GPU tests, then every implementation on the FULL sweep from
# config/workloads.yaml (all 4 layers x batch sizes 1..256 x group sizes 32/64/128),
# then the report tables (analysis/report.py, tables only: matplotlib is not in
# the CARC environment; make the figures on your own machine, see carc/run_on_carc.sh).
#
# Submit from the repo root:
#
#   sbatch carc/jobs/full_bench.sh
#   INT4_IMPLS="cublas cublas_bf16 marlin" sbatch carc/jobs/full_bench.sh   # subset
#
# Split into shorter jobs (shorter jobs start sooner: Slurm backfills them into
# gaps), one group size each; carc/run_on_carc.sh split does this:
#
#   INT4_GROUP_SIZES=32 INT4_SKIP_TESTS=1 sbatch --time=01:15:00 carc/jobs/full_bench.sh
#
# Every split job runs cublas/cublas_bf16 too, so each speedup is measured on the
# same GPU as the kernel it describes. INT4_SKIP_TESTS=1 skips pytest (run it once
# with carc/jobs/gpu_tests.sh); every measured case is still checked for
# correctness by the benchmark itself.
#
# Keep cublas and cublas_bf16 in INT4_IMPLS: the speedup columns are computed
# against them.
#
# Output:
#   results/full_bench_<jobid>.log        the log
#   results/full_<jobid>.csv              raw results (one row per measurement,
#                                         written as soon as it is measured, so a
#                                         job that hits its time limit keeps them)
#   results/report_full_<jobid>/tables.md the tables
#
# Time: about 860 measurements (8 impls x 4 layers x 9 batch sizes x 3 group
# sizes), each ~125 short runs plus a correctness check, plus Triton
# compilation per tile shape and one CUDA build. Expected well under 2 hours;
# 4 hours are requested so the job is never cut short.

#SBATCH --job-name=int4-full
#SBATCH --account=prasanna_933
#SBATCH --partition=gpu
#SBATCH --constraint=a100-80gb
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a100:1    # one A100; the constraint picks the 80 GB variant
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/full_bench_%j.log

# -e: stop at the first failure, so the benchmark never runs after a failing
# test. pipefail: a failure inside a pipe counts. (No -u: see env_setup.sh.)
set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
source carc/env_setup.sh

echo
echo "=== nvidia-smi ==="
nvidia-smi

echo
if [[ -n "${INT4_SKIP_TESTS:-}" ]]; then
    echo "=== tests skipped (INT4_SKIP_TESTS set) ==="
else
    echo "=== tests (GPU tests run here; they are skipped on machines without a GPU) ==="
    python -m pytest tests -v -rs
fi

echo
read -r -a IMPLS <<< "${INT4_IMPLS:-cublas cublas_bf16 marlin torchao triton_kernel triton_kernel_v2 triton_kernel_v2_tuned cuda_kernel}"
CSV="results/full_${SLURM_JOB_ID}.csv"
GS=()
[[ -n "${INT4_GROUP_SIZES:-}" ]] && GS=(--group-sizes ${INT4_GROUP_SIZES})
echo "=== full benchmark: ${IMPLS[*]} ${GS[*]} -> $CSV ==="
python run_benchmark.py --impls "${IMPLS[@]}" "${GS[@]}" --out "$CSV"

echo
echo "=== report tables ==="
python -m analysis.report "$CSV" --no-plots

echo
echo "=== done at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
