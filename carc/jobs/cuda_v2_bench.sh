#!/bin/bash
# CUDA kernel v2 (impls/cuda_kernel_v2): GPU tests, then the full sweep for v2
# next to the kernels it is compared with, all on the SAME A100 in one job.
#
# Submit from the repo root:
#
#   sbatch carc/jobs/cuda_v2_bench.sh
#
# Built so that one problem cannot cost the whole run:
#   1. v1 + v2 GPU tests (then, if they pass, a v2 tuning sweep over WK:
#      analysis/cuda_v2_sweep.py, results/cuda_v2_sweep_<jobid>.csv). If v2 fails them, the benchmark still runs, WITHOUT
#      v2 (a kernel that fails correctness never gets a speed number anyway).
#   2. The full sweep for cublas, cublas_bf16, marlin, torchao and cuda_kernel
#      (v1), then cuda_kernel_v2 in a SEPARATE process: even a crash inside v2
#      cannot lose the other kernels' rows. Each process writes its rows as soon
#      as they are measured.
#   3. Report tables over both CSVs together.
#
# Output:
#   results/cuda_v2_bench_<jobid>.log    the log
#   results/cuda_v2_<jobid>_base.csv     baselines + Marlin + TorchAO + v1
#   results/cuda_v2_<jobid>_v2.csv       cublas + cublas_bf16 + v2 (baselines re-measured
#                                        in that process, for its speedup columns)
#   results/cuda_v2_<jobid>.csv          both merged (what analysis/ should read)
#
# Time: Harsh's full run of all 8 kernels took about 4 minutes of benchmark
# (job 14591907); this one is smaller. 1 hour is requested as a safety margin.

#SBATCH --job-name=int4-cuda-v2
#SBATCH --account=prasanna_933
#SBATCH --partition=gpu
#SBATCH --constraint=a100-80gb
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=results/cuda_v2_bench_%j.log

# No -e on purpose: every step below decides itself what a failure means.
set -o pipefail

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
source carc/env_setup.sh || { echo "environment setup failed"; exit 1; }
nvidia-smi

BASE="results/cuda_v2_${SLURM_JOB_ID}_base.csv"
V2="results/cuda_v2_${SLURM_JOB_ID}_v2.csv"
ALL="results/cuda_v2_${SLURM_JOB_ID}.csv"

echo
echo "=== 1. GPU tests: CUDA v1 and v2 ==="
python -m pytest tests/test_cuda_kernel_v2.py tests/test_cuda_kernel.py -v -rs
TESTS_OK=$?
if [[ $TESTS_OK -eq 0 ]]; then echo "[v2] tests PASSED"; else echo "[v2] tests FAILED (exit $TESTS_OK): v2 is left out of the benchmark"; fi

if [[ $TESTS_OK -eq 0 ]]; then
    echo
    echo "=== 1b. v2 tuning sweep: every WK per layer and batch size, next to Marlin (G=128) ==="
    python -m analysis.cuda_v2_sweep --out "results/cuda_v2_sweep_${SLURM_JOB_ID}.csv" \
        || echo "[sweep] exited with an error (the benchmark below still runs)"
fi

echo
echo "=== 2a. full sweep: baselines, Marlin, TorchAO, CUDA v1 -> $BASE ==="
python run_benchmark.py --impls cublas cublas_bf16 marlin torchao cuda_kernel --out "$BASE" \
    || echo "[bench] base sweep exited with an error (rows measured so far are kept)"

if [[ $TESTS_OK -eq 0 ]]; then
    echo
    echo "=== 2b. full sweep: CUDA v2 (own process) -> $V2 ==="
    python run_benchmark.py --impls cublas cublas_bf16 cuda_kernel_v2 --out "$V2" \
        || echo "[bench] v2 sweep exited with an error (rows measured so far are kept)"
fi

echo
echo "=== 3. merge and report ==="
python - "$BASE" "$V2" "$ALL" <<'EOF'
import csv, sys
from pathlib import Path
base, v2, out = map(Path, sys.argv[1:])
rows, fields = [], None
for p, keep in ((base, None), (v2, {"cuda_kernel_v2"})):
    if not p.exists():
        continue
    with p.open() as f:
        r = csv.DictReader(f)
        fields = fields or r.fieldnames
        rows += [row for row in r if keep is None or row["impl"] in keep]
if rows:
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[merge] {len(rows)} rows -> {out}")
EOF
[[ -f "$ALL" ]] && python -m analysis.report "$ALL" --no-plots

echo
echo "=== v2 vs Marlin at G=128 (latency in us) ==="
[[ -f "$ALL" ]] && python - "$ALL" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["group_size"] == "128" and r["latency_us"]]
lat = {(r["impl"], r["layer"], int(r["M"])): float(r["latency_us"]) for r in rows}
for layer in dict.fromkeys(r["layer"] for r in rows):
    print(f"\n{layer:9s} {'M':>4s} {'cuBLAS':>8s} {'Marlin':>8s} {'v1':>8s} {'v2':>8s}  v2/Marlin")
    for M in sorted({k[2] for k in lat}):
        g = lambda i: lat.get((i, layer, M))
        f = lambda v: f"{v:8.1f}" if v else "       -"
        ratio = f"{g('cuda_kernel_v2') / g('marlin'):.2f}x" if g("cuda_kernel_v2") and g("marlin") else ""
        print(f"{'':9s} {M:4d} {f(g('cublas'))} {f(g('marlin'))} {f(g('cuda_kernel'))} {f(g('cuda_kernel_v2'))}  {ratio}")
EOF

echo
echo "=== done at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
