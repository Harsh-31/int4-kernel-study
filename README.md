# INT4 Kernel Study: 4-bit weight matrix multiply for LLM decoding on an A100

EE 451 Parallel and Distributed Computing, course project.
Team: Harsh Sharma, Soorya Narayanan Venkat Ramanujam, Surendira Balaji Natarajan.

A single-GPU study of **INT4 weight-only (W4A16) matrix-multiply kernels** for large
language model (LLM) decoding. We compare two existing kernels (Marlin, TorchAO) and our
own Triton and CUDA kernels with the 16-bit cuBLAS baseline on an NVIDIA A100-80GB,
using the exact layer shapes of Llama-3-8B. We then explain the results with
memory-bandwidth and roofline analysis.

The goal is a **correct, fairly measured, well-explained comparison**, not a kernel that
beats the state of the art.

---

## Why this matters

When an LLM generates text, it produces one token at a time, and every token passes
through every layer. Each layer is mainly a matrix multiply: a few rows of activations
times a large weight matrix. For small batches the arithmetic is tiny, so the time is
set almost entirely by **how fast the GPU can read the weights from memory**
(Llama-3-8B: 16 GB of FP16 weights, read again for every token).

Storing each weight in 4 bits instead of 16 means about 4× fewer bytes to read, so a good
4-bit kernel should be up to about 4× faster. That holds only while memory is the
bottleneck: with many tokens per batch, each weight is reused and arithmetic takes over.

**Hypothesis.** A parallel kernel that reads 4× fewer bytes and keeps all 108 SMs of the
A100 busy will be up to about 4× faster than cuBLAS FP16 for one token at a time. Its
advantage will shrink as the batch grows.

---

## Key results

Final dataset: the full benchmark on USC CARC (A100 80GB PCIe, measured peak memory
bandwidth 1668 GB/s, job 14591907). It covers 9 batch sizes × 3 group sizes × 4 layers
× 8 implementations = **864 measurements, all of them correct**.

**One token at a time** (group size 128). Latency in µs, lower is better; (×) is the
speedup over cuBLAS FP16.

| Layer (K → N) | cuBLAS FP16 | Marlin | TorchAO* | Our CUDA | Our Triton (v2 tuned) |
|---|---|---|---|---|---|
| attn_qkv (4096 → 6144) | 42.0 | 18.4 (2.3×) | 19.5 (2.2×) | 24.6 (1.7×) | 36.9 (1.1×) |
| attn_out (4096 → 4096) | 26.6 | 17.4 (1.5×) | 16.4 (1.6×) | 17.4 (1.5×) | 29.7 (0.9×) |
| mlp_up (4096 → 28672) | 157.7 | 50.2 (3.1×) | 57.3 (2.8×) | 70.7 (2.2×) | 137.2 (1.1×) |
| mlp_down (14336 → 4096) | 84.0 | 29.7 (2.8×) | 38.9 (2.2×) | 43.0 (2.0×) | 68.6 (1.2×) |

**Batch size at which 4-bit stops winning** (group size 128, range over the 4 layers):

| Kernel | Speedup at 1 token | Still faster than cuBLAS up to | Tensor cores |
|---|---|---|---|
| Marlin | 1.5–3.1× | 32–128 tokens | yes |
| TorchAO* | 1.6–2.8× | 4–8 tokens | yes |
| Our Triton (v2 tuned) | 0.9–1.2× | 8 tokens (never on attn_out) | yes |
| Our CUDA | 1.5–2.2× | 1–2 tokens | no |

\* TorchAO is timed as its kernel only. See [Caveats](#caveats).

**Takeaways**

- **The hypothesis holds for one token.** Marlin, TorchAO and our CUDA kernel are
  1.5–3.1× faster than cuBLAS FP16. As predicted, the gain shrinks and reverses with
  larger batches.
- **Keeping every SM busy matters as much as reading fewer bytes.** On attn_out, Triton
  v1 creates only 64 work items for 108 SMs. Adding split-K (v2) took it from
  87 µs to 31 µs, 2.8× faster.
- **Our CUDA kernel matches Marlin on attn_out for one token** (17.4 µs each). It slows
  down quickly with more tokens, for two reasons:
  - It re-reads the activations for every output column: about 15 GB of repeated reads
    at 64 tokens on mlp_up, against 58 MB of weights.
  - It uses ordinary CUDA cores, not tensor cores.
- **Group size (32/64/128) changes the speedups only a little.** Group size 32 lowers the
  best possible speedup from about 3.9× to about 3.5×, because there are more scale
  numbers to read. Our Triton kernel is affected the most.
- **Measuring carefully matters.** Flushing the L2 cache by *writing* a buffer inflated
  latencies by up to 1.65×, because dirty cache lines were written back inside the
  timed region. The harness now flushes by *reading* (see `analysis/flush_experiment.py`).

**Our CUDA kernels v1, v2 and v2 tuned across batch sizes** (CUDA v2: jobs 15191045 and
15254708 tuned). Speedup over cuBLAS FP16, geometric mean over the 4 layers, group size 128:

| Tokens at once | CUDA v1 | CUDA v2 | CUDA v2 tuned | Fastest of the three |
|---|---|---|---|---|
| 1 | **1.83×** | 1.77× | 1.41× | v1 (v2 about 3% slower) |
| 2 | 1.05× | **1.79×** | 1.39× | v2, 1.7× faster than v1 |
| 4 | 0.62× | **1.76×** | 1.31× | v2, 2.8× faster than v1 |
| 8 | 0.34× | **1.68×** | 1.54× | v2, 4.9× faster than v1 |
| 16 | 0.19× | **1.39×** | 1.30× | v2, 7.3× faster than v1 |
| 32 | 0.10× | **0.85×** | 0.61× | v2, 8.5× faster than v1 |
| 64 | 0.05× | 0.25× | **0.53×** | v2 tuned, 11× faster than v1 |
| 128 | 0.03× | 0.15× | **0.37×** | v2 tuned, 12× faster than v1 |
| 256 | 0.02× | 0.11× | **0.37×** | v2 tuned, 18× faster than v1 |

v1 is the specialist for a single token. v2's tensor cores win from 2 tokens on, and v2
tuned's shared-memory reuse wins from 64 tokens. Over all batch sizes, v1 → v2 tuned is
4.6× faster.

**Accuracy on real Llama-3-8B weights** (decoder layers 0 and 4; CARC jobs 15251501 and
15619906). Speed tests use random weights, so accuracy was also checked on real weights:

- **4-bit rounding itself** (round-to-nearest, no kernel involved) changes a layer's
  output by 11.3–14.9% at group size 128, 10.4–13.2% at 64 and 9.5–11.6% at 32. The worst
  case is layer 0 attn_qkv, which has outlier weights.
- **The kernels** were run on the real 4-bit weights: 2 layers × 3 group sizes × 4 shapes ×
  9 batch sizes = 216 checks per kernel. **All 1,944 checks passed** (7 four-bit kernels
  and the 2 cuBLAS baselines). The kernels add only about 0.02% error on top of the 10–15%
  that 4-bit rounding costs.

| Kernel | Precision | Typical error | Average vs cuBLAS | Worst case vs cuBLAS | Result |
|---|---|---|---|---|---|
| Our CUDA v1 | FP16 | 0.02% | 0.83 | 1.00 | 216/216 pass |
| Our CUDA v2 (tuned) | FP16 | 0.02% | 0.83 | 1.01 | 216/216 pass |
| Our Triton v1 | FP16 | 0.02% | 0.83 | 1.02 | 216/216 pass |
| Our Triton v2 | FP16 | 0.02% | 0.83 | 1.01 | 216/216 pass |
| Our Triton v2 tuned | FP16 | 0.02% | 0.83 | 1.01 | 216/216 pass |
| Marlin | FP16 | 0.02% | 0.83 | 1.00 | 216/216 pass |
| TorchAO | BF16 | 0.3% | 0.92 | 1.41 | 216/216 pass |

Each kernel's error is divided by cuBLAS's error in the same precision: 1.0 = as accurate
as cuBLAS, below 1.0 = slightly more accurate, 2.0 = pass limit. TorchAO computes in BF16,
which keeps fewer digits than FP16, so its error is larger but well within the limit.

All figures (speedup, % of peak bandwidth and roofline, for each group size) and the
tables behind them are in
[`analysis/figures/nvidia-a100-80gb-pcie_2026-11-29T114023+0000/`](analysis/figures/nvidia-a100-80gb-pcie_2026-11-29T114023+0000/);
the CUDA v1/v2 comparison is in
[`analysis/figures/cuda_v2_compare/`](analysis/figures/cuda_v2_compare/).
The final slides are `presentation/EE-451 Project Presentation.pptx`, and the report (LaTeX,
two-column ICML style) is in [`report/`](report/).

---

## Implementations compared

| Folder | Kernel | Weights | Compute dtype | Notes |
|---|---|---|---|---|
| `impls/cublas` | cuBLAS GEMM (`torch.matmul`) | FP16 | FP16 | Baseline. Uses the INT4 weights dequantized once to FP16, so the values are identical. |
| `impls/cublas_bf16` | cuBLAS GEMM | BF16 | BF16 | Precision-matched baseline for BF16 kernels |
| `impls/marlin` | Marlin, through vLLM 0.21.0's ops | INT4 | FP16 | Tensor cores; used in vLLM |
| `impls/torchao` | TorchAO tinygemm (`aten._weight_int4pack_mm`) | INT4 | BF16 | Tensor cores |
| `impls/triton_kernel` | **Ours**, Triton v1 | INT4 | FP16 | Simple tiled kernel (tensor cores via `tl.dot`) |
| `impls/triton_kernel_v2` | **Ours**, Triton v2 | INT4 | FP16 | v1 + split-K, to keep all SMs busy |
| `impls/triton_kernel_v2_tuned` | **Ours**, Triton v2 tuned | INT4 | FP16 | v2 with tile settings from an A100 sweep (`analysis/triton_inspect.py`) |
| `impls/cuda_kernel` | **Ours**, CUDA v1 (`int4_kernel.cu`) | INT4 | FP16 (FP32 accumulate) | One warp per output column, 16-byte coalesced loads, CUDA cores; built as a batch-1 decode kernel |
| `impls/cuda_kernel_v2` | **Ours**, CUDA v2 / v2 tuned (`int4_mma_kernel.cu`) | INT4 | FP16 (FP32 accumulate) | Tensor cores (`mma.sync`), conversion-free 4-bit unpacking, in-block split-K (WK); v2 tuned adds shared-memory input reuse for larger batches |
| `impls/bitblas` | BitBLAS | — | — | **Excluded**: BitBLAS 0.1.0 needs the CUDA 12 runtime and our environment is CUDA 13. Kept for reference only, never run. |

Every folder exposes the same interface, so the harness can loop over all of them:

- `prepare(weights, scales, zeros, group_size)`: one-time setup (repacking). Not timed.
- `run(x)`: the matrix multiply. Timed.
- Optional:
  - `COMPUTE_DTYPE`: FP16 by default, or BF16.
  - `prepare_input(x)`: for example an FP16 → BF16 cast. Not timed.
  - `reference_weights()`: weights decoded from the library's own packed data.
  - `WEIGHT_BITS`: the number of bits per weight.

Adding an implementation means adding one folder with this interface.

---

## Workloads

All numbers live in [`config/workloads.yaml`](config/workloads.yaml). Nothing is
hard-coded elsewhere.

- **Layers:** the four linear layers of a Llama-3-8B decoder block (weight K × N):
  - attn_qkv: 4096 × 6144 (q, k, v fused)
  - attn_out: 4096 × 4096
  - mlp_up: 4096 × 28672 (gate and up fused)
  - mlp_down: 14336 × 4096
- **Batch sizes M (tokens):** 1, 2, 4, 8, 16, 32, 64, 128, 256.
- **Group sizes:** 32, 64, 128. Each group of weights along K shares one FP16 scale.
- **Quantization:** symmetric, w = (q − 8) · s with q in 0..15. Every scale is rounded up
  to a value that is exact in both FP16 and BF16, so FP16 and BF16 kernels get identical
  weights.
- **Weights:** random FP16 with a fixed seed (1234). Speed depends only on the shapes,
  not on the values.

---

## Methodology

**Timing** (`common/harness.py`), the same for every implementation:

- One-time setup is excluded from timing: repacking, compilation, autotuning and input
  casts.
- 25 warm-up runs, then 100 timed runs. We report the **median**.
- Each run is timed with CUDA events, synchronizing before the timer is read.
- **Before every run, the L2 cache is flushed by reading a 256 MB buffer**, so the weights
  really come from HBM.
- Recorded for every case:
  - latency (µs)
  - effective bandwidth (GB/s)
  - % of the measured peak bandwidth
  - speedup vs cuBLAS FP16 and vs cuBLAS BF16
- Bytes counted for INT4: N·K/2 for the weights, plus scales, plus activations in and
  outputs out.

**Correctness** (`common/correctness.py`): checked before every timing. A kernel without
a correct result gets no speed number.

- **Reference:** each library's own packed weights, dequantized in PyTorch and multiplied
  in FP32.
- **Precision-matched rule:** a kernel passes if its max-abs error and its relative-L2
  error are both at most 2× those of cuBLAS **in the same dtype**. FP16 kernels are
  compared with cuBLAS FP16, BF16 kernels with cuBLAS BF16.
- **Tests:** 263 automated tests in `tests/` (pytest), run at the start of every
  benchmark job.

---

## Repository layout

```
├── run_benchmark.py          # the benchmark: correctness check, then timing -> results/*.csv
├── run_real_weight_check.py  # real-weight check, part B (every kernel on real weights; GPU)
├── config/workloads.yaml     # every shape, batch size, group size, run count, seed
├── common/                   # shared code, used by every implementation
│   ├── config.py             #   loads workloads.yaml
│   ├── harness.py            #   timing: warm-up, L2 flush, CUDA events, median, bytes, CSV
│   ├── correctness.py        #   FP32 reference and the precision-matched check
│   ├── quantize.py           #   INT4 quantization (random weights for speed tests)
│   └── real_weights.py       #   real Llama-3-8B layer weights (quality checks only)
├── impls/                    # one folder per implementation (see the table above)
├── tests/                    # pytest correctness tests for every implementation
├── analysis/
│   ├── plots.py              #   figures + markdown tables from a results CSV
│   ├── real_weight_error.py  #   real-weight check, part A (4-bit error on real weights; CPU)
│   ├── triton_inspect.py     #   Triton register/spill counts and tile sweep
│   ├── flush_experiment.py   #   L2 flush A/B experiment (write vs read flush)
│   ├── profile_case.py, ncu_summary.py   # Nsight Compute tools (see Caveats)
│   └── figures/              #   generated figures, one folder per results CSV
├── carc/
│   ├── env_setup.sh          # creates / activates the conda environment on USC CARC
│   └── jobs/                 # Slurm job scripts (all GPU work runs through these)
├── results/                  # raw result CSVs and job logs (never edited by hand)
├── presentation/             # slide decks (final: EE-451 Project Presentation.pptx)
└── report/                   # final report (LaTeX, two-column ICML style)
```

---

## Running it on CARC from your own machine

`carc/run_on_carc.sh` pushes the code to CARC, submits a Slurm job, waits for it, pulls
`results/` back and draws the figures locally. CARC asks for Duo once per run; the script
reuses a single SSH connection for every step.

```bash
export CARC_USER=<your NetID>
carc/run_on_carc.sh all        # push to /scratch1/<NetID>, create the env if missing, run the full sweep
carc/run_on_carc.sh setup      # only create/update the conda env (CPU Slurm job, no GPU)
carc/run_on_carc.sh early      # quick check: early sweep on an A100 (~30 min)
carc/run_on_carc.sh full       # final numbers: full sweep on an A100 (up to 4 h)
carc/run_on_carc.sh split      # same sweep as 3 shorter A100 jobs (one per group size): queue sooner
carc/run_on_carc.sh tests      # GPU correctness tests only, on an A40 (debug queue, minutes)
carc/run_on_carc.sh pull       # pull results again (e.g. after NO_WAIT=1 or Ctrl-C)
carc/run_on_carc.sh status     # your jobs in the queue
```

Code goes to `/scratch1/<NetID>/int4-kernel-study`, the conda environment to
`/scratch1/<NetID>/int4-env`. Jobs are charged to your first Slurm account containing
`molisch` (set `CARC_ACCOUNT=<account>` or `CARC_ACCOUNT_MATCH=<text>` to change that).

Every benchmark job runs the GPU tests first and stops if any fail. Results land in
`results/`:

| file | what it is |
|---|---|
| `full_<job>.csv`, `early_<job>.csv` | raw measurements, one row per (impl, layer, M, G) |
| `*_<job>.log` | the job log |
| `report_<csv>/tables.md` | latency, speedup and %-of-peak tables, correctness, caveats |
| `report_<csv>/*.png` | latency, speedup, bandwidth, roofline, group-size and kernel-progression figures |

To regenerate the tables and figures from any CSV: `python3 -m analysis.report results/<file>.csv`
(needs only `pyyaml` and `matplotlib`, no GPU).

---

## How to reproduce

The project runs on the USC CARC Discovery cluster (Slurm). Cluster-specific files
are kept in `carc/`, so the Python code itself is not tied to CARC.
**Never run GPU work on the login node**; every GPU run goes through a job script.

### 1. Environment (once)

```bash
bash carc/env_setup.sh        # creates the conda env (no GPU needed; login node is fine)
source carc/env_setup.sh      # loads it (the job scripts do this themselves)
```

Software:
- Python 3.11
- PyTorch 2.11.0 (CUDA 13.0)
- Triton 3.6.0
- vLLM 0.21.0 (for Marlin)
- TorchAO 0.18.0
- the CUDA 13.0 compiler, from pip (`cuda-toolkit==13.0.2`)
- pyyaml, pytest, matplotlib

The CUDA compiler comes from pip at exactly the CUDA version PyTorch was built with, so
our CUDA kernel matches PyTorch's runtime. No CARC `cuda` module is loaded. Paths and
caches can be changed with environment variables; see the top of `carc/env_setup.sh`.

### 2. Run the benchmark

Submit from the repo root:

```bash
sbatch carc/jobs/full_bench.sh     # tests, then the full sweep (all M x all G), ~4 min on an A100
sbatch carc/jobs/early_bench.sh    # smaller sweep: M = 1, 16, 64; G = 128
INT4_IMPLS="cublas cublas_bf16 marlin" sbatch carc/jobs/full_bench.sh   # a subset
```

Each job first runs `pytest tests`, and stops if any test fails. It then runs
`run_benchmark.py`, which writes `results/<gpu>_<timestamp>.csv` and the log
`results/full_bench_<jobid>.log`. Keep `cublas` and `cublas_bf16` in any subset: the
speedup columns are computed against them.

`run_benchmark.py` options:

| Option | What it does |
|---|---|
| `--early` | Use the small sweep instead of the full one. |
| `--impls <names>` | Run only these implementations. |
| `--scheme symmetric\|asymmetric` | Override the quantization scheme from the config. |
| `--out <file>` | Write the results to a specific CSV. |

### 3. Make the figures (CPU only)

```bash
python -m analysis.plots results/<file>.csv     # or no argument: newest CSV in results/
```

This writes `speedup_G*.png`, `pct_peak_G*.png`, `roofline_G*.png` and `table_G*.md` to
`analysis/figures/<csv name>/`.

### 4. Other jobs

| Job | Purpose |
|---|---|
| `carc/jobs/triton_inspect.sh` | Triton compiler register/spill counts and tile-size sweep. |
| `carc/jobs/flush_ab.sh` | L2 flush experiment: write vs read flush. |
| `carc/jobs/gpu_check.sh` | Quick GPU sanity check on the debug partition. |
| `carc/jobs/profile_ncu.sh` | Nsight Compute profiles. Needs GPU counter access, which CARC blocks. |

### 5. Real-weight quality checks (optional)

These check accuracy on the real Llama-3-8B weights. They are never used for speed.

```bash
hf auth login                                   # needs Meta's license accepted on Hugging Face
python -m analysis.real_weight_error            # part A (CPU)
sbatch carc/jobs/real_weight_check.sh           # part B (GPU): runs run_real_weight_check.py
```

- **Part A** measures the output error of 4-bit vs the original 16-bit weights, for every
  scheme and group size. It downloads only the needed decoder layers into `models/`.
- **Part B** checks every kernel's correctness on the real weights. It reads the cached
  layer files and never downloads, so copy `models/llama3-8b_layer*.safetensors` to the
  GPU machine first. `INT4_IMPLS="cuda_kernel_v2" sbatch carc/jobs/real_weight_check.sh`
  checks only the kernels you name.

Weights stay out of git: `models/` and `*.safetensors` are in `.gitignore`.
Results: see [Key results](#key-results).

---

## Results files

| File | Contents |
|---|---|
| `results/nvidia-a100-80gb-pcie_2026-11-29T114023+0000.csv` | **Final full benchmark** (864 rows), CARC job 14591907 |
| `results/full_bench_14591907.log` | Its log: GPU info, 263 passing tests, measured peak bandwidth |
| `results/nvidia-a100-80gb-pcie_2026-11-24T063936+0000.csv` | Early benchmark (M = 1/16/64, G = 128) |
| `results/early_bench_14480484.log` | Its log |
| `results/cuda_v2_15191045*.csv`, `results/cuda_v2_bench_15191045.log` | CUDA v2 benchmark (with cuBLAS baselines) |
| `results/cuda_v2_15254708*.csv`, `results/cuda_v2_bench_15254708.log` | CUDA v2 tuned benchmark |
| `results/cuda_v2_sweep_15254708.csv` | CUDA v2 split (WK) sweep |
| `results/real_weight_error_2026-12-02T030715+0000.csv` | Real weights, part A: error of 4-bit rounding |
| `results/real_weight_check_nvidia-a100-80gb-pcie_2026-12-03T143518+0000.csv`, `results/real_weight_check_15251501.log` | Real weights, part B: every kernel except CUDA v2 (1,728 checks) |
| `results/real_weight_check_nvidia-a100-80gb-pcie_2026-12-05T115935+0000.csv`, `results/real_weight_check_15619906.log` | Real weights, part B: CUDA v2 tuned (216 checks) |

CSV columns: `impl, layer, K, N, M, group_size, latency_us, bandwidth_gbs, pct_peak,
speedup_vs_fp16, speedup_vs_bf16, correct, compute_dtype, gpu, timestamp`.
Results measured before 2026-11-16 used the old write-based L2 flush and must not be
reported. `analysis/plots.py` refuses them.

---

## Caveats

- **TorchAO is timed as its kernel only.** TorchAO's normal `linear()` casts FP16
  activations to BF16, dispatches through Python, and casts the output back.
  `impls/torchao` instead calls `aten._weight_int4pack_mm` directly on a BF16 input
  prepared outside the timed region, the same way Marlin's op is called directly. A real
  FP16 model using TorchAO would also pay for the two casts and the dispatch overhead.
  `tests/test_torchao.py` checks that the direct call computes exactly what `linear()`
  computes.
- **TorchAO's accuracy is BF16-level.** BF16 has 8 significant bits, FP16 has 11, so
  TorchAO is judged against cuBLAS BF16, not FP16.
- **Speed tests use random weights.** Speed depends only on the shapes. Accuracy on real
  weights is a separate check, on 2 of Llama-3-8B's 32 decoder layers, with plain
  round-to-nearest 4-bit (GPTQ or AWQ would lower the rounding error with the same kernels).
- **No Nsight Compute counters.** CARC blocks GPU performance counters for normal users
  (`ERR_NVGPUCTRPERM`). Our kernels are diagnosed with counter-free evidence instead:
  compiler register/spill counts, tile sweeps, and roofline and bandwidth analysis.
- **BitBLAS is excluded:** it needs CUDA 12, and we do not mix CUDA 12 and 13 in one
  environment.
- **Single GPU, layer-level study.** We time individual linear layers, not a full model's
  tokens per second.

See [`CLAUDE.md`](CLAUDE.md) for the complete project rules.
