# INT4 Kernel Study

This project is a single-GPU study of INT4 weight-only (W4A16) matrix-multiply kernels for LLM decoding. During decode, each linear layer multiplies a small batch of activations by a large weight matrix, so performance is limited mostly by how fast weights can be read from memory. Storing weights in 4 bits instead of 16 should therefore cut latency by up to about 4x. Using the linear-layer shapes of Llama-3-8B across a range of batch sizes and quantization group sizes, we benchmark existing kernels (Marlin, TorchAO) and our own Triton and CUDA kernels against a cuBLAS FP16 baseline on an NVIDIA A100-80GB. (BitBLAS was evaluated but excluded, because version 0.1.0 requires the CUDA 12 runtime and our environment is CUDA 13; its code stays in `impls/bitblas/` for reference.) We check every kernel against a shared FP32 reference and explain the results with roofline and Nsight Compute analysis. The goal is a correct, well-explained comparison, not a kernel that beats the state of the art.

See `CLAUDE.md` for the full project rules, and `config/workloads.yaml` for all workload parameters.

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
