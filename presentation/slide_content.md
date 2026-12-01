# Slide content: INT4 Weight-Only Matrix Multiply for LLM Decode

Each slide has: **title**, **on-slide text** (short bullets), **figure** (if any), and
**speaker notes** (what to say). Numbers are from the A100-80GB early benchmark
(job 14480484, `results/nvidia-a100-80gb-pcie_2026-11-24T063936+0000.csv`).
Figures are in `analysis/figures/nvidia-a100-80gb-pcie_2026-11-24T063936+0000/`.

Items marked **[FILL IN]** need your input.

---

## 1. Title

**Fast Quantized LLM Decode: INT4 Weight-Only Matrix Multiply Kernels on the A100**

Harsh Sharma · EE 451 Parallel and Distributed Computing · [FILL IN: date]

---

## 2. Introduction: the problem

**On slide**
- LLMs write text **one token at a time**; every token runs every layer
- Each layer is a matrix multiply: `output = input × weights`
- At small batch, the GPU mostly **waits for weights to arrive from memory**
- Llama-3-8B: ~16 GB of FP16 weights read **per token**
  → ≥ 9.6 ms/token on an A100 (1.67 TB/s), just to read them
- **INT4** stores each weight in 4 bits instead of 16 → ~4× less to read

**Applications:** chat assistants, code completion, on-premise and edge serving,
anywhere response latency and GPU cost matter.

**Speaker notes**
When a model like Llama answers you, it produces one word (token) at a time, and
for each word it runs every layer. Each layer is basically one matrix multiply.
The weights are huge, about 16 GB for Llama-3-8B, and the GPU has to read all of
them for every token. Even at the A100's full memory speed that's almost 10 ms
per token, just for reading. So the bottleneck isn't the math, it's moving
the data. INT4 quantization shrinks every weight from 16 bits to 4 bits, so
there's about 4× less to read.

---

## 3. Introduction: why it matters and why parallelism

**On slide**
- Decode at batch 1 does ~**1 FLOP per byte** read; the A100 can do ~**187**
  → hugely **memory-bound**
- Speed = how fast we can **stream weights from HBM**
- One SM cannot saturate HBM: we need **thousands of threads across all 108 SMs**
  issuing wide, coalesced loads at once
- INT4 adds work: unpack 4-bit values and scale them (dequantize) on the fly
  → this must be **fused into the multiply**, done in registers, and spread across threads

**Speaker notes**
At batch size 1, each weight is used for exactly one multiply-add, so the GPU
does about 1 operation per byte it reads. The A100 could do about 187. The GPU's
math units sit idle; everything depends on memory bandwidth. Reaching the full
1.67 TB/s takes massive parallelism: every SM needs many warps with memory
requests in flight. INT4 also adds unpacking work, which has to be hidden inside
the parallel kernel; a separate dequantize pass would re-write and re-read the
weights and lose the benefit.

---

## 4. Changes from the original proposal

| Proposed | What happened | Why |
|---|---|---|
| CPU baseline (OpenMP + AVX2) | Dropped | Scope cut to single-GPU kernels after the team changed [FILL IN: your wording] |
| Triton prototype | ✅ Done (3 versions) | |
| Fused CUDA kernel | ✅ Done | |
| vLLM integration, tokens/s | Not done | Time; kernel-level study first |
| Multi-GPU (NCCL, tensor parallel) | Not done | Time and team size; GPU queue waits of 1–4 days on CARC |
| Perplexity / model quality | Replaced by numerical correctness tests | Kept the focus on kernel speed and correctness |
| Nsight Compute profiling | Replaced by counter-free analysis | CARC blocks GPU performance counters (`ERR_NVGPUCTRPERM`) |
| (new) TorchAO comparison | Added | A second production INT4 kernel |
| (new) BitBLAS | Tried, excluded | Needs CUDA 12; our environment is CUDA 13 |

**Speaker notes**
The proposal covered CPU, single GPU, vLLM and multi-GPU. I narrowed the project
to a careful single-GPU kernel study, for two reasons: the team changed, and GPU
jobs on CARC often waited days in the queue. The single-GPU part was done in
depth: two existing INT4 libraries, three Triton versions, and a CUDA kernel,
all measured the same way.

---

## 5. Context: challenges and existing solutions

**On slide: challenges**
1. **Memory-bound**: success = % of peak bandwidth, not FLOPs
2. **Too little work at batch 1**: a small layer may not create enough blocks to fill 108 SMs
3. **Dequantization cost**: unpacking must not slow the memory stream
4. **Data layout**: packed 4-bit weights must allow coalesced loads
5. **Fair measurement**: cache effects, warm-up, precision differences

**On slide: existing solutions**
- **cuBLAS FP16 / BF16**: NVIDIA's library, no quantization (our baseline)
- **Marlin** (PPoPP '25): state-of-the-art INT4 kernel, tensor cores, used in vLLM
- **TorchAO** (tinygemm): PyTorch's INT4 kernel, BF16 only
- BitBLAS: excluded (requires CUDA 12)

**Speaker notes**
The main challenge is that we're limited by memory, so we judge kernels by how
close they get to the memory bandwidth limit. At batch 1, a layer with only 4096
outputs may not even make enough work to keep all 108 SMs busy, which turned out to
matter a lot for our Triton kernel. For comparison we used NVIDIA's cuBLAS as the
uncompressed baseline, and two production INT4 kernels, Marlin and TorchAO.

---

## 6. Objectives and contributions

**On slide**
- Build a **fair, reproducible benchmark harness** for INT4 matmul kernels
- Measure **Marlin and TorchAO** against cuBLAS on real Llama-3-8B layer shapes
- Write **our own INT4 kernels**: in Triton (3 versions) and in CUDA
- **Explain** every result with bandwidth and roofline analysis
- Goal: a correct, well-explained study, **not** beating Marlin

**Contributions**
- Harness + 263 correctness tests, precision-matched pass/fail rule
- Found a benchmarking pitfall: a *write*-based L2 flush inflates latency up to **1.65×**
- Triton kernel improved **2.8×** (v1 → v2) via split-K
- CUDA kernel: **1.5–2.2× faster than cuBLAS** at batch 1; matches Marlin on one layer

---

## 7. Parallelization hypothesis

**On slide**
> Because small-batch decode is memory-bound, a kernel that reads **4× fewer
> bytes** (INT4), dequantizes in registers, and spreads the weight stream across
> **all SMs** will run up to **~3.8× faster** than cuBLAS FP16 at batch 1.
> The advantage will **shrink as batch size grows**, because the work becomes
> compute-bound.

**Why we expect this**
- Time ≈ bytes moved ÷ bandwidth → 4× fewer bytes ≈ 4× faster
  (~3.8× after scale overhead)
- Parallel loads from every SM are needed to reach full bandwidth
- At large batch, each weight is reused many times → math dominates

**Speaker notes**
If the time is just "bytes ÷ bandwidth", making the bytes four times smaller
should make it almost four times faster. The scales add a little, so the ideal is
about 3.8×. That only holds if the kernel actually reaches high bandwidth, which
needs parallelism across the whole GPU. And as batch grows, the weights are
reused more, so math becomes the limit and the INT4 benefit should fade.

---

## 8. Key idea: our CUDA kernel

**On slide**
- **One warp (32 threads) = one output column**
- The 32 lanes split K; each lane loads **16 bytes = 32 INT4 weights** at once
- Lanes read **neighbouring** 16-byte chunks → one coalesced **512-byte** read per warp
- Unpack in registers: `w = (q − 8) × scale`; one scale multiply per 32 weights
- FP32 accumulation; **warp-shuffle reduction** (no shared memory)
- 8 warps per block → 8 columns per block → N=4096 gives **512 blocks** (enough for 108 SMs)
- Template `M_TILE` = 1 / 2 / 4 / 8 rows of input per warp

**Figure suggestion:** a diagram: one column of packed weights, split into 32
chunks, arrows from lanes 0–31, then a reduction tree into lane 0.

**Speaker notes**
Each warp owns one output value per input row. The weights for that column are
stored contiguously, so the 32 threads of the warp read 32 neighbouring 16-byte
pieces: one perfectly coalesced memory transaction. Each thread unpacks its 32
four-bit values in registers, multiplies with the matching inputs, and keeps a
partial sum. Then the 32 partial sums are added with warp shuffles, which pass
values directly between registers. Eight warps per block gives 512 blocks for
the smallest layer, enough to keep all SMs busy.

---

## 9. Key idea: our Triton kernels

**On slide**
| Version | Idea | Result |
|---|---|---|
| v1 | Tiled: each program computes a BLOCK_M × BLOCK_N output tile; dequantize, then `tl.dot` on **tensor cores** | Correct but slow at batch 1 (only 64 programs on a 4096-wide layer → SMs idle) |
| v2 | + **split-K**: also split the K loop across programs, combine with atomic adds | **2.8×** faster on attn_out at M=1 (87 → 31 µs) |
| v2 tuned | + tile sizes from a sweep on the A100 (BLOCK_M=16, BLOCK_N=128, 8 warps, 2 stages) | **1.6–2.2×** faster than v2 at M=64 |

**Platforms and why**
- **CUDA**: full control over threads, vector loads, warp shuffles
- **Triton**: quick tiled prototypes, tensor cores via `tl.dot`
- **PyTorch** harness; **Slurm** on USC CARC

**Speaker notes**
v1 made one program per 64 output columns. For a 4096-column layer that's only
64 programs, but the A100 has 108 SMs, so many sat idle. v2 fixes this with
split-K: it also cuts the long K dimension into pieces, so more programs run in
parallel and add their partial results with atomic adds. It picks the split
automatically so there are at least 4 programs per SM. That alone made attn_out
2.8× faster. Then a tile-size sweep gave the tuned version, which mainly helps
at larger batch.

---

## 10. Parameters and their expected effect

| Parameter | Values | Expected effect |
|---|---|---|
| Batch size M | 1, 16, 64 (full sweep: 1–256) | Small M: memory-bound, INT4 wins. Large M: compute-bound, tensor cores win |
| Group size G | 128 (full sweep: 32, 64, 128) | Smaller G = more scales = slightly more bytes, a bit slower |
| Warps per block (CUDA) | 8 | More columns per block; enough blocks to fill the SMs |
| M_TILE (CUDA) | 1/2/4/8 | Rows per warp; more rows = more register use |
| SPLIT_K (Triton v2) | auto, 1–32 | More parallelism when the layer is narrow |
| BLOCK_M / BLOCK_N / warps / stages (Triton) | 16 / 128 / 8 / 2 (tuned) | Tile shape: reuse vs parallelism vs registers |

---

## 11. Experimental setup

**On slide**
- **Hardware:** NVIDIA A100 80GB PCIe (108 SMs, measured peak 1668 GB/s); development on A40
- **Software:** CUDA 13, PyTorch, Triton, vLLM (Marlin), TorchAO; Slurm on USC CARC
- **Workloads:** Llama-3-8B layer shapes (K → N)
  attn_qkv 4096→6144 · attn_out 4096→4096 · mlp_up 4096→28672 · mlp_down 14336→4096
- **Data:** random FP16 weights, fixed seed; symmetric INT4, group size 128
- **Timing:** CUDA events, 25 warm-up runs, **median of 100**, L2 cache flushed
  (by **reading** a 256 MB buffer) before every run, so weights come from HBM
- **Correctness:** each kernel vs an FP32 reference built from its own packed weights;
  pass if error ≤ 2× cuBLAS's error in the same precision; **263 tests pass**
- Results shown: batch 1/16/64, G=128 (**full sweep queued on CARC**)

**Speaker notes**
A benchmarking detail I'm proud of: at first we flushed the cache by *writing* a
big buffer. That left dirty data that the GPU wrote back to memory during the
next timed run, which made kernels look up to 1.65× slower. Flushing by reading
fixed it.

---

## 12. Results: speedup over cuBLAS FP16

**Figure:** `speedup_G128.png`

**On slide (3 takeaways)**
- **Batch 1:** INT4 wins. Marlin up to **3.2×** (ideal ~3.8×); our CUDA **1.5–2.2×**
- **Batch 64:** almost everyone drops **below 1×**; only Marlin stays ahead on the MLP layers
- The bigger the layer, the closer to ideal (mlp_up best)

**Speaker notes**
The dotted line is the ideal, about 3.8×. The grey line at 1 is cuBLAS. At batch
1 every good INT4 kernel is well above 1, confirming the hypothesis. As batch
grows, the lines fall: the work turns compute-bound, and cuBLAS's tensor cores
are hard to beat. Only Marlin, which combines INT4 and tensor cores, stays
above 1 at batch 64 on the big layers.

---

## 13. Results: batch size 1 (latency, µs)

| Layer | cuBLAS FP16 | Marlin | TorchAO* | **Our CUDA** | Triton v2 tuned |
|---|---|---|---|---|---|
| attn_qkv | 42.0 | 18.4 (2.28×) | 19.5 (2.16×) | **24.6 (1.71×)** | 36.9 (1.14×) |
| attn_out | 26.6 | 17.4 (1.53×) | 16.4 (1.62×) | **17.4 (1.53×)** | 29.7 (0.90×) |
| mlp_up | 157.7 | 49.2 (3.21×) | 57.3 (2.75×) | **70.7 (2.23×)** | 137.2 (1.15×) |
| mlp_down | 84.0 | 29.7 (2.83×) | 38.9 (2.16×) | **43.0 (1.95×)** | 68.6 (1.22×) |

\*TorchAO is timed as its kernel only, without the FP16↔BF16 casts a real FP16 model would pay.

**Speaker notes**
Our CUDA kernel is 1.5 to 2.2 times faster than cuBLAS at batch 1, and on attn_out
it ties Marlin exactly. It's about twice as fast as our best Triton kernel.

---

## 14. Analysis: why our CUDA kernel collapses at larger batch

**On slide**
| Batch | mlp_up time | vs cuBLAS |
|---|---|---|
| 1 | 71 µs | 2.23× |
| 16 | 868 µs | 0.19× |
| 64 | 3397 µs | 0.05× |

- Time grows **in proportion to batch size**
- Each warp re-reads **all input rows** for its column → at M=64 that's
  **~15 GB** of input reads (vs 58 MB of weights), at ~4.4 TB/s from cache
- Uses ordinary CUDA cores; cuBLAS and Marlin use **tensor cores (16× more math throughput)**

**Speaker notes**
Each warp handles one column, and it re-reads the inputs for every column. At
batch 1 that's cheap. At batch 64 the input re-reading dominates: about 15 GB of
cache traffic for one layer, and the time grows linearly with batch, at a
constant ~4.4 TB/s, which confirms the cause. The design is right for decode at
batch 1 and wrong for batch 64. Fixes: reuse inputs across several columns per
warp, and use tensor cores.

---

## 15. Analysis: bandwidth and roofline

**Figures:** `pct_peak_G128.png` (and/or `roofline_G128.png`)

**On slide**
- cuBLAS uses **70–90%** of peak bandwidth: it's already near the memory limit
- INT4 kernels use less of it (Marlin 30–74%, our CUDA 30–51% at batch 1)
  but read **4× fewer bytes**, so they still finish first
- Roofline: cuBLAS sits **on** the memory roof → our measurements are sound;
  Marlin reaches far above the CUDA-core limit thanks to tensor cores

**Speaker notes**
The INT4 kernels win by moving less data, not by moving it faster. There's room
left: even Marlin only reaches about 74% of peak on the biggest layer. On the
roofline, cuBLAS lands right on the line, a good sanity check for our timing
method.

---

## 16. Conclusion

**On slide**
- **Hypothesis confirmed at batch 1:** INT4 is 1.5–3.2× faster than cuBLAS FP16
- **And confirmed as batch grows:** the advantage shrinks and reverses,
  as the memory-bound → compute-bound shift predicts
- **Parallelism matters as much as data size:** split-K alone gave Triton 2.8×,
  by filling idle SMs
- **Our CUDA kernel** matches Marlin on attn_out at batch 1, but needs input reuse
  and tensor cores to handle larger batches
- **Measurement matters:** a wrong cache flush skewed results by up to 1.65×

**Lessons learned**
- Count bytes first; the roofline tells you which optimisation can help
- Fill the GPU: number of blocks vs number of SMs
- Verify correctness and timing method before trusting any speedup

**Future work:** full sweep (batch 1–256, G 32/64/128); CUDA v2 with input reuse
and tensor cores; vLLM end-to-end; multi-GPU

---

## 17. Individual contributions

[FILL IN: The template asks for each of 3 members. Per our discussion, you did this
project alone. State that plainly, in your own words, for example:]

**On slide**
- **Harsh Sharma**: all parts: benchmark harness, correctness tests, Marlin/TorchAO
  integration, Triton kernels v1/v2/tuned, CUDA kernel, A100 experiments, analysis
- [Teammate names from the proposal]: [FILL IN: your wording on their status]

[FILL IN: check your course's policy on AI assistance. This project used an AI
coding assistant (including writing the CUDA kernel), so add a disclosure line if
the policy asks for one.]
