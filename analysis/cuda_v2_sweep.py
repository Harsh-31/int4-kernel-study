"""Tuning sweep for CUDA kernel v2: every allowed WK (warps per column tile) per
layer and batch size, next to Marlin, with the benchmark's own timing rules.

    python -m analysis.cuda_v2_sweep [--group-size 128] [--out results/x.csv]

GPU only (run it in a Slurm job, carc/jobs/cuda_v2_bench.sh). For each layer and
full-sweep batch size it prints Marlin's latency, v2 with the automatic WK
(choose_wk), and v2 with each allowed WK forced, after checking that each
forced setting is correct. The CSV lets us fix choose_wk() from measurements.
"""

import argparse
import csv
from pathlib import Path

import torch

from common.config import batch_sizes, load_config, quant_scheme
from common.correctness import check
from common.harness import make_l2_flush_buffer, measure_latency_us
from common.quantize import random_activations, random_quantized_weights
from impls import cuda_kernel_v2 as v2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("results/cuda_v2_sweep.csv"))
    args = p.parse_args()
    G = args.group_size

    try:
        from impls import marlin
    except Exception as e:                        # Marlin missing: sweep v2 alone
        print(f"[sweep] no Marlin ({e})")
        marlin = None

    flush = make_l2_flush_buffer()
    rows = []
    with torch.inference_mode():
        for layer, shape in load_config()["layers"].items():
            K, N = shape["K"], shape["N"]
            qw = random_quantized_weights(K, N, G, quant_scheme(), device="cuda")
            if marlin is not None:
                marlin.prepare(qw.q, qw.scales, qw.zeros, G)
                mlat = {M: measure_latency_us(lambda: marlin.run(x), flush)
                        for M in batch_sizes("full")
                        for x in [random_activations(M, K, device="cuda")]}
            v2.prepare(qw.q, qw.scales, qw.zeros, G)
            w_ref = v2.reference_weights()
            print(f"\n{layer} (K={K}, N={N}, G={G})")
            print(f"{'M':>5} {'Marlin':>8} {'auto':>12}   " + "  ".join(f"WK={w:<5d}" for w in v2.WK_CHOICES))
            for M in batch_sizes("full"):
                x = random_activations(M, K, device="cuda")
                var = v2.variant_for(M)
                auto_wk = v2.choose_wk(M, N, var, v2._state["num_sms"])
                cells = {}
                for wk in v2.allowed_wk(M, N, var):
                    v2.WK_OVERRIDE = wk
                    ok = check(v2.run(x), x, w_ref, v2.COMPUTE_DTYPE).passed
                    cells[wk] = measure_latency_us(lambda: v2.run(x), flush) if ok else None
                    rows.append(dict(layer=layer, K=K, N=N, M=M, group_size=G, variant=var, wk=wk,
                                     auto=int(wk == auto_wk), correct=ok,
                                     latency_us=round(cells[wk], 3) if ok else "",
                                     marlin_us=round(mlat[M], 3) if marlin is not None else ""))
                v2.WK_OVERRIDE = None
                best = min((w for w in cells if cells[w]), key=lambda w: cells[w], default=None)
                f = lambda w: (f"{cells[w]:7.1f}{'*' if w == best else ' '}" if cells.get(w)
                               else ("   FAIL " if w in cells else "     -  "))
                ms = f"{mlat[M]:8.1f}" if marlin is not None else "       -"
                auto = f"{cells[auto_wk]:7.1f}(WK{auto_wk})" if cells.get(auto_wk) else "      -"
                print(f"{M:5d} {ms} {auto:>12}   " + "  ".join(f(w) for w in v2.WK_CHOICES))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[sweep] {len(rows)} rows -> {args.out}   (* = fastest WK)")


if __name__ == "__main__":
    main()
