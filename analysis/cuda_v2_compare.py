"""Compare our CUDA kernels: v1, v2 and v2 tuned, next to Marlin (CPU only).

    python -m analysis.cuda_v2_compare [--group-size 128]

CUDA v2 was benchmarked twice, with two different versions of its code (names as in
the final slide deck):

  v2        job 15191045 (2026-12-01), code at commit e5ae232: tile shapes per batch size
  v2 tuned  job 15254708 (2026-12-03), code at commit 7c938a0: + flexible split-K (WK) and
            activations through shared memory for larger batches (the code in impls/ now)

Both CSVs label the kernel "cuda_kernel_v2"; this script tells them apart by file.
Every speedup is against cuBLAS FP16 measured IN THE SAME JOB (the speedup_vs_fp16
column), so the two runs are compared fairly. CUDA v1 and Marlin come from the
v2 tuned job (job 15254708); in job 15191045 they agree within ~1%.

Writes to analysis/figures/cuda_v2_compare/:
  speedup_by_batch_G<G>.png   geometric-mean speedup over the four layers, per batch size
  speedup_per_layer_G<G>.png  the same, one panel per layer
  tables.md                   the numbers behind both figures, plus batch-1 latencies
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.plots import GRID, INK, MUTED, load  # noqa: E402
from common.config import REPO_ROOT, load_config  # noqa: E402

RESULTS = REPO_ROOT / "results"
RUN_V2A = RESULTS / "cuda_v2_15191045.csv"
RUN_V2B = RESULTS / "cuda_v2_15254708.csv"
OUT = REPO_ROOT / "analysis" / "figures" / "cuda_v2_compare"

# name -> (label, csv, impl in that csv, color, marker, linestyle)
SERIES = {
    "v1":     ("CUDA v1 (CUDA cores)", RUN_V2B, "cuda_kernel", "#008300", "P", "--"),
    "v2a":    ("CUDA v2 (job 15191045)", RUN_V2A, "cuda_kernel_v2", "#a08cf0", "X", "--"),
    "v2b":    ("CUDA v2 tuned (job 15254708)", RUN_V2B, "cuda_kernel_v2", "#6250d6", "X", "-"),
    "marlin": ("Marlin (reference)", RUN_V2B, "marlin", "#2a78d6", "o", "-"),
}
FOOT = ("Data: CARC A100 80GB PCIe, jobs 15191045 (v2) and 15254708 (v2 tuned, v1, Marlin); "
        "group size {G}. Speedup vs cuBLAS FP16 measured in the same job.")

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def speedups(rows, impl, G):
    """{(layer, M): speedup vs cuBLAS FP16} for one kernel and group size."""
    # load() already dropped incorrect results and turned a missing speedup into None.
    return {(r["layer"], r["M"]): r["speedup_vs_fp16"]
            for r in rows if r["impl"] == impl and r["group_size"] == G and r["speedup_vs_fp16"] is not None}


def latencies(rows, impl, G):
    return {(r["layer"], r["M"]): r["latency_us"] for r in rows if r["impl"] == impl and r["group_size"] == G}


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def collect(G):
    loaded = {p: load(p) for p in {RUN_V2A, RUN_V2B}}
    sp = {k: speedups(loaded[csv], impl, G) for k, (_, csv, impl, *_) in SERIES.items()}
    lat = {k: latencies(loaded[csv], impl, G) for k, (_, csv, impl, *_) in SERIES.items()}
    base = latencies(loaded[RUN_V2B], "cublas", G)
    return sp, lat, base


def style_axes(ax, Ms):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(Ms, [str(m) for m in Ms])
    ticks = [0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4]
    ax.set_yticks(ticks, ["1/32", "1/16", "1/8", "1/4", "1/2", "1×", "2×", "4×"])
    ax.minorticks_off()
    ax.axhline(1, color=MUTED, linewidth=1.2, zorder=1)
    ax.grid(color=GRID, linewidth=0.8, zorder=0)


def fig_overall(sp, Ms, layers, G, path):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for k, (label, _, _, c, mk, ls) in SERIES.items():
        y = [geomean([sp[k][(l, M)] for l in layers]) for M in Ms]
        ax.plot(Ms, y, color=c, marker=mk, linestyle=ls, linewidth=2.2, markersize=7, label=label, zorder=3)
    style_axes(ax, Ms)
    ax.text(Ms[-1], 1.05, "cuBLAS FP16 = 1×", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set_xlabel("tokens processed at once (batch size)")
    ax.set_ylabel("speedup over cuBLAS FP16 (higher is faster)")
    ax.set_title("Our CUDA kernels, step by step: v1 → v2 → v2 tuned", color=INK, loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.text(0.01, 0.01, FOOT.format(G=G) + "\nGeometric mean over the four Llama-3-8B layers.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fig_layers(sp, Ms, layers, shapes, G, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey=True)
    for ax, layer in zip(axes.flat, layers):
        for k, (label, _, _, c, mk, ls) in SERIES.items():
            ax.plot(Ms, [sp[k][(layer, M)] for M in Ms], color=c, marker=mk, linestyle=ls,
                    linewidth=2, markersize=6, label=label, zorder=3)
        style_axes(ax, Ms)
        K, N = shapes[layer]["K"], shapes[layer]["N"]
        ax.set_title(f"{layer}  ({K} → {N:,})", color=INK, loc="left", fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("batch size")
    for ax in axes[:, 0]:
        ax.set_ylabel("speedup vs cuBLAS FP16")
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.text(0.01, 0.01, FOOT.format(G=G), fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def tables(sp, lat, base, Ms, layers, G, path):
    head = "| kernel | " + " | ".join(f"M={M}" for M in Ms) + " |\n|---|" + "---|" * len(Ms) + "\n"
    out = [
        "# CUDA kernels: v1, v2, v2 tuned (with Marlin for reference)\n\n",
        f"Group size {G}. GPU: NVIDIA A100 80GB PCIe (CARC).  ",
        "v2 = first version (job 15191045, commit e5ae232); v2 tuned = (job 15254708, commit 7c938a0, "
        "the code in `impls/cuda_kernel_v2`). v1 and Marlin from job 15254708.  ",
        "Speedups are vs cuBLAS FP16 measured in the same job; all cases passed correctness.\n\n",
        "## Geometric-mean speedup over the four layers\n\n", head,
    ]
    for k, (label, *_) in SERIES.items():
        out.append(f"| {label} | " + " | ".join(
            f"{geomean([sp[k][(l, M)] for l in layers]):.2f}x" for M in Ms) + " |\n")
    for layer in layers:
        out += [f"\n## {layer}: speedup vs cuBLAS FP16\n\n", head]
        for k, (label, *_) in SERIES.items():
            out.append(f"| {label} | " + " | ".join(f"{sp[k][(layer, M)]:.2f}x" for M in Ms) + " |\n")
    out += ["\n## Batch 1: latency (µs)\n\n| layer | cuBLAS FP16 | " +
            " | ".join(SERIES[k][0] for k in SERIES) + " |\n|---|---|" + "---|" * len(SERIES) + "\n"]
    for layer in layers:
        out.append(f"| {layer} | {base[(layer, 1)]:.1f} | " +
                   " | ".join(f"{lat[k][(layer, 1)]:.1f}" for k in SERIES) + " |\n")
    out.append("\ncuBLAS column: job 15254708. v2's own cuBLAS (job 15191045) is within ~1% of it.\n")
    path.write_text("".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group-size", type=int, default=128)
    G = ap.parse_args().group_size
    cfg = load_config()
    layers = list(cfg["layers"])
    Ms = list(cfg["batch_sizes"]["full"])
    sp, lat, base = collect(G)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_overall(sp, Ms, layers, G, OUT / f"speedup_by_batch_G{G}.png")
    fig_layers(sp, Ms, layers, cfg["layers"], G, OUT / f"speedup_per_layer_G{G}.png")
    tables(sp, lat, base, Ms, layers, G, OUT / "tables.md")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
