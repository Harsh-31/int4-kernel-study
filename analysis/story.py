"""Four summary figures that tell the study's story at a glance (CPU only).

    python -m analysis.story results/<file>.csv [--group-size 128]

Writes to analysis/figures/<csv name>/:

  story_heatmap_G<G>.png          where 4-bit wins: speedup of one whole decoder block
                                  (all four layers) over cuBLAS FP16, kernel x batch size
  story_tokens_per_s_G<G>.png     what it means for a chatbot: tokens per second at
                                  batch size 1 (linear layers of all decoder blocks)
  story_ideal_vs_actual_G<G>.png  how close each kernel gets to the memory-speed limit
                                  at batch size 1 (one decoder block)
  story_progression_G<G>.png      how our kernels improved, step by step (attn_out, 1 token)

All numbers come from the results CSV and config/workloads.yaml. The memory-speed
limit uses the measured peak bandwidth recorded in the CSV (pct_peak column).
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from analysis.plots import GRID, INK, LABEL, MUTED, STYLE, load, newest_csv  # noqa: E402
from common.config import REPO_ROOT, load_config  # noqa: E402
from common.harness import bytes_moved  # noqa: E402

FP16_GREY = "#8a8984"
WIN, LOSE, EVEN = "#2a78d6", "#d9622b", "#f4f3ef"   # diverging: faster / slower / same
FOOT = "Data: CARC A100 80GB PCIe, full benchmark; INT4 group size {G}. *TorchAO timed as its kernel only."

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def kernels(rows):
    """INT4 kernels present, in the fixed STYLE order."""
    return [i for i in STYLE if any(r["impl"] == i for r in rows)]


def lat(rows, impl, M, layer=None):
    """Latency (us) of one layer, or summed over all four layers (one decoder block)."""
    sel = [r for r in rows if r["impl"] == impl and r["M"] == M and (layer is None or r["layer"] == layer)]
    return sum(r["latency_us"] for r in sel) if sel else None


def peak_gbs(rows):
    return next(r["bandwidth_gbs"] / r["pct_peak"] * 100 for r in rows if r["pct_peak"] > 0)


def ideal_us(rows, M, G, bits, layer=None):
    """Time to move the minimum bytes at the measured peak bandwidth."""
    shapes = {(r["layer"], r["K"], r["N"]) for r in rows if layer is None or r["layer"] == layer}
    n = sum(bytes_moved(K, N, M, G, bits, "symmetric") for _, K, N in shapes)
    return n / (peak_gbs(rows) * 1e9) * 1e6


def footer(fig, G):
    fig.text(0.01, 0.01, FOOT.format(G=G), fontsize=8, color=MUTED, ha="left", va="bottom")


def rank_order(rows, impls):
    """Same order as the ranked roofline: geometric-mean speedup over all layers and M."""
    def gm(i):
        v = [r["speedup_vs_fp16"] for r in rows if r["impl"] == i and r["speedup_vs_fp16"]]
        return math.exp(sum(map(math.log, v)) / len(v))
    return sorted(impls, key=lambda i: -gm(i))


# 1 ------------------------------------------------------------------ heatmap
def heatmap(rows, G, path):
    Ms = sorted({r["M"] for r in rows})
    impls = rank_order(rows, kernels(rows))
    data = [[lat(rows, "cublas", M) / lat(rows, i, M) for M in Ms] for i in impls]

    cmap = LinearSegmentedColormap.from_list("winlose", [LOSE, EVEN, WIN])
    norm = TwoSlopeNorm(vmin=math.log2(0.125), vcenter=0.0, vmax=math.log2(4))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.imshow([[math.log2(v) for v in row] for row in data], cmap=cmap, norm=norm, aspect="auto")
    for y, row in enumerate(data):
        for x, v in enumerate(row):
            strong = abs(math.log2(v)) > 1.2
            ax.text(x, y, f"{v:.1f}×" if v >= 0.95 else f"{v:.2f}×", ha="center", va="center",
                    fontsize=10, color="white" if strong else INK,
                    fontweight="bold" if v >= 1 else "normal")
    # White gaps between cells, then a dark line along the win/lose boundary.
    for x in range(len(Ms) + 1):
        ax.axvline(x - 0.5, color="white", linewidth=2)
    for y in range(len(impls) + 1):
        ax.axhline(y - 0.5, color="white", linewidth=2)
    for y, row in enumerate(data):
        for x, v in enumerate(row):
            if v >= 1 and (x + 1 == len(row) or row[x + 1] < 1):
                ax.plot([x + 0.5, x + 0.5], [y - 0.5, y + 0.5], color=INK, linewidth=2.2)
            if v >= 1 and y + 1 < len(data) and data[y + 1][x] < 1:
                ax.plot([x - 0.5, x + 0.5], [y + 0.5, y + 0.5], color=INK, linewidth=2.2)
            if v >= 1 and y > 0 and data[y - 1][x] < 1:
                ax.plot([x - 0.5, x + 0.5], [y - 0.5, y - 0.5], color=INK, linewidth=2.2)
    ax.set_xticks(range(len(Ms)), [str(M) for M in Ms])
    ax.set_yticks(range(len(impls)), [LABEL[i] for i in impls], color=INK)
    ax.tick_params(length=0)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("tokens processed at once (batch size)", color=MUTED, labelpad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.99, 0.065, "blue = faster than cuBLAS FP16    orange = slower    "
             "outlined = the region where 4-bit wins", ha="right", fontsize=9, color=MUTED)
    footer(fig, G)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


# 2 --------------------------------------------------------------- tokens/s
def tokens_per_s(rows, G, path, blocks):
    impls = ["cublas"] + kernels(rows)
    tps = {i: 1e6 / (blocks * lat(rows, i, 1)) for i in impls}
    order = sorted(impls, key=lambda i: tps[i])
    base = tps["cublas"]
    lim16 = 1e6 / (blocks * ideal_us(rows, 1, G, 16))
    lim4 = 1e6 / (blocks * ideal_us(rows, 1, G, 4))

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for y, i in enumerate(order):
        c = FP16_GREY if i == "cublas" else STYLE[i][0]
        ax.barh(y, tps[i], height=0.62, color=c, zorder=2)
        txt = f"{tps[i]:.0f} tokens/s" + ("   (baseline)" if i == "cublas" else f"   {tps[i] / base:.1f}×")
        ax.text(tps[i] + 6, y, txt, va="center", fontsize=10, color=INK, zorder=4,
                fontweight="bold" if i != "cublas" and tps[i] / base >= 2 else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for x, name in ((lim16, "16-bit limit"), (lim4, "4-bit limit")):
        ax.axvline(x, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        ax.text(x, len(order) - 0.35, f"{name}\n{x:.0f} tokens/s", ha="center", va="bottom",
                fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(order)), [LABEL[i] for i in order], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, lim4 * 1.12)
    ax.set_ylim(-0.6, len(order) + 0.5)
    ax.set_xlabel("tokens generated per second, one user (higher is better)")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    fig.text(0.01, 0.055, f"Llama-3-8B: {blocks} blocks x 4 linear layers, batch size 1 (no attention or "
             "output layer). Dashed = fastest possible at full memory speed.",
             fontsize=8, color=MUTED)
    footer(fig, G)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


# 3 ---------------------------------------------------------- ideal vs actual
def ideal_vs_actual(rows, G, path):
    impls = ["cublas"] + kernels(rows)
    meas = {i: lat(rows, i, 1) for i in impls}
    ideal = {i: ideal_us(rows, 1, G, 16 if i == "cublas" else 4) for i in impls}
    order = sorted(impls, key=lambda i: -meas[i])          # fastest at the top

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for y, i in enumerate(order):
        c = FP16_GREY if i == "cublas" else STYLE[i][0]
        ax.barh(y, ideal[i], height=0.62, color=c, zorder=2)
        ax.barh(y, meas[i] - ideal[i], left=ideal[i], height=0.62, color=c, alpha=0.25,
                hatch="////", edgecolor=c, linewidth=0, zorder=2)
        ax.text(meas[i] + 4, y, f"{meas[i]:.0f} µs   {100 * ideal[i] / meas[i]:.0f}% of ideal",
                va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(order)), [LABEL[i] for i in order], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(meas.values()) * 1.32)
    ax.set_xlabel("time for one decoder block (all four layers), 1 token, µs (lower is better)")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=MUTED, label="ideal: minimum bytes at full memory speed"),
                       Patch(facecolor=MUTED, alpha=0.25, hatch="////", edgecolor=MUTED,
                             label="extra time: unpacking, scheduling, overheads")],
              loc="upper right", frameon=False, fontsize=9)
    footer(fig, G)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


# 4 -------------------------------------------------------------- progression
def progression(rows, G, path, layer="attn_out"):
    steps = [("cublas", "cuBLAS FP16\n(16-bit baseline)"),
             ("triton_kernel", "Triton v1\nsimple tiles"),
             ("triton_kernel_v2", "Triton v2\n+ split-K"),
             ("triton_kernel_v2_tuned", "Triton v2 tuned\n+ tile sweep"),
             ("cuda_kernel", "CUDA v1\nhand-written"),
             ("marlin", "Marlin\n(state of the art)")]
    steps = [(i, n) for i, n in steps if lat(rows, i, 1, layer)]
    vals = [lat(rows, i, 1, layer) for i, _ in steps]
    limit = ideal_us(rows, 1, G, 4, layer)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xs = range(len(steps))
    for x, (i, _), v in zip(xs, steps, vals):
        c = FP16_GREY if i == "cublas" else STYLE[i][0]
        ax.bar(x, v, width=0.62, color=c, zorder=2)
        ax.text(x, v + max(vals) * 0.02, f"{v:.1f} µs", ha="center", va="bottom", fontsize=10,
                color=INK, fontweight="bold")
    # Arrows between our consecutive versions, labelled with the gain.
    ours = [k for k, (i, _) in enumerate(steps) if i.startswith(("triton", "cuda"))]
    for k, (a, b) in enumerate(zip(ours, ours[1:])):
        f = vals[a] / vals[b]
        # alternate the height so neighbouring labels never touch
        y = max(vals[a], vals[b]) + max(vals) * (0.13 + 0.14 * (k % 2))
        ax.annotate("", xy=(b - 0.18, y - max(vals) * 0.03), xytext=(a + 0.18, y - max(vals) * 0.03),
                    arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.1,
                                    connectionstyle="arc3,rad=-0.25"))
        what = {"triton_kernel_v2": "split-K", "triton_kernel_v2_tuned": "tile sweep",
                "cuda_kernel": "new CUDA kernel"}.get(steps[b][0], "")
        gain = f"{f:.1f}× faster" if f >= 1.05 else f"{f:.2f}× faster"
        ax.text((a + b) / 2, y + max(vals) * 0.03, f"{what}\n{gain}", ha="center", fontsize=9,
                color=INK, linespacing=1.2)
    ax.axhline(limit, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
    ax.text(len(steps) - 0.5, max(vals) * 1.3, f"dashed line = 4-bit memory-speed limit, {limit:.1f} µs",
            ha="right", va="top", fontsize=9, color=MUTED)
    ax.set_xticks(list(xs), [n for _, n in steps], fontsize=9, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_ylabel("latency, µs (lower is better)")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    footer(fig, G)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="?", type=Path)
    ap.add_argument("--group-size", type=int, default=128)
    a = ap.parse_args()
    src = a.csv or newest_csv()
    G = a.group_size
    rows = [r for r in load(src) if r["group_size"] == G]
    if not rows:
        raise SystemExit(f"no rows with group size {G} in {src}")
    out = REPO_ROOT / "analysis" / "figures" / src.stem
    out.mkdir(parents=True, exist_ok=True)
    heatmap(rows, G, out / f"story_heatmap_G{G}.png")
    tokens_per_s(rows, G, out / f"story_tokens_per_s_G{G}.png", load_config()["decoder_blocks"])
    ideal_vs_actual(rows, G, out / f"story_ideal_vs_actual_G{G}.png")
    progression(rows, G, out / f"story_progression_G{G}.png")
    print(f"[story] {src.name} G={G} -> {out}")


if __name__ == "__main__":
    main()
