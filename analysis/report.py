"""Turn a benchmark CSV into the report's tables and figures.

    python -m analysis.report                      # newest valid benchmark CSV in results/
    python -m analysis.report results/<file>.csv   # a specific one (or several, merged)
    python -m analysis.report --no-plots           # tables only (no matplotlib needed)

Runs anywhere (no GPU): it only reads the CSV that run_benchmark.py wrote.
Output goes to results/report_<csv name>/ (regenerated every run, never edit by hand):

  tables.md                 latency, speedup vs cuBLAS FP16/BF16, % of peak bandwidth,
                            best INT4 kernel per case, correctness failures, caveats
  latency_G<G>.png          latency vs batch size, one panel per layer
  speedup_G<G>.png          speedup vs cuBLAS FP16 vs batch size
  pct_peak_G<G>.png         % of measured peak HBM bandwidth vs batch size
  roofline_G<G>.png         achieved TFLOP/s vs arithmetic intensity, with the
                            measured-bandwidth roof and the compute roofs from config
  group_size.png            latency vs group size at the smallest and largest batch size
  progression.png           our kernels step by step (Triton v1 -> v2 -> v2 tuned, CUDA v1)
                            as speedup vs cuBLAS FP16

Roofline numbers
----------------
  FLOPs           = 2 * M * N * K            (one multiply + one add per weight per row)
  bytes           = bandwidth_gbs * latency  (the harness's minimum-bytes formula, see
                                              common/harness.bytes_moved)
  intensity       = FLOPs / bytes            (FLOP per byte)
  memory roof     = measured peak bandwidth * intensity. The peak is the harness's own
                    device-to-device copy, recovered from the CSV as bandwidth / pct_peak.
  compute roofs   = spec peaks under `roofline:` in config/workloads.yaml
                    (FP16 tensor cores, and FP32 CUDA cores for our CUDA kernel).
A point far below both roofs is limited by something else (latency, launch overhead,
too little parallelism), which is exactly what small-M decode looks like.

Rows that failed correctness have no latency and are never plotted (CLAUDE.md rule);
they are listed in tables.md instead.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CONFIG_PATH = REPO_ROOT / "config" / "workloads.yaml"

# CSVs written before the read-only L2 flush (2026-11-16) must not be reported (CLAUDE.md).
FIRST_VALID_DATE = "2026-11-16"
BENCH_COLUMNS = {"impl", "layer", "M", "group_size", "latency_us", "speedup_vs_fp16"}

# Fixed implementation order = fixed color + marker. Color follows the implementation,
# never its rank, so every figure uses the same color for the same kernel.
IMPL_ORDER = ["cublas", "cublas_bf16", "marlin", "torchao",
              "triton_kernel", "triton_kernel_v2", "triton_kernel_v2_tuned", "cuda_kernel",
              "cuda_kernel_v2"]
LABELS = {
    "cublas": "cuBLAS FP16", "cublas_bf16": "cuBLAS BF16", "marlin": "Marlin",
    "torchao": "TorchAO (kernel only)", "triton_kernel": "Triton v1",
    "triton_kernel_v2": "Triton v2 (split-K)", "triton_kernel_v2_tuned": "Triton v2 tuned",
    "cuda_kernel": "CUDA v1", "cuda_kernel_v2": "CUDA v2 (tensor cores)",
}
# Categorical palette (validated default instance, light mode), slots 1..8 in order.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#0e7c86"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
BASELINES = {"cublas", "cublas_bf16"}
OUR_KERNELS = ["triton_kernel", "triton_kernel_v2", "triton_kernel_v2_tuned", "cuda_kernel",
               "cuda_kernel_v2"]

TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


# ------------------------------------------------------------------- loading

def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def is_bench_csv(path: Path) -> bool:
    try:
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
    except OSError:
        return False
    return BENCH_COLUMNS <= set(header)


def newest_bench_csv(results_dir: Path = RESULTS_DIR) -> Path:
    """Newest results/*.csv that has the benchmark columns and valid timestamps."""
    candidates = [p for p in results_dir.glob("*.csv") if is_bench_csv(p)]
    candidates = [p for p in candidates if all(r["timestamp"][:10] >= FIRST_VALID_DATE
                                               for r in _read(p) if r.get("timestamp"))]
    if not candidates:
        raise SystemExit(f"no benchmark CSV from {FIRST_VALID_DATE} or later in {results_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _num(v: str):
    if v is None or v == "":
        return None
    return float(v)


def load_rows(paths: list[Path]) -> list[dict]:
    """Rows with numeric fields converted. Refuses CSVs older than the read-flush fix."""
    rows = []
    for p in paths:
        for r in _read(p):
            if r.get("timestamp", "")[:10] < FIRST_VALID_DATE:
                raise SystemExit(f"{p}: rows from before {FIRST_VALID_DATE} used the write "
                                 "flush and must not be reported (CLAUDE.md)")
            rows.append(dict(
                impl=r["impl"], layer=r["layer"], K=int(r["K"]), N=int(r["N"]),
                M=int(r["M"]), G=int(r["group_size"]),
                latency_us=_num(r["latency_us"]), bandwidth_gbs=_num(r["bandwidth_gbs"]),
                pct_peak=_num(r["pct_peak"]), speedup_vs_fp16=_num(r["speedup_vs_fp16"]),
                speedup_vs_bf16=_num(r["speedup_vs_bf16"]),
                correct=r["correct"].strip().lower() == "true",
                compute_dtype=r["compute_dtype"], gpu=r["gpu"], timestamp=r["timestamp"],
            ))
    return rows


def impl_rank(name: str) -> int:
    return IMPL_ORDER.index(name) if name in IMPL_ORDER else len(IMPL_ORDER)


def style(name: str) -> dict:
    i = impl_rank(name) % len(COLORS)
    return dict(color=COLORS[i], marker=MARKERS[i], label=LABELS.get(name, name))


# ------------------------------------------------------------- derived values

def measured_peak_gbs(rows: list[dict]) -> float | None:
    """The harness's measured peak, recovered as bandwidth / (pct_peak / 100)."""
    vals = [r["bandwidth_gbs"] / (r["pct_peak"] / 100.0) for r in rows
            if r["bandwidth_gbs"] and r["pct_peak"]]
    return statistics.median(vals) if vals else None


def flops(r: dict) -> float:
    return 2.0 * r["M"] * r["N"] * r["K"]


def bytes_of(r: dict) -> float:
    return r["bandwidth_gbs"] * 1e9 * r["latency_us"] * 1e-6


def intensity(r: dict) -> float:
    return flops(r) / bytes_of(r)


def tflops(r: dict) -> float:
    return flops(r) / (r["latency_us"] * 1e-6) / 1e12


def timed(rows: list[dict]) -> list[dict]:
    """Only rows that passed correctness and have a latency (never plot a failure)."""
    return [r for r in rows if r["correct"] and r["latency_us"] is not None]


# -------------------------------------------------------------------- tables

def _fmt(v, digits=1, suffix=""):
    return "—" if v is None else f"{v:.{digits}f}{suffix}"


def _grid_table(rows, layer, G, impls, Ms, field, digits, suffix=""):
    cell = {(r["impl"], r["M"]): r for r in rows if r["layer"] == layer and r["G"] == G}
    out = ["| impl | " + " | ".join(f"M={m}" for m in Ms) + " |",
           "|---|" + "---:|" * len(Ms)]
    for impl in impls:
        vals = []
        for m in Ms:
            r = cell.get((impl, m))
            if r is None:
                vals.append("—")
            elif not r["correct"]:
                vals.append("FAIL")
            else:
                vals.append(_fmt(r[field], digits, suffix))
        out.append(f"| {LABELS.get(impl, impl)} | " + " | ".join(vals) + " |")
    return "\n".join(out)


def best_int4_table(rows, G, layers, Ms):
    """Fastest correct INT4 kernel per (layer, M), with its speedup vs cuBLAS FP16."""
    out = ["| layer | " + " | ".join(f"M={m}" for m in Ms) + " |", "|---|" + "---|" * len(Ms)]
    for layer in layers:
        cells = []
        for m in Ms:
            cands = [r for r in timed(rows) if r["layer"] == layer and r["G"] == G
                     and r["M"] == m and r["impl"] not in BASELINES]
            if not cands:
                cells.append("—")
                continue
            b = min(cands, key=lambda r: r["latency_us"])
            cells.append(f"{LABELS.get(b['impl'], b['impl'])} ({_fmt(b['speedup_vs_fp16'], 2)}x)")
        out.append(f"| {layer} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_tables(rows: list[dict], cfg: dict, out: Path, sources: list[Path]) -> Path:
    layers = [l for l in cfg["layers"] if any(r["layer"] == l for r in rows)]
    Gs = sorted({r["G"] for r in rows})
    Ms = sorted({r["M"] for r in rows})
    impls = sorted({r["impl"] for r in rows}, key=impl_rank)
    peak = measured_peak_gbs(rows)
    gpus = sorted({r["gpu"] for r in rows})

    lines = ["# INT4 kernel study: benchmark tables", "",
             f"Source: {', '.join(p.name for p in sources)}  ",
             f"GPU: {', '.join(gpus)}  ",
             f"Measured peak HBM bandwidth (device-to-device copy): {_fmt(peak, 0)} GB/s  ",
             f"Timing: median of {cfg['runs']['timed']} runs after {cfg['runs']['warmup']} "
             "warm-up runs, L2 flushed by a read before every run, CUDA events.", ""]

    lines += ["## Caveats", "",
              "- **TorchAO is timed as its kernel only** (`aten._weight_int4pack_mm` on a BF16 "
              "input prepared outside the timed region). Its numbers exclude the FP16->BF16 "
              "casts and the tensor-subclass Python dispatch a real FP16 model would pay.",
              "- **BF16 kernels** (TorchAO, cuBLAS BF16) are checked against cuBLAS BF16 and have "
              "BF16-level accuracy, not FP16-level.",
              "- **BitBLAS is excluded**: version 0.1.0 needs the CUDA 12 runtime; our "
              "environment is CUDA 13.",
              "- Our kernels (Triton, CUDA) support the symmetric scheme only, the project "
              "default.",
              "- Cells marked FAIL failed correctness and have no speed number; — = not run "
              "(unsupported shape or group size).", ""]

    fails = [r for r in rows if not r["correct"]]
    lines += ["## Correctness", ""]
    if fails:
        lines += ["| impl | layer | M | G |", "|---|---|---:|---:|"]
        lines += [f"| {LABELS.get(r['impl'], r['impl'])} | {r['layer']} | {r['M']} | {r['G']} |"
                  for r in sorted(fails, key=lambda r: (impl_rank(r["impl"]), r["layer"], r["G"], r["M"]))]
    else:
        lines += [f"All {len(rows)} measured cases passed the precision-matched rule."]
    lines.append("")

    for G in Gs:
        lines += [f"## Group size {G}", "", "### Fastest INT4 kernel (speedup vs cuBLAS FP16)", "",
                  best_int4_table(rows, G, layers, Ms), ""]
        for layer in layers:
            r0 = next(r for r in rows if r["layer"] == layer)
            lines += [f"### {layer} (K={r0['K']}, N={r0['N']}), G={G}", "",
                      "Latency (us)", "", _grid_table(rows, layer, G, impls, Ms, "latency_us", 1), "",
                      "Speedup vs cuBLAS FP16", "",
                      _grid_table(rows, layer, G, impls, Ms, "speedup_vs_fp16", 2, "x"), "",
                      "% of measured peak bandwidth", "",
                      _grid_table(rows, layer, G, impls, Ms, "pct_peak", 1, "%"), ""]

    path = out / "tables.md"
    path.write_text("\n".join(lines))
    return path


# ------------------------------------------------------------------- figures

def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6,
    })
    return plt


def _panels(plt, layers):
    n = len(layers)
    cols = 2 if n > 1 else 1
    nrows = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(5.2 * cols, 3.6 * nrows), squeeze=False)
    flat = [a for row in axes for a in row]
    for a in flat[n:]:
        a.set_visible(False)
    return fig, flat[:n]


def _legend_below(fig, axes):
    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = sorted(handles, key=lambda l: impl_rank(next((k for k, v in LABELS.items() if v == l), l)))
    fig.legend([handles[l] for l in order], order, loc="lower center",
               ncol=min(4, len(order)), bbox_to_anchor=(0.5, 0.0))


def _save(fig, path, legend_rows):
    fig.tight_layout(rect=(0, 0.06 * legend_rows, 1, 1))
    # bbox_inches="tight" grows the canvas so the title and legend are never clipped.
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)


def _per_layer_vs_m(plt, rows, cfg, G, field, ylabel, title, path, logy, ref_line=None):
    rows = [r for r in timed(rows) if r["G"] == G and r[field] is not None]
    layers = [l for l in cfg["layers"] if any(r["layer"] == l for r in rows)]
    if not layers:
        return None
    fig, axes = _panels(plt, layers)
    impls = sorted({r["impl"] for r in rows}, key=impl_rank)
    for ax, layer in zip(axes, layers):
        for impl in impls:
            pts = sorted((r["M"], r[field]) for r in rows if r["layer"] == layer and r["impl"] == impl)
            if pts:
                ax.plot(*zip(*pts), **style(impl))
        if ref_line is not None:
            ax.axhline(ref_line, color=TEXT_2, linewidth=1, linestyle="--")
        r0 = next(r for r in rows if r["layer"] == layer)
        ax.set_title(f"{layer}  (K={r0['K']}, N={r0['N']})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["M"] for r in rows}))
        ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("batch size M (tokens)")
        ax.set_ylabel(ylabel)
    fig.suptitle(f"{title}, group size {G}", color=TEXT)
    _legend_below(fig, axes)
    _save(fig, path, 2)
    plt.close(fig)
    return path


def plot_roofline(plt, rows, cfg, G, path):
    rows = [r for r in timed(rows) if r["G"] == G and r["bandwidth_gbs"]]
    peak = measured_peak_gbs(rows)
    layers = [l for l in cfg["layers"] if any(r["layer"] == l for r in rows)]
    if not rows or peak is None:
        return None
    roofs = cfg.get("roofline", {}).get("compute_tflops", {})
    fig, axes = _panels(plt, layers)
    impls = sorted({r["impl"] for r in rows}, key=impl_rank)
    for ax, layer in zip(axes, layers):
        lr = [r for r in rows if r["layer"] == layer]
        xs = [intensity(r) for r in lr]
        lo, hi = min(xs) / 2, max(xs) * 4
        grid = [lo * (hi / lo) ** (i / 100) for i in range(101)]
        top = max(roofs.values()) if roofs else max(tflops(r) for r in lr) * 4
        ax.plot(grid, [min(peak * 1e9 * x / 1e12, top) for x in grid], color=TEXT_2,
                linewidth=1.5, label=f"memory roof, {peak:.0f} GB/s")
        for i, (name, t) in enumerate(roofs.items()):
            ax.axhline(t, color=TEXT_2, linewidth=1, linestyle=["--", ":", "-."][i % 3])
            ax.annotate(name, (grid[0], t), textcoords="offset points", xytext=(2, 3),
                        color=TEXT_2, fontsize=7)
        for impl in impls:
            pts = sorted((intensity(r), tflops(r)) for r in lr if r["impl"] == impl)
            if pts:
                ax.plot(*zip(*pts), linewidth=1, **style(impl))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(layer)
        ax.set_xlabel("arithmetic intensity (FLOP / byte)")
        ax.set_ylabel("achieved TFLOP/s")
    fig.suptitle(f"Roofline, group size {G}\n(each point is one batch size; larger M to the right)",
                 color=TEXT)
    _legend_below(fig, axes)
    _save(fig, path, 3)
    plt.close(fig)
    return path


def plot_group_size(plt, rows, cfg, path):
    rows = [r for r in timed(rows) if r["impl"] not in BASELINES]
    Gs = sorted({r["G"] for r in rows})
    Ms = sorted({r["M"] for r in rows})
    if len(Gs) < 2 or not Ms:
        return None
    Ms = sorted({Ms[0], Ms[-1]})
    layers = [l for l in cfg["layers"] if any(r["layer"] == l for r in rows)]
    fig, axes = plt.subplots(len(Ms), len(layers), figsize=(3.4 * len(layers), 3.0 * len(Ms)),
                             squeeze=False)
    impls = sorted({r["impl"] for r in rows}, key=impl_rank)
    for i, m in enumerate(Ms):
        for j, layer in enumerate(layers):
            ax = axes[i][j]
            for impl in impls:
                pts = sorted((r["G"], r["latency_us"]) for r in rows
                             if r["layer"] == layer and r["impl"] == impl and r["M"] == m)
                if pts:
                    ax.plot(*zip(*pts), **style(impl))
            ax.set_xscale("log", base=2)
            ax.set_xticks(Gs)
            ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
            ax.set_title(f"{layer}, M={m}")
            ax.set_xlabel("group size")
            ax.set_ylabel("latency (us)")
    flat = [a for row in axes for a in row]
    fig.suptitle("Group size effect\n(INT4 kernels)", color=TEXT)
    _legend_below(fig, flat)
    _save(fig, path, 1.2)
    plt.close(fig)
    return path


def write_figures(rows: list[dict], cfg: dict, out: Path) -> list[Path]:
    try:
        plt = _setup_mpl()
    except ImportError:
        print("[report] matplotlib not installed: tables only "
              "(python -m pip install matplotlib to get the figures)")
        return []
    made = []
    for G in sorted({r["G"] for r in rows}):
        made.append(_per_layer_vs_m(plt, rows, cfg, G, "latency_us", "latency (us, log)",
                                    "Latency vs batch size", out / f"latency_G{G}.png", True))
        made.append(_per_layer_vs_m(plt, rows, cfg, G, "speedup_vs_fp16",
                                    "speedup vs cuBLAS FP16 (x)", "Speedup vs cuBLAS FP16",
                                    out / f"speedup_G{G}.png", False, ref_line=1.0))
        made.append(_per_layer_vs_m(plt, rows, cfg, G, "pct_peak",
                                    "% of measured peak bandwidth", "Bandwidth utilisation",
                                    out / f"pct_peak_G{G}.png", False))
        made.append(plot_roofline(plt, rows, cfg, G, out / f"roofline_G{G}.png"))
    made.append(plot_group_size(plt, rows, cfg, out / "group_size.png"))
    ours = [r for r in rows if r["impl"] in OUR_KERNELS or r["impl"] == "marlin"]
    if ours:
        G = max(r["G"] for r in ours)
        made.append(_per_layer_vs_m(plt, ours, cfg, G, "speedup_vs_fp16",
                                    "speedup vs cuBLAS FP16 (x)",
                                    "Our kernels step by step (Marlin for reference)",
                                    out / "progression.png", False, ref_line=1.0))
    return [p for p in made if p]


# ---------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description="Tables and figures from a benchmark CSV.")
    ap.add_argument("csv", nargs="*", type=Path,
                    help="benchmark CSV(s); default: newest valid one in results/")
    ap.add_argument("--out", type=Path, default=None, help="output folder")
    ap.add_argument("--no-plots", action="store_true", help="tables only")
    args = ap.parse_args(argv)

    sources = args.csv or [newest_bench_csv()]
    for p in sources:
        if not is_bench_csv(p):
            raise SystemExit(f"{p} is not a benchmark CSV (missing {sorted(BENCH_COLUMNS)})")
    rows = load_rows(sources)
    if not rows:
        raise SystemExit("no rows")
    cfg = load_config()
    out = args.out or RESULTS_DIR / f"report_{sources[0].stem}"
    out.mkdir(parents=True, exist_ok=True)

    tables = write_tables(rows, cfg, out, sources)
    figs = [] if args.no_plots else write_figures(rows, cfg, out)
    print(f"[report] {len(rows)} rows from {', '.join(str(p) for p in sources)}")
    print(f"[report] wrote {tables}")
    for f in figs:
        print(f"[report] wrote {f}")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
