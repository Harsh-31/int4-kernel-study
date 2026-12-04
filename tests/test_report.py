"""Tests for analysis/report.py (CPU only, synthetic CSV).

  * the roofline math: FLOPs, bytes, intensity and TFLOP/s from a CSV row;
  * the measured peak is recovered from bandwidth / pct_peak;
  * failed rows show as FAIL, are listed under Correctness, and are never plotted;
  * CSVs from before the read-flush fix (2026-11-16) are refused;
  * the full report (tables and, if matplotlib is installed, figures) is written.
"""

import csv
import importlib.util

import pytest

from analysis import report

# Same columns as common.harness.CSV_COLUMNS (not imported: this test must run
# on a laptop without the CUDA stack; test_csv_columns_match checks they agree).
CSV_COLUMNS = ["impl", "layer", "K", "N", "M", "group_size", "latency_us", "bandwidth_gbs",
               "pct_peak", "speedup_vs_fp16", "speedup_vs_bf16", "correct", "compute_dtype",
               "gpu", "timestamp"]
PEAK = 1500.0   # GB/s, the fake "measured peak"


def _row(impl, layer, K, N, M, G, lat, correct=True, ts="2026-11-22T00:00:00+00:00"):
    nbytes = K * N // 2 + (K // G) * N * 2 + M * K * 2 + M * N * 2
    bw = nbytes / (lat * 1e-6) / 1e9 if correct else None
    base = dict(impl=impl, layer=layer, K=K, N=N, M=M, group_size=G, compute_dtype="float16",
                gpu="NVIDIA A100-SXM4-80GB", timestamp=ts, speedup_vs_bf16="")
    if not correct:
        return dict(base, latency_us="", bandwidth_gbs="", pct_peak="", speedup_vs_fp16="",
                    correct=False)
    return dict(base, latency_us=lat, bandwidth_gbs=round(bw, 1),
                pct_peak=round(100 * bw / PEAK, 1), speedup_vs_fp16=round(100.0 / lat, 3),
                correct=True)


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture
def bench_csv(tmp_path):
    rows = []
    for G in (64, 128):
        for M in (1, 16, 64):
            rows.append(_row("cublas", "attn_out", 4096, 4096, M, G, 100.0))
            rows.append(_row("marlin", "attn_out", 4096, 4096, M, G, 30.0 + M / 10))
            rows.append(_row("cuda_kernel", "attn_out", 4096, 4096, M, G, 40.0 + M))
    rows.append(_row("triton_kernel", "attn_out", 4096, 4096, 64, 128, 0, correct=False))
    return _write(tmp_path / "bench.csv", rows)


def test_roofline_math(bench_csv):
    rows = report.load_rows([bench_csv])
    r = next(r for r in rows if r["impl"] == "marlin" and r["M"] == 16 and r["G"] == 128)
    assert report.flops(r) == 2 * 16 * 4096 * 4096
    expected_bytes = 4096 * 4096 // 2 + 32 * 4096 * 2 + 16 * 4096 * 2 * 2
    assert report.bytes_of(r) == pytest.approx(expected_bytes, rel=1e-3)
    assert report.intensity(r) == pytest.approx(report.flops(r) / expected_bytes, rel=1e-3)
    assert report.tflops(r) == pytest.approx(report.flops(r) / (r["latency_us"] * 1e-6) / 1e12)
    assert report.measured_peak_gbs(rows) == pytest.approx(PEAK, rel=1e-2)


def test_failures_listed_not_plotted(bench_csv, tmp_path):
    rows = report.load_rows([bench_csv])
    assert all(r["impl"] != "triton_kernel" for r in report.timed(rows))
    out = tmp_path / "out"
    out.mkdir()
    text = report.write_tables(rows, report.load_config(), out, [bench_csv]).read_text()
    assert "FAIL" in text
    assert "| Triton v1 | attn_out | 64 | 128 |" in text
    assert "TorchAO is timed as its kernel only" in text


def test_old_csv_refused(tmp_path):
    p = _write(tmp_path / "old.csv",
               [_row("cublas", "attn_out", 4096, 4096, 1, 128, 100.0, ts="2026-11-14T00:00:00+00:00")])
    with pytest.raises(SystemExit):
        report.load_rows([p])


def test_full_report(bench_csv, tmp_path):
    out = report.main([str(bench_csv), "--out", str(tmp_path / "rep")])
    assert (out / "tables.md").exists()
    if importlib.util.find_spec("matplotlib"):
        for name in ("latency_G128.png", "speedup_G128.png", "pct_peak_G128.png",
                     "roofline_G128.png", "group_size.png", "progression.png"):
            assert (out / name).stat().st_size > 0, name


def test_csv_columns_match():
    harness = pytest.importorskip("common.harness", exc_type=Exception)
    assert harness.CSV_COLUMNS == CSV_COLUMNS
