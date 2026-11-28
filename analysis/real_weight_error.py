"""Part A: how much error 4-bit adds on REAL Llama-3-8B weights.

    python -m analysis.real_weight_error

For every configured decoder layer (config: real_weights.layers), study layer
(attn_qkv, attn_out, mlp_up, mlp_down), quantization scheme and group size, it
quantizes the real weights with OUR code (common/quantize.py, the same code
that makes every kernel's weights) and compares

    y     = x @ W         original 16-bit weights
    y_hat = x @ W_hat     4-bit weights decoded back: W_hat = (q - z) * s

both computed in FP32, so the only difference is the 4-bit rounding. This
measures the 4-bit FORMAT, not any kernel (part B, run_real_weight_check.py,
checks the kernels).

Reported per case:
  weight_rel_l2   ||W_hat - W|| / ||W||          error of the weights themselves
  out_rel_l2      ||y_hat - y|| / ||y||          error of the layer's output
  out_max_abs     max |y_hat - y|
  random_out_rel_l2  out_rel_l2 for RANDOM N(0,1) weights of the same shape,
                  for comparison: real weights have rare large values, which
                  stretch a group's scale and so raise the error
  fp16_mb, int4_mb  memory of the weight matrix (INT4: weights + scales
                  (+ zero points for the asymmetric scheme), as in
                  common/harness.bytes_moved)

The input x is random N(0, 1) with the fixed seed (real activations would need
running the whole model). Runs on the CPU in a few minutes; the first run
downloads one ~5 GB model file (see common/real_weights.py).

Writes results/real_weight_error_<time>.csv and prints a table per scheme.
"""

import csv
from datetime import datetime, timezone

import torch

from common.config import QUANT_SCHEMES, group_sizes, load_config, quant_scheme
from common.harness import RESULTS_DIR, bytes_moved
from common.quantize import quantize, random_activations, random_weights
from common.real_weights import load_layer

MB = 2**20
COLUMNS = ["model", "layer_idx", "layer", "K", "N", "scheme", "group_size", "M",
           "weight_rel_l2", "out_rel_l2", "out_max_abs", "random_out_rel_l2",
           "fp16_mb", "int4_mb", "timestamp"]


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b||"""
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


def output_error(w: torch.Tensor, x32: torch.Tensor, G: int, scheme: str):
    """Quantize w, then (weight error, output rel-L2, output max-abs), all in FP32."""
    w32 = w.to(torch.float32)
    w_hat = quantize(w, G, scheme).dequantize(torch.float32)
    y, y_hat = x32 @ w32, x32 @ w_hat
    return rel_l2(w_hat, w32), rel_l2(y_hat, y), (y_hat - y).abs().max().item()


def main() -> None:
    cfg = load_config()
    rw = cfg["real_weights"]
    M = rw["M"]
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out_csv = RESULTS_DIR / f"real_weight_error_{timestamp.replace(':', '')}.csv"
    # The configured scheme first (it is what the benchmark uses), then the other.
    schemes = [quant_scheme()] + [s for s in QUANT_SCHEMES if s != quant_scheme()]

    rows = []
    with torch.inference_mode():
        for layer_idx in rw["layers"]:
            weights = load_layer(layer_idx)
            for layer, w in weights.items():
                K, N = w.shape
                x32 = random_activations(M, K).to(torch.float32)
                w_rand = random_weights(K, N)
                for scheme in schemes:
                    for G in group_sizes("full"):
                        w_err, out_err, out_max = output_error(w, x32, G, scheme)
                        _, rand_err, _ = output_error(w_rand, x32, G, scheme)
                        # Weight memory only: drop the activation in/out bytes.
                        io = M * K * 2 + M * N * 2
                        rows.append(dict(
                            model=rw["model"], layer_idx=layer_idx, layer=layer, K=K, N=N,
                            scheme=scheme, group_size=G, M=M,
                            weight_rel_l2=round(w_err, 6), out_rel_l2=round(out_err, 6),
                            out_max_abs=round(out_max, 6), random_out_rel_l2=round(rand_err, 6),
                            fp16_mb=round((bytes_moved(K, N, M, G, 16, scheme) - io) / MB, 2),
                            int4_mb=round((bytes_moved(K, N, M, G, 4, scheme) - io) / MB, 2),
                            timestamp=timestamp))
                        print(f"[real] layer {layer_idx:2d} {layer:9s} {scheme:10s} G={G:<4d} "
                              f"output error {100 * out_err:6.3f}%  (random weights "
                              f"{100 * rand_err:6.3f}%)  {rows[-1]['int4_mb']:7.2f} MB "
                              f"vs FP16 {rows[-1]['fp16_mb']:7.2f} MB")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # Summary: output error (%) per layer and group size, real weights.
    Gs = group_sizes("full")
    for scheme in schemes:
        print(f"\nOutput error (relative L2, %) with real weights, {scheme} scheme")
        print("| decoder layer | layer | " + " | ".join(f"G={G}" for G in Gs) + " |")
        print("|---|---|" + "---|" * len(Gs))
        for layer_idx in rw["layers"]:
            for layer in cfg["layers"]:
                errs = [r["out_rel_l2"] for G in Gs for r in rows
                        if (r["layer_idx"], r["layer"], r["scheme"], r["group_size"])
                        == (layer_idx, layer, scheme, G)]
                print(f"| {layer_idx} | {layer} | " + " | ".join(f"{100 * e:.2f}" for e in errs) + " |")
    print(f"\n[real] wrote {out_csv}")


if __name__ == "__main__":
    main()
