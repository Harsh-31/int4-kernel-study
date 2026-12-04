"""Part B: check every kernel's correctness on REAL Llama-3-8B weights (GPU).

    python run_real_weight_check.py                       # every implementation
    python run_real_weight_check.py --impls marlin cuda_kernel

The same check as run_benchmark.py and the tests, with real weights in place
of random ones: for every configured decoder layer (config: real_weights.layers),
group size, study layer, implementation and batch size, it quantizes the real
weights with common/quantize.py, runs the kernel and applies the CLAUDE.md
rule (common/correctness.check): max-abs and relative-L2 error both <= 2x the
error of cuBLAS in the kernel's own dtype, against the FP32 reference built
from the kernel's own packed weights. No timing.

The real weights must already be cached (models/llama3-8b_layer<L>.safetensors,
made by `python -m analysis.real_weight_error` on your computer, then copied to
the GPU machine); this script never downloads. Run it on a GPU node through a
Slurm job (on CARC: `sbatch carc/jobs/real_weight_check.sh`), never on the
login node.

Writes results/real_weight_check_<gpu>_<time>.csv. Exits with an error if any
case fails.
"""

import argparse
import csv
import sys
from datetime import datetime, timezone

import torch

from common.config import batch_sizes, group_sizes, load_config, quant_scheme
from common.correctness import check
from common.harness import (
    EXCLUDED_IMPLS,
    RESULTS_DIR,
    compute_dtype,
    discover_impls,
    prepare_input,
    reference_weights,
)
from common.quantize import quantize, random_activations
from common.real_weights import load_layer

DTYPE_NAMES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
COLUMNS = ["impl", "layer_idx", "layer", "K", "N", "M", "group_size", "scheme",
           "impl_max_abs", "impl_rel_l2", "cublas_max_abs", "cublas_rel_l2",
           "correct", "compute_dtype", "gpu", "timestamp"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check every kernel on real Llama-3-8B weights.")
    parser.add_argument("--impls", nargs="+", default=None,
                        help="subset of impls/ (default: every implemented one)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a GPU (on CARC: sbatch carc/jobs/real_weight_check.sh)")

    impls = discover_impls()
    if args.impls:
        excluded = [n for n in args.impls if n in EXCLUDED_IMPLS]
        if excluded:
            sys.exit(f"excluded: {excluded} ({[EXCLUDED_IMPLS[n] for n in excluded]})")
        impls = {k: v for k, v in impls.items() if k in args.impls}

    scheme = quant_scheme()
    gpu = torch.cuda.get_device_name(0)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    slug = "".join(c if c.isalnum() else "-" for c in gpu).strip("-").lower()
    out_csv = RESULTS_DIR / f"real_weight_check_{slug}_{timestamp.replace(':', '')}.csv"
    print(f"[real] GPU: {gpu}  scheme={scheme}  impls={list(impls)}")

    rows, failures = [], 0
    with torch.inference_mode():
        for layer_idx in load_config()["real_weights"]["layers"]:
            weights = load_layer(layer_idx, download=False)
            for G in group_sizes("full"):
                for layer, w in weights.items():
                    K, N = w.shape
                    qw = quantize(w.to("cuda"), G, scheme)
                    for name, impl in impls.items():
                        impl.prepare(qw.q, qw.scales, qw.zeros, G)
                        w_ref = reference_weights(name, impl, qw)
                        dtype = compute_dtype(impl)
                        for M in batch_sizes("full"):
                            x = random_activations(M, K, device="cuda")
                            result = check(impl.run(prepare_input(impl, x)), x, w_ref, dtype)
                            failures += not result.passed
                            rows.append(dict(
                                impl=name, layer_idx=layer_idx, layer=layer, K=K, N=N, M=M,
                                group_size=G, scheme=scheme,
                                impl_max_abs=result.impl.max_abs, impl_rel_l2=result.impl.rel_l2,
                                cublas_max_abs=result.baseline.max_abs,
                                cublas_rel_l2=result.baseline.rel_l2,
                                correct=result.passed, compute_dtype=DTYPE_NAMES[dtype],
                                gpu=gpu, timestamp=timestamp))
                            print(f"[real] {'PASS' if result.passed else 'FAIL'} {name:22s} "
                                  f"layer {layer_idx:2d} {layer:9s} G={G:<4d} M={M:<4d} "
                                  f"rel-L2 {result.impl.rel_l2:.2e} (cuBLAS "
                                  f"{DTYPE_NAMES[dtype]} {result.baseline.rel_l2:.2e})")
                        w_ref = None
                    del qw
                    torch.cuda.empty_cache()

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[real] {len(rows) - failures} / {len(rows)} cases passed; wrote {out_csv}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
