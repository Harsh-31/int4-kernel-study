"""Run the GPU tests and the benchmark on Modal (modal.com) instead of CARC.

Same software as the CARC environment (carc/env_setup.sh): Python 3.11,
vLLM 0.34.0 (Marlin) with the torch it pins, TorchAO 0.18.0, and the pip CUDA
compiler of the exact CUDA release torch uses. Same code, same harness, same
rules (CLAUDE.md); only the machine differs. Modal's A100-80GB is not
necessarily the PCIe card CARC has, so compare kernels only within one run
(every run measures cuBLAS too, and the harness measures the peak bandwidth).

Usage (from the repo root, with a Modal profile active):

    modal run cloud/modal_bench.py --mode compile          # CPU only: does the CUDA code build?
    modal run cloud/modal_bench.py --mode quick            # A100: v2 tests + short benchmark
    modal run cloud/modal_bench.py --mode full             # A100: v2 tests + full sweep, every kernel

Options: --impls "cublas marlin cuda_kernel_v2"  --group-sizes "128"  --tests "tests/test_cuda_kernel_v2.py"

Credits: the image is built once and cached; compiled CUDA extensions are kept
in a Modal Volume, so a GPU run does not pay for compilation twice; tests run
before the benchmark and a failure stops the run; every GPU call has a hard
time limit. Output lands in results/modal_<time>.csv and .log.
"""

import datetime as dt
import os
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
REMOTE = "/root/repo"

# Exact versions from the CARC setup log (results/setup_env_*.log).
VLLM, TORCHAO = "0.34.0", "0.18.0"
CUDA_EXTRAS = "nvcc,nvvm,crt,cudart,cccl"
PICK_TOOLKIT = (
    "import re; from importlib.metadata import requires; "
    "print(next(m.group(2) for r in requires('torch') or [] "
    "for m in [re.match(r'cuda-toolkit(\\[[^\\]]*\\])?\\s*==\\s*([0-9.]+)', r)] if m))"
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "git")
    .pip_install(f"vllm=={VLLM}")
    .run_commands(
        # Freeze the torch/triton vLLM chose, then add the rest without moving them.
        "python -m pip freeze | grep -iE '^(torch|triton)==' > /constraints.txt && cat /constraints.txt",
        f"python -m pip install -c /constraints.txt torchao=={TORCHAO} pyyaml pytest ninja",
        f'python -m pip install -c /constraints.txt "cuda-toolkit[{CUDA_EXTRAS}]==$(python -c "{PICK_TOOLKIT}")"',
    )
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_extensions", "TORCH_CUDA_ARCH_LIST": "8.0;8.6",
          "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO, REMOTE, ignore=[".git", "results", "models", "docs", "presentation",
                                         "analysis/figures", "**/__pycache__", "**/.DS_Store"])
)

# GPU type: INT4_MODAL_GPU=A100-80GB (default). "none" leaves the GPU function out
# entirely (compile mode on an account without GPU access).
GPU = os.environ.get("INT4_MODAL_GPU", "A100-80GB")

app = modal.App("int4-kernel-study", image=image)
cache = modal.Volume.from_name("int4-build-cache", create_if_missing=True)


def _env() -> dict:
    """CUDA_HOME -> the pip CUDA toolkit matching torch (as carc/env_setup.sh does)."""
    import os
    import sysconfig

    import torch
    root = f"{sysconfig.get_paths()['purelib']}/nvidia/cu{torch.version.cuda.split('.')[0]}"
    env = dict(os.environ, CUDA_HOME=root, PATH=f"{root}/bin:{os.environ['PATH']}")
    return env


def _sh(cmd: str, env: dict, log: list) -> int:
    log.append(f"\n$ {cmd}\n")
    p = subprocess.run(cmd, shell=True, cwd=REMOTE, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.append(p.stdout)
    print(p.stdout[-4000:])
    return p.returncode


BUILD = ("python -c \"import impls.cuda_kernel as a, impls.cuda_kernel_v2 as b; "
         "a._load(); b._load(); print('both CUDA kernels compiled')\"")


@app.function(cpu=4, memory=8192, timeout=20 * 60, volumes={"/cache": cache})
def compile_only() -> str:
    """Compile both CUDA kernels on a CPU container (no GPU billed)."""
    env, log = _env(), []
    _sh("python -c 'import torch; print(torch.__version__, torch.version.cuda)'; nvcc --version | tail -2",
        env, log)
    rc = _sh(BUILD, env, log)
    # Register / spill report for v2 from the compiler (ptxas -v), sm_80 only.
    _sh("python -c \"from torch.utils import cpp_extension as c; import time; c.load(name=f'v2_ptxas_{int(time.time())}', "
        "sources=['impls/cuda_kernel_v2/int4_mma_kernel.cu'], extra_cuda_cflags=['-O3', "
        "'-gencode=arch=compute_80,code=sm_80', '-Xptxas=-v'], verbose=True)\" 2>&1 "
        "| grep -E 'registers|spill|Compiling entry' | sed 's/ptxas info *: //'", env, log)
    cache.commit()
    return f"exit {rc}\n" + "".join(log)


def bench(tests: str, impls: str, group_sizes: str, batch_flag: str) -> dict:
    env, log = _env(), []
    _sh("nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv", env, log)
    _sh(BUILD, env, log)                                  # cached build: seconds
    if tests and _sh(f"python -m pytest {tests} -q -rs -x", env, log) != 0:
        return {"ok": False, "log": "".join(log), "csv": ""}
    gs = f"--group-sizes {group_sizes}" if group_sizes else ""
    rc = _sh(f"python run_benchmark.py --impls {impls} {gs} {batch_flag} --out /tmp/out.csv", env, log)
    csv = Path("/tmp/out.csv").read_text() if Path("/tmp/out.csv").exists() else ""
    return {"ok": rc == 0, "log": "".join(log), "csv": csv}


if GPU.lower() != "none":
    bench = app.function(gpu=GPU, cpu=8, memory=65536, timeout=45 * 60,
                         volumes={"/cache": cache})(bench)

ALL_IMPLS = ("cublas cublas_bf16 marlin torchao triton_kernel triton_kernel_v2 "
             "triton_kernel_v2_tuned cuda_kernel cuda_kernel_v2")


@app.local_entrypoint()
def main(mode: str = "quick", impls: str = "", group_sizes: str = "", tests: str = ""):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H%M%S")
    if mode == "compile":
        print(compile_only.remote())
        return
    if mode == "quick":     # v2 tests, then the early sweep (M = 1, 16, 64; G = 128)
        res = bench.remote(tests or "tests/test_cuda_kernel_v2.py",
                           impls or "cublas cublas_bf16 marlin torchao cuda_kernel cuda_kernel_v2",
                           group_sizes, "--early")
    elif mode == "full":    # v2 + v1 tests, then the full sweep
        res = bench.remote(tests or "tests/test_cuda_kernel_v2.py tests/test_cuda_kernel.py",
                           impls or ALL_IMPLS, group_sizes, "")
    else:
        raise SystemExit(f"unknown mode {mode!r}: compile, quick or full")
    out = REPO / "results"
    (out / f"modal_{mode}_{stamp}.log").write_text(res["log"])
    if res["csv"]:
        (out / f"modal_{mode}_{stamp}.csv").write_text(res["csv"])
    print(f"\nok={res['ok']}  ->  results/modal_{mode}_{stamp}.{{log,csv}}")
