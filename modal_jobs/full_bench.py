"""FULL benchmark on a Modal cloud A100-80GB (https://modal.com).

The Modal counterpart of carc/jobs/full_bench.sh, used because the CARC A100
queue did not start the job in 5 days. It does the same three things:

  1. pytest tests/           (stop if any test fails: no speed for a wrong kernel)
  2. python run_benchmark.py --impls <the same 8 implementations>  (full sweep)
  3. bring the result CSV and the log back to results/ on this computer

No project code is changed: the repo is uploaded as it is, and all shapes,
batch sizes, group sizes, run counts and the seed still come from
config/workloads.yaml.

Run from the repo root (one-time setup first: `pip install modal`, `modal setup`):

    modal run modal_jobs/full_bench.py

Every result file is also saved in the Modal volume "int4-results". If your
laptop disconnects before the files are downloaded, fetch them with:

    modal volume ls int4-results
    modal volume get int4-results <file name> results/
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

# --------------------------------------------------------------------------
# Software versions. Fill these in from the CARC environment so both machines
# run exactly the same libraries. On the CARC login node run:
#
#   /project2/prasanna_933/hsharma9/int4-env/bin/python -m pip freeze \
#       | grep -iE '^(torch|triton|vllm|torchao|cuda-toolkit)=='
#
# carc/env_setup.sh installs them in this order: vLLM first (it chooses
# torch/triton), then torchao etc. pinned to that torch, then the CUDA
# compiler (cuda-toolkit) at the exact CUDA version torch was built with.
# --------------------------------------------------------------------------
PYTHON_VERSION = "3.11"          # CARC: Python 3.11.18
VERSIONS = {
    # Copied from the CARC int4-env with the command above (2026-11-27).
    "vllm": "0.21.0",
    "torch": "2.11.0",
    "triton": "3.6.0",
    "torchao": "0.18.0",
    "cuda-toolkit": "13.0.2",    # matches torch's CUDA 13.0 build
}
# Same CUDA pieces as CUDA_EXTRAS in carc/env_setup.sh (nvcc + what it needs).
CUDA_EXTRAS = "nvcc,nvvm,crt,cudart,cccl"

# Same list as the default in carc/jobs/full_bench.sh. Keep cublas and
# cublas_bf16: the speedup columns are computed against them.
IMPLS = ["cublas", "cublas_bf16", "marlin", "torchao", "triton_kernel",
         "triton_kernel_v2", "triton_kernel_v2_tuned", "cuda_kernel"]

REPO = Path(__file__).resolve().parent.parent   # repo root on this computer
REMOTE_REPO = "/root/project"                   # where it is uploaded
VOLUME_DIR = "/vol"                             # Modal volume mount point

missing = [pkg for pkg, ver in VERSIONS.items() if ver == "FILL_ME"]
if missing:
    sys.exit(f"modal_jobs/full_bench.py: fill in VERSIONS for {missing} "
             "(see the comment above VERSIONS)")

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    # A host C++ compiler: torch.utils.cpp_extension compiles our CUDA
    # kernel's C++ wrapper with it (on CARC the system gcc does this).
    .apt_install("build-essential")
    .pip_install(f"vllm=={VERSIONS['vllm']}")
    .pip_install(
        f"torch=={VERSIONS['torch']}",      # pinned again so nothing replaces it
        f"triton=={VERSIONS['triton']}",
        f"torchao=={VERSIONS['torchao']}",
        f"cuda-toolkit[{CUDA_EXTRAS}]=={VERSIONS['cuda-toolkit']}",
        "pyyaml", "pytest", "matplotlib",
    )
    .env({"PYTHONUNBUFFERED": "1", "PYTHONNOUSERSITE": "1"})
    # Upload the repo last (Modal requires local files at the end of the
    # image). Old results, figures and the presentation are not needed.
    .add_local_dir(REPO, remote_path=REMOTE_REPO, ignore=[
        ".git", "**/__pycache__", "**/.pytest_cache", "results/*",
        "analysis/figures", "presentation", "modal_jobs", "models",
        "**/*.safetensors",
    ])
)

app = modal.App("int4-kernel-study")
volume = modal.Volume.from_name("int4-results", create_if_missing=True)


def _cuda_home() -> str:
    """site-packages/nvidia/cu<major>: the pip-installed CUDA toolkit.

    Same rule as cuda_root() in carc/env_setup.sh: use the CUDA version torch
    was built with, so our compiled kernel matches the runtime torch loads.
    """
    import sysconfig
    import torch
    major = torch.version.cuda.split(".")[0]
    return f"{sysconfig.get_paths()['purelib']}/nvidia/cu{major}"


def _run(cmd: list[str], log, env: dict) -> None:
    """Run a command, print its output live and copy it into the log file."""
    print(f"\n=== {' '.join(cmd)} ===", flush=True)
    log.write(f"\n=== {' '.join(cmd)} ===\n")
    proc = subprocess.Popen(cmd, cwd=REMOTE_REPO, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    log.flush()
    if proc.wait() != 0:
        raise RuntimeError(f"failed (exit {proc.returncode}): {' '.join(cmd)}")


@app.function(
    image=image,
    gpu="A100-80GB",            # the 80 GB A100, as required for final numbers
    cpu=8.0,                    # random weights are generated on the CPU
    memory=65536,               # MiB; the A40 job was OOM-killed with less
    timeout=3 * 60 * 60,        # hard stop (and cost cap) after 3 hours
    volumes={VOLUME_DIR: volume},
)
def full_bench() -> dict[str, bytes]:
    stamp = time.strftime("%Y-%m-%dT%H%M%S", time.gmtime())
    results = Path(REMOTE_REPO) / "results"
    results.mkdir(exist_ok=True)

    cuda_home = _cuda_home()
    threads = str(os.cpu_count() or 1)
    env = dict(os.environ, CUDA_HOME=cuda_home,
               PATH=f"{cuda_home}/bin:{os.environ['PATH']}",
               OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               MKL_NUM_THREADS=threads)

    log_path = results / f"full_bench_modal_{stamp}.log"
    try:
        with open(log_path, "w") as log:
            log.write(f"=== Modal full benchmark at {stamp} UTC, CUDA_HOME={cuda_home} ===\n")
            _run(["nvidia-smi"], log, env)
            _run(["nvcc", "--version"], log, env)
            _run([sys.executable, "-m", "pip", "freeze"], log, env)  # exact versions, for the record
            _run([sys.executable, "-m", "pytest", "tests", "-v", "-rs"], log, env)
            _run([sys.executable, "run_benchmark.py", "--impls", *IMPLS], log, env)
    finally:
        # Save whatever exists, even after a failure, so the log can be read.
        out = {p.name: p.read_bytes() for p in results.iterdir() if p.is_file()}
        for name, data in out.items():
            Path(VOLUME_DIR, name).write_bytes(data)
        volume.commit()
    return out


def _save_locally(files: dict[str, bytes]) -> None:
    local = REPO / "results"
    local.mkdir(exist_ok=True)
    for name, data in files.items():
        dest = local / name
        if dest.exists():
            print(f"[modal] {dest} already exists, not overwritten")
            continue
        dest.write_bytes(data)
        print(f"[modal] saved {dest}")


@app.local_entrypoint()
def main() -> None:
    _save_locally(full_bench.remote())


# --------------------------------------------------------------------------
# Part B of the real-weight check: every kernel on real Llama-3-8B weights.
#
#     python -m analysis.real_weight_error            # first, on this computer:
#                                                     # downloads + caches the layers
#     modal run modal_jobs/full_bench.py::real_weights
#
# The cached layer files (models/llama3-8b_layer<L>.safetensors, ~440 MB each)
# are uploaded to a private Modal volume, so the GPU job never needs a Hugging
# Face login. The weights stay out of the repo upload ("models" is not in the
# repo image: it is .gitignored and matched below).
# --------------------------------------------------------------------------
WEIGHTS_DIR = "/weights"
weights_volume = modal.Volume.from_name("int4-real-weights", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=60 * 60,            # hard stop (and cost cap) after 1 hour
    volumes={VOLUME_DIR: volume, WEIGHTS_DIR: weights_volume},
)
def real_weight_check() -> dict[str, bytes]:
    stamp = time.strftime("%Y-%m-%dT%H%M%S", time.gmtime())
    results = Path(REMOTE_REPO) / "results"
    results.mkdir(exist_ok=True)
    before = {p.name for p in results.iterdir()}
    cuda_home = _cuda_home()
    env = dict(os.environ, CUDA_HOME=cuda_home, PATH=f"{cuda_home}/bin:{os.environ['PATH']}",
               INT4_REAL_WEIGHTS_DIR=WEIGHTS_DIR)
    log_path = results / f"real_weight_check_modal_{stamp}.log"
    try:
        with open(log_path, "w") as log:
            _run(["nvidia-smi"], log, env)
            _run([sys.executable, "run_real_weight_check.py"], log, env)
    finally:
        out = {p.name: p.read_bytes() for p in results.iterdir()
               if p.is_file() and p.name not in before}
        for name, data in out.items():
            Path(VOLUME_DIR, name).write_bytes(data)
        volume.commit()
    return out


@app.local_entrypoint()
def real_weights() -> None:
    files = sorted((REPO / "models").glob("llama3-8b_layer*.safetensors"))
    if not files:
        sys.exit("no models/llama3-8b_layer*.safetensors; run "
                 "`python -m analysis.real_weight_error` first")
    print(f"[modal] uploading {[f.name for f in files]} to the private volume int4-real-weights")
    with weights_volume.batch_upload(force=True) as batch:
        for f in files:
            batch.put_file(str(f), f"/{f.name}")
    _save_locally(real_weight_check.remote())
