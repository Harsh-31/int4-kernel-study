"""Our INT4 x FP16 matmul in CUDA, version 2: tensor cores (kernel: int4_mma_kernel.cu).

What changed from v1 (impls/cuda_kernel) and why is explained at the top of
int4_mma_kernel.cu. In short: tensor cores (mma.sync) instead of FP32 CUDA
cores, 4-bit -> FP16 unpacking without any number-format conversion
instruction, a weight layout that matches the tensor-core registers, and
several K blocks of weights in flight per warp.

Scope: symmetric scheme (w = (q - 8) * s), group sizes that are multiples of
32 (all of ours), K a multiple of 128, N a multiple of 16, any M. FP16 in and
out, FP32 accumulation (like cuBLAS FP16), so COMPUTE_DTYPE = float16. Each
weight reaches the tensor cores as exactly fp16((q - 8) * s), the same FP16
value cuBLAS FP16 multiplies by in the correctness baseline.

Tile shape per batch size (compile-time variants in the .cu file):

    variant  M        rows per block  columns per block  K blocks in flight per warp
    0        1-4      16              8                  4
    1        5-16     16              16                 4
    2        17-32    32              16                 2
    3        33+      64 (repeated)   8                  2

Small M: narrow blocks (more of them, so every SM is busy) and a deep load
pipeline (memory-bound). Larger M: more rows and columns per block, so each
loaded weight and activation is reused by more tensor-core instructions.

Weight format (built in prepare(), see pack()):

    packed[tile, kb, lane, word]   int32, shape [N/8, K/128, 32, 4]

Lane l = 4*g + t holds column n = 8*tile + g and k = 128*kb + 32*t + 8*word + r,
with nibble p of the word holding r = NIBBLE_ORDER[p]. Scales are stored
transposed, [N, K/G], like v1.

Building works exactly like v1 (torch.utils.cpp_extension.load, ninja, nvcc
from CUDA_HOME, compiled once for sm_80 and sm_86 and cached).
"""

import os
from pathlib import Path

import torch

from common.quantize import SYMMETRIC_ZERO, dequantize

COMPUTE_DTYPE = torch.float16
KBLOCK = 128                # k values per tile
SOURCE = Path(__file__).with_name("int4_mma_kernel.cu")
ARCH_LIST = "8.0;8.6"       # A100 and A40 (mma.m16n8k16 needs sm_80+)

# Nibble p (bits 4p..4p+3) of a word holds local k offset r = NIBBLE_ORDER[p],
# so that (word >> 4c) & 0x000F000F is the pair (r = 2c, 2c + 1).
NIBBLE_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
# Upper bound of M for variants 0, 1, 2; larger M uses variant 3.
VARIANT_MAX_M = (4, 16, 32)

_state: dict = {}
_ext = None


# ------------------------------------------------------------------- build

def _load():
    """Compile (first time only) and import the CUDA extension."""
    global _ext
    if _ext is not None:
        return _ext
    from torch.utils import cpp_extension

    from impls.cuda_kernel import _cudart_link_dir   # same build fix as v1
    if not cpp_extension.is_ninja_available():
        raise RuntimeError("impls/cuda_kernel_v2 needs ninja to compile: "
                           "python -m pip install ninja   (inside the int4 environment)")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ARCH_LIST)
    name = "int4_cuda_kernel_v2"
    try:
        build_dir = Path(cpp_extension._get_build_directory(name, verbose=False))
    except AttributeError:
        build_dir = Path.home() / ".cache" / name
    _ext = cpp_extension.load(name=name, sources=[str(SOURCE)],
                              extra_cuda_cflags=["-O3", "-lineinfo"],
                              extra_ldflags=_cudart_link_dir(build_dir),
                              verbose=False)
    return _ext


# ------------------------------------------------------------------ packing

def pack(q: torch.Tensor) -> torch.Tensor:
    """[K, N] values 0..15 -> [N/8, K/128, 32, 4] int32 in the tensor-core layout."""
    K, N = q.shape
    if K % KBLOCK or N % 8:
        raise ValueError(f"pack needs K % {KBLOCK} == 0 and N % 8 == 0, got K={K}, N={N}")
    # [N, K] -> [tile, g, kb, t, word, r]: n = 8*tile + g, k = 128*kb + 32*t + 8*word + r
    v = q.to(torch.int64).t().reshape(N // 8, 8, K // KBLOCK, 4, 4, 8)
    v = v.permute(0, 2, 1, 3, 4, 5)                           # [tile, kb, g, t, word, r]
    v = v[..., NIBBLE_ORDER]                                  # now indexed by nibble p
    shifts = 4 * torch.arange(8, dtype=torch.int64, device=q.device)
    words = (v << shifts).sum(-1)                             # 0 .. 2^32 - 1
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words)   # as signed int32
    return words.to(torch.int32).reshape(N // 8, K // KBLOCK, 32, 4).contiguous()


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack(): [N/8, K/128, 32, 4] int32 -> [K, N] uint8."""
    T, KB = packed.shape[:2]
    w = packed.to(torch.int64) & 0xFFFFFFFF
    shifts = 4 * torch.arange(8, dtype=torch.int64, device=packed.device)
    nib = (w.unsqueeze(-1) >> shifts) & 0xF                   # [..., word, p]
    v = torch.empty_like(nib)
    v[..., NIBBLE_ORDER] = nib                                # back to r order
    v = v.reshape(T, KB, 8, 4, 4, 8).permute(0, 2, 1, 3, 4, 5)   # [tile, g, kb, t, word, r]
    return v.reshape(T * 8, KB * KBLOCK).t().to(torch.uint8).contiguous()


def variant_for(M: int) -> int:
    for v, top in enumerate(VARIANT_MAX_M):
        if M <= top:
            return v
    return len(VARIANT_MAX_M)


# ------------------------------------------------------------------ prepare

def prepare(weights: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
            group_size: int) -> None:
    """Pack the weights, transpose the scales, compile the kernel. Not timed."""
    _state.clear()
    K, N = weights.shape
    if not bool(torch.all(zeros == SYMMETRIC_ZERO)):
        raise NotImplementedError("cuda_kernel_v2 supports the symmetric scheme only")
    if K % KBLOCK or N % 16 or group_size % 32 or K % group_size:
        raise NotImplementedError("cuda_kernel_v2 needs K % 128 == 0, N % 16 == 0 and a "
                                  "group size that is a multiple of 32 dividing K")
    _load()
    _state.update(K=K, N=N, group_size=group_size, packed=pack(weights),
                  scales_t=scales.t().contiguous())


# ---------------------------------------------------------------------- run

def run(x: torch.Tensor) -> torch.Tensor:
    """y [M, N] FP16 = x [M, K] FP16 @ dequant(W). The only timed call."""
    st = _state
    return _ext.int4_matmul(x, st["packed"], st["scales_t"], st["group_size"],
                            variant_for(x.shape[0]))


# ------------------------------------------------- reference (from our packed data)

def reference_weights() -> torch.Tensor:
    """[K, N] FP32 weights decoded from the packed buffer and scales the kernel reads."""
    st = _state
    q = unpack(st["packed"])
    scales = st["scales_t"].t().contiguous()
    z = torch.full_like(scales, SYMMETRIC_ZERO, dtype=torch.uint8)
    return dequantize(q, scales, z, st["group_size"])
