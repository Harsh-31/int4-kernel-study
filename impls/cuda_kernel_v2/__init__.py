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

    variant  M        rows per block  columns per warp  K blocks in flight  x from
    0        1-4      16              8                 8                   global (L1)
    1        5-16     16              16                4                   global (L1)
    2        17-32    32              16                4                   shared memory
    3        33+      64 (repeated)   16                2                   shared memory

Plus WK, the number of warps sharing one column tile (splitting its K), chosen
per layer by choose_wk(): the smallest of 1, 2, 4, 8 that gives the GPU at
least WARPS_PER_SM_TARGET warps per SM. Wide layers (mlp_up) get WK = 1: one
warp streams a whole column of weights with a deep pipeline. Narrow layers
(attn_out) get a larger WK so there are still enough warps. WK_OVERRIDE (set by
analysis/cuda_v2_sweep.py) forces one value, to measure every choice.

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
# Per variant: rows per block, 8-column tiles per warp, x staged in shared memory.
VARIANT_SHAPE = {0: (16, 1, False), 1: (16, 2, False), 2: (32, 2, True), 3: (64, 2, True)}
WARPS = 8                        # warps per block (as in the .cu file)
XS_ROW_BYTES = 320               # one shared-memory x row (as in the .cu file)
SMEM_LIMIT = 100 * 1024          # keep 2 blocks per SM (A100: 164 KB per SM)
WARPS_PER_SM_TARGET = 16         # enough warps in flight to keep HBM busy
WK_CHOICES = (1, 2, 4, 8)
WK_OVERRIDE = None               # int: force this WK (tuning sweep only)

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


def allowed_wk(M: int, N: int, variant: int) -> list[int]:
    """WK values this layer and variant can use (N fits whole blocks; shared memory fits)."""
    rows, nt, xs = VARIANT_SHAPE[variant]
    ok = []
    for wk in WK_CHOICES:
        if N % ((WARPS // wk) * 8 * nt):
            continue
        if xs and 2 * wk * rows * XS_ROW_BYTES > SMEM_LIMIT:
            continue
        ok.append(wk)
    return ok


def choose_wk(M: int, N: int, variant: int, num_sms: int) -> int:
    """Smallest WK giving at least WARPS_PER_SM_TARGET warps per SM, else the largest allowed."""
    rows, nt, _ = VARIANT_SHAPE[variant]
    chunks = -(-M // rows)
    tiles = N // (8 * nt)
    ok = allowed_wk(M, N, variant)
    for wk in ok:
        if chunks * tiles * wk >= WARPS_PER_SM_TARGET * num_sms:
            return wk
    return ok[-1]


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
                  scales_t=scales.t().contiguous(),
                  num_sms=torch.cuda.get_device_properties(weights.device).multi_processor_count,
                  launch={})          # M -> (variant, wk), filled on first use (outside timing)


# ---------------------------------------------------------------------- run

def run(x: torch.Tensor) -> torch.Tensor:
    """y [M, N] FP16 = x [M, K] FP16 @ dequant(W). The only timed call."""
    st = _state
    M = x.shape[0]
    cfg = st["launch"].get(M)
    if cfg is None or WK_OVERRIDE is not None:
        v = variant_for(M)
        wk = WK_OVERRIDE if WK_OVERRIDE is not None else choose_wk(M, st["N"], v, st["num_sms"])
        cfg = st["launch"][M] = (v, wk)
    return _ext.int4_matmul(x, st["packed"], st["scales_t"], st["group_size"], cfg[0], cfg[1])


# ------------------------------------------------- reference (from our packed data)

def reference_weights() -> torch.Tensor:
    """[K, N] FP32 weights decoded from the packed buffer and scales the kernel reads."""
    st = _state
    q = unpack(st["packed"])
    scales = st["scales_t"].t().contiguous()
    z = torch.full_like(scales, SYMMETRIC_ZERO, dtype=torch.uint8)
    return dequantize(q, scales, z, st["group_size"])
