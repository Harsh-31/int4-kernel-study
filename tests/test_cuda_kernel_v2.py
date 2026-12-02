"""Tests for our CUDA INT4 kernel, version 2 (impls/cuda_kernel_v2, tensor cores).

CPU (run anywhere):
  * pack() / unpack() are exact inverses;
  * a step-by-step CPU simulation of the kernel's tensor-core instructions
    (which lane holds which x and w values, per the PTX fragment layout of
    mma.m16n8k16) gives x @ w: this checks the weight layout, the nibble order,
    the K permutation and the "magic number" unpacking without a GPU;
  * the tile-shape choice per batch size.
GPU (run via Slurm or Modal; the first test compiles the kernel):
  * reference_weights() decodes the packed data exactly;
  * the kernel passes the precision-matched rule (FP16: <= 2x cuBLAS FP16's
    error) on all four layers at every full-sweep batch size, at every group
    size, and at batch sizes that do not fill a tile (3, 9, 17, 33, 100);
  * the asymmetric scheme is refused.
"""

import pytest
import torch

from common.config import batch_sizes, group_sizes, load_config
from common.correctness import check
from common.quantize import random_activations, random_quantized_weights
from impls import cuda_kernel_v2 as ck

LAYERS = list(load_config()["layers"])
G = group_sizes("early")[0]
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (run via Slurm)")


# --------------------------------------------------------------------- CPU

def test_pack_unpack_round_trip():
    q = torch.randint(0, 16, (256, 24), dtype=torch.uint8)
    packed = ck.pack(q)
    assert packed.dtype == torch.int32 and packed.shape == (3, 2, 32, 4)
    assert torch.equal(ck.unpack(packed), q)


def _dequant_pair(word: int, shift: int, scale: float):
    """What dequant_pair() in the .cu file computes, for (word >> shift)."""
    v = (word >> shift) & 0xFFFFFFFF
    lo, hi = v & 0xF, (v >> 16) & 0xF
    # 0x6400 | q is the FP16 number 1024 + q; minus 1032 gives q - 8; times the scale.
    as_half = lambda bits: torch.tensor([bits], dtype=torch.int16).view(torch.float16).item()
    assert as_half(0x6400 | lo) == 1024 + lo and as_half(0x6400 | hi) == 1024 + hi
    return ((1024 + lo) - 1032) * scale, ((1024 + hi) - 1032) * scale


def _simulate_kernel(x: torch.Tensor, packed: torch.Tensor, scales_t: torch.Tensor,
                     group_size: int) -> torch.Tensor:
    """Rebuild every mma.m16n8k16 the kernel issues from what each lane holds.

    Fragment layout (PTX ISA), lane = 4g + t:
      A reg0 (row g, L 2t,2t+1)  reg1 (row g+8, L 2t,2t+1)
        reg2 (row g, L 2t+8,+9)  reg3 (row g+8, L 2t+8,+9)
      B reg0 (L 2t,2t+1, col g)  reg1 (L 2t+8,+9, col g)
      C c0,c1 (row g, col 2t,2t+1)  c2,c3 (row g+8, col 2t,2t+1)
    """
    M, K = x.shape
    T, KB = packed.shape[:2]
    words = packed.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros(M, T * 8, dtype=torch.float64)
    for m0 in range(0, M, 16):
        xt = torch.zeros(16, K, dtype=torch.float64)
        xt[: min(16, M - m0)] = x[m0:m0 + 16].double()
        for tile in range(T):
            acc = torch.zeros(16, 8, dtype=torch.float64)
            for kb in range(KB):
                for s in range(8):
                    A = torch.zeros(16, 16, dtype=torch.float64)
                    B = torch.zeros(16, 8, dtype=torch.float64)
                    for lane in range(32):
                        g, t = divmod(lane, 4)
                        k = kb * 128 + 32 * t + 4 * s      # this lane's 4 k values: k .. k+3
                        A[g, 2 * t:2 * t + 2] = xt[g, k:k + 2]
                        A[g + 8, 2 * t:2 * t + 2] = xt[g + 8, k:k + 2]
                        A[g, 2 * t + 8:2 * t + 10] = xt[g, k + 2:k + 4]
                        A[g + 8, 2 * t + 8:2 * t + 10] = xt[g + 8, k + 2:k + 4]
                        word = int(words[tile, kb, lane, s // 2])
                        sc = float(scales_t[8 * tile + g, (kb * 128 + 32 * t) // group_size])
                        sh = 0 if s % 2 == 0 else 8
                        B[2 * t:2 * t + 2, g] = torch.tensor(_dequant_pair(word, sh, sc), dtype=torch.float64)
                        B[2 * t + 8:2 * t + 10, g] = torch.tensor(_dequant_pair(word, sh + 4, sc), dtype=torch.float64)
                    acc += A @ B
            rows = min(16, M - m0)
            out[m0:m0 + rows, 8 * tile:8 * tile + 8] = acc[:rows]
    return out


@pytest.mark.parametrize("group_size", [32, 128])
def test_simulated_tensor_core_fragments_compute_x_times_w(group_size):
    torch.manual_seed(0)
    K, N, M = 256, 16, 5
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8)
    scales = torch.rand(K // group_size, N, dtype=torch.float64) * 0.1 + 0.01
    x = torch.randn(M, K, dtype=torch.float64)
    w = (q.double() - 8) * scales.repeat_interleave(group_size, dim=0)
    got = _simulate_kernel(x, ck.pack(q), scales.t().contiguous(), group_size)
    assert torch.allclose(got, x @ w, rtol=1e-12, atol=1e-12)


def test_variant_choice():
    assert [ck.variant_for(m) for m in (1, 4, 5, 16, 17, 32, 33, 64, 256)] == [0, 0, 1, 1, 2, 2, 3, 3, 3]


def test_wk_choice_fits_every_layer():
    """choose_wk always returns an allowed WK, and wide layers get fewer warps per tile."""
    for shape in load_config()["layers"].values():
        for M in batch_sizes("full"):
            v = ck.variant_for(M)
            ok = ck.allowed_wk(M, shape["N"], v)
            assert ok and ck.choose_wk(M, shape["N"], v, 108) in ok
    assert ck.choose_wk(1, 28672, 0, 108) <= ck.choose_wk(1, 4096, 0, 108)


# --------------------------------------------------------------------- GPU

def _prepare(layer, group_size=G):
    shape = load_config()["layers"][layer]
    qw = random_quantized_weights(shape["K"], shape["N"], group_size, "symmetric", device="cuda")
    ck.prepare(qw.q, qw.scales, qw.zeros, group_size)
    return qw


def _assert_correct(K, Ms):
    w_ref = ck.reference_weights()
    for M in Ms:
        x = random_activations(M, K, device="cuda")
        out = ck.run(x)
        assert out.shape == (M, w_ref.shape[1]) and out.dtype == torch.float16
        result = check(out, x, w_ref, ck.COMPUTE_DTYPE)
        assert result.passed, f"M={M}: cuda v2 {result.impl} vs cuBLAS FP16 {result.baseline}"


@gpu
@pytest.mark.parametrize("layer", LAYERS)
def test_packed_weights_decode_exactly(layer):
    qw = _prepare(layer)
    assert torch.equal(ck.reference_weights(), qw.dequantize())


@gpu
@pytest.mark.parametrize("layer", LAYERS)
def test_cuda_kernel_v2_passes_correctness(layer):
    qw = _prepare(layer)
    _assert_correct(qw.q.shape[0], batch_sizes("full"))


@gpu
@pytest.mark.parametrize("group_size", group_sizes("full"))
def test_every_group_size(group_size):
    qw = _prepare("mlp_down", group_size)
    _assert_correct(qw.q.shape[0], [1, 16, 64])


@gpu
def test_batch_sizes_that_do_not_fill_a_tile():
    qw = _prepare("attn_qkv")
    _assert_correct(qw.q.shape[0], [3, 9, 17, 33, 100])


@gpu
@pytest.mark.parametrize("layer", ["attn_qkv", "mlp_down"])
def test_every_wk_of_every_variant(layer):
    """Every K split the kernel can be launched with gives a correct result."""
    qw = _prepare(layer)
    K, N = qw.q.shape
    w_ref = ck.reference_weights()
    try:
        for M in (1, 7, 20, 70):
            x = random_activations(M, K, device="cuda")
            for wk in ck.allowed_wk(M, N, ck.variant_for(M)):
                ck.WK_OVERRIDE = wk
                result = check(ck.run(x), x, w_ref, ck.COMPUTE_DTYPE)
                assert result.passed, f"M={M} WK={wk}: {result.impl} vs {result.baseline}"
    finally:
        ck.WK_OVERRIDE = None


@gpu
def test_asymmetric_is_refused():
    qw = random_quantized_weights(4 * 128, 64, G, "asymmetric", device="cuda")
    with pytest.raises(NotImplementedError):
        ck.prepare(qw.q, qw.scales, qw.zeros, G)
