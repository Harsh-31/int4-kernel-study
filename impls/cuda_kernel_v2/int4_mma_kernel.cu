// INT4 x FP16 matrix multiply in CUDA, version 2 (impls/cuda_kernel_v2).
//
//   out[m, n] = sum_k x[m, k] * w[k, n],     w[k, n] = (q[k, n] - 8) * s[k / G, n]
//
// Same math and the same answer as v1 (impls/cuda_kernel), built to run at
// memory speed instead of being held back by arithmetic.
//
// ------------------------------------------------------------ why v1 was slow
// v1 used ordinary CUDA cores in FP32. For every weight it ran an int -> float
// conversion, and for every (activation, output column) pair a half -> float
// conversion. On the A100 those conversions run at a quarter of normal speed,
// so v1 was limited by conversions, not by memory: going from 1 to 2 tokens
// almost doubled its time (mlp_up: 70.7 -> 126 us), while Marlin stayed at 50 us.
//
// ------------------------------------------------------------ what v2 changes
// 1. TENSOR CORES. The multiply is done with the A100's tensor-core
//    instruction mma.sync.m16n8k16: a 16 x 16 FP16 tile of x times a 16 x 8
//    FP16 tile of w, accumulated in FP32 (like cuBLAS). One instruction does
//    2048 multiply-adds, so the math costs almost nothing, even at 64+ tokens.
//    With fewer than 16 tokens the unused rows are zeros (wasted, but free).
//
// 2. CONVERSION-FREE UNPACKING (the "magic number" trick). The FP16 number
//    with bit pattern 0x6400 | q is exactly 1024 + q for q = 0..15, because at
//    1024 one step of FP16 is exactly 1. So one bitwise instruction
//        (word & 0x000F000F) | 0x64006400
//    turns two 4-bit values into two FP16 numbers (1024 + q), and one
//    half2 subtract of 1032 gives q - 8 exactly. Times the scale (one half2
//    multiply, rounded once) gives exactly fp16((q - 8) * s): the same FP16
//    weight cuBLAS FP16 would see. No int -> float conversion anywhere.
//
// 3. A WEIGHT LAYOUT MADE FOR THE TENSOR-CORE REGISTERS (built in prepare()).
//    Each lane's 16-byte load holds exactly the 32 weights its mma fragments
//    need, in the nibble order the trick above unpacks, and a warp's 32 loads
//    are one contiguous 512-byte block. Nothing is shuffled after loading.
//    The K order inside each 128-wide block is permuted the same way for x and
//    w (a dot product does not care about order), so each lane can also read
//    its activations with plain 16-byte loads.
//
// 4. MANY LOADS IN FLIGHT. Weights are read once and never reused, so they go
//    straight to registers with an L1-bypassing load, STAGES blocks ahead of
//    the math (a software pipeline). Memory stays busy while the tensor cores
//    work. Activations (small, read by every block) keep the L1 cache.
//
// 5. SPLIT-K INSIDE THE BLOCK. The 8 warps of a block take turns over the
//    128-wide K blocks (warp w gets blocks w, w + 8, ...), so even a short
//    layer gives every warp work, and neighbouring warps read neighbouring
//    memory. The 8 partial sums are added in shared memory in a fixed order
//    (deterministic), then written once as FP16. One kernel launch, no
//    workspace, no atomics.
//
// --------------------------------------------------------------- the layout
// Tile = 8 output columns x 128 values of k. Inside a tile, lane l of a warp
// (g = l / 4 = column within the tile, t = l % 4) owns column n = 8*tile + g and
// the 32 k values  k = 128*kb + 32*t + j, j = 0..31, as four 32-bit words
// (word i holds j = 8i .. 8i+7). Inside word i, nibble p holds
//     j = 8i + r  with  r = 0, 2, 4, 6, 1, 3, 5, 7   for p = 0..7,
// so that (word >> 4c) & 0x000F000F gives the pair (r = 2c, 2c + 1) for c = 0..3.
//
// mma.m16n8k16 fragments (PTX ISA, "Matrix Fragments for mma.m16n8k16"),
// for lane (g, t), with L = the 16 "logical" k positions of one mma:
//     A (x):  reg0 = (row g,   L 2t..2t+1)   reg1 = (row g+8, L 2t..2t+1)
//             reg2 = (row g,   L 2t+8..+9)   reg3 = (row g+8, L 2t+8..+9)
//     B (w):  reg0 = (L 2t..2t+1, col g)     reg1 = (L 2t+8..+9, col g)
//     C:      c0,c1 = (row g, col 2t..2t+1)  c2,c3 = (row g+8, col 2t..2t+1)
// We map mma step s (0..7 inside a 128 block) and logical L to the real k
//     k = 32*(L % 8 / 2) + 4*s + 2*(L / 8) + L % 2,
// a one-to-one map onto 0..127. So for lane t, step s uses k = 32t + 4s + 0..3:
// A's reg0/reg2 are x[row][32t + 4s + 0,1] and [+2,3]; B's reg0/reg1 are the
// same four k of column g. Both sides read the same lane-local 32 k values.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int WARP_SIZE = 32;
constexpr int WARPS = 8;              // warps per block, splitting K between them
constexpr int THREADS = WARPS * WARP_SIZE;
constexpr int KBLOCK = 128;           // k values per tile (32 per lane)

// ---------------------------------------------------------------- helpers

// 16-byte load that skips L1 (weights are read exactly once) and uses the
// read-only path. L1 stays free for the activations, which every block reuses.
__device__ __forceinline__ uint4 load_weights(const uint4* p) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t as_u32(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ half2 as_h2(uint32_t u) { return *reinterpret_cast<half2*>(&u); }

// Two 4-bit weights (bits 0-3 and 16-19 of v) -> half2 of (q - 8) * s, exact
// up to one FP16 rounding of the product (the same rounding cuBLAS's weight has).
__device__ __forceinline__ uint32_t dequant_pair(uint32_t v, half2 scale) {
    const half2 biased = as_h2((v & 0x000F000Fu) | 0x64006400u);   // (1024 + q0, 1024 + q1)
    const half2 q_minus_8 = __hsub2(biased, as_h2(0x64086408u));    // minus (1032, 1032): exact
    return as_u32(__hmul2(q_minus_8, scale));
}

// D = A x B + D on the tensor cores: 16 x 16 FP16 times 16 x 8 FP16, FP32 accumulate.
__device__ __forceinline__ void mma_16x8x16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                            uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ----------------------------------------------------------------- kernel
//
// Grid: x = row chunks of 16*M_TILES rows (fastest-varying, so the chunks that
// share weights run at the same time and the repeat reads hit L2),
//       y = column blocks of 8*NT columns.
// Template parameters (compile-time, so every array lives in registers):
//   M_TILES  16-row tiles per block (1, 2 or 4)
//   NT       8-column tiles per warp (1 or 2)
//   STAGES   K blocks each warp keeps in flight ahead of the math
template <int M_TILES, int NT, int STAGES>
__global__ void __launch_bounds__(THREADS, 2) int4_mma_kernel(
    const half* __restrict__ x,        // [M, K]
    const uint4* __restrict__ wq,      // [N/8, K/128, 32 lanes] 16-byte pieces
    const half* __restrict__ scales,   // [N, K/G]
    half* __restrict__ out,            // [M, N]
    int M, int N, int K, int group_size)
{
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int g = lane / 4;            // column inside an 8-column tile; row inside a 16-row tile
    const int t = lane % 4;            // which 32 of the 128 k values

    const int KB = K / KBLOCK;
    const int groups = K / group_size;
    const int m0 = blockIdx.x * (16 * M_TILES);
    const int tile0 = blockIdx.y * NT;                 // first 8-column tile of this block

    const uint4* wbase = wq + (size_t)tile0 * KB * WARP_SIZE + lane;
    const half* sbase = scales + (size_t)(8 * tile0 + g) * groups;

    // This warp's K blocks: kb = warp, warp + WARPS, ...  (n_my of them)
    const int n_my = (KB - warp + WARPS - 1) / WARPS;

    float acc[M_TILES][NT][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.f;

    // Register pipeline: slot st holds the weights + scales of one K block.
    uint4 wbuf[STAGES][NT];
    half sbuf[STAGES][NT];

    auto load_slot = [&](uint4 (&w)[NT], half (&s)[NT], int j) {
        if (j < n_my) {
            const int kb = warp + WARPS * j;
            const int grp = (kb * KBLOCK + 32 * t) / group_size;   // the lane's 32 k share one group
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w[nt] = load_weights(wbase + ((size_t)nt * KB + kb) * WARP_SIZE);
                s[nt] = __ldg(sbase + (size_t)nt * 8 * groups + grp);
            }
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES; ++st) load_slot(wbuf[st], sbuf[st], st);

    for (int j0 = 0; j0 < n_my; j0 += STAGES) {
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            const int j = j0 + st;
            if (j < n_my) {
                const int kb = warp + WARPS * j;
                const size_t kcol = (size_t)kb * KBLOCK + 32 * t;   // this lane's first k

                half2 s2[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) s2[nt] = __half2half2(sbuf[st][nt]);

                // Word i of the lane's 16 bytes covers mma steps 2i and 2i+1.
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    // Unpack this word's 8 weights for every column tile first
                    // (b[nt][0..1] = step 2i, b[nt][2..3] = step 2i+1) ...
                    uint32_t b[NT][4];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        // (a select, not a pointer cast: i is a constant after
                        // unrolling, so this stays in registers)
                        const uint4& wv = wbuf[st][nt];
                        const uint32_t word = i == 0 ? wv.x : i == 1 ? wv.y : i == 2 ? wv.z : wv.w;
                        b[nt][0] = dequant_pair(word, s2[nt]);         // step 2i,   k +0,+1
                        b[nt][1] = dequant_pair(word >> 4, s2[nt]);    // step 2i,   k +2,+3
                        b[nt][2] = dequant_pair(word >> 8, s2[nt]);    // step 2i+1, k +0,+1
                        b[nt][3] = dequant_pair(word >> 12, s2[nt]);   // step 2i+1, k +2,+3
                    }
                    // ... then one 16-row tile of activations at a time (so only
                    // 8 activation registers are live, not 8 per tile): rows g and
                    // g+8, 8 k values (16 bytes) from kcol + 8i. Rows past M are zeros.
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 a[2];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int row = m0 + 16 * mt + g + 8 * h;
                            a[h] = row < M
                                ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * K + kcol + 8 * i))
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            mma_16x8x16(acc[mt][nt], a[0].x, a[1].x, a[0].y, a[1].y, b[nt][0], b[nt][1]);
                            mma_16x8x16(acc[mt][nt], a[0].z, a[1].z, a[0].w, a[1].w, b[nt][2], b[nt][3]);
                        }
                    }
                }
            }
            // Refill this slot with the block STAGES ahead.
            load_slot(wbuf[st], sbuf[st], j + STAGES);
        }
    }

    // ---- add the 8 warps' partial sums (fixed order) and write FP16
    constexpr int ROWS = 16 * M_TILES, COLS = 8 * NT;
    __shared__ float red[WARPS][ROWS][COLS];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int r = 16 * mt + g, c = 8 * nt + 2 * t;
            red[warp][r][c] = acc[mt][nt][0];
            red[warp][r][c + 1] = acc[mt][nt][1];
            red[warp][r + 8][c] = acc[mt][nt][2];
            red[warp][r + 8][c + 1] = acc[mt][nt][3];
        }
    __syncthreads();

    const int rows_here = min(ROWS, M - m0);
    for (int idx = threadIdx.x; idx < rows_here * COLS; idx += THREADS) {
        const int r = idx / COLS, c = idx % COLS;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += red[w][r][c];
        out[(size_t)(m0 + r) * N + 8 * tile0 + c] = __float2half_rn(sum);
    }
}

// ------------------------------------------------------------------ launch

template <int M_TILES, int NT, int STAGES>
static void launch(const torch::Tensor& x, const torch::Tensor& wq, const torch::Tensor& scales,
                   torch::Tensor& out, int N, int group_size) {
    const int M = x.size(0), K = x.size(1);
    const dim3 grid((M + 16 * M_TILES - 1) / (16 * M_TILES), N / (8 * NT));
    int4_mma_kernel<M_TILES, NT, STAGES><<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const uint4*>(wq.data_ptr<int32_t>()),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        M, N, K, group_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Python entry point:
//   int4_matmul(x [M, K] fp16, wq [N/8, K/128, 32, 4] int32, scales [N, K/G] fp16, G, variant)
// variant picks the tile shape (chosen in __init__.py from M; see the table there).
torch::Tensor int4_matmul(torch::Tensor x, torch::Tensor wq, torch::Tensor scales,
                          int64_t group_size, int64_t variant) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous(),
                "x must be a contiguous 2-D FP16 CUDA tensor");
    TORCH_CHECK(wq.is_cuda() && wq.scalar_type() == at::kInt && wq.is_contiguous() && wq.dim() == 4,
                "wq must be a contiguous [N/8, K/128, 32, 4] int32 CUDA tensor");
    TORCH_CHECK(scales.is_cuda() && scales.scalar_type() == at::kHalf && scales.is_contiguous(),
                "scales must be a contiguous FP16 CUDA tensor");
    const int64_t M = x.size(0), K = x.size(1), N = wq.size(0) * 8;
    TORCH_CHECK(K % KBLOCK == 0, "K must be a multiple of 128");
    TORCH_CHECK(N % 16 == 0, "N must be a multiple of 16");
    TORCH_CHECK(group_size % 32 == 0 && K % group_size == 0,
                "the group size must be a multiple of 32 and divide K");
    TORCH_CHECK(wq.size(1) == K / KBLOCK && wq.size(2) == 32 && wq.size(3) == 4, "wq shape does not match K");
    TORCH_CHECK(scales.size(0) == N && scales.size(1) == K / group_size, "scales must be [N, K/G]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(wq.data_ptr()) % 16 == 0,
                "x and wq must be 16-byte aligned");

    auto out = torch::empty({M, N}, x.options());
    if (M == 0) return out;
    const int n = (int)N, gs = (int)group_size;
    switch (variant) {
        case 0: launch<1, 1, 4>(x, wq, scales, out, n, gs); break;   // M <= 4
        case 1: launch<1, 2, 4>(x, wq, scales, out, n, gs); break;   // M <= 16
        case 2: launch<2, 2, 2>(x, wq, scales, out, n, gs); break;   // M <= 32
        case 3: launch<4, 1, 2>(x, wq, scales, out, n, gs); break;   // M > 32, 64-row chunks
        default: TORCH_CHECK(false, "unknown variant ", variant);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4_matmul", &int4_matmul,
          "INT4 x FP16 matmul on tensor cores (symmetric, FP32 accumulation)");
}
