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
// 4. MANY LOADS IN FLIGHT, FOR LONG. Weights are read once and never reused,
//    so they go straight to registers with an L1-bypassing load, STAGES K
//    blocks ahead of the math (a software pipeline). Each warp streams a
//    long run of K blocks (first A100 run: blocks that read only 16 KB spent
//    most of their life waiting for the first bytes; see WK below).
//
// 5. FLEXIBLE SPLIT-K INSIDE THE BLOCK (template parameter WK). WK warps share
//    one column tile and take turns over its 128-wide K blocks (warp kw gets
//    kb = kw, kw + WK, ...); a block of 8 warps holds 8 / WK column tiles.
//    WK = 1: one warp streams a tile's whole K (long-lived, deep pipeline: best
//    for wide layers). WK = 8: all 8 warps split one tile's K (enough warps for
//    narrow layers). The host picks WK from the layer shape (see __init__.py).
//    The WK partial sums are added in shared memory in a fixed order
//    (deterministic), then written once as FP16. One launch, no atomics.
//
// 6. ACTIVATIONS THROUGH SHARED MEMORY FOR LARGER BATCHES (template XS).
//    With many rows, x is big and every column tile reads all of it. First
//    A100 run: at 64 tokens each warp read 16 KB of x per 512 B of weights from
//    cache, and that, not the weights, set the speed. With XS the block copies
//    each 128-wide K slice of x into shared memory ONCE (cp.async, double
//    buffered: the next slice is copied while the current one is used), and
//    all of the block's column tiles read it from there. The shared-memory row
//    is padded so the 8 rows a load instruction touches hit different banks.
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
//
// Shared-memory x slice (XS): row r of a 128-wide slice is stored as 16 chunks
// of 8 halves in the order q = 4*i + t (chunk q holds x[r][32t + 8i .. +7]),
// followed by 32 halves of padding (row = 160 halves = 320 bytes). A 16-byte
// read by lane (g, t) for word i hits bytes 320*g + 64*i + 16*t: the 8 lanes of
// one shared-memory phase land in 8 different 16-byte bank groups.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int WARP_SIZE = 32;
constexpr int WARPS = 8;              // warps per block
constexpr int THREADS = WARPS * WARP_SIZE;
constexpr int KBLOCK = 128;           // k values per tile (32 per lane)
constexpr int XS_ROW = 160;           // halves per shared-memory x row (128 + 32 padding)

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

// Asynchronous 16-byte copy global -> shared (cp.async, sm_80+). src_bytes = 0
// copies nothing and writes 16 zero bytes (used for rows past M).
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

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

template <int M_TILES, int NT, int WK, bool XS>
constexpr int smem_bytes() {
    constexpr int red = WARPS * 16 * M_TILES * 8 * NT * 4;               // partial sums (FP32)
    constexpr int xs = XS ? 2 * WK * 16 * M_TILES * XS_ROW * 2 : 0;    // 2 x slices (FP16)
    return red > xs ? red : xs;
}

// ----------------------------------------------------------------- kernel
//
// Grid: x = row chunks of 16*M_TILES rows (fastest-varying, so the chunks that
// share weights run at the same time and the repeat reads hit L2),
//       y = column blocks of (8 / WK) * 8 * NT columns.
// Template parameters (compile-time, so every array lives in registers):
//   M_TILES  16-row tiles per block (1, 2 or 4)
//   NT       8-column tiles per warp (1 or 2)
//   STAGES   K blocks each warp keeps in flight ahead of the math
//   WK       warps sharing one column tile (splitting its K): 1, 2, 4 or 8
//   XS       stage x through shared memory (larger batches)
template <int M_TILES, int NT, int STAGES, int WK, bool XS>
__global__ void __launch_bounds__(THREADS, 2) int4_mma_kernel(
    const half* __restrict__ x,        // [M, K]
    const uint4* __restrict__ wq,      // [N/8, K/128, 32 lanes] 16-byte pieces
    const half* __restrict__ scales,   // [N, K/G]
    half* __restrict__ out,            // [M, N]
    int M, int N, int K, int group_size)
{
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int TG = WARPS / WK;                 // column-tile groups per block
    constexpr int ROWS = 16 * M_TILES;
    constexpr int XS_SLICE = WK * ROWS * XS_ROW;   // halves per x buffer

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int g = lane / 4;            // column inside an 8-column tile; row inside a 16-row tile
    const int t = lane % 4;            // which 32 of the 128 k values
    const int tg = warp / WK;          // this warp's column-tile group
    const int kw = warp % WK;          // this warp's share of K

    const int KB = K / KBLOCK;
    const int groups = K / group_size;
    const int m0 = blockIdx.x * ROWS;
    const int tile0 = (blockIdx.y * TG + tg) * NT;     // first 8-column tile of this warp

    const uint4* wbase = wq + (size_t)tile0 * KB * WARP_SIZE + lane;
    const half* sbase = scales + (size_t)(8 * tile0 + g) * groups;

    // This warp's K blocks: kb = kw, kw + WK, ...  (n_my of them). With XS every
    // warp runs the same number of steps (n_loop), because the block copies x
    // together and waits at barriers; extra steps only help copy.
    const int n_my = (KB - kw + WK - 1) / WK;
    const int n_loop = XS ? (KB + WK - 1) / WK : n_my;
    half* xs = reinterpret_cast<half*>(smem);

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
            const int kb = kw + WK * j;
            const int grp = (kb * KBLOCK + 32 * t) / group_size;   // the lane's 32 k share one group
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                w[nt] = load_weights(wbase + ((size_t)nt * KB + kb) * WARP_SIZE);
                s[nt] = __ldg(sbase + (size_t)nt * 8 * groups + grp);
            }
        }
    };

    // XS: the whole block copies step j's x slices (one per K share kw) into
    // buffer j % 2, asynchronously. Rows past M (and K blocks past the end) are zero.
    auto stage_x = [&](int j) {
        half* buf = xs + (j & 1) * XS_SLICE;
        for (int idx = threadIdx.x; idx < WK * ROWS * 16; idx += THREADS) {
            const int kwi = idx / (ROWS * 16), rem = idx % (ROWS * 16);
            const int row = rem / 16, q = rem % 16, i = q / 4, tt = q % 4;
            const int kb = kwi + WK * j, grow = m0 + row;
            const bool ok = kb < KB && grow < M;
            const half* src = ok ? x + (size_t)grow * K + (size_t)kb * KBLOCK + 32 * tt + 8 * i : x;
            cp_async16(buf + (kwi * ROWS + row) * XS_ROW + q * 8, src, ok ? 16 : 0);
        }
        cp_async_commit();
    };

#pragma unroll
    for (int st = 0; st < STAGES; ++st) load_slot(wbuf[st], sbuf[st], st);
    if constexpr (XS) stage_x(0);

    for (int j0 = 0; j0 < n_loop; j0 += STAGES) {
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            const int j = j0 + st;
            if constexpr (XS) {
                if (j < n_loop) {                       // same for every warp
                    if (j + 1 < n_loop) { stage_x(j + 1); cp_async_wait<1>(); }
                    else                 { cp_async_wait<0>(); }
                    __syncthreads();                    // slice j is in shared memory
                }
            }
            if (j < n_my) {
                const int kb = kw + WK * j;
                const size_t kcol = (size_t)kb * KBLOCK + 32 * t;   // this lane's first k
                const half* xsl = xs + (j & 1) * XS_SLICE + kw * ROWS * XS_ROW;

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
                    // ... then one 16-row tile of activations at a time: rows g
                    // and g+8, 8 k values (16 bytes) from kcol + 8i. Rows past M are zeros.
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 a[2];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int r = 16 * mt + g + 8 * h;
                            if constexpr (XS) {
                                a[h] = *reinterpret_cast<const uint4*>(xsl + r * XS_ROW + (4 * i + t) * 8);
                            } else {
                                a[h] = m0 + r < M
                                    ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + r) * K + kcol + 8 * i))
                                    : make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            mma_16x8x16(acc[mt][nt], a[0].x, a[1].x, a[0].y, a[1].y, b[nt][0], b[nt][1]);
                            mma_16x8x16(acc[mt][nt], a[0].z, a[1].z, a[0].w, a[1].w, b[nt][2], b[nt][3]);
                        }
                    }
                }
            }
            if constexpr (XS) {
                if (j < n_loop) __syncthreads();        // everyone is done with buffer j % 2
            }
            // Refill this slot with the K block STAGES ahead.
            load_slot(wbuf[st], sbuf[st], j + STAGES);
        }
    }

    // ---- add the WK partial sums of each column tile (fixed order) and write FP16
    constexpr int COLS = 8 * NT;                 // columns per warp
    constexpr int COLS_BLOCK = TG * COLS;        // columns per block
    __syncthreads();                             // (shared memory is reused below)
    float* red = reinterpret_cast<float*>(smem);   // [WARPS][ROWS][COLS]
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int r = 16 * mt + g, c = 8 * nt + 2 * t;
            float* base = red + (size_t)warp * ROWS * COLS;
            base[r * COLS + c] = acc[mt][nt][0];
            base[r * COLS + c + 1] = acc[mt][nt][1];
            base[(r + 8) * COLS + c] = acc[mt][nt][2];
            base[(r + 8) * COLS + c + 1] = acc[mt][nt][3];
        }
    __syncthreads();

    const int rows_here = min(ROWS, M - m0);
    for (int idx = threadIdx.x; idx < rows_here * COLS_BLOCK; idx += THREADS) {
        const int r = idx / COLS_BLOCK, c = idx % COLS_BLOCK;
        const int tgi = c / COLS, cl = c % COLS;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) sum += red[((size_t)(tgi * WK + k) * ROWS + r) * COLS + cl];
        out[(size_t)(m0 + r) * N + (size_t)blockIdx.y * COLS_BLOCK + c] = __float2half_rn(sum);
    }
}

// ------------------------------------------------------------------ launch

template <int M_TILES, int NT, int STAGES, int WK, bool XS>
static void launch(const torch::Tensor& x, const torch::Tensor& wq, const torch::Tensor& scales,
                   torch::Tensor& out, int N, int group_size) {
    const int M = x.size(0), K = x.size(1);
    constexpr int cols_block = (WARPS / WK) * 8 * NT;
    TORCH_CHECK(N % cols_block == 0, "N = ", N, " is not a multiple of ", cols_block,
                " (columns per block for this WK)");
    constexpr int smem = smem_bytes<M_TILES, NT, WK, XS>();
    TORCH_CHECK(smem <= 160 * 1024, "this variant with WK = ", WK, " needs ", smem,
                " bytes of shared memory; use a smaller WK");
    auto kernel = int4_mma_kernel<M_TILES, NT, STAGES, WK, XS>;
    if constexpr (smem > 48 * 1024) {
        // More than 48 KB of dynamic shared memory must be allowed explicitly (once).
        static bool attr_set = false;
        if (!attr_set) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            attr_set = true;
        }
    }
    const dim3 grid((M + 16 * M_TILES - 1) / (16 * M_TILES), N / cols_block);
    kernel<<<grid, THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const uint4*>(wq.data_ptr<int32_t>()),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        M, N, K, group_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int M_TILES, int NT, int STAGES, bool XS>
static void launch_wk(int wk, const torch::Tensor& x, const torch::Tensor& wq,
                      const torch::Tensor& scales, torch::Tensor& out, int N, int gs) {
    switch (wk) {
        case 1: launch<M_TILES, NT, STAGES, 1, XS>(x, wq, scales, out, N, gs); break;
        case 2: launch<M_TILES, NT, STAGES, 2, XS>(x, wq, scales, out, N, gs); break;
        case 4: launch<M_TILES, NT, STAGES, 4, XS>(x, wq, scales, out, N, gs); break;
        case 8: launch<M_TILES, NT, STAGES, 8, XS>(x, wq, scales, out, N, gs); break;
        default: TORCH_CHECK(false, "wk must be 1, 2, 4 or 8, got ", wk);
    }
}

// Python entry point:
//   int4_matmul(x [M, K] fp16, wq [N/8, K/128, 32, 4] int32, scales [N, K/G] fp16, G, variant, wk)
// variant picks the tile shape and wk the K split (both chosen in __init__.py).
torch::Tensor int4_matmul(torch::Tensor x, torch::Tensor wq, torch::Tensor scales,
                          int64_t group_size, int64_t variant, int64_t wk) {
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
    const int n = (int)N, gs = (int)group_size, w = (int)wk;
    switch (variant) {
        case 0: launch_wk<1, 1, 8, false>(w, x, wq, scales, out, n, gs); break;   // M <= 4
        case 1: launch_wk<1, 2, 4, false>(w, x, wq, scales, out, n, gs); break;   // M <= 16
        case 2: launch_wk<2, 2, 4, true>(w, x, wq, scales, out, n, gs); break;    // M <= 32
        case 3: launch_wk<4, 2, 2, true>(w, x, wq, scales, out, n, gs); break;    // M > 32, 64-row chunks
        default: TORCH_CHECK(false, "unknown variant ", variant);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4_matmul", &int4_matmul,
          "INT4 x FP16 matmul on tensor cores (symmetric, FP32 accumulation)");
}
