// Twin GEMM kernels for the RTX 5070 (sm_120a) that differ in one GPU feature
// Vulkan does not expose. C[M,N] (f32) = A[M,K] * B[N,K]^T, F16 operands with
// K contiguous, F32 accumulation, mma.sync m16n8k16 everywhere. Shared tiles
// use the TMA 64-byte swizzle in every variant, so compute and shared-memory
// access are identical; only the feature under test changes.
//
//   twins M N K variant...   (prints one JSON line per variant)
//
// Variants (128x128 tiles on 256 threads unless noted):
//   sync        ordinary global loads into registers, stored to shared memory,
//               two stages: what a Vulkan shader can express
//   sync-d2     sync with two tiles in flight in registers
//   cpasync     cp.async (LDGSTS) ring of 3 stages
//   tma         TMA tensor loads with mbarriers, 3 stages, one issuing thread
//   tma-s2      tma with 2 stages
//   tma-mc      tma in a 2-CTA cluster; each CTA loads half of the shared A
//               tile and multicasts it to both CTAs
//   ws / ws-realloc
//               warp-specialized TMA kernel: one producer warpgroup, two
//               consumer warpgroups, 128x256 tile, 4 stages; ws-realloc adds
//               setmaxnreg (producer 40, consumers 232 registers)
//   tma-256     non-specialized TMA kernel with the same 128x256 tile and 4
//               stages on 256 threads (no register limit from a producer)
//   tma-256-s2, sync-256, sync-d2-256, cpasync-256
//               equal-tile controls at 128x256
//   tma-192, ws192, ws192-realloc
//               192x256 tiles, 3 stages; the specialized form needs register
//               reallocation to avoid spilling
//   cublas      cublasGemmEx reference
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                           \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));    \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

constexpr int BK = 32;  // halves per tile row: 64 bytes, the TMA 64B swizzle span

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Byte offset of 16-byte chunk `c` (0..3) of tile row `r` under the 64B swizzle.
__device__ __forceinline__ uint32_t swz(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// mbarrier and TMA helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(bar),
        "r"(parity)
        : "memory");
}
// The destination is .shared::cta. With the usual .shared::cluster form, ptxas
// for sm_120a guards every load with a call into a driver routine for the case
// where the address belongs to another CTA, and a kernel containing that call
// gets its setmaxnreg ignored ("C7506 ... ignored to maintain compatibility
// into 'extern' call").
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void tma_load_multicast(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar,
                                                   uint16_t mask) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, "
        "%3}], [%4], %5;\n" ::"r"(dst),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(bar), "h"(mask)
        : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}

// One warp's share of a BK step: MT m16 tiles by NT n8 tiles, starting at
// rows wm0 of the A tile and wn0 of the B tile.
template <int MT, int NT>
__device__ __forceinline__ void warp_mma(float (&acc)[MT][NT][4], uint32_t sA, uint32_t sB, int wm0, int wn0, int lane) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        uint32_t a[MT][4], b[NT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i)
            ldmatrix_x4(sA + swz(wm0 + i * 16 + (lane & 15), 2 * s + (lane >> 4)), a[i][0], a[i][1], a[i][2], a[i][3]);
#pragma unroll
        for (int j = 0; j < NT; j += 2)
            ldmatrix_x4(sB + swz(wn0 + j * 8 + (lane & 7) + ((lane >> 4) << 3), 2 * s + ((lane >> 3) & 1)), b[j][0],
                        b[j][1], b[j + 1][0], b[j + 1][1]);
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) mma16816(acc[i][j], a[i], b[j]);
    }
}

template <int MT, int NT>
__device__ __forceinline__ void store_acc(float* C, int N, int row0, int col0, float (&acc)[MT][NT][4], int lane) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            int r = row0 + i * 16 + (lane >> 2), c = col0 + j * 8 + 2 * (lane & 3);
            *reinterpret_cast<float2*>(&C[(size_t)r * N + c]) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(&C[(size_t)(r + 8) * N + c]) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
}

// Copy a ROWS x BK tile with T threads: cp.async, or through registers.
template <int ROWS, int T>
__device__ __forceinline__ void cp_async_tile(uint32_t s, const half* g, int ld, int tid) {
#pragma unroll
    for (int q = tid; q < ROWS * 4; q += T)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s + swz(q >> 2, q & 3)),
                     "l"(g + (size_t)(q >> 2) * ld + (q & 3) * 8));
}
template <int ROWS, int T>
struct RegTile {
    uint4 v[ROWS * 4 / T];
    __device__ __forceinline__ void load(const half* g, int ld, int tid) {
#pragma unroll
        for (int i = 0; i < ROWS * 4 / T; ++i) {
            int q = tid + i * T;
            v[i] = *reinterpret_cast<const uint4*>(g + (size_t)(q >> 2) * ld + (q & 3) * 8);
        }
    }
    __device__ __forceinline__ void store(uint32_t s, int tid) const {
#pragma unroll
        for (int i = 0; i < ROWS * 4 / T; ++i) {
            int q = tid + i * T;
            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(s + swz(q >> 2, q & 3)), "r"(v[i].x),
                         "r"(v[i].y), "r"(v[i].z), "r"(v[i].w));
        }
    }
};

enum Mode { SYNC, SYNC2, CPASYNC, TMA, TMA_MC };

// Non-specialized kernel: WGM x WGN warps, each computing (BM/WGM) x (BN/WGN).
template <int BM, int BN, int WGM, int WGN, int S, Mode MODE>
__global__ void __launch_bounds__(WGM* WGN * 32, 1)
    gemm(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB, const half* __restrict__ A,
         const half* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    constexpr int T = WGM * WGN * 32;
    constexpr int MT = BM / WGM / 16, NT = BN / WGN / 8;
    constexpr uint32_t STAGE = (BM + BN) * 64;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
    const uint32_t bars = base + S * STAGE;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int wm0 = (warp / WGN) * (BM / WGM), wn0 = (warp % WGN) * (BN / WGN);
    const int KT = K / BK;
    auto sA = [&](int s) { return base + s * STAGE; };
    auto sB = [&](int s) { return base + s * STAGE + BM * 64; };
    float acc[MT][NT][4] = {};

    if constexpr (MODE == SYNC) {
        static_assert(S == 2, "register prefetch uses two shared stages");
        // One tile in flight in registers.
        RegTile<BM, T> ra;
        RegTile<BN, T> rb;
        ra.load(A + (size_t)m0 * K, K, tid);
        rb.load(B + (size_t)n0 * K, K, tid);
        ra.store(sA(0), tid);
        rb.store(sB(0), tid);
        __syncthreads();
        for (int kt = 0; kt < KT; ++kt) {
            const bool next = kt + 1 < KT;
            if (next) {
                ra.load(A + (size_t)m0 * K + (kt + 1) * BK, K, tid);
                rb.load(B + (size_t)n0 * K + (kt + 1) * BK, K, tid);
            }
            warp_mma<MT, NT>(acc, sA(kt & 1), sB(kt & 1), wm0, wn0, lane);
            if (next) {
                ra.store(sA((kt + 1) & 1), tid);
                rb.store(sB((kt + 1) & 1), tid);
            }
            __syncthreads();
        }
    } else if constexpr (MODE == SYNC2) {
        // Two tiles in flight in registers: tile kt+2 is requested while tile
        // kt is multiplied, and stored to shared memory one iteration later.
        static_assert(S == 2, "register prefetch uses two shared stages");
        RegTile<BM, T> ra[2];
        RegTile<BN, T> rb[2];
        ra[0].load(A + (size_t)m0 * K, K, tid);
        rb[0].load(B + (size_t)n0 * K, K, tid);
        ra[0].store(sA(0), tid);
        rb[0].store(sB(0), tid);
        if (KT > 1) {
            ra[1].load(A + (size_t)m0 * K + BK, K, tid);
            rb[1].load(B + (size_t)n0 * K + BK, K, tid);
        }
        __syncthreads();
        auto step = [&](int kt, RegTile<BM, T>& fa, RegTile<BN, T>& fb, RegTile<BM, T>& na, RegTile<BN, T>& nb) {
            // fa/fb held tile kt (already stored) and receive tile kt+2;
            // na/nb hold tile kt+1.
            if (kt + 2 < KT) {
                fa.load(A + (size_t)m0 * K + (kt + 2) * BK, K, tid);
                fb.load(B + (size_t)n0 * K + (kt + 2) * BK, K, tid);
            }
            warp_mma<MT, NT>(acc, sA(kt & 1), sB(kt & 1), wm0, wn0, lane);
            if (kt + 1 < KT) {
                na.store(sA((kt + 1) & 1), tid);
                nb.store(sB((kt + 1) & 1), tid);
            }
            __syncthreads();
        };
        for (int kt = 0; kt < KT; kt += 2) {
            step(kt, ra[0], rb[0], ra[1], rb[1]);
            if (kt + 1 < KT) step(kt + 1, ra[1], rb[1], ra[0], rb[0]);
        }
    } else if constexpr (MODE == CPASYNC) {
        for (int t = 0; t < S - 1; ++t) {
            if (t < KT) {
                cp_async_tile<BM, T>(sA(t), A + (size_t)m0 * K + t * BK, K, tid);
                cp_async_tile<BN, T>(sB(t), B + (size_t)n0 * K + t * BK, K, tid);
            }
            asm volatile("cp.async.commit_group;\n");
        }
        for (int kt = 0; kt < KT; ++kt) {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
            __syncthreads();
            const int t = kt + S - 1;
            if (t < KT) {
                cp_async_tile<BM, T>(sA(t % S), A + (size_t)m0 * K + t * BK, K, tid);
                cp_async_tile<BN, T>(sB(t % S), B + (size_t)n0 * K + t * BK, K, tid);
            }
            asm volatile("cp.async.commit_group;\n");
            warp_mma<MT, NT>(acc, sA(kt % S), sB(kt % S), wm0, wn0, lane);
        }
    } else {
        // TMA, optionally sharing A across a cluster of two CTAs along N.
        const uint32_t rank = MODE == TMA_MC ? cluster_rank() : 0;
        if (tid == 0) {
            for (int s = 0; s < S; ++s) mbar_init(bars + 8 * s, 1);
            fence_barrier_init();
        }
        if constexpr (MODE == TMA_MC)
            cluster_sync();
        else
            __syncthreads();
        auto issue = [&](int t) {
            const int s = t % S;
            mbar_expect_tx(bars + 8 * s, STAGE);
            if constexpr (MODE == TMA_MC) {
                // This CTA's half of A lands in both CTAs at the same offset.
                tma_load_multicast(sA(s) + rank * (BM / 2) * 64, &tA, t * BK, m0 + rank * (BM / 2), bars + 8 * s, 0x3);
            } else {
                tma_load(sA(s), &tA, t * BK, m0, bars + 8 * s);
            }
            tma_load(sB(s), &tB, t * BK, n0, bars + 8 * s);
        };
        if (tid == 0)
            for (int t = 0; t < S - 1 && t < KT; ++t) issue(t);
        for (int kt = 0; kt < KT; ++kt) {
            if (kt > 0) {
                // Everyone (in both CTAs, when multicasting) is done with the
                // stage that the next load overwrites.
                if constexpr (MODE == TMA_MC)
                    cluster_sync();
                else
                    __syncthreads();
            }
            if (tid == 0 && kt + S - 1 < KT) issue(kt + S - 1);
            mbar_wait(bars + 8 * (kt % S), (kt / S) & 1);
            warp_mma<MT, NT>(acc, sA(kt % S), sB(kt % S), wm0, wn0, lane);
        }
        if constexpr (MODE == TMA_MC) cluster_sync();
    }
    store_acc<MT, NT>(C, N, m0 + wm0, n0 + wn0, acc, lane);
}

// Warp-specialized TMA kernel: warpgroup 0 produces, warpgroups 1-2 consume
// a BM x BN tile as 2 x 4 warps. REALLOC moves registers from the producer to
// the consumers with setmaxnreg; without it every thread is capped at 168.
template <int BM, int BN, int S, bool REALLOC>
__global__ void __launch_bounds__(384, 1)
    gemm_ws(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB, float* __restrict__ C, int M,
            int N, int K) {
    constexpr int MT = BM / 2 / 16, NT = BN / 4 / 8;
    constexpr uint32_t STAGE = (BM + BN) * 64;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
    const uint32_t full = base + S * STAGE, empty = full + 8 * S;
    const int tid = threadIdx.x, lane = tid & 31;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int KT = K / BK;
    if (tid == 0) {
        for (int s = 0; s < S; ++s) {
            mbar_init(full + 8 * s, 1);
            mbar_init(empty + 8 * s, 8);
        }
        fence_barrier_init();
    }
    __syncthreads();
    // Warpgroup index made visibly uniform, as CUTLASS does for setmaxnreg.
    const int wg = __shfl_sync(0xffffffff, tid / 128, 0);
    if (wg == 0) {
        if constexpr (REALLOC) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        if (tid == 0)
            for (int kt = 0; kt < KT; ++kt) {
                const int s = kt % S;
                if (kt >= S) mbar_wait(empty + 8 * s, ((kt / S) - 1) & 1);
                mbar_expect_tx(full + 8 * s, STAGE);
                tma_load(base + s * STAGE, &tA, kt * BK, m0, full + 8 * s);
                tma_load(base + s * STAGE + BM * 64, &tB, kt * BK, n0, full + 8 * s);
            }
    } else {
        if constexpr (REALLOC) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        const int cw = (tid - 128) >> 5;
        const int wm0 = (cw / 4) * (BM / 2), wn0 = (cw % 4) * (BN / 4);
        float acc[MT][NT][4] = {};
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % S;
            mbar_wait(full + 8 * s, (kt / S) & 1);
            warp_mma<MT, NT>(acc, base + s * STAGE, base + s * STAGE + BM * 64, wm0, wn0, lane);
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + 8 * s);
        }
        store_acc<MT, NT>(C, N, m0 + wm0, n0 + wn0, acc, lane);
    }
}

static CUtensorMap make_map(const half* ptr, int rows, int K, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {BK, (cuuint32_t)box_rows};
    cuuint32_t es[2] = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)ptr, dims, strides, box, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)r);
        exit(1);
    }
    return m;
}

struct Variant {
    std::string name;
    const void* func;  // for attributes
    int smem, threads, bm, bn;
    std::function<void(dim3, int)> launch;
};

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: twins M N K variant...\n");
        return 1;
    }
    const int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    CK(cudaFree(0));
    std::vector<half> hA((size_t)M * K), hB((size_t)N * K);
    uint64_t state = 7;
    auto rnd = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (float)((state >> 40) & 0xFFFFFF) / (float)(1 << 24) * 2.f - 1.f;
    };
    for (auto& x : hA) x = __float2half(rnd());
    for (auto& x : hB) x = __float2half(rnd());
    half *A, *B;
    float *C, *R;
    CK(cudaMalloc(&A, hA.size() * 2));
    CK(cudaMalloc(&B, hB.size() * 2));
    CK(cudaMalloc(&C, (size_t)M * N * 4));
    CK(cudaMalloc(&R, (size_t)M * N * 4));
    CK(cudaMemcpy(A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
    const CUtensorMap mA128 = make_map(A, M, K, 128), mA64 = make_map(A, M, K, 64), mA192 = make_map(A, M, K, 192),
                      mB128 = make_map(B, N, K, 128), mB256 = make_map(B, N, K, 256);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float one = 1.f, zero = 0.f;
    auto cublas = [&](float* out) {
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, K, A, CUDA_R_16F, K, &zero, out,
                     CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    cublas(R);
    CK(cudaDeviceSynchronize());
    std::vector<float> ref((size_t)M * N);
    CK(cudaMemcpy(ref.data(), R, ref.size() * 4, cudaMemcpyDeviceToHost));
    float ref_max = 0;
    for (float x : ref) ref_max = std::max(ref_max, std::fabs(x));

    auto smem = [](int bm, int bn, int s) { return s * (bm + bn) * 64 + 1024 + 16 * s + 64; };
    std::vector<Variant> all = {
        {"sync", (const void*)gemm<128, 128, 2, 4, 2, SYNC>, smem(128, 128, 2), 256, 128, 128,
         [&](dim3 g, int sm) { gemm<128, 128, 2, 4, 2, SYNC><<<g, 256, sm>>>(mA128, mB128, A, B, C, M, N, K); }},
        {"sync-d2", (const void*)gemm<128, 128, 2, 4, 2, SYNC2>, smem(128, 128, 2), 256, 128, 128,
         [&](dim3 g, int sm) { gemm<128, 128, 2, 4, 2, SYNC2><<<g, 256, sm>>>(mA128, mB128, A, B, C, M, N, K); }},
        {"tma-192", (const void*)gemm<192, 256, 2, 4, 3, TMA>, smem(192, 256, 3), 256, 192, 256,
         [&](dim3 g, int sm) { gemm<192, 256, 2, 4, 3, TMA><<<g, 256, sm>>>(mA192, mB256, A, B, C, M, N, K); }},
        {"ws192", (const void*)gemm_ws<192, 256, 3, false>, smem(192, 256, 3), 384, 192, 256,
         [&](dim3 g, int sm) { gemm_ws<192, 256, 3, false><<<g, 384, sm>>>(mA192, mB256, C, M, N, K); }},
        {"ws192-realloc", (const void*)gemm_ws<192, 256, 3, true>, smem(192, 256, 3), 384, 192, 256,
         [&](dim3 g, int sm) { gemm_ws<192, 256, 3, true><<<g, 384, sm>>>(mA192, mB256, C, M, N, K); }},
        {"cpasync", (const void*)gemm<128, 128, 2, 4, 3, CPASYNC>, smem(128, 128, 3), 256, 128, 128,
         [&](dim3 g, int sm) { gemm<128, 128, 2, 4, 3, CPASYNC><<<g, 256, sm>>>(mA128, mB128, A, B, C, M, N, K); }},
        {"tma", (const void*)gemm<128, 128, 2, 4, 3, TMA>, smem(128, 128, 3), 256, 128, 128,
         [&](dim3 g, int sm) { gemm<128, 128, 2, 4, 3, TMA><<<g, 256, sm>>>(mA128, mB128, A, B, C, M, N, K); }},
        {"tma-mc", (const void*)gemm<128, 128, 2, 4, 3, TMA_MC>, smem(128, 128, 3), 256, 128, 128,
         [&](dim3 g, int sm) {
             cudaLaunchConfig_t cfg = {};
             cfg.gridDim = g;
             cfg.blockDim = dim3(256);
             cfg.dynamicSmemBytes = sm;
             cudaLaunchAttribute attr[1];
             attr[0].id = cudaLaunchAttributeClusterDimension;
             attr[0].val.clusterDim.x = 2;
             attr[0].val.clusterDim.y = 1;
             attr[0].val.clusterDim.z = 1;
             cfg.attrs = attr;
             cfg.numAttrs = 1;
             CK(cudaLaunchKernelEx(&cfg, gemm<128, 128, 2, 4, 3, TMA_MC>, mA64, mB128, (const half*)A, (const half*)B, C,
                                   M, N, K));
         }},
        {"tma-256", (const void*)gemm<128, 256, 2, 4, 4, TMA>, smem(128, 256, 4), 256, 128, 256,
         [&](dim3 g, int sm) { gemm<128, 256, 2, 4, 4, TMA><<<g, 256, sm>>>(mA128, mB256, A, B, C, M, N, K); }},
        {"tma-256-s2", (const void*)gemm<128, 256, 2, 4, 2, TMA>, smem(128, 256, 2), 256, 128, 256,
         [&](dim3 g, int sm) { gemm<128, 256, 2, 4, 2, TMA><<<g, 256, sm>>>(mA128, mB256, A, B, C, M, N, K); }},
        {"sync-256", (const void*)gemm<128, 256, 2, 4, 2, SYNC>, smem(128, 256, 2), 256, 128, 256,
         [&](dim3 g, int sm) { gemm<128, 256, 2, 4, 2, SYNC><<<g, 256, sm>>>(mA128, mB256, A, B, C, M, N, K); }},
        {"sync-d2-256", (const void*)gemm<128, 256, 2, 4, 2, SYNC2>, smem(128, 256, 2), 256, 128, 256,
         [&](dim3 g, int sm) { gemm<128, 256, 2, 4, 2, SYNC2><<<g, 256, sm>>>(mA128, mB256, A, B, C, M, N, K); }},
        {"cpasync-256", (const void*)gemm<128, 256, 2, 4, 4, CPASYNC>, smem(128, 256, 4), 256, 128, 256,
         [&](dim3 g, int sm) { gemm<128, 256, 2, 4, 4, CPASYNC><<<g, 256, sm>>>(mA128, mB256, A, B, C, M, N, K); }},
        {"tma-s2", (const void*)gemm<128, 128, 2, 4, 2, TMA>, smem(128, 128, 2), 256, 128, 128,
         [&](dim3 g, int sm) { gemm<128, 128, 2, 4, 2, TMA><<<g, 256, sm>>>(mA128, mB128, A, B, C, M, N, K); }},
        {"ws", (const void*)gemm_ws<128, 256, 4, false>, smem(128, 256, 4), 384, 128, 256,
         [&](dim3 g, int sm) { gemm_ws<128, 256, 4, false><<<g, 384, sm>>>(mA128, mB256, C, M, N, K); }},
        {"ws-realloc", (const void*)gemm_ws<128, 256, 4, true>, smem(128, 256, 4), 384, 128, 256,
         [&](dim3 g, int sm) { gemm_ws<128, 256, 4, true><<<g, 384, sm>>>(mA128, mB256, C, M, N, K); }},
        {"cublas", nullptr, 0, 0, 0, 0, [&](dim3, int) { cublas(C); }},
    };

    for (int a = 4; a < argc; ++a) {
        auto it = std::find_if(all.begin(), all.end(), [&](const Variant& v) { return v.name == argv[a]; });
        if (it == all.end()) {
            fprintf(stderr, "unknown variant %s\n", argv[a]);
            return 1;
        }
        Variant& v = *it;
        int regs = 0, local = 0;
        dim3 grid(1);
        if (v.func) {
            CK(cudaFuncSetAttribute(v.func, cudaFuncAttributeMaxDynamicSharedMemorySize, v.smem));
            cudaFuncAttributes fa;
            CK(cudaFuncGetAttributes(&fa, v.func));
            regs = fa.numRegs;
            local = (int)fa.localSizeBytes;
            if (M % v.bm || N % v.bn) {
                printf("{\"variant\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"skipped\":\"tile does not divide\"}\n",
                       v.name.c_str(), M, N, K);
                continue;
            }
            grid = dim3(N / v.bn, M / v.bm);
        }
        CK(cudaMemset(C, 0xFF, (size_t)M * N * 4));
        v.launch(grid, v.smem);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<float> out((size_t)M * N);
        CK(cudaMemcpy(out.data(), C, out.size() * 4, cudaMemcpyDeviceToHost));
        float err = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            float d = std::fabs(out[i] - ref[i]);
            err = std::isnan(d) ? INFINITY : std::max(err, d);
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        // A variant slower than 5 ms per launch (emulated features) gets three
        // single-launch samples instead of the usual protocol.
        float probe_ms;
        cudaEventRecord(e0);
        v.launch(grid, v.smem);
        cudaEventRecord(e1);
        CK(cudaEventSynchronize(e1));
        cudaEventElapsedTime(&probe_ms, e0, e1);
        const bool slow = probe_ms > 5.f;
        const int REPS = slow ? 1 : 30;
        const size_t want = slow ? 3 : 30;
        const double warm = slow ? 0.0 : 1.0;
        auto start = std::chrono::steady_clock::now();
        std::vector<double> samples;
        while (samples.size() < want ||
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < warm) {
            cudaEventRecord(e0);
            for (int r = 0; r < REPS; ++r) v.launch(grid, v.smem);
            cudaEventRecord(e1);
            CK(cudaEventSynchronize(e1));
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= warm)
                samples.push_back(ms * 1e3 / REPS);
        }
        std::sort(samples.begin(), samples.end());
        const double us = samples[samples.size() / 2];
        printf("{\"variant\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"us\":%.3f,\"tflops\":%.2f,\"max_abs_err_rel\":%.3g,"
               "\"regs\":%d,\"local_bytes\":%d,\"smem\":%d,\"threads\":%d,\"samples\":%zu}\n",
               v.name.c_str(), M, N, K, us, 2.0 * M * N * K / us / 1e6, err / ref_max, regs, local, v.smem, v.threads,
               samples.size());
        fflush(stdout);
    }
    return 0;
}
