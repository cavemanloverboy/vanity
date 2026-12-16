#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "vanity_keypair.h"
#include "base58.h"
#include "sha256.h"
#include "ed25519/fe8.cuh"

__device__ static int kp_done = 0;
__device__ static unsigned long long kp_count = 0;

#ifndef KP_MAX_THREADS
#define KP_MAX_THREADS 256
#endif
#ifndef KP_MIN_BLOCKS
#define KP_MIN_BLOCKS 2
#endif
#ifndef KP_BATCH
#define KP_BATCH 96
#endif

typedef struct __align__(16) {
    uint4 lo;
    uint4 hi;
} fe8_vec;

static __device__ __forceinline__ void fe8_store_v(fe8_vec *dst, const fe8 a)
{
    dst->lo = make_uint4(a[0], a[1], a[2], a[3]);
    dst->hi = make_uint4(a[4], a[5], a[6], a[7]);
}

static __device__ __forceinline__ void fe8_load_v(fe8 dst, const fe8_vec *src)
{
    uint4 v0 = src->lo;
    uint4 v1 = src->hi;
    dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
    dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
}

/* TU-local 40-byte SHA-256 bootstrap (host_seed[32] || idx_le[8]) -> 4 big-endian u64 words.
   Kept TU-local + noinline so __launch_bounds__ reg caps never collide with sha256.cu at nvlink. */
static __constant__ uint32_t KP_SHA256_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static __device__ __noinline__ void kp_sha256_40(
    const uint8_t host_seed[32], uint64_t idx, uint64_t out_be[4])
{
    uint32_t W[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        W[i] = ((uint32_t)host_seed[4 * i    ] << 24)
             | ((uint32_t)host_seed[4 * i + 1] << 16)
             | ((uint32_t)host_seed[4 * i + 2] <<  8)
             | ((uint32_t)host_seed[4 * i + 3]      );
    }
    W[8]  = __byte_perm((uint32_t)idx, 0, 0x0123);
    W[9]  = __byte_perm((uint32_t)(idx >> 32), 0, 0x0123);
    W[10] = 0x80000000U;
    W[11] = 0U; W[12] = 0U; W[13] = 0U; W[14] = 0U;
    W[15] = 320U; /* 40 bytes = 320 bits */

    uint32_t a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint32_t e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;

    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = W[i];
        } else {
            wi = SIG1(W[(i - 2) & 15]) + W[(i - 7) & 15] + SIG0(W[(i - 15) & 15]) + W[i & 15];
            W[i & 15] = wi;
        }
        uint32_t t1 = h + EP1(e) + CH(e, f, g) + KP_SHA256_K[i] + wi;
        uint32_t t2 = EP0(a) + MAJ(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    uint32_t s0 = a + 0x6a09e667U, s1 = b + 0xbb67ae85U;
    uint32_t s2 = c + 0x3c6ef372U, s3 = d + 0xa54ff53aU;
    uint32_t s4 = e + 0x510e527fU, s5 = f + 0x9b05688cU;
    uint32_t s6 = g + 0x1f83d9abU, s7 = h + 0x5be0cd19U;

    out_be[0] = ((uint64_t)s0 << 32) | (uint64_t)s1;
    out_be[1] = ((uint64_t)s2 << 32) | (uint64_t)s3;
    out_be[2] = ((uint64_t)s4 << 32) | (uint64_t)s5;
    out_be[3] = ((uint64_t)s6 << 32) | (uint64_t)s7;
}

static __device__ __forceinline__ void store_seed_be(uint8_t out[32], const uint64_t s[4])
{
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t v = s[i];
        out[8 * i + 0] = (uint8_t)(v >> 56);
        out[8 * i + 1] = (uint8_t)(v >> 48);
        out[8 * i + 2] = (uint8_t)(v >> 40);
        out[8 * i + 3] = (uint8_t)(v >> 32);
        out[8 * i + 4] = (uint8_t)(v >> 24);
        out[8 * i + 5] = (uint8_t)(v >> 16);
        out[8 * i + 6] = (uint8_t)(v >>  8);
        out[8 * i + 7] = (uint8_t)(v      );
    }
}

/* Cold verification path for SKIP_X=true: replay j steps from batch_start_seed
   to recover exact seed & X, compute sign_x = fe8_is_odd(A.X * zinv), then exact base58. */
template<bool MULTI>
static __device__ __noinline__ bool vanity_kp_verify_replay(
    const uint64_t batch_start_seed[4],
    int j,
    const uint32_t yc[8],
    const fe8 zinv,
    const ge8_comb_table *comb,
    const uint8_t *prefix, ulong prefix_len,
    const uint8_t *suffix, ulong suffix_len,
    uint8_t matched_seed_out[32])
{
    uint64_t cur[4] = {
        batch_start_seed[0], batch_start_seed[1],
        batch_start_seed[2], batch_start_seed[3]
    };
    uint64_t nxt[4];
    uint32_t scalar_le[8];
    for (int step = 0; step <= j; ++step) {
        sha512_32_fast(cur, scalar_le, nxt);
        if (step < j) {
            cur[0] = nxt[0]; cur[1] = nxt[1];
            cur[2] = nxt[2]; cur[3] = nxt[3];
        }
    }

    ge8_p3 A;
    ge8_scalarmult_base_comb(&A, scalar_le, comb);
    fe8 x;
    fe8_mul(x, A.X, zinv);
    uint32_t sign_x = fe8_is_odd(x);

    uint pubkey_words[8];
    #pragma unroll
    for (int k = 0; k < 7; ++k) pubkey_words[k] = __byte_perm(yc[k], 0, 0x0123);
    pubkey_words[7] = __byte_perm(yc[7] | (sign_x << 31), 0, 0x0123);

    bool hit = MULTI
        ? fd_base58_check_match_any_32_words(pubkey_words)
        : fd_base58_check_match_32_words(pubkey_words, prefix, prefix_len, suffix, suffix_len);
    if (hit) {
        store_seed_be(matched_seed_out, cur);
    }
    return hit;
}

/* Fallback verification path for SKIP_X=false (d_ff_mode == 0): X is already known,
   only replay sha512 to recover seed if base58 matches. */
template<bool MULTI>
static __device__ __noinline__ bool vanity_kp_verify_with_x(
    const uint64_t batch_start_seed[4],
    int j,
    const uint32_t yc[8],
    const fe8 x_proj,
    const fe8 zinv,
    const uint8_t *prefix, ulong prefix_len,
    const uint8_t *suffix, ulong suffix_len,
    uint8_t matched_seed_out[32])
{
    fe8 x;
    fe8_mul(x, x_proj, zinv);
    uint32_t sign_x = fe8_is_odd(x);

    uint pubkey_words[8];
    #pragma unroll
    for (int k = 0; k < 7; ++k) pubkey_words[k] = __byte_perm(yc[k], 0, 0x0123);
    pubkey_words[7] = __byte_perm(yc[7] | (sign_x << 31), 0, 0x0123);

    bool hit = MULTI
        ? fd_base58_check_match_any_32_words(pubkey_words)
        : fd_base58_check_match_32_words(pubkey_words, prefix, prefix_len, suffix, suffix_len);
    if (hit) {
        uint64_t cur[4] = {
            batch_start_seed[0], batch_start_seed[1],
            batch_start_seed[2], batch_start_seed[3]
        };
        uint64_t nxt[4];
        uint32_t dummy[8];
        for (int step = 0; step < j; ++step) {
            sha512_32_fast(cur, dummy, nxt);
            cur[0] = nxt[0]; cur[1] = nxt[1];
            cur[2] = nxt[2]; cur[3] = nxt[3];
        }
        store_seed_be(matched_seed_out, cur);
    }
    return hit;
}

template<bool MULTI, bool SKIP_X>
static __global__ void __launch_bounds__(KP_MAX_THREADS, KP_MIN_BLOCKS)
vanity_keypair_search(uint8_t *buffer, uint64_t stride, unsigned long long max_cycles,
                      const ge8_comb_table *comb);

/* Device-wide nanosecond clock. clock64() is per-SM and cannot be compared
   across the grid; %globaltimer is what makes a 2s slice mean 2s wall. */
static __device__ __forceinline__ unsigned long long kp_wall_ns()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* Launch exactly one resident wave: enough blocks to fill every SM, not
   enough to queue a second wave (which would multiply wall time). */
template <typename Kernel>
static int one_wave_blocks(Kernel kernel, int nthreads, int sms, const char *who)
{
    int bps = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, kernel, nthreads, 0);
    if (e != cudaSuccess || bps < 1) {
        fprintf(stderr, "%s: occupancy query failed (%s); using 1 block/SM\n",
                who, e != cudaSuccess ? cudaGetErrorString(e) : "0 blocks");
        bps = 1;
    }
    return bps * sms;
}

static int build_comb_or_die(ge8_comb_table **out, cudaStream_t stream, const char *who)
{
    cudaError_t err = cudaMalloc((void **)out, sizeof(ge8_comb_table));
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: cudaMalloc comb: %s\n", who, cudaGetErrorString(err));
        return -1;
    }
    ge8_niels *temporary;
    err = cudaMalloc((void **)&temporary, (size_t)COMB_TABLE_LEN * sizeof(ge8_niels));
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: cudaMalloc temporary comb: %s\n", who, cudaGetErrorString(err));
        cudaFree(*out);
        *out = NULL;
        return -1;
    }
    build_comb_table8<<<COMB_WINDOWS, 256, 0, stream>>>(temporary);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: build_comb_table8 launch: %s\n", who, cudaGetErrorString(err));
        cudaFree(temporary);
        cudaFree(*out);
        *out = NULL;
        return -1;
    }
    normalize_comb_table8<<<(COMB_TABLE_LEN + 127) / 128, 128, 0, stream>>>(temporary, *out);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: normalize_comb_table8 launch: %s\n", who, cudaGetErrorString(err));
        cudaFree(temporary);
        cudaFree(*out);
        *out = NULL;
        return -1;
    }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: build_comb_table8 sync: %s\n", who, cudaGetErrorString(err));
        cudaFree(temporary);
        cudaFree(*out);
        *out = NULL;
        return -1;
    }
    cudaFree(temporary);
    return 0;
}

// ─── persistent context ─────────────────────────────────────────────────────

typedef struct {
    int device_id;
    cudaStream_t stream;
    uint8_t *d_buffer;
    ge8_comb_table *d_comb;
    int num_blocks;
    int num_threads;
    unsigned long long target_cycles;
    uint64_t out_offset;
    int multi;
    int skip_x;
} GpuKeypairCtx;

extern "C" void* gpu_keypair_init(
    int id,
    uint8_t *patterns, uint64_t patterns_len,
    bool case_insensitive)
{
    cudaSetDevice(id);

    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_keypair_init(%d): cudaGetDeviceProperties: %s\n", id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    uint32_t n_pat = 0;
    if (patterns_len >= 4) memcpy(&n_pat, patterns, 4);
    int multi = n_pat > 1;
    if (multi)
        vanity_upload_pattern_table(patterns, patterns_len);
    vanity_upload_fast_filter(patterns, patterns_len, case_insensitive);

    uint32_t ff_mode = 0;
    cudaMemcpyFromSymbol(&ff_mode, d_ff_mode, sizeof(ff_mode));
    int skip_x = (ff_mode != 0) ? 1 : 0;

    int nthreads = KP_MAX_THREADS;
    int nblocks;
    if (multi) {
        nblocks = skip_x
            ? one_wave_blocks(vanity_keypair_search<true, true>, nthreads,
                              prop.multiProcessorCount, "gpu_keypair_init")
            : one_wave_blocks(vanity_keypair_search<true, false>, nthreads,
                              prop.multiProcessorCount, "gpu_keypair_init");
    } else {
        nblocks = skip_x
            ? one_wave_blocks(vanity_keypair_search<false, true>, nthreads,
                              prop.multiProcessorCount, "gpu_keypair_init")
            : one_wave_blocks(vanity_keypair_search<false, false>, nthreads,
                              prop.multiProcessorCount, "gpu_keypair_init");
    }

    GpuKeypairCtx *ctx = (GpuKeypairCtx *)malloc(sizeof(GpuKeypairCtx));
    ctx->device_id   = id;
    ctx->num_blocks  = nblocks;
    ctx->num_threads = nthreads;
    ctx->multi       = multi;
    ctx->skip_x      = skip_x;
    /* 2s wall-clock slice, timed with %globaltimer (nanoseconds). */
    ctx->target_cycles = 2000000000ULL;

    cudaStreamCreate(&ctx->stream);

    // Buffer: [seed:32] [pat_len:8] [patterns:N] [out:32]
    uint64_t buf_size = 32 + 8 + patterns_len + 32;
    ctx->out_offset = 32 + 8 + patterns_len;

    err = cudaMalloc((void**)&ctx->d_buffer, buf_size);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_keypair_init(%d): cudaMalloc: %s\n", id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    /* Canonical base58 match indices + LUT (same scheme as gpu_grind_init). */
    {
        static const char alphabet_normal[59] =
            "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        static const char alphabet_ci[59] =
            "123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";
        const char *alphabet = case_insensitive ? alphabet_ci : alphabet_normal;

        uint8_t host_match_lut[58];
        for (int i = 0; i < 58; ++i) {
            host_match_lut[i] = (uint8_t)i;
            for (int j = 0; j < i; ++j) {
                if (alphabet[j] == alphabet[i]) {
                    host_match_lut[i] = (uint8_t)j;
                    break;
                }
            }
        }

        cudaMemcpy(ctx->d_buffer + 32, &patterns_len, 8, cudaMemcpyHostToDevice);
        if (patterns_len > 0)
            cudaMemcpy(ctx->d_buffer + 40, patterns, patterns_len, cudaMemcpyHostToDevice);

        cudaMemcpyToSymbol(d_match_lut, host_match_lut, sizeof(host_match_lut));
    }

    if (build_comb_or_die(&ctx->d_comb, ctx->stream, "gpu_keypair_init") != 0) {
        exit(EXIT_FAILURE);
    }

    return (void *)ctx;
}

extern "C" void gpu_keypair_set_active_mask(void *opaque, unsigned long long mask)
{
    GpuKeypairCtx *ctx = (GpuKeypairCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpyToSymbol(d_active_mask, &mask, sizeof(mask));
}

extern "C" void gpu_keypair_launch(void *opaque, uint8_t *seed)
{
    GpuKeypairCtx *ctx = (GpuKeypairCtx *)opaque;
    cudaSetDevice(ctx->device_id);

    cudaMemcpy(ctx->d_buffer, seed, 32, cudaMemcpyHostToDevice);
    cudaMemset(ctx->d_buffer + ctx->out_offset, 0, 32);

    int zero = 0;
    unsigned long long zero_ull = 0;
    cudaMemcpyToSymbol(kp_done, &zero, sizeof(int));
    cudaMemcpyToSymbol(kp_count, &zero_ull, sizeof(unsigned long long));

    uint64_t total_threads = (uint64_t)ctx->num_blocks * ctx->num_threads;
    if (ctx->multi) {
        if (ctx->skip_x) {
            vanity_keypair_search<true, true><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, total_threads, ctx->target_cycles, ctx->d_comb);
        } else {
            vanity_keypair_search<true, false><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, total_threads, ctx->target_cycles, ctx->d_comb);
        }
    } else {
        if (ctx->skip_x) {
            vanity_keypair_search<false, true><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, total_threads, ctx->target_cycles, ctx->d_comb);
        } else {
            vanity_keypair_search<false, false><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, total_threads, ctx->target_cycles, ctx->d_comb);
        }
    }

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr,
                "gpu_keypair_launch: kernel launch failed: %s\n"
                "  if this is 'no kernel image is available', rebuild with your GPU's\n"
                "  compute capability, e.g. VANITY_CUDA_ARCH=86 for an RTX 3090.\n",
                cudaGetErrorString(launch_err));
        exit(EXIT_FAILURE);
    }
}

extern "C" int gpu_keypair_query(void *opaque)
{
    GpuKeypairCtx *ctx = (GpuKeypairCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    return cudaStreamQuery(ctx->stream) == cudaSuccess ? 1 : 0;
}

// out layout: [seed:32] [count:8]
extern "C" void gpu_keypair_read(void *opaque, uint8_t *out)
{
    GpuKeypairCtx *ctx = (GpuKeypairCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpy(out, ctx->d_buffer + ctx->out_offset, 32, cudaMemcpyDeviceToHost);
    cudaMemcpyFromSymbol(out + 32, kp_count, 8, 0, cudaMemcpyDeviceToHost);
}

extern "C" void gpu_keypair_destroy(void *opaque)
{
    GpuKeypairCtx *ctx = (GpuKeypairCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaStreamSynchronize(ctx->stream);
    cudaStreamDestroy(ctx->stream);
    cudaFree(ctx->d_comb);
    cudaFree(ctx->d_buffer);
    free(ctx);
}

// ─── kernel ─────────────────────────────────────────────────────────────────

template<bool MULTI, bool SKIP_X>
static __global__ void __launch_bounds__(KP_MAX_THREADS, KP_MIN_BLOCKS)
vanity_keypair_search(uint8_t *buffer, uint64_t stride, unsigned long long max_cycles,
                      const ge8_comb_table *comb)
{
    (void)stride;
    const uint8_t *host_seed = buffer;

    uint64_t pat_len;
    memcpy(&pat_len, buffer + 32, 8);
    const uint8_t *patterns = buffer + 40;
    uint8_t *out = buffer + 40 + pat_len;

    uint32_t n_pat = 0;
    memcpy(&n_pat, patterns, 4);
    const uint8_t *prefix = patterns;
    ulong prefix_len = 0;
    const uint8_t *suffix = patterns;
    ulong suffix_len = 0;
    if (!MULTI && n_pat == 1) {
        prefix_len = patterns[6];
        prefix = patterns + 7;
        suffix_len = patterns[7 + prefix_len];
        suffix = patterns + 8 + prefix_len;
    }

    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;

    uint64_t seed_be[4];
    kp_sha256_40(host_seed, idx, seed_be);

    fe8_vec Ys[KP_BATCH];
    fe8_vec Zs[KP_BATCH - 1];
    fe8_vec Ps[KP_BATCH - 1];
    fe8_vec Xs[SKIP_X ? 1 : KP_BATCH];

    unsigned long long start_ns = kp_wall_ns();
    uint64_t iter = 0;
    uint32_t watchdog = 1u;

    for (;;)
    {
        if (--watchdog == 0) {
            watchdog = 8u;
            if (__ldcg(&kp_done) != 0) {
                atomicAdd(&kp_count, iter);
                return;
            }
            if (kp_wall_ns() - start_ns >= max_cycles) {
                atomicAdd(&kp_count, iter);
                return;
            }
        }

        uint64_t batch_start_seed[4] = {
            seed_be[0], seed_be[1], seed_be[2], seed_be[3]
        };

        fe8 acc;
        for (int j = 0; j < KP_BATCH; ++j) {
            uint32_t scalar_le[8];
            uint64_t next_seed[4];
            sha512_32_fast(seed_be, scalar_le, next_seed);

            ge8_p3 A;
            ge8_scalarmult_base_comb(&A, scalar_le, comb);
            fe8_store_v(&Ys[j], A.Y);
            if (!SKIP_X) {
                fe8_store_v(&Xs[j], A.X);
            }
            if (j == 0) {
                fe8_copy(acc, A.Z);
            } else {
                fe8_store_v(&Zs[j - 1], A.Z);
                fe8_store_v(&Ps[j - 1], acc);
                fe8_mul(acc, acc, A.Z);
            }

            seed_be[0] = next_seed[0];
            seed_be[1] = next_seed[1];
            seed_be[2] = next_seed[2];
            seed_be[3] = next_seed[3];
        }

        fe8 inv_acc;
        fe8_invert(inv_acc, acc);

        int matched = -1;
        for (int j = KP_BATCH - 1; j >= 0; --j) {
            fe8 zinv;
            if (j > 0) {
                fe8 tmp;
                fe8_load_v(tmp, &Ps[j - 1]);
                fe8_mul(zinv, inv_acc, tmp);
                fe8_load_v(tmp, &Zs[j - 1]);
                fe8_mul(inv_acc, inv_acc, tmp);
            } else {
                fe8_copy(zinv, inv_acc);
            }

            fe8 y_proj, y_aff;
            fe8_load_v(y_proj, &Ys[j]);
            fe8_mul(y_aff, y_proj, zinv);

            uint32_t yc[8];
            fe8_canon(yc, y_aff);

            if (SKIP_X) {
                if (vanity_ff_maybe_match_yonly(yc)) {
                    uint8_t cand_seed[32];
                    if (vanity_kp_verify_replay<MULTI>(
                            batch_start_seed, j, yc, zinv, comb,
                            prefix, prefix_len, suffix, suffix_len, cand_seed))
                    {
                        if (atomicMax(&kp_done, 1) == 0) {
                            memcpy(out, cand_seed, 32);
                        }
                        matched = KP_BATCH - j;
                        break;
                    }
                }
            } else {
                fe8 x_proj;
                fe8_load_v(x_proj, &Xs[j]);
                uint8_t cand_seed[32];
                if (vanity_kp_verify_with_x<MULTI>(
                        batch_start_seed, j, yc, x_proj, zinv,
                        prefix, prefix_len, suffix, suffix_len, cand_seed))
                {
                    if (atomicMax(&kp_done, 1) == 0) {
                        memcpy(out, cand_seed, 32);
                    }
                    matched = KP_BATCH - j;
                    break;
                }
            }
        }

        if (matched >= 0) {
            atomicAdd(&kp_count, iter + (uint64_t)matched);
            return;
        }
        iter += (uint64_t)KP_BATCH;
    }
}

// ─── doppler ──────────────────────────────────────────────────────────────
//
// Shares this translation unit's ed25519 machinery (fe8/ge8/sha512). Matches a
// pubkey when at least dop_required of its four 8-byte segments are sign-
// extendable 32-bit values: low 4 bytes are an i32 and high 4 bytes are its
// sign extension (all 0x00 if bit 31 clear, all 0xFF if set). No base58.

__device__ static int dop_done = 0;
__device__ static unsigned long long dop_count = 0;
__device__ static uint32_t dop_required = 1;

static __global__ void __launch_bounds__(KP_MAX_THREADS, KP_MIN_BLOCKS)
vanity_doppler_search(uint8_t *buffer, uint64_t stride, unsigned long long max_cycles,
                      const ge8_comb_table *comb);

static __device__ __noinline__ bool vanity_dop_verify_replay(
    const uint64_t batch_start_seed[4],
    int j,
    const uint32_t yc[8],
    const fe8 zinv,
    const ge8_comb_table *comb,
    uint32_t base_matches,
    uint8_t matched_seed_out[32])
{
    uint64_t cur[4] = {
        batch_start_seed[0], batch_start_seed[1],
        batch_start_seed[2], batch_start_seed[3]
    };
    uint64_t nxt[4];
    uint32_t scalar_le[8];
    for (int step = 0; step <= j; ++step) {
        sha512_32_fast(cur, scalar_le, nxt);
        if (step < j) {
            cur[0] = nxt[0]; cur[1] = nxt[1];
            cur[2] = nxt[2]; cur[3] = nxt[3];
        }
    }

    uint32_t total = base_matches;
    if (total < dop_required) {
        ge8_p3 A;
        ge8_scalarmult_base_comb(&A, scalar_le, comb);
        fe8 x;
        fe8_mul(x, A.X, zinv);
        uint32_t sign_x = fe8_is_odd(x);
        uint32_t fill3 = (uint32_t)((int32_t)yc[6] >> 31);
        uint32_t y7_signed = yc[7] | (sign_x << 31);
        if (y7_signed == fill3) total++;
    }
    if (total >= dop_required) {
        store_seed_be(matched_seed_out, cur);
        return true;
    }
    return false;
}

typedef struct {
    int device_id;
    cudaStream_t stream;
    uint8_t *d_buffer;
    ge8_comb_table *d_comb;
    int num_blocks;
    int num_threads;
    unsigned long long target_cycles;
    uint64_t out_offset;
} GpuDopplerCtx;

extern "C" void* gpu_doppler_init(int id, uint32_t required_segments)
{
    cudaSetDevice(id);

    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_doppler_init(%d): cudaGetDeviceProperties: %s\n", id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    int nthreads = KP_MAX_THREADS;
    int nblocks = one_wave_blocks(vanity_doppler_search, nthreads,
                                  prop.multiProcessorCount, "gpu_doppler_init");

    GpuDopplerCtx *ctx = (GpuDopplerCtx *)malloc(sizeof(GpuDopplerCtx));
    ctx->device_id   = id;
    ctx->num_blocks  = nblocks;
    ctx->num_threads = nthreads;
    /* 2s wall-clock slice, timed with %globaltimer (nanoseconds). */
    ctx->target_cycles = 2000000000ULL;

    cudaStreamCreate(&ctx->stream);

    // Buffer: [seed:32] [out:32]
    uint64_t buf_size = 32 + 32;
    ctx->out_offset = 32;

    err = cudaMalloc((void**)&ctx->d_buffer, buf_size);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_doppler_init(%d): cudaMalloc: %s\n", id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    cudaMemcpyToSymbol(dop_required, &required_segments, sizeof(uint32_t), 0, cudaMemcpyHostToDevice);

    if (build_comb_or_die(&ctx->d_comb, ctx->stream, "gpu_doppler_init") != 0) {
        exit(EXIT_FAILURE);
    }

    return (void *)ctx;
}

extern "C" void gpu_doppler_launch(void *opaque, uint8_t *seed)
{
    GpuDopplerCtx *ctx = (GpuDopplerCtx *)opaque;
    cudaSetDevice(ctx->device_id);

    cudaMemcpy(ctx->d_buffer, seed, 32, cudaMemcpyHostToDevice);
    cudaMemset(ctx->d_buffer + ctx->out_offset, 0, 32);

    int zero = 0;
    unsigned long long zero_ull = 0;
    cudaMemcpyToSymbol(dop_done, &zero, sizeof(int));
    cudaMemcpyToSymbol(dop_count, &zero_ull, sizeof(unsigned long long));

    vanity_doppler_search<<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
        ctx->d_buffer,
        (uint64_t)ctx->num_blocks * ctx->num_threads,
        ctx->target_cycles,
        ctx->d_comb);

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr,
                "gpu_doppler_launch: kernel launch failed: %s\n"
                "  if this is 'no kernel image is available', rebuild with your GPU's\n"
                "  compute capability, e.g. VANITY_CUDA_ARCH=86 for an RTX 3090.\n",
                cudaGetErrorString(launch_err));
        exit(EXIT_FAILURE);
    }
}

extern "C" int gpu_doppler_query(void *opaque)
{
    GpuDopplerCtx *ctx = (GpuDopplerCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    return cudaStreamQuery(ctx->stream) == cudaSuccess ? 1 : 0;
}

// out layout: [seed:32] [count:8]
extern "C" void gpu_doppler_read(void *opaque, uint8_t *out)
{
    GpuDopplerCtx *ctx = (GpuDopplerCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpy(out, ctx->d_buffer + ctx->out_offset, 32, cudaMemcpyDeviceToHost);
    cudaMemcpyFromSymbol(out + 32, dop_count, 8, 0, cudaMemcpyDeviceToHost);
}

extern "C" void gpu_doppler_destroy(void *opaque)
{
    GpuDopplerCtx *ctx = (GpuDopplerCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaStreamSynchronize(ctx->stream);
    cudaStreamDestroy(ctx->stream);
    cudaFree(ctx->d_comb);
    cudaFree(ctx->d_buffer);
    free(ctx);
}

static __global__ void __launch_bounds__(KP_MAX_THREADS, KP_MIN_BLOCKS)
vanity_doppler_search(uint8_t *buffer, uint64_t stride, unsigned long long max_cycles,
                      const ge8_comb_table *comb)
{
    (void)stride;
    const uint8_t *host_seed = buffer;
    uint8_t *out = buffer + 32;

    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;

    uint64_t seed_be[4];
    kp_sha256_40(host_seed, idx, seed_be);

    fe8_vec Ys[KP_BATCH];
    fe8_vec Zs[KP_BATCH - 1];
    fe8_vec Ps[KP_BATCH - 1];

    unsigned long long start_ns = kp_wall_ns();
    uint64_t iter = 0;
    uint32_t watchdog = 1u;
    uint32_t req = dop_required;

    for (;;)
    {
        if (--watchdog == 0) {
            watchdog = 8u;
            if (__ldcg(&dop_done) != 0) {
                atomicAdd(&dop_count, iter);
                return;
            }
            if (kp_wall_ns() - start_ns >= max_cycles) {
                atomicAdd(&dop_count, iter);
                return;
            }
        }

        uint64_t batch_start_seed[4] = {
            seed_be[0], seed_be[1], seed_be[2], seed_be[3]
        };

        fe8 acc;
        for (int j = 0; j < KP_BATCH; ++j) {
            uint32_t scalar_le[8];
            uint64_t next_seed[4];
            sha512_32_fast(seed_be, scalar_le, next_seed);

            ge8_p3 A;
            ge8_scalarmult_base_comb(&A, scalar_le, comb);
            fe8_store_v(&Ys[j], A.Y);
            if (j == 0) {
                fe8_copy(acc, A.Z);
            } else {
                fe8_store_v(&Zs[j - 1], A.Z);
                fe8_store_v(&Ps[j - 1], acc);
                fe8_mul(acc, acc, A.Z);
            }

            seed_be[0] = next_seed[0];
            seed_be[1] = next_seed[1];
            seed_be[2] = next_seed[2];
            seed_be[3] = next_seed[3];
        }

        fe8 inv_acc;
        fe8_invert(inv_acc, acc);

        int matched = -1;
        for (int j = KP_BATCH - 1; j >= 0; --j) {
            fe8 zinv;
            if (j > 0) {
                fe8 tmp;
                fe8_load_v(tmp, &Ps[j - 1]);
                fe8_mul(zinv, inv_acc, tmp);
                fe8_load_v(tmp, &Zs[j - 1]);
                fe8_mul(inv_acc, inv_acc, tmp);
            } else {
                fe8_copy(zinv, inv_acc);
            }

            fe8 y_proj, y_aff;
            fe8_load_v(y_proj, &Ys[j]);
            fe8_mul(y_aff, y_proj, zinv);

            uint32_t yc[8];
            fe8_canon(yc, y_aff);

            uint32_t m = 0U;
            if (yc[1] == (uint32_t)((int32_t)yc[0] >> 31)) m++;
            if (yc[3] == (uint32_t)((int32_t)yc[2] >> 31)) m++;
            if (yc[5] == (uint32_t)((int32_t)yc[4] >> 31)) m++;
            uint32_t m3 = (yc[7] == (((uint32_t)((int32_t)yc[6] >> 31)) & 0x7FFFFFFFU)) ? 1U : 0U;

            if (m + m3 >= req) {
                uint8_t cand_seed[32];
                if (vanity_dop_verify_replay(
                        batch_start_seed, j, yc, zinv, comb, m, cand_seed))
                {
                    if (atomicMax(&dop_done, 1) == 0) {
                        memcpy(out, cand_seed, 32);
                    }
                    matched = KP_BATCH - j;
                    break;
                }
            }
        }

        if (matched >= 0) {
            atomicAdd(&dop_count, iter + (uint64_t)matched);
            return;
        }
        iter += (uint64_t)KP_BATCH;
    }
}
