#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "base58.h"
#include "vanity.h"
#include "sha256.h"

// ─── device state ───────────────────────────────────────────────────────────

__device__ int done = 0;
__device__ unsigned long long count = 0;

/* Canonicalizing LUT lives in base58.cu; gpu_grind_init uploads it here. */
extern __constant__ uint8_t d_match_lut[58];

/* Pre-added SHA-256 block-1 message schedule + K constants (depends only on
   owner[0..31] + 96-byte padding). Saves 64 integer additions per hash. */
__constant__ WORD d_sha_W1_K[64];

/* Loop-invariant slots of SHA-256 block-0 message schedule:
     [0..7] = byte-swapped `base` (32 bytes) */
__constant__ WORD d_sha_W0_fixed[8];

/* SHA-256 working state (a..h) after rounds 0..7 of block-0. */
__constant__ WORD d_sha_state_r7[8];

/* Precomputed SIG0(W[1..7]) + W[0..6] for block-0 schedule. */
__constant__ WORD d_sha_sig0_w0[7];

/* Alphanumeric charset for 32-byte seeds (62 chars). */
__constant__ uint8_t d_alnum[62] = {
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z'
};

static const WORD HOST_SHA256_K[64] = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U,
    0x3956C25BU, 0x59F111F1U, 0x923F82A4U, 0xAB1C5ED5U,
    0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U,
    0x72BE5D74U, 0x80DEB1FEU, 0x9BDC06A7U, 0xC19BF174U,
    0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU,
    0x2DE92C6FU, 0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU,
    0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U,
    0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U,
    0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU, 0x53380D13U,
    0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U,
    0xA2BFE8A1U, 0xA81A664BU, 0xC24B8B70U, 0xC76C51A3U,
    0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U,
    0x19A4C116U, 0x1E376C08U, 0x2748774CU, 0x34B0BCB5U,
    0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
    0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U,
    0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U, 0xC67178F2U
};

static __constant__ WORD D_SHA256_K[64] = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U,
    0x3956C25BU, 0x59F111F1U, 0x923F82A4U, 0xAB1C5ED5U,
    0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U,
    0x72BE5D74U, 0x80DEB1FEU, 0x9BDC06A7U, 0xC19BF174U,
    0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU,
    0x2DE92C6FU, 0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU,
    0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U,
    0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U,
    0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU, 0x53380D13U,
    0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U,
    0xA2BFE8A1U, 0xA81A664BU, 0xC24B8B70U, 0xC76C51A3U,
    0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U,
    0x19A4C116U, 0x1E376C08U, 0x2748774CU, 0x34B0BCB5U,
    0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
    0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U,
    0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U, 0xC67178F2U
};

/* Slow-path exact verification from raw 32-byte seed words sw[0..6] || w15.
   Recomputes full SHA-256 + exact base58 only on the tiny fraction of hashes
   that pass the fast filter, keeping s1..s7 and raw_base58[45] out of the hot loop. */
template<bool MULTI>
static __device__ __noinline__ bool vanity_grind_slow_verify_seed(
    const WORD sw_prefix[7], WORD w15,
    const uint8_t *target, ulong target_len,
    const uint8_t *suffix, ulong suffix_len)
{
    WORD W[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) W[i] = d_sha_W0_fixed[i];
#pragma unroll
    for (int i = 0; i < 7; ++i) W[8 + i] = sw_prefix[i];
    W[15] = w15;

    WORD a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    WORD e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;
    for (int i = 0; i < 64; ++i) {
        WORD wi = (i < 16) ? W[i]
            : (W[i & 15] += SIG1(W[(i - 2) & 15]) + W[(i - 7) & 15] + SIG0(W[(i - 15) & 15]));
        VANITY_SHA_R(D_SHA256_K[i], wi);
    }
    WORD s0 = 0x6a09e667U + a, s1 = 0xbb67ae85U + b, s2 = 0x3c6ef372U + c, s3 = 0xa54ff53aU + d;
    WORD s4 = 0x510e527fU + e, s5 = 0x9b05688cU + f, s6 = 0x1f83d9abU + g, s7 = 0x5be0cd19U + h;

    a = s0; b = s1; c = s2; d = s3; e = s4; f = s5; g = s6; h = s7;
    for (int r = 0; r < 64; ++r) {
        VANITY_SHA_R_WK(d_sha_W1_K[r]);
    }
    uint digest[8] = {
        s0 + a, s1 + b, s2 + c, s3 + d,
        s4 + e, s5 + f, s6 + g, s7 + h
    };
    return MULTI
        ? fd_base58_check_match_any_32_words(digest)
        : fd_base58_check_match_32_words(digest, target, target_len, suffix, suffix_len);
}

static __device__ __forceinline__ unsigned long long grind_wall_ns()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* Compact 16-word rolling one-block SHA-256 of 40 bytes (in32 || tag). */
static __device__ __noinline__ void grind_sha256_40(const uint8_t in32[32], uint64_t tag, uint8_t out[32])
{
    WORD W[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        W[i] = ((WORD)in32[4*i    ] << 24) | ((WORD)in32[4*i + 1] << 16)
             | ((WORD)in32[4*i + 2] <<  8) | ((WORD)in32[4*i + 3]      );
    }
    W[8]  = (WORD)(tag & 0xFFFFFFFFULL);
    W[9]  = (WORD)(tag >> 32);
    W[10] = 0x80000000U;
    W[11] = 0U; W[12] = 0U; W[13] = 0U; W[14] = 0U;
    W[15] = 320U;

    WORD a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    WORD e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;
    for (int i = 0; i < 64; ++i) {
        WORD wi = (i < 16) ? W[i]
            : (W[i & 15] += SIG1(W[(i - 2) & 15]) + W[(i - 7) & 15] + SIG0(W[(i - 15) & 15]));
        VANITY_SHA_R(D_SHA256_K[i], wi);
    }
    WORD st[8] = {
        0x6a09e667U + a, 0xbb67ae85U + b, 0x3c6ef372U + c, 0xa54ff53aU + d,
        0x510e527fU + e, 0x9b05688cU + f, 0x1f83d9abU + g, 0x5be0cd19U + h
    };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[4*i    ] = (uint8_t)(st[i] >> 24);
        out[4*i + 1] = (uint8_t)(st[i] >> 16);
        out[4*i + 2] = (uint8_t)(st[i] >>  8);
        out[4*i + 3] = (uint8_t)(st[i]      );
    }
}

// ─── persistent context ─────────────────────────────────────────────────────

typedef struct {
    int device_id;
    cudaStream_t stream;
    uint8_t *d_buffer;
    int num_blocks;
    int num_threads;
    unsigned long long target_ns;
    uint64_t out_offset;
    int multi;
    int prefix_fast;
} GpuGrindCtx;

#ifndef GRIND_THREADS
#define GRIND_THREADS 256
#endif
#ifndef GRIND_MIN_BLOCKS
#define GRIND_MIN_BLOCKS 2
#endif

template<bool MULTI, bool PREFIX_FAST>
__global__ void __launch_bounds__(GRIND_THREADS, GRIND_MIN_BLOCKS)
vanity_search(uint8_t *buffer, uint32_t fma_one, unsigned long long max_ns);

template <typename Kernel>
static int grind_one_wave_blocks(Kernel kernel, int nthreads, int sms)
{
    int bps = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kernel, nthreads, 0);
    if (e != cudaSuccess || bps < 1) bps = 4;
    return bps * sms;
}

extern "C" void* gpu_grind_init(
    int id,
    uint8_t *base,
    uint8_t *owner,
    uint8_t *patterns, uint64_t patterns_len,
    bool case_insensitive)
{
    cudaSetDevice(id);

    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_grind_init(%d): cudaGetDeviceProperties: %s\n", id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    uint32_t n_pat = 0;
    if (patterns_len >= 4) memcpy(&n_pat, patterns, 4);
    int multi = n_pat > 1;
    if (multi)
        vanity_upload_pattern_table(patterns, patterns_len);
    vanity_upload_fast_filter(patterns, patterns_len, case_insensitive);

    uint32_t ff_mode_host = 0;
    cudaMemcpyFromSymbol(&ff_mode_host, d_ff_mode, sizeof(ff_mode_host));
    int prefix_fast = (ff_mode_host == 1);

    int nthreads = GRIND_THREADS;
    int nblocks;
    if (multi) {
        nblocks = prefix_fast
            ? grind_one_wave_blocks(vanity_search<true, true>, nthreads, prop.multiProcessorCount)
            : grind_one_wave_blocks(vanity_search<true, false>, nthreads, prop.multiProcessorCount);
    } else {
        nblocks = prefix_fast
            ? grind_one_wave_blocks(vanity_search<false, true>, nthreads, prop.multiProcessorCount)
            : grind_one_wave_blocks(vanity_search<false, false>, nthreads, prop.multiProcessorCount);
    }

    GpuGrindCtx *ctx = (GpuGrindCtx *)malloc(sizeof(GpuGrindCtx));
    ctx->device_id   = id;
    ctx->num_blocks  = nblocks;
    ctx->num_threads = nthreads;
    ctx->target_ns   = 4000000000ULL;
    ctx->multi       = multi;
    ctx->prefix_fast = prefix_fast;

    cudaStreamCreate(&ctx->stream);

    // Buffer: [seed:32] [base:32] [owner:32] [pat_len:8] [patterns:N] [out:32]
    uint64_t buf_size = 32 + 32 + 32 + 8 + patterns_len + 32;
    ctx->out_offset = 32 + 32 + 32 + 8 + patterns_len;

    err = cudaMalloc((void**)&ctx->d_buffer, buf_size);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_grind_init(%d): cudaMalloc: %s\n", id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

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

    cudaMemcpy(ctx->d_buffer + 32, base, 32, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_buffer + 64, owner, 32, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_buffer + 96, &patterns_len, 8, cudaMemcpyHostToDevice);
    if (patterns_len > 0)
        cudaMemcpy(ctx->d_buffer + 104, patterns, patterns_len, cudaMemcpyHostToDevice);

    cudaMemcpyToSymbol(d_match_lut, host_match_lut, sizeof(host_match_lut));

    /* Precompute SHA-256 block-1 message schedule + K[i] from owner[0..31]
       for 96-byte message (base:32 || seed:32 || owner:32 -> 768 bits). */
    {
        BYTE b1[64];
        memset(b1, 0, sizeof(b1));
        memcpy(b1, owner, 32);
        b1[32] = (BYTE)0x80;
        b1[62] = (BYTE)0x03; /* 768 = 0x0300 */
        b1[63] = (BYTE)0x00;

        WORD host_W1[64];
        WORD host_W1_K[64];
        for (int i = 0; i < 16; ++i) {
            host_W1[i] = ((WORD)b1[4*i    ] << 24) | ((WORD)b1[4*i + 1] << 16)
                       | ((WORD)b1[4*i + 2] <<  8) | ((WORD)b1[4*i + 3]      );
        }
        for (int i = 16; i < 64; ++i) {
            host_W1[i] = SIG1(host_W1[i-2]) + host_W1[i-7]
                       + SIG0(host_W1[i-15]) + host_W1[i-16];
        }
        for (int i = 0; i < 64; ++i) {
            host_W1_K[i] = host_W1[i] + HOST_SHA256_K[i];
        }
        cudaMemcpyToSymbol(d_sha_W1_K, host_W1_K, sizeof(host_W1_K));
    }

    /* Precompute loop-invariant slots of SHA-256 block-0 (base[0..31]) and state after round 7. */
    {
        WORD host_W0[8];
        for (int i = 0; i < 8; ++i) {
            host_W0[i] = ((WORD)base[4*i    ] << 24) | ((WORD)base[4*i + 1] << 16)
                       | ((WORD)base[4*i + 2] <<  8) | ((WORD)base[4*i + 3]      );
        }
        cudaMemcpyToSymbol(d_sha_W0_fixed, host_W0, sizeof(host_W0));

        WORD sig0_w0[7];
        for (int i = 0; i < 7; ++i)
            sig0_w0[i] = SIG0(host_W0[i + 1]) + host_W0[i];
        cudaMemcpyToSymbol(d_sha_sig0_w0, sig0_w0, sizeof(sig0_w0));

        WORD a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
        WORD e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;
        VANITY_SHA_R(0x428A2F98U, host_W0[0]); VANITY_SHA_R(0x71374491U, host_W0[1]);
        VANITY_SHA_R(0xB5C0FBCFU, host_W0[2]); VANITY_SHA_R(0xE9B5DBA5U, host_W0[3]);
        VANITY_SHA_R(0x3956C25BU, host_W0[4]); VANITY_SHA_R(0x59F111F1U, host_W0[5]);
        VANITY_SHA_R(0x923F82A4U, host_W0[6]); VANITY_SHA_R(0xAB1C5ED5U, host_W0[7]);
        WORD sr7[8] = { a, b, c, d, e, f, g, h };
        cudaMemcpyToSymbol(d_sha_state_r7, sr7, sizeof(sr7));
    }

    return (void *)ctx;
}

extern "C" void gpu_grind_set_active_mask(void *opaque, unsigned long long mask)
{
    GpuGrindCtx *ctx = (GpuGrindCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpyToSymbol(d_active_mask, &mask, sizeof(mask));
}

extern "C" void gpu_grind_launch(void *opaque, uint8_t *seed)
{
    GpuGrindCtx *ctx = (GpuGrindCtx *)opaque;
    cudaSetDevice(ctx->device_id);

    cudaMemcpy(ctx->d_buffer, seed, 32, cudaMemcpyHostToDevice);
    cudaMemset(ctx->d_buffer + ctx->out_offset, 0, 32);

    int zero = 0;
    unsigned long long zero_ull = 0;
    cudaMemcpyToSymbol(done, &zero, sizeof(int));
    cudaMemcpyToSymbol(count, &zero_ull, sizeof(unsigned long long));

    uint32_t fma_one = 1U;
    if (ctx->multi) {
        if (ctx->prefix_fast)
            vanity_search<true, true><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, fma_one, ctx->target_ns);
        else
            vanity_search<true, false><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, fma_one, ctx->target_ns);
    } else {
        if (ctx->prefix_fast)
            vanity_search<false, true><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, fma_one, ctx->target_ns);
        else
            vanity_search<false, false><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, fma_one, ctx->target_ns);
    }

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr,
                "gpu_grind_launch: kernel launch failed: %s\n"
                "  if this is 'no kernel image is available', rebuild with your GPU's\n"
                "  compute capability, e.g. VANITY_CUDA_ARCH=86 for an RTX 3090.\n",
                cudaGetErrorString(launch_err));
        exit(EXIT_FAILURE);
    }
}

extern "C" int gpu_grind_query(void *opaque)
{
    GpuGrindCtx *ctx = (GpuGrindCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    return cudaStreamQuery(ctx->stream) == cudaSuccess ? 1 : 0;
}

// out layout: [seed:32] [count:8]
extern "C" void gpu_grind_read(void *opaque, uint8_t *out)
{
    GpuGrindCtx *ctx = (GpuGrindCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpy(out, ctx->d_buffer + ctx->out_offset, 32, cudaMemcpyDeviceToHost);
    cudaMemcpyFromSymbol(out + 32, count, 8, 0, cudaMemcpyDeviceToHost);
}

extern "C" void gpu_grind_destroy(void *opaque)
{
    GpuGrindCtx *ctx = (GpuGrindCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaStreamSynchronize(ctx->stream);
    cudaStreamDestroy(ctx->stream);
    cudaFree(ctx->d_buffer);
    free(ctx);
}

// ─── kernel ─────────────────────────────────────────────────────────────────

#define ROLL_W(I) \
    (W[(I) & 15] += SIG1(W[((I) - 2) & 15]) + W[((I) - 7) & 15] + SIG0(W[((I) - 15) & 15]))

#define SHA_R_ROLL(K, I) \
    do { WORD _wi = ROLL_W(I); VANITY_SHA_R((K), _wi); } while (0)

#define ADD_FMA(A, B, ONE) vanity_add_fma((A), (B), (ONE))

#define VANITY_SHA_R_WK_FMA(WK, ONE)                         \
    do {                                                     \
        WORD _t1 = ADD_FMA(h, (WK), (ONE));                  \
        _t1 = ADD_FMA(_t1, CH(e, f, g), (ONE));              \
        _t1 = ADD_FMA(_t1, EP1(e), (ONE));                   \
        WORD _t2 = ADD_FMA(EP0(a), MAJ(a, b, c), (ONE));     \
        h = g; g = f; f = e;                                 \
        e = ADD_FMA(d, _t1, (ONE));                          \
        d = c; c = b; b = a;                                 \
        a = ADD_FMA(_t1, _t2, (ONE));                        \
    } while (0)

#define VANITY_SHA_R_FMA(K, M, ONE)                          \
    do {                                                     \
        WORD _t1 = ADD_FMA(h, (K), (ONE));                   \
        _t1 = ADD_FMA(_t1, (M), (ONE));                      \
        _t1 = ADD_FMA(_t1, CH(e, f, g), (ONE));              \
        _t1 = ADD_FMA(_t1, EP1(e), (ONE));                   \
        WORD _t2 = ADD_FMA(EP0(a), MAJ(a, b, c), (ONE));     \
        h = g; g = f; f = e;                                 \
        e = ADD_FMA(d, _t1, (ONE));                          \
        d = c; c = b; b = a;                                 \
        a = ADD_FMA(_t1, _t2, (ONE));                        \
    } while (0)

#define ROLL_W_FMA(I, ONE)                                                    \
    (W[(I) & 15] = ADD_FMA(                                                   \
        ADD_FMA(W[(I) & 15], SIG0(W[((I) - 15) & 15]), (ONE)),                \
        ADD_FMA(W[((I) - 7) & 15], SIG1(W[((I) - 2) & 15]), (ONE)), (ONE)))

#define SHA_R_ROLL_FMA(K, I, ONE) \
    do { WORD _wi = ROLL_W_FMA((I), (ONE)); VANITY_SHA_R_FMA((K), _wi, (ONE)); } while (0)

/* Block-uniform precomputed state after block-0 rounds 0..14 (plus hoisted
   round-15..18 terms) and schedule constants for W[16..35]. Because only W[15]
   varies across a block's 32-byte seeds, rounds 0..15 collapse to 3 adds and
   W[16,18,20] + SIG0(W[16,18,20]) are 100% constant. */
struct GrindBlockPrecomp {
    WORD sw[7];       /* seed[0..27] = W[8..14] */
    WORD sr14[7];     /* a..g after round 14; h is folded into r15_t1_base */
    WORD r15_t1_base, r15_t2;
    WORD r16_h_wk, r17_h_k, r18_h_wk;
    WORD w16, c17, w18, c19, w20, c21, c22, c23;
    WORD c24, c25, c26, c27, c28, c29, c31, c33, c35;
    WORD w20_k20;
};

template<bool MULTI, bool PREFIX_FAST>
__global__ void __launch_bounds__(GRIND_THREADS, GRIND_MIN_BLOCKS)
vanity_search(uint8_t *buffer, uint32_t fma_one, unsigned long long max_ns)
{
    __shared__ GrindBlockPrecomp sh;
    __shared__ int sh_stop;
    __shared__ uint8_t sh_rng[32];

    uint64_t pat_len;
    memcpy(&pat_len, buffer + 96, 8);
    uint8_t *patterns = buffer + 104;
    uint8_t *out = buffer + 104 + pat_len;

    uint32_t n_pat = 0;
    memcpy(&n_pat, patterns, 4);
    const uint8_t *target = patterns;
    ulong target_len = 0;
    const uint8_t *suffix = patterns;
    ulong suffix_len = 0;
    if (!MULTI && n_pat == 1) {
        target_len = patterns[6];
        target = patterns + 7;
        suffix_len = patterns[7 + target_len];
        suffix = patterns + 8 + target_len;
    }

    if (threadIdx.x == 0) {
        grind_sha256_40(buffer, (uint64_t)blockIdx.x, sh_rng);
        sh_stop = 0;
    }
    __syncthreads();

    /* Each thread owns a distinct (d3, d2) slice in 'A'..'P' x 'A'..'P' for the
       last 4 bytes of the 32-byte seed (W[15]), sweeping (d1, d0) across 'A'..'Z'
       x 'A'..'Z' (676 hashes) per outer block re-seed. */
    const WORD my_hi = ((0x41U + ((threadIdx.x >> 4) & 15U)) << 24)
                     | ((0x41U + (threadIdx.x & 15U)) << 16);

    /* Kernel parameter `fma_one == 1` is runtime-opaque to ptxas, forcing true
       FMA-pipe IMAD (Rd = Ra * R_one + Rc) instead of ALU-pipe IADD3. */
    const WORD one = fma_one;

    unsigned long long start_ns = grind_wall_ns();
    uint64_t iter = 0;
    uint32_t outer = 0;

    for (;;)
    {
        __syncthreads();
        if (threadIdx.x == 0) {
            if (__ldcg(&done) != 0 || (grind_wall_ns() - start_ns >= max_ns)) {
                sh_stop = 1;
            } else {
                if (outer > 0) {
                    grind_sha256_40(sh_rng, (uint64_t)outer, sh_rng);
                }
                WORD sw[7];
#pragma unroll
                for (int k = 0; k < 7; ++k) {
                    sw[k] = ((WORD)d_alnum[sh_rng[4*k    ] % 62] << 24)
                          | ((WORD)d_alnum[sh_rng[4*k + 1] % 62] << 16)
                          | ((WORD)d_alnum[sh_rng[4*k + 2] % 62] <<  8)
                          | ((WORD)d_alnum[sh_rng[4*k + 3] % 62]      );
                    sh.sw[k] = sw[k];
                }

                WORD a = d_sha_state_r7[0], b = d_sha_state_r7[1];
                WORD c = d_sha_state_r7[2], d = d_sha_state_r7[3];
                WORD e = d_sha_state_r7[4], f = d_sha_state_r7[5];
                WORD g = d_sha_state_r7[6], h = d_sha_state_r7[7];
                VANITY_SHA_R(0xD807AA98U, sw[0]); /* r8  */
                VANITY_SHA_R(0x12835B01U, sw[1]); /* r9  */
                VANITY_SHA_R(0x243185BEU, sw[2]); /* r10 */
                VANITY_SHA_R(0x550C7DC3U, sw[3]); /* r11 */
                VANITY_SHA_R(0x72BE5D74U, sw[4]); /* r12 */
                VANITY_SHA_R(0x80DEB1FEU, sw[5]); /* r13 */
                VANITY_SHA_R(0x9BDC06A7U, sw[6]); /* r14 */

                sh.sr14[0] = a; sh.sr14[1] = b; sh.sr14[2] = c; sh.sr14[3] = d;
                sh.sr14[4] = e; sh.sr14[5] = f; sh.sr14[6] = g;
                /* Hoist all w15-independent parts of Round 15 (K[15] = 0xC19BF174). */
                sh.r15_t1_base = h + EP1(e) + CH(e, f, g) + 0xC19BF174U;
                sh.r15_t2      = EP0(a) + MAJ(a, b, c);

                WORD w16 = SIG1(sw[6]) + sw[1] + d_sha_sig0_w0[0];
                WORD c17 = sw[2] + d_sha_sig0_w0[1];
                WORD w18 = SIG1(w16) + sw[3] + d_sha_sig0_w0[2];
                WORD c19 = sw[4] + d_sha_sig0_w0[3];
                WORD w20 = SIG1(w18) + sw[5] + d_sha_sig0_w0[4];
                WORD c21 = sw[6] + d_sha_sig0_w0[5];
                WORD c22 = SIG1(w20) + d_sha_sig0_w0[6];
                WORD c23 = w16 + SIG0(sw[0]) + d_sha_W0_fixed[7];
                WORD c24 = SIG0(sw[1]) + sw[0];
                WORD c25 = w18 + SIG0(sw[2]) + sw[1];
                WORD c26 = SIG0(sw[3]) + sw[2];
                WORD c27 = w20 + SIG0(sw[4]) + sw[3];
                WORD c28 = SIG0(sw[5]) + sw[4];
                WORD c29 = SIG0(sw[6]) + sw[5];
                WORD c31 = SIG0(w16);
                WORD c33 = SIG0(w18);
                WORD c35 = SIG0(w20);

                sh.w16 = w16; sh.c17 = c17; sh.w18 = w18; sh.c19 = c19;
                sh.w20 = w20; sh.c21 = c21; sh.c22 = c22; sh.c23 = c23;
                sh.c24 = c24; sh.c25 = c25; sh.c26 = c26; sh.c27 = c27;
                sh.c28 = c28; sh.c29 = c29; sh.c31 = c31; sh.c33 = c33; sh.c35 = c35;
                sh.r16_h_wk = g + w16 + 0xE49B69C1U;
                sh.r17_h_k  = f + 0xEFBE4786U;
                sh.r18_h_wk = e + w18 + 0x0FC19DC6U;
                sh.w20_k20  = w20 + 0x2DE92C6FU;
            }
        }
        __syncthreads();
        if (sh_stop) {
            atomicAdd(&count, iter);
            return;
        }
        outer++;

        /* Hoist all block-uniform precomputed constants out of the inner loops
           so ptxas can place them in Uniform Registers (UR) instead of emitting
           ~30 LDS per hash across the __noinline__ slow-verify call barrier. */
        const WORD p_sr0 = sh.sr14[0], p_sr1 = sh.sr14[1], p_sr2 = sh.sr14[2];
        const WORD p_sr3 = sh.sr14[3], p_sr4 = sh.sr14[4], p_sr5 = sh.sr14[5];
        const WORD p_r15_t1 = sh.r15_t1_base, p_r15_t2 = sh.r15_t2;
        const WORD p_r16_hwk = sh.r16_h_wk, p_r17_hk = sh.r17_h_k, p_r18_hwk = sh.r18_h_wk;
        const WORD p_w16 = sh.w16, p_c17 = sh.c17, p_w18 = sh.w18, p_c19 = sh.c19;
        const WORD p_w20 = sh.w20, p_c21 = sh.c21, p_c22 = sh.c22, p_c23 = sh.c23;
        const WORD p_c24 = sh.c24, p_c25 = sh.c25, p_c26 = sh.c26, p_c27 = sh.c27;
        const WORD p_c28 = sh.c28, p_c29 = sh.c29, p_c31 = sh.c31;
        const WORD p_c33 = sh.c33, p_c35 = sh.c35, p_w20_k20 = sh.w20_k20;
        const WORD p_sw6 = sh.sw[6];

        /* Sweep 26 x 26 = 676 hashes per thread in 'A'..'Z' x 'A'..'Z'. */
        for (uint32_t d1 = 0; d1 < 26; ++d1) {
            WORD base_w15 = my_hi | ((0x41U + d1) << 8) | 0x41U;
            WORD w15_shr10 = base_w15 >> 10; /* low 8 bits shifted out: constant across d0! */
            for (uint32_t d0 = 0; d0 < 26; ++d0) {
                WORD w15 = base_w15 + d0;

                /* Rounds 0..15 completed in 3 adds! */
                WORD t1_r15 = ADD_FMA(p_r15_t1, w15, one);
                WORD a = ADD_FMA(p_r15_t2, t1_r15, one);
                WORD b = p_sr0, c = p_sr1, d = p_sr2;
                WORD e = ADD_FMA(p_sr3, t1_r15, one);
                WORD f = p_sr4, g = p_sr5, h;

                /* Block-0 rounds 16..35 with just-in-time W[16..35] & hoisted SIG0(w16,w18,w20). */
                WORD W[16];
                W[0] = p_w16;
                { /* r16: h + w16 + K[16] pre-added in p_r16_hwk */
                    WORD _t1 = ADD_FMA(p_r16_hwk, CH(e, f, g), one);
                    _t1 = ADD_FMA(_t1, EP1(e), one);
                    WORD _t2 = ADD_FMA(EP0(a), MAJ(a, b, c), one);
                    h = g; g = f; f = e;
                    e = ADD_FMA(d, _t1, one);
                    d = c; c = b; b = a;
                    a = ADD_FMA(_t1, _t2, one);
                }

                WORD sig1_w15 = XOR3(ROTRIGHT(w15, 17), ROTRIGHT(w15, 19), w15_shr10);
                WORD w17 = ADD_FMA(sig1_w15, p_c17, one);               W[1] = w17;
                { /* r17: h + K[17] pre-added in p_r17_hk */
                    WORD _t1 = ADD_FMA(p_r17_hk, w17, one);
                    _t1 = ADD_FMA(_t1, CH(e, f, g), one);
                    _t1 = ADD_FMA(_t1, EP1(e), one);
                    WORD _t2 = ADD_FMA(EP0(a), MAJ(a, b, c), one);
                    h = g; g = f; f = e;
                    e = ADD_FMA(d, _t1, one);
                    d = c; c = b; b = a;
                    a = ADD_FMA(_t1, _t2, one);
                }

                W[2] = p_w18;
                { /* r18: h + w18 + K[18] pre-added in p_r18_hwk */
                    WORD _t1 = ADD_FMA(p_r18_hwk, CH(e, f, g), one);
                    _t1 = ADD_FMA(_t1, EP1(e), one);
                    WORD _t2 = ADD_FMA(EP0(a), MAJ(a, b, c), one);
                    h = g; g = f; f = e;
                    e = ADD_FMA(d, _t1, one);
                    d = c; c = b; b = a;
                    a = ADD_FMA(_t1, _t2, one);
                }

                WORD w19 = ADD_FMA(SIG1(w17), p_c19, one);               W[3] = w19;
                VANITY_SHA_R_FMA(0x240CA1CCU, w19, one);                                          /* r19 */

                W[4] = p_w20;
                VANITY_SHA_R_WK_FMA(p_w20_k20, one);                                              /* r20 */

                WORD w21 = ADD_FMA(SIG1(w19), p_c21, one);               W[5] = w21;
                VANITY_SHA_R_FMA(0x4A7484AAU, w21, one);                                          /* r21 */

                WORD w22 = ADD_FMA(w15, p_c22, one);                     W[6] = w22;
                VANITY_SHA_R_FMA(0x5CB0A9DCU, w22, one);                                          /* r22 */

                WORD w23 = ADD_FMA(SIG1(w21), p_c23, one);               W[7] = w23;
                VANITY_SHA_R_FMA(0x76F988DAU, w23, one);                                          /* r23 */

                WORD w24 = ADD_FMA(ADD_FMA(SIG1(w22), w17, one), p_c24, one); W[8] = w24;
                VANITY_SHA_R_FMA(0x983E5152U, w24, one);                                          /* r24 */

                WORD w25 = ADD_FMA(SIG1(w23), p_c25, one);               W[9] = w25;
                VANITY_SHA_R_FMA(0xA831C66DU, w25, one);                                          /* r25 */

                WORD w26 = ADD_FMA(ADD_FMA(SIG1(w24), w19, one), p_c26, one); W[10] = w26;
                VANITY_SHA_R_FMA(0xB00327C8U, w26, one);                                          /* r26 */

                WORD w27 = ADD_FMA(SIG1(w25), p_c27, one);               W[11] = w27;
                VANITY_SHA_R_FMA(0xBF597FC7U, w27, one);                                          /* r27 */

                WORD w28 = ADD_FMA(ADD_FMA(SIG1(w26), w21, one), p_c28, one); W[12] = w28;
                VANITY_SHA_R_FMA(0xC6E00BF3U, w28, one);                                          /* r28 */

                WORD w29 = ADD_FMA(ADD_FMA(SIG1(w27), w22, one), p_c29, one); W[13] = w29;
                VANITY_SHA_R_FMA(0xD5A79147U, w29, one);                                          /* r29 */

                WORD w30 = ADD_FMA(ADD_FMA(SIG1(w28), w23, one), ADD_FMA(SIG0(w15), p_sw6, one), one);
                W[14] = w30;
                VANITY_SHA_R_FMA(0x06CA6351U, w30, one);                                          /* r30 */

                WORD w31 = ADD_FMA(ADD_FMA(SIG1(w29), w24, one), ADD_FMA(w15, p_c31, one), one);
                W[15] = w31;
                VANITY_SHA_R_FMA(0x14292967U, w31, one);                                          /* r31 */

                /* r32..r35: SIG0(w18)=p_c33 and SIG0(w20)=p_c35 are hoisted! */
                SHA_R_ROLL_FMA(0x27B70A85U, 32, one);
                { /* r33: W[1] += SIG1(W[15]) + W[10] + SIG0(W[2]=w18) */
                    WORD _w33 = ADD_FMA(ADD_FMA(W[1], p_c33, one), ADD_FMA(W[10], SIG1(W[15]), one), one);
                    W[1] = _w33;
                    VANITY_SHA_R_FMA(0x2E1B2138U, _w33, one);
                }
                SHA_R_ROLL_FMA(0x4D2C6DFCU, 34, one);
                { /* r35: W[3] += SIG1(W[1]) + W[12] + SIG0(W[4]=w20) */
                    WORD _w35 = ADD_FMA(ADD_FMA(W[3], p_c35, one), ADD_FMA(W[12], SIG1(W[1]), one), one);
                    W[3] = _w35;
                    VANITY_SHA_R_FMA(0x53380D13U, _w35, one);
                }

                /* Block-0 rounds 36..63 (only 28 full rolling schedule words!) */
                SHA_R_ROLL_FMA(0x650A7354U, 36, one); SHA_R_ROLL_FMA(0x766A0ABBU, 37, one);
                SHA_R_ROLL_FMA(0x81C2C92EU, 38, one); SHA_R_ROLL_FMA(0x92722C85U, 39, one);
                SHA_R_ROLL_FMA(0xA2BFE8A1U, 40, one); SHA_R_ROLL_FMA(0xA81A664BU, 41, one);
                SHA_R_ROLL_FMA(0xC24B8B70U, 42, one); SHA_R_ROLL_FMA(0xC76C51A3U, 43, one);
                SHA_R_ROLL_FMA(0xD192E819U, 44, one); SHA_R_ROLL_FMA(0xD6990624U, 45, one);
                SHA_R_ROLL_FMA(0xF40E3585U, 46, one); SHA_R_ROLL_FMA(0x106AA070U, 47, one);
                SHA_R_ROLL_FMA(0x19A4C116U, 48, one); SHA_R_ROLL_FMA(0x1E376C08U, 49, one);
                SHA_R_ROLL_FMA(0x2748774CU, 50, one); SHA_R_ROLL_FMA(0x34B0BCB5U, 51, one);
                SHA_R_ROLL_FMA(0x391C0CB3U, 52, one); SHA_R_ROLL_FMA(0x4ED8AA4AU, 53, one);
                SHA_R_ROLL_FMA(0x5B9CCA4FU, 54, one); SHA_R_ROLL_FMA(0x682E6FF3U, 55, one);
                SHA_R_ROLL_FMA(0x748F82EEU, 56, one); SHA_R_ROLL_FMA(0x78A5636FU, 57, one);
                SHA_R_ROLL_FMA(0x84C87814U, 58, one); SHA_R_ROLL_FMA(0x8CC70208U, 59, one);
                SHA_R_ROLL_FMA(0x90BEFFFAU, 60, one); SHA_R_ROLL_FMA(0xA4506CEBU, 61, one);
                SHA_R_ROLL_FMA(0xBEF9A3F7U, 62, one); SHA_R_ROLL_FMA(0xC67178F2U, 63, one);

                WORD s0 = ADD_FMA(a, 0x6a09e667U, one);
                WORD s1 = ADD_FMA(b, 0xbb67ae85U, one);
                WORD s2 = ADD_FMA(c, 0x3c6ef372U, one);
                WORD s3 = ADD_FMA(d, 0xa54ff53aU, one);
                WORD s4 = ADD_FMA(e, 0x510e527fU, one);
                WORD s5 = ADD_FMA(f, 0x9b05688cU, one);
                WORD s6 = ADD_FMA(g, 0x1f83d9abU, one);
                WORD s7 = ADD_FMA(h, 0x5be0cd19U, one);

                /* ── Block 1: pre-added W1+K from __constant__ memory ── */
                a = s0; b = s1; c = s2; d = s3;
                e = s4; f = s5; g = s6; h = s7;

#pragma unroll
                for (int r = 0; r < 63; ++r) {
                    VANITY_SHA_R_WK_FMA(d_sha_W1_K[r], one);
                }

                bool maybe;
                if (PREFIX_FAST) {
                    WORD t1 = ADD_FMA(h, d_sha_W1_K[63], one);
                    t1 = ADD_FMA(t1, CH(e, f, g), one);
                    t1 = ADD_FMA(t1, EP1(e), one);
                    WORD t2 = ADD_FMA(EP0(a), MAJ(a, b, c), one);
                    WORD o0 = ADD_FMA(s0, ADD_FMA(t1, t2, one), one);
                    maybe = vanity_ff_check_prefix32(o0);
                } else {
                    VANITY_SHA_R_WK_FMA(d_sha_W1_K[63], one);
                    uint dig[8] = {
                        ADD_FMA(s0, a, one), ADD_FMA(s1, b, one), ADD_FMA(s2, c, one), ADD_FMA(s3, d, one),
                        ADD_FMA(s4, e, one), ADD_FMA(s5, f, one), ADD_FMA(s6, g, one), ADD_FMA(s7, h, one)
                    };
                    maybe = vanity_ff_maybe_match(dig);
                }

                if (__builtin_expect(maybe, 0)) {
                    WORD sw_pre[7];
#pragma unroll
                    for (int k = 0; k < 7; ++k) sw_pre[k] = sh.sw[k];
                    bool hit = vanity_grind_slow_verify_seed<MULTI>(
                        sw_pre, w15,
                        target, target_len, suffix, suffix_len);
                    if (hit) {
                        if (atomicMax(&done, 1) == 0) {
#pragma unroll
                            for (int k = 0; k < 7; ++k) {
                                WORD w = sw_pre[k];
                                out[4*k    ] = (uint8_t)(w >> 24);
                                out[4*k + 1] = (uint8_t)(w >> 16);
                                out[4*k + 2] = (uint8_t)(w >>  8);
                                out[4*k + 3] = (uint8_t)(w      );
                            }
                            out[28] = (uint8_t)(w15 >> 24);
                            out[29] = (uint8_t)(w15 >> 16);
                            out[30] = (uint8_t)(w15 >>  8);
                            out[31] = (uint8_t)(w15      );
                        }
                        sh_stop = 1;
                    }
                }
            }
        }
        iter += 676ULL;
    }
}
