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
   owner). Saves 64 integer additions per hash. */
__constant__ WORD d_sha_W1_K[64];

/* Loop-invariant slots of SHA-256 block-0 message schedule:
     [0..7]   = byte-swapped `base`  (32 bytes)
     [12..15] = byte-swapped `owner[0..15]` */
__constant__ WORD d_sha_W0_fixed[16];

/* SHA-256 working state (a..h) after rounds 0..7 of block-0. */
__constant__ WORD d_sha_state_r7[8];

/* Precomputed round-constant + W[12..15] for block-0 rounds 12..15. */
__constant__ WORD d_sha_W0_K12_15[4];

/* Precomputed SIG0(W[1..7]) + W[0..6] and SIG0(W[12]) for block-0 schedule. */
__constant__ WORD d_sha_sig0_w0[8];

__constant__ WORD d_sha_sig1_w14;
__constant__ WORD d_sha_sig1_w15;

/* Alphanumeric charset for 16-byte seeds (62 chars). */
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

/* Slow-path exact verification from raw seed_words[0..3]. Recomputes full
   SHA-256 + exact base58 only on the tiny fraction of hashes that pass the
   fast filter, so s1..s7 and raw_base58[45] stay completely out of the hot loop. */
template<bool MULTI>
static __device__ __noinline__ bool vanity_grind_slow_verify_seed(
    WORD sw0, WORD sw1, WORD sw2, WORD sw3,
    const uint8_t *target, ulong target_len,
    const uint8_t *suffix, ulong suffix_len)
{
    WORD W[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) W[i] = d_sha_W0_fixed[i];
    W[8] = sw0; W[9] = sw1; W[10] = sw2; W[11] = sw3;
    W[12] = d_sha_W0_fixed[12]; W[13] = d_sha_W0_fixed[13];
    W[14] = d_sha_W0_fixed[14]; W[15] = d_sha_W0_fixed[15];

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
#define GRIND_MIN_BLOCKS 3
#endif

template<bool MULTI, bool PREFIX_FAST>
__global__ void __launch_bounds__(GRIND_THREADS, GRIND_MIN_BLOCKS)
vanity_search(uint8_t *buffer, uint64_t stride, unsigned long long max_ns);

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

    // Buffer: [seed:32] [base:32] [owner:32] [pat_len:8] [patterns:N] [out:16]
    uint64_t buf_size = 32 + 32 + 32 + 8 + patterns_len + 16;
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

    /* Precompute SHA-256 block-1 message schedule + K[i] from owner. */
    {
        BYTE b1[64];
        memset(b1, 0, sizeof(b1));
        memcpy(b1, owner + 16, 16);
        b1[16] = (BYTE)0x80;
        b1[62] = (BYTE)0x02;
        b1[63] = (BYTE)0x80;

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

    /* Precompute loop-invariant slots of SHA-256 block-0 and helper terms. */
    {
        WORD host_W0[16] = {0};
        for (int i = 0; i < 8; ++i) {
            host_W0[i] = ((WORD)base[4*i    ] << 24) | ((WORD)base[4*i + 1] << 16)
                       | ((WORD)base[4*i + 2] <<  8) | ((WORD)base[4*i + 3]      );
        }
        for (int i = 0; i < 4; ++i) {
            host_W0[12 + i] = ((WORD)owner[4*i    ] << 24) | ((WORD)owner[4*i + 1] << 16)
                            | ((WORD)owner[4*i + 2] <<  8) | ((WORD)owner[4*i + 3]      );
        }
        cudaMemcpyToSymbol(d_sha_W0_fixed, host_W0, sizeof(host_W0));

        WORD w0_k12_15[4] = {
            host_W0[12] + HOST_SHA256_K[12],
            host_W0[13] + HOST_SHA256_K[13],
            host_W0[14] + HOST_SHA256_K[14],
            host_W0[15] + HOST_SHA256_K[15]
        };
        cudaMemcpyToSymbol(d_sha_W0_K12_15, w0_k12_15, sizeof(w0_k12_15));

        WORD sig0_w0[8];
        for (int i = 0; i < 7; ++i)
            sig0_w0[i] = SIG0(host_W0[i + 1]) + host_W0[i];
        sig0_w0[7] = SIG0(host_W0[12]);
        cudaMemcpyToSymbol(d_sha_sig0_w0, sig0_w0, sizeof(sig0_w0));

        WORD s1_14 = SIG1(host_W0[14]);
        WORD s1_15 = SIG1(host_W0[15]);
        cudaMemcpyToSymbol(d_sha_sig1_w14, &s1_14, sizeof(WORD));
        cudaMemcpyToSymbol(d_sha_sig1_w15, &s1_15, sizeof(WORD));

        WORD a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
        WORD e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;
        VANITY_SHA_R(0x428A2F98U, host_W0[0]); VANITY_SHA_R(0x71374491U, host_W0[1]);
        VANITY_SHA_R(0xB5C0FBCFU, host_W0[2]); VANITY_SHA_R(0xE9B5DBA5U, host_W0[3]);
        VANITY_SHA_R(0x3956C25BU, host_W0[4]); VANITY_SHA_R(0x59F111F1U, host_W0[5]);
        VANITY_SHA_R(0x923F82A4U, host_W0[6]); VANITY_SHA_R(0xAB1C5ED5U, host_W0[7]);
        WORD host_state_r7[8] = {a, b, c, d, e, f, g, h};
        cudaMemcpyToSymbol(d_sha_state_r7, host_state_r7, sizeof(host_state_r7));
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
    cudaMemset(ctx->d_buffer + ctx->out_offset, 0, 16);

    int zero = 0;
    unsigned long long zero_ull = 0;
    cudaMemcpyToSymbol(done, &zero, sizeof(int));
    cudaMemcpyToSymbol(count, &zero_ull, sizeof(unsigned long long));

    uint64_t stride = (uint64_t)ctx->num_blocks * ctx->num_threads;
    if (ctx->multi) {
        if (ctx->prefix_fast)
            vanity_search<true, true><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, stride, ctx->target_ns);
        else
            vanity_search<true, false><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, stride, ctx->target_ns);
    } else {
        if (ctx->prefix_fast)
            vanity_search<false, true><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, stride, ctx->target_ns);
        else
            vanity_search<false, false><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
                ctx->d_buffer, stride, ctx->target_ns);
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

// out layout: [seed:16] [count:8]
extern "C" void gpu_grind_read(void *opaque, uint8_t *out)
{
    GpuGrindCtx *ctx = (GpuGrindCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpy(out, ctx->d_buffer + ctx->out_offset, 16, cudaMemcpyDeviceToHost);
    cudaMemcpyFromSymbol(out + 16, count, 8, 0, cudaMemcpyDeviceToHost);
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

/* Block-uniform precomputed state after block-0 rounds 0..10 and schedule
   constants for W[16..26]. Stored in __shared__ (88 bytes/block -> broadcast
   reads, zero per-thread register pressure!). */
struct GrindBlockPrecomp {
    WORD sw0, sw1, sw2;
    WORD sr10[7]; /* a..g after round 10; h is folded into r11_t1_base */
    WORD r11_t1_base, r11_t2;
    WORD w16, w17, c18, w19, c20, w21, c22, w23, c24, c25, c26;
    int stop;
};

template<bool MULTI, bool PREFIX_FAST>
__global__ void __launch_bounds__(GRIND_THREADS, GRIND_MIN_BLOCKS)
vanity_search(uint8_t *buffer, uint64_t stride, unsigned long long max_ns)
{
    (void)stride;
    __shared__ GrindBlockPrecomp sh;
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
        sh.stop = 0;
    }
    __syncthreads();

    /* Each thread owns a distinct (d3, d2) slice in 'A'..'P' x 'A'..'P' (up to 256 threads),
       and sweeps (d1, d0) across 'A'..'Z' x 'A'..'Z' (676 hashes) per outer block re-seed. */
    const WORD my_hi = ((0x41U + ((threadIdx.x >> 4) & 15U)) << 24)
                     | ((0x41U + (threadIdx.x & 15U)) << 16);

    unsigned long long start_ns = grind_wall_ns();
    uint64_t iter = 0;
    uint32_t outer = 0;

    for (;;)
    {
        __syncthreads();
        if (threadIdx.x == 0) {
            if (__ldcg(&done) != 0 || (grind_wall_ns() - start_ns >= max_ns)) {
                sh.stop = 1;
            } else {
                if (outer > 0) {
                    grind_sha256_40(sh_rng, (uint64_t)outer, sh_rng);
                }
                WORD sw0 = ((WORD)d_alnum[sh_rng[0]  % 62] << 24)
                         | ((WORD)d_alnum[sh_rng[1]  % 62] << 16)
                         | ((WORD)d_alnum[sh_rng[2]  % 62] <<  8)
                         | ((WORD)d_alnum[sh_rng[3]  % 62]      );
                WORD sw1 = ((WORD)d_alnum[sh_rng[4]  % 62] << 24)
                         | ((WORD)d_alnum[sh_rng[5]  % 62] << 16)
                         | ((WORD)d_alnum[sh_rng[6]  % 62] <<  8)
                         | ((WORD)d_alnum[sh_rng[7]  % 62]      );
                WORD sw2 = ((WORD)d_alnum[sh_rng[8]  % 62] << 24)
                         | ((WORD)d_alnum[sh_rng[9]  % 62] << 16)
                         | ((WORD)d_alnum[sh_rng[10] % 62] <<  8)
                         | ((WORD)d_alnum[sh_rng[11] % 62]      );
                sh.sw0 = sw0; sh.sw1 = sw1; sh.sw2 = sw2;

                WORD a = d_sha_state_r7[0], b = d_sha_state_r7[1];
                WORD c = d_sha_state_r7[2], d = d_sha_state_r7[3];
                WORD e = d_sha_state_r7[4], f = d_sha_state_r7[5];
                WORD g = d_sha_state_r7[6], h = d_sha_state_r7[7];
                VANITY_SHA_R(0xD807AA98U, sw0);
                VANITY_SHA_R(0x12835B01U, sw1);
                VANITY_SHA_R(0x243185BEU, sw2);
                sh.sr10[0] = a; sh.sr10[1] = b; sh.sr10[2] = c; sh.sr10[3] = d;
                sh.sr10[4] = e; sh.sr10[5] = f; sh.sr10[6] = g;
                /* Hoist all w11-independent parts of Round 11 (saves 15 ALU ops/hash!). */
                sh.r11_t1_base = h + EP1(e) + CH(e, f, g) + 0x550C7DC3U;
                sh.r11_t2      = EP0(a) + MAJ(a, b, c);

                WORD w16 = d_sha_sig1_w14 + sw1 + d_sha_sig0_w0[0];
                WORD w17 = d_sha_sig1_w15 + sw2 + d_sha_sig0_w0[1];
                WORD c18 = SIG1(w16) + d_sha_sig0_w0[2];
                WORD w19 = SIG1(w17) + d_sha_W0_fixed[12] + d_sha_sig0_w0[3];
                WORD c20 = d_sha_W0_fixed[13] + d_sha_sig0_w0[4];
                WORD w21 = SIG1(w19) + d_sha_W0_fixed[14] + d_sha_sig0_w0[5];
                WORD c22 = d_sha_W0_fixed[15] + d_sha_sig0_w0[6];
                WORD w23 = SIG1(w21) + w16 + SIG0(sw0) + d_sha_W0_fixed[7];
                WORD c24 = w17 + SIG0(sw1) + sw0;
                WORD c25 = SIG1(w23) + SIG0(sw2) + sw1;
                WORD c26 = w19 + sw2;

                sh.w16 = w16; sh.w17 = w17; sh.c18 = c18; sh.w19 = w19;
                sh.c20 = c20; sh.w21 = w21; sh.c22 = c22; sh.w23 = w23;
                sh.c24 = c24; sh.c25 = c25; sh.c26 = c26;
            }
        }
        __syncthreads();
        if (sh.stop) {
            atomicAdd(&count, iter);
            return;
        }
        outer++;

        /* Sweep 26 x 26 = 676 hashes per thread in 'A'..'Z' x 'A'..'Z'.
           All threads execute the exact same 676 iterations in lockstep. */
        for (uint32_t d1 = 0; d1 < 26; ++d1) {
            WORD base_w11 = my_hi | ((0x41U + d1) << 8) | 0x41U;
            for (uint32_t d0 = 0; d0 < 26; ++d0) {
                WORD w11 = base_w11 + d0;

                /* Round 11 completed in 3 adds using hoisted r11_t1_base & r11_t2! */
                WORD t1_r11 = sh.r11_t1_base + w11;
                WORD a = sh.r11_t2 + t1_r11;
                WORD b = sh.sr10[0], c = sh.sr10[1], d = sh.sr10[2];
                WORD e = sh.sr10[3] + t1_r11;
                WORD f = sh.sr10[4], g = sh.sr10[5], h = sh.sr10[6];

                WORD W[16];
                W[0]  = sh.w16;
                W[1]  = sh.w17;
                WORD w18 = w11 + sh.c18;
                W[2]  = w18;
                W[3]  = sh.w19;
                WORD w20 = SIG1(w18) + sh.c20;
                W[4]  = w20;
                W[5]  = sh.w21;
                WORD w22 = SIG1(w20) + sh.c22;
                W[6]  = w22;
                W[7]  = sh.w23;
                WORD w24 = SIG1(w22) + sh.c24;
                W[8]  = w24;
                WORD w25 = w18 + sh.c25;
                W[9]  = w25;
                WORD w26 = SIG1(w24) + SIG0(w11) + sh.c26;
                W[10] = w26;
                WORD w27 = SIG1(w25) + w20 + d_sha_sig0_w0[7] + w11;
                W[11] = w27;
                W[12] = d_sha_W0_fixed[12];
                W[13] = d_sha_W0_fixed[13];
                W[14] = d_sha_W0_fixed[14];
                W[15] = d_sha_W0_fixed[15];

                VANITY_SHA_R_WK(d_sha_W0_K12_15[0]);
                VANITY_SHA_R_WK(d_sha_W0_K12_15[1]);
                VANITY_SHA_R_WK(d_sha_W0_K12_15[2]);
                VANITY_SHA_R_WK(d_sha_W0_K12_15[3]);

                VANITY_SHA_R(0xE49B69C1U, W[0]);  VANITY_SHA_R(0xEFBE4786U, W[1]);
                VANITY_SHA_R(0x0FC19DC6U, W[2]);  VANITY_SHA_R(0x240CA1CCU, W[3]);
                VANITY_SHA_R(0x2DE92C6FU, W[4]);  VANITY_SHA_R(0x4A7484AAU, W[5]);
                VANITY_SHA_R(0x5CB0A9DCU, W[6]);  VANITY_SHA_R(0x76F988DAU, W[7]);
                VANITY_SHA_R(0x983E5152U, W[8]);  VANITY_SHA_R(0xA831C66DU, W[9]);
                VANITY_SHA_R(0xB00327C8U, W[10]); VANITY_SHA_R(0xBF597FC7U, W[11]);

                SHA_R_ROLL(0xC6E00BF3U, 28); SHA_R_ROLL(0xD5A79147U, 29);
                SHA_R_ROLL(0x06CA6351U, 30); SHA_R_ROLL(0x14292967U, 31);
                SHA_R_ROLL(0x27B70A85U, 32); SHA_R_ROLL(0x2E1B2138U, 33);
                SHA_R_ROLL(0x4D2C6DFCU, 34); SHA_R_ROLL(0x53380D13U, 35);
                SHA_R_ROLL(0x650A7354U, 36); SHA_R_ROLL(0x766A0ABBU, 37);
                SHA_R_ROLL(0x81C2C92EU, 38); SHA_R_ROLL(0x92722C85U, 39);
                SHA_R_ROLL(0xA2BFE8A1U, 40); SHA_R_ROLL(0xA81A664BU, 41);
                SHA_R_ROLL(0xC24B8B70U, 42); SHA_R_ROLL(0xC76C51A3U, 43);
                SHA_R_ROLL(0xD192E819U, 44); SHA_R_ROLL(0xD6990624U, 45);
                SHA_R_ROLL(0xF40E3585U, 46); SHA_R_ROLL(0x106AA070U, 47);
                SHA_R_ROLL(0x19A4C116U, 48); SHA_R_ROLL(0x1E376C08U, 49);
                SHA_R_ROLL(0x2748774CU, 50); SHA_R_ROLL(0x34B0BCB5U, 51);
                SHA_R_ROLL(0x391C0CB3U, 52); SHA_R_ROLL(0x4ED8AA4AU, 53);
                SHA_R_ROLL(0x5B9CCA4FU, 54); SHA_R_ROLL(0x682E6FF3U, 55);
                SHA_R_ROLL(0x748F82EEU, 56); SHA_R_ROLL(0x78A5636FU, 57);
                SHA_R_ROLL(0x84C87814U, 58); SHA_R_ROLL(0x8CC70208U, 59);
                SHA_R_ROLL(0x90BEFFFAU, 60); SHA_R_ROLL(0xA4506CEBU, 61);
                SHA_R_ROLL(0xBEF9A3F7U, 62); SHA_R_ROLL(0xC67178F2U, 63);

                WORD s0 = 0x6a09e667U + a;
                WORD s1 = 0xbb67ae85U + b;
                WORD s2 = 0x3c6ef372U + c;
                WORD s3 = 0xa54ff53aU + d;
                WORD s4 = 0x510e527fU + e;
                WORD s5 = 0x9b05688cU + f;
                WORD s6 = 0x1f83d9abU + g;
                WORD s7 = 0x5be0cd19U + h;

                /* ── Block 1: pre-added W1+K from __constant__ memory ── */
                a = s0; b = s1; c = s2; d = s3;
                e = s4; f = s5; g = s6; h = s7;

#pragma unroll
                for (int r = 0; r < 63; ++r) {
                    VANITY_SHA_R_WK(d_sha_W1_K[r]);
                }

                bool maybe;
                if (PREFIX_FAST) {
                    /* Round 63: only need a_64 = t1 + t2 to form o0 = s0 + a_64!
                       s1..s7 are completely dead across all 64 rounds of Block 1! */
                    WORD t1 = h + EP1(e) + CH(e, f, g) + d_sha_W1_K[63];
                    WORD t2 = EP0(a) + MAJ(a, b, c);
                    WORD o0 = s0 + (t1 + t2);
                    maybe = vanity_ff_check_prefix32(o0);
                } else {
                    VANITY_SHA_R_WK(d_sha_W1_K[63]);
                    uint dig[8] = {
                        s0 + a, s1 + b, s2 + c, s3 + d,
                        s4 + e, s5 + f, s6 + g, s7 + h
                    };
                    maybe = vanity_ff_maybe_match(dig);
                }

                if (__builtin_expect(maybe, 0)) {
                    bool hit = vanity_grind_slow_verify_seed<MULTI>(
                        sh.sw0, sh.sw1, sh.sw2, w11,
                        target, target_len, suffix, suffix_len);
                    if (hit) {
                        if (atomicMax(&done, 1) == 0) {
                            WORD sw[4] = {sh.sw0, sh.sw1, sh.sw2, w11};
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                WORD w = sw[k];
                                out[4*k    ] = (uint8_t)(w >> 24);
                                out[4*k + 1] = (uint8_t)(w >> 16);
                                out[4*k + 2] = (uint8_t)(w >>  8);
                                out[4*k + 3] = (uint8_t)(w      );
                            }
                        }
                        sh.stop = 1;
                    }
                }
                iter++;
            }
        }
    }
}
