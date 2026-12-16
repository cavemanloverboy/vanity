#ifndef BS58_H
#define BS58_H

#include <stdint.h>
#include <string.h>

/* Defined in base58.cu. */
extern __device__ uint8_t const base58_chars[];
extern __device__ uint8_t const base58_chars_ci[];
extern __device__ uint const enc_table_32[8][8];
extern __constant__ uint8_t d_match_lut[58];

#ifndef VANITY_MAX_PATTERNS
#define VANITY_MAX_PATTERNS 64
#define VANITY_MAX_PATTERN_LEN 44
#endif

extern __constant__ uint32_t d_n_patterns;
extern __constant__ unsigned long long d_active_mask;
extern __constant__ uint8_t d_prefix_len[VANITY_MAX_PATTERNS];
extern __constant__ uint8_t d_suffix_len[VANITY_MAX_PATTERNS];
extern __constant__ uint8_t d_prefix[VANITY_MAX_PATTERNS][VANITY_MAX_PATTERN_LEN];
extern __constant__ uint8_t d_suffix[VANITY_MAX_PATTERNS][VANITY_MAX_PATTERN_LEN];

/* Fast-reject base58 filter uploaded to __constant__ memory.
   mode 0: disabled (always fall through to exact matcher)
   mode 1: prefix 32-bit intervals on state[0] (d_ff_count <= 16)
   mode 2: suffix mod 58^m (m <= 4) with magic multiply (d_ff_count <= 16 targets)
   mode 3: multi-pattern suffix mod 58 64-bit bitmask */
#define VANITY_FF_MAX 16
extern __constant__ uint32_t d_ff_mode;
extern __constant__ uint32_t d_ff_count;
extern __constant__ uint32_t d_ff_lo[VANITY_FF_MAX];
extern __constant__ uint32_t d_ff_span[VANITY_FF_MAX];
extern __constant__ uint32_t d_ff_suf_w[8];
extern __constant__ uint32_t d_ff_suf_mod;
extern __constant__ uint64_t d_ff_suf_magic;
extern __constant__ uint64_t d_ff_suf58_mask;

#ifdef __cplusplus
extern "C" {
#endif
void vanity_upload_pattern_table(const uint8_t *blob, uint64_t blob_len);
void vanity_upload_fast_filter(const uint8_t *blob, uint64_t blob_len, bool case_insensitive);
#ifdef __cplusplus
}
#endif

__device__ ulong fd_base58_encode_32(uint8_t *bytes, uint8_t *out, bool case_insensitive);

/* Fast-reject on state[0] alone (only valid when d_ff_mode == 1). */
static __device__ __forceinline__ bool vanity_ff_check_prefix32(uint w0)
{
    uint32_t n = d_ff_count;
    if (n == 1)
        return (w0 - d_ff_lo[0]) <= d_ff_span[0];
    if (n == 2)
        return ((w0 - d_ff_lo[0]) <= d_ff_span[0]) |
               ((w0 - d_ff_lo[1]) <= d_ff_span[1]);
    bool ok = false;
    for (uint32_t i = 0; i < n; ++i)
        ok |= ((w0 - d_ff_lo[i]) <= d_ff_span[i]);
    return ok;
}

/* Fast-reject on all 8 MSB-first words. Returns false only when a match is
   mathematically impossible; returns true to trigger exact verification. */
static __device__ __forceinline__ bool vanity_ff_maybe_match(const uint state[8])
{
    uint32_t mode = d_ff_mode;
    if (mode == 1) {
        return vanity_ff_check_prefix32(state[0]);
    }
    if (mode == 2 || mode == 3) {
        uint64_t acc = (uint64_t)state[7];
        acc += (uint64_t)state[6] * (uint64_t)d_ff_suf_w[6];
        acc += (uint64_t)state[5] * (uint64_t)d_ff_suf_w[5];
        acc += (uint64_t)state[4] * (uint64_t)d_ff_suf_w[4];
        acc += (uint64_t)state[3] * (uint64_t)d_ff_suf_w[3];
        acc += (uint64_t)state[2] * (uint64_t)d_ff_suf_w[2];
        acc += (uint64_t)state[1] * (uint64_t)d_ff_suf_w[1];
        acc += (uint64_t)state[0] * (uint64_t)d_ff_suf_w[0];
        uint64_t q = __umul64hi(acc, d_ff_suf_magic);
        uint32_t M = d_ff_suf_mod;
        uint64_t r = acc - q * (uint64_t)M;
        if (r >= (uint64_t)M) r -= (uint64_t)M;
        uint32_t rem = (uint32_t)r;
        if (mode == 3) {
            return ((d_ff_suf58_mask >> rem) & 1ULL) != 0ULL;
        }
        uint32_t n = d_ff_count;
        if (n == 1) return rem == d_ff_lo[0];
        bool ok = false;
        for (uint32_t i = 0; i < n; ++i)
            ok |= (rem == d_ff_lo[i]);
        return ok;
    }
    return true;
}

/* Sign-agnostic fast-reject directly on canonical little-endian y[0..7]
   (bit 31 of y[7] == 0). Tests both sign_x == 0 and sign_x == 1 for suffix
   modes so X * Z^{-1} can be completely skipped on non-matching Ed25519 keys! */
static __device__ __forceinline__ bool vanity_ff_maybe_match_yonly(const uint32_t yc[8])
{
    uint32_t mode = d_ff_mode;
    if (mode == 1) {
        return vanity_ff_check_prefix32(__byte_perm(yc[0], 0, 0x0123));
    }
    if (mode == 2 || mode == 3) {
        uint64_t acc = (uint64_t)__byte_perm(yc[7], 0, 0x0123);
        acc += (uint64_t)__byte_perm(yc[6], 0, 0x0123) * (uint64_t)d_ff_suf_w[6];
        acc += (uint64_t)__byte_perm(yc[5], 0, 0x0123) * (uint64_t)d_ff_suf_w[5];
        acc += (uint64_t)__byte_perm(yc[4], 0, 0x0123) * (uint64_t)d_ff_suf_w[4];
        acc += (uint64_t)__byte_perm(yc[3], 0, 0x0123) * (uint64_t)d_ff_suf_w[3];
        acc += (uint64_t)__byte_perm(yc[2], 0, 0x0123) * (uint64_t)d_ff_suf_w[2];
        acc += (uint64_t)__byte_perm(yc[1], 0, 0x0123) * (uint64_t)d_ff_suf_w[1];
        acc += (uint64_t)__byte_perm(yc[0], 0, 0x0123) * (uint64_t)d_ff_suf_w[0];
        uint64_t q = __umul64hi(acc, d_ff_suf_magic);
        uint32_t M = d_ff_suf_mod;
        uint64_t r = acc - q * (uint64_t)M;
        if (r >= (uint64_t)M) r -= (uint64_t)M;
        uint32_t rem0 = (uint32_t)r;
        uint32_t delta = (M == 58U) ? 12U : 128U;
        uint32_t rem1 = rem0 + delta;
        if (rem1 >= M) rem1 -= M;
        if (mode == 3) {
            return (((d_ff_suf58_mask >> rem0) | (d_ff_suf58_mask >> rem1)) & 1ULL) != 0ULL;
        }
        uint32_t n = d_ff_count;
        if (n == 1) return (rem0 == d_ff_lo[0]) | (rem1 == d_ff_lo[0]);
        bool ok = false;
        for (uint32_t i = 0; i < n; ++i)
            ok |= (rem0 == d_ff_lo[i]) | (rem1 == d_ff_lo[i]);
        return ok;
    }
    return true;
}

/* Word-form fused base58 encode + prefix/suffix match with early
   rejection. Caller passes the SHA-256 digest as 8 native uint words
   (state[0..7], MSB-first interpretation), avoiding the byte-emit /
   byte-load / byte-swap roundtrip that the byte-form caller forced
   us into previously. The two byte-swaps cancel exactly:
   binary[i] == state[i].

   `target` and `suffix` are arrays of canonical raw_base58 indices
   (0..57) precomputed on the host via gpu_grind_init. d_match_lut folds
   raw_base58 values into the same canonical space, so neither a
   b58_chars[] lookup nor a case_insensitive branch is in the path.

   Inlined into the call site so __launch_bounds__ register caps on the
   parent kernel apply transitively. */
static __device__ __forceinline__ bool fd_base58_check_match_32_words(const uint state[8],
                                                                       const uint8_t *target,
                                                                       ulong target_len,
                                                                       const uint8_t *suffix,
                                                                       ulong suffix_len)
{
    /* Count leading zero bytes of the big-endian byte view of state[].
       Each word contributes 0..4 leading zero bytes; advance through
       words that are entirely zero. __clz lowers to a single SFU op. */
    ulong in_leading_0s = 0UL;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        ulong lz_bytes = (ulong)((unsigned)__clz((int)state[i]) >> 3);
        in_leading_0s += lz_bytes;
        if (lz_bytes != 4UL) break;
    }

    ulong R1div = 656356768UL; /* = 58^5 */

    ulong intermediate[9] = {0};
    for (ulong i = 0UL; i < 8UL; i++)
        for (ulong j = 0UL; j < 8UL; j++)
            intermediate[j + 1UL] += (ulong)state[i] * (ulong)enc_table_32[i][j];

    for (ulong i = 8UL; i > 0UL; i--)
    {
        intermediate[i - 1UL] += (intermediate[i] / R1div);
        intermediate[i] %= R1div;
    }

    uint8_t raw_base58[45];
    ulong limbs_done = 0UL;
    #define VANITY_BS58_EMIT_LIMB(L) do { \
        uint v = (uint)intermediate[(L)]; \
        raw_base58[5UL*(L) + 4UL] = (uint8_t)((v / 1U) % 58U); \
        raw_base58[5UL*(L) + 3UL] = (uint8_t)((v / 58U) % 58U); \
        raw_base58[5UL*(L) + 2UL] = (uint8_t)((v / 3364U) % 58U); \
        raw_base58[5UL*(L) + 1UL] = (uint8_t)((v / 195112U) % 58U); \
        raw_base58[5UL*(L) + 0UL] = (uint8_t)(v / 11316496U); \
    } while (0)
    #define VANITY_BS58_ENSURE_LIMB(L) do { \
        while (limbs_done <= (L)) { VANITY_BS58_EMIT_LIMB(limbs_done); limbs_done++; } \
    } while (0)

    VANITY_BS58_ENSURE_LIMB(0UL);

    ulong raw_leading_0s = 0UL;
    while (raw_leading_0s < 45UL)
    {
        if (raw_leading_0s / 5UL >= limbs_done)
            VANITY_BS58_ENSURE_LIMB(raw_leading_0s / 5UL);
        if (raw_base58[raw_leading_0s])
            break;
        raw_leading_0s++;
    }

    ulong skip = raw_leading_0s - in_leading_0s;
    ulong encoded_length = 45UL - skip;

    for (ulong i = 0UL; i < target_len; i++)
    {
        ulong rb_idx = skip + i;
        VANITY_BS58_ENSURE_LIMB(rb_idx / 5UL);
        if (d_match_lut[raw_base58[rb_idx]] != target[i])
            return false;
    }

    if (suffix_len > 0UL)
    {
        ulong tail_start = skip + encoded_length - suffix_len;
        ulong last_limb = (skip + encoded_length - 1UL) / 5UL;
        VANITY_BS58_ENSURE_LIMB(last_limb);
        for (ulong i = 0UL; i < suffix_len; i++)
        {
            if (d_match_lut[raw_base58[tail_start + i]] != suffix[i])
                return false;
        }
    }

    return true;

    #undef VANITY_BS58_EMIT_LIMB
    #undef VANITY_BS58_ENSURE_LIMB
}

/* Multi-pattern: encode once, OR each pair from __constant__ SoA.
   Forceinlined only into the MULTI=true kernel (the 1-pattern kernel
   never calls this), so its registers cannot leak into that occupancy. */
static __device__ __forceinline__ bool fd_base58_check_match_any_32_words(const uint state[8])
{
    ulong in_leading_0s = 0UL;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        ulong lz_bytes = (ulong)((unsigned)__clz((int)state[i]) >> 3);
        in_leading_0s += lz_bytes;
        if (lz_bytes != 4UL) break;
    }

    ulong R1div = 656356768UL;
    ulong intermediate[9] = {0};
    for (ulong i = 0UL; i < 8UL; i++)
        for (ulong j = 0UL; j < 8UL; j++)
            intermediate[j + 1UL] += (ulong)state[i] * (ulong)enc_table_32[i][j];

    for (ulong i = 8UL; i > 0UL; i--)
    {
        intermediate[i - 1UL] += (intermediate[i] / R1div);
        intermediate[i] %= R1div;
    }

    uint8_t raw_base58[45];
    ulong limbs_done = 0UL;
    #define VANITY_BS58_EMIT_LIMB_M(L) do { \
        uint v = (uint)intermediate[(L)]; \
        raw_base58[5UL*(L) + 4UL] = (uint8_t)((v / 1U) % 58U); \
        raw_base58[5UL*(L) + 3UL] = (uint8_t)((v / 58U) % 58U); \
        raw_base58[5UL*(L) + 2UL] = (uint8_t)((v / 3364U) % 58U); \
        raw_base58[5UL*(L) + 1UL] = (uint8_t)((v / 195112U) % 58U); \
        raw_base58[5UL*(L) + 0UL] = (uint8_t)(v / 11316496U); \
    } while (0)
    #define VANITY_BS58_ENSURE_LIMB_M(L) do { \
        while (limbs_done <= (L)) { VANITY_BS58_EMIT_LIMB_M(limbs_done); limbs_done++; } \
    } while (0)

    VANITY_BS58_ENSURE_LIMB_M(0UL);

    ulong raw_leading_0s = 0UL;
    while (raw_leading_0s < 45UL)
    {
        if (raw_leading_0s / 5UL >= limbs_done)
            VANITY_BS58_ENSURE_LIMB_M(raw_leading_0s / 5UL);
        if (raw_base58[raw_leading_0s])
            break;
        raw_leading_0s++;
    }

    ulong skip = raw_leading_0s - in_leading_0s;
    ulong encoded_length = 45UL - skip;

    uint32_t n_pat = d_n_patterns;
    if (n_pat == 0)
        return true;

    for (uint32_t pi = 0; pi < n_pat; pi++)
    {
        if ((d_active_mask & (1ULL << pi)) == 0)
            continue;
        uint8_t plen = d_prefix_len[pi];
        uint8_t slen = d_suffix_len[pi];

        bool ok = true;
        for (ulong i = 0UL; i < (ulong)plen; i++)
        {
            ulong rb_idx = skip + i;
            VANITY_BS58_ENSURE_LIMB_M(rb_idx / 5UL);
            if (d_match_lut[raw_base58[rb_idx]] != d_prefix[pi][i])
            {
                ok = false;
                break;
            }
        }
        if (ok && slen > 0)
        {
            ulong tail_start = skip + encoded_length - (ulong)slen;
            ulong last_limb = (skip + encoded_length - 1UL) / 5UL;
            VANITY_BS58_ENSURE_LIMB_M(last_limb);
            for (ulong i = 0UL; i < (ulong)slen; i++)
            {
                if (d_match_lut[raw_base58[tail_start + i]] != d_suffix[pi][i])
                {
                    ok = false;
                    break;
                }
            }
        }
        if (ok)
            return true;
    }

    return false;

    #undef VANITY_BS58_EMIT_LIMB_M
    #undef VANITY_BS58_ENSURE_LIMB_M
}

#endif
