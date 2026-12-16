#include <string.h>
#include <cuda_runtime.h>
#include "base58.h"

__device__ uint8_t const base58_chars[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
// ci = case insensitive (map all uppercase to lowercase except for L)
__device__ uint8_t const base58_chars_ci[] = "123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";

/* Canonicalizing LUT for fd_base58_check_match_32. Uploaded once per
   launch by gpu_grind_init. In normal (case-sensitive) mode this is
   identity; in CI mode it folds the multiple raw indices that encode
   the same character to a single canonical index, so the inner compare
   is always raw_base58[i] -> d_match_lut[...] vs precomputed target. */
__constant__ uint8_t d_match_lut[58];

#include "pattern_table.h"

__constant__ uint32_t d_n_patterns;
__constant__ unsigned long long d_active_mask = ~0ULL;
__constant__ uint8_t d_prefix_len[VANITY_MAX_PATTERNS];
__constant__ uint8_t d_suffix_len[VANITY_MAX_PATTERNS];
__constant__ uint8_t d_prefix[VANITY_MAX_PATTERNS][VANITY_MAX_PATTERN_LEN];
__constant__ uint8_t d_suffix[VANITY_MAX_PATTERNS][VANITY_MAX_PATTERN_LEN];

__constant__ uint32_t d_ff_mode = 0;
__constant__ uint32_t d_ff_count = 0;
__constant__ uint32_t d_ff_lo[VANITY_FF_MAX];
__constant__ uint32_t d_ff_span[VANITY_FF_MAX];
__constant__ uint32_t d_ff_suf_w[8];
__constant__ uint32_t d_ff_suf_mod = 1;
__constant__ uint64_t d_ff_suf_magic = 0;
__constant__ uint64_t d_ff_suf58_mask = ~0ULL;

extern "C" void vanity_upload_pattern_table(const uint8_t *blob, uint64_t blob_len)
{
    uint8_t flat[VANITY_PT_SIZE];
    vanity_unpack_patterns(blob, blob_len, flat);
    uint32_t n = 0;
    memcpy(&n, flat + VANITY_PT_N, 4);
    cudaMemcpyToSymbol(d_n_patterns, &n, 4);
    cudaMemcpyToSymbol(d_prefix_len, flat + VANITY_PT_PLEN, VANITY_MAX_PATTERNS);
    cudaMemcpyToSymbol(d_suffix_len, flat + VANITY_PT_SLEN, VANITY_MAX_PATTERNS);
    cudaMemcpyToSymbol(d_prefix, flat + VANITY_PT_PREF,
                       VANITY_MAX_PATTERNS * VANITY_MAX_PATTERN_LEN);
    cudaMemcpyToSymbol(d_suffix, flat + VANITY_PT_SUF,
                       VANITY_MAX_PATTERNS * VANITY_MAX_PATTERN_LEN);
}

/* ─── host exact u256 helpers for fast-reject filter ─────────────────────── */

typedef struct { uint32_t w[8]; } ff_u256; /* big-endian: w[0] = MSB */

static int ff_u256_cmp(const ff_u256 *a, const ff_u256 *b)
{
    for (int i = 0; i < 8; ++i) {
        if (a->w[i] < b->w[i]) return -1;
        if (a->w[i] > b->w[i]) return 1;
    }
    return 0;
}

static bool ff_u256_mul_u32(const ff_u256 *a, uint32_t m, ff_u256 *out)
{
    uint64_t carry = 0;
    for (int i = 7; i >= 0; --i) {
        uint64_t prod = (uint64_t)a->w[i] * (uint64_t)m + carry;
        out->w[i] = (uint32_t)prod;
        carry = prod >> 32;
    }
    return carry != 0; /* true = overflow */
}

static bool ff_u256_mul_u64(const ff_u256 *a, uint64_t m, ff_u256 *out)
{
    /* Split m into lo32 + hi32 * 2^32. */
    uint32_t mlo = (uint32_t)m;
    uint32_t mhi = (uint32_t)(m >> 32);
    uint64_t acc[10] = {0};
    for (int i = 0; i < 8; ++i) {
        uint64_t p0 = (uint64_t)a->w[7 - i] * (uint64_t)mlo;
        acc[i]     += (uint32_t)p0;
        acc[i + 1] += p0 >> 32;
        uint64_t p1 = (uint64_t)a->w[7 - i] * (uint64_t)mhi;
        acc[i + 1] += (uint32_t)p1;
        acc[i + 2] += p1 >> 32;
    }
    uint64_t carry = 0;
    for (int i = 0; i < 10; ++i) {
        uint64_t v = acc[i] + carry;
        acc[i] = (uint32_t)v;
        carry = v >> 32;
    }
    if (carry || acc[8] || acc[9]) return true;
    for (int i = 0; i < 8; ++i) out->w[7 - i] = (uint32_t)acc[i];
    return false;
}

static void ff_u256_sub1(ff_u256 *a)
{
    for (int i = 7; i >= 0; --i) {
        if (a->w[i] > 0) { a->w[i]--; return; }
        a->w[i] = 0xFFFFFFFFU;
    }
}

/* Return all raw base58 indices (0..57) that canonicalize to `canon`. */
static int ff_expand_canon(uint8_t canon, bool ci, uint8_t out[2])
{
    if (!ci) { out[0] = canon; return 1; }
    static const char alpha_ci[59] =
        "123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";
    char ch = alpha_ci[canon];
    int n = 0;
    for (int i = 0; i < 58; ++i) {
        if (alpha_ci[i] == ch) out[n++] = (uint8_t)i;
    }
    return n;
}

typedef struct { uint32_t lo; uint32_t hi; } ff_iv;

static void ff_add_prefix_intervals(
    int z, const uint8_t *digits, int m,
    const ff_u256 pow58[45], const bool pow58_ovf[45],
    ff_iv *ivs, int *n_ivs, int max_ivs)
{
    /* Compute [min_x, max_x] for z leading zero bytes. */
    ff_u256 min_x = {{0}}, max_x = {{0}};
    if (z >= 4) {
        /* state[0] must be 0 */
        if (*n_ivs < max_ivs) { ivs[*n_ivs].lo = 0; ivs[*n_ivs].hi = 0; (*n_ivs)++; }
        return;
    }
    for (int b = z; b < 32; ++b) max_x.w[b / 4] |= 0xFFU << (24 - 8 * (b % 4));
    if (m == 0) {
        /* Prefix is all '1's: X in [0, max_x]. */
        if (*n_ivs < max_ivs) { ivs[*n_ivs].lo = 0; ivs[*n_ivs].hi = max_x.w[0]; (*n_ivs)++; }
        return;
    }
    /* Exactly z leading zero bytes: byte z is non-zero => X >= 256^(31 - z). */
    min_x.w[z / 4] |= 1U << (24 - 8 * (z % 4));

    uint64_t qval = 0;
    for (int i = 0; i < m; ++i) qval = qval * 58ULL + (uint64_t)digits[i];

    for (int L = m; L <= 44; ++L) {
        int shift = L - m;
        if (shift >= 45 || pow58_ovf[shift]) break;
        ff_u256 low;
        if (ff_u256_mul_u64(&pow58[shift], qval, &low)) break;
        if (L - 1 < 45 && !pow58_ovf[L - 1]) {
            if (ff_u256_cmp(&low, &pow58[L - 1]) < 0) low = pow58[L - 1];
        }
        ff_u256 high;
        if (ff_u256_mul_u64(&pow58[shift], qval + 1ULL, &high)) {
            high = max_x;
        } else {
            ff_u256_sub1(&high);
        }
        if (ff_u256_cmp(&low, &min_x) < 0) low = min_x;
        if (ff_u256_cmp(&high, &max_x) > 0) high = max_x;
        if (ff_u256_cmp(&low, &high) <= 0) {
            if (*n_ivs < max_ivs) {
                ivs[*n_ivs].lo = low.w[0];
                ivs[*n_ivs].hi = high.w[0];
                (*n_ivs)++;
            } else {
                *n_ivs = max_ivs + 1;
                return;
            }
        }
    }
}

static void ff_merge_intervals(ff_iv *ivs, int *n_ivs)
{
    int n = *n_ivs;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (ivs[j].lo < ivs[i].lo) { ff_iv t = ivs[i]; ivs[i] = ivs[j]; ivs[j] = t; }
    int out = 0;
    for (int i = 0; i < n; ++i) {
        if (out > 0 && (uint64_t)ivs[i].lo <= (uint64_t)ivs[out - 1].hi + 1ULL) {
            if (ivs[i].hi > ivs[out - 1].hi) ivs[out - 1].hi = ivs[i].hi;
        } else {
            ivs[out++] = ivs[i];
        }
    }
    *n_ivs = out;
}

extern "C" void vanity_upload_fast_filter(const uint8_t *blob, uint64_t blob_len, bool case_insensitive)
{
    uint32_t mode = 0, count = 0;
    uint32_t lo[VANITY_FF_MAX] = {0}, span[VANITY_FF_MAX] = {0};
    uint32_t suf_w[8] = {0};
    uint32_t suf_mod = 1;
    uint64_t suf_magic = 0;
    uint64_t suf58_mask = ~0ULL;

    uint8_t flat[VANITY_PT_SIZE];
    vanity_unpack_patterns(blob, blob_len, flat);
    uint32_t n_pat = 0;
    memcpy(&n_pat, flat + VANITY_PT_N, 4);
    const uint8_t *plens = flat + VANITY_PT_PLEN;
    const uint8_t *slens = flat + VANITY_PT_SLEN;
    const uint8_t *prefs = flat + VANITY_PT_PREF;
    const uint8_t *sufs  = flat + VANITY_PT_SUF;

    bool all_have_prefix = (n_pat > 0);
    bool all_have_suffix = (n_pat > 0);
    for (uint32_t pi = 0; pi < n_pat; ++pi) {
        if (plens[pi] == 0) all_have_prefix = false;
        if (slens[pi] == 0) all_have_suffix = false;
    }

    if (all_have_prefix) {
        ff_u256 pow58[45];
        bool pow58_ovf[45];
        memset(pow58, 0, sizeof(pow58));
        pow58[0].w[7] = 1;
        pow58_ovf[0] = false;
        for (int k = 1; k < 45; ++k) {
            if (pow58_ovf[k - 1]) {
                pow58_ovf[k] = true;
            } else {
                pow58_ovf[k] = ff_u256_mul_u32(&pow58[k - 1], 58U, &pow58[k]);
            }
        }

        ff_iv ivs[128];
        int n_ivs = 0;
        bool overflowed = false;

        for (uint32_t pi = 0; pi < n_pat && !overflowed; ++pi) {
            const uint8_t *p = prefs + pi * VANITY_MAX_PATTERN_LEN;
            int plen = (int)plens[pi];
            int z = 0;
            while (z < plen && p[z] == 0) z++;
            int rem = plen - z;
            if (rem == 0) {
                ff_add_prefix_intervals(z, NULL, 0, pow58, pow58_ovf, ivs, &n_ivs, 128);
            } else if (!case_insensitive) {
                int m = rem < 9 ? rem : 9;
                ff_add_prefix_intervals(z, p + z, m, pow58, pow58_ovf, ivs, &n_ivs, 128);
            } else {
                /* Expand up to 2 non-'1' chars for CI (<= 4 variants per pattern). */
                int m = rem < 2 ? rem : 2;
                uint8_t c0[2], c1[2];
                int n0 = ff_expand_canon(p[z], true, c0);
                int n1 = (m >= 2) ? ff_expand_canon(p[z + 1], true, c1) : 1;
                if (m == 1) c1[0] = 0;
                for (int i0 = 0; i0 < n0 && !overflowed; ++i0) {
                    for (int i1 = 0; i1 < n1 && !overflowed; ++i1) {
                        uint8_t q[2] = { c0[i0], c1[i1] };
                        ff_add_prefix_intervals(z, q, m, pow58, pow58_ovf, ivs, &n_ivs, 128);
                        if (n_ivs > 128) overflowed = true;
                    }
                }
            }
            if (n_ivs > 128) overflowed = true;
        }

        if (!overflowed && n_ivs > 0) {
            ff_merge_intervals(ivs, &n_ivs);
            if (n_ivs <= VANITY_FF_MAX) {
                mode = 1;
                count = (uint32_t)n_ivs;
                for (int i = 0; i < n_ivs; ++i) {
                    lo[i] = ivs[i].lo;
                    span[i] = ivs[i].hi - ivs[i].lo;
                }
            }
        }
    }

    if (mode == 0 && all_have_suffix) {
        if (n_pat == 1) {
            const uint8_t *s = sufs;
            int slen = (int)slens[0];
            int m = case_insensitive ? (slen < 2 ? slen : 2) : (slen < 4 ? slen : 4);
            uint32_t M = 1;
            for (int i = 0; i < m; ++i) M *= 58U;

            uint32_t targets[16];
            int nt = 0;
            if (!case_insensitive) {
                uint32_t val = 0;
                for (int i = slen - m; i < slen; ++i) val = val * 58U + s[i];
                targets[nt++] = val;
            } else {
                uint8_t c0[2], c1[2];
                int n0 = ff_expand_canon(s[slen - m], true, c0);
                int n1 = (m >= 2) ? ff_expand_canon(s[slen - 1], true, c1) : 1;
                for (int i0 = 0; i0 < n0; ++i0) {
                    for (int i1 = 0; i1 < n1; ++i1) {
                        uint32_t val = (m == 1) ? c0[i0] : ((uint32_t)c0[i0] * 58U + c1[i1]);
                        targets[nt++] = val;
                    }
                }
            }

            if (nt > 0 && nt <= VANITY_FF_MAX) {
                mode = 2;
                count = (uint32_t)nt;
                for (int i = 0; i < nt; ++i) lo[i] = targets[i];
                suf_mod = M;
                /* floor(2^64 / M) = (2^64 - 1) / M for M > 1. */
                suf_magic = (~0ULL) / (uint64_t)M;
                uint64_t w = 1;
                for (int i = 7; i >= 0; --i) {
                    suf_w[i] = (uint32_t)w;
                    w = (w << 32) % (uint64_t)M;
                }
            }
        } else {
            /* Multi-pattern suffix-only: 64-bit bitmask over last char (mod 58). */
            uint64_t mask = 0;
            for (uint32_t pi = 0; pi < n_pat; ++pi) {
                const uint8_t *s = sufs + pi * VANITY_MAX_PATTERN_LEN;
                uint8_t last = s[slens[pi] - 1];
                uint8_t cs[2];
                int nc = ff_expand_canon(last, case_insensitive, cs);
                for (int k = 0; k < nc; ++k) mask |= 1ULL << cs[k];
            }
            mode = 3;
            suf_mod = 58U;
            suf_magic = (~0ULL) / 58ULL;
            suf58_mask = mask;
            uint64_t w = 1;
            for (int i = 7; i >= 0; --i) {
                suf_w[i] = (uint32_t)w;
                w = (w << 32) % 58ULL;
            }
        }
    }

    cudaMemcpyToSymbol(d_ff_mode, &mode, sizeof(mode));
    cudaMemcpyToSymbol(d_ff_count, &count, sizeof(count));
    cudaMemcpyToSymbol(d_ff_lo, lo, sizeof(lo));
    cudaMemcpyToSymbol(d_ff_span, span, sizeof(span));
    cudaMemcpyToSymbol(d_ff_suf_w, suf_w, sizeof(suf_w));
    cudaMemcpyToSymbol(d_ff_suf_mod, &suf_mod, sizeof(suf_mod));
    cudaMemcpyToSymbol(d_ff_suf_magic, &suf_magic, sizeof(suf_magic));
    cudaMemcpyToSymbol(d_ff_suf58_mask, &suf58_mask, sizeof(suf58_mask));
}

#define BASE58_INVALID_CHAR ((uint8_t)255)
#define BASE58_INVERSE_TABLE_OFFSET ((uint8_t)'1')
#define BASE58_INVERSE_TABLE_SENTINEL ((uint8_t)(1UL + (uint8_t)('z') - BASE58_INVERSE_TABLE_OFFSET))
#define BAD BASE58_INVALID_CHAR

/* base58_inverse maps (character value - '1') to [0, 58).  Invalid
   base58 characters map to BASE58_INVALID_CHAR.  The character after
   what 'z' would map to also maps to BASE58_INVALID_CHAR to facilitate
   branchless lookups.  Don't make it static so that it can be used from
   tests. */

#define BAD BASE58_INVALID_CHAR

// uint8_t const base58_inverse[] = {
//     (uint8_t)0, (uint8_t)1, (uint8_t)2, (uint8_t)3, (uint8_t)4, (uint8_t)5, (uint8_t)6, (uint8_t)7, (uint8_t)8, (uint8_t)BAD,
//     (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)9, (uint8_t)10, (uint8_t)11, (uint8_t)12,
//     (uint8_t)13, (uint8_t)14, (uint8_t)15, (uint8_t)16, (uint8_t)BAD, (uint8_t)17, (uint8_t)18, (uint8_t)19, (uint8_t)20, (uint8_t)21,
//     (uint8_t)BAD, (uint8_t)22, (uint8_t)23, (uint8_t)24, (uint8_t)25, (uint8_t)26, (uint8_t)27, (uint8_t)28, (uint8_t)29, (uint8_t)30,
//     (uint8_t)31, (uint8_t)32, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)BAD, (uint8_t)33, (uint8_t)34,
//     (uint8_t)35, (uint8_t)36, (uint8_t)37, (uint8_t)38, (uint8_t)39, (uint8_t)40, (uint8_t)41, (uint8_t)42, (uint8_t)43, (uint8_t)BAD,
//     (uint8_t)44, (uint8_t)45, (uint8_t)46, (uint8_t)47, (uint8_t)48, (uint8_t)49, (uint8_t)50, (uint8_t)51, (uint8_t)52, (uint8_t)53,
//     (uint8_t)54, (uint8_t)55, (uint8_t)56, (uint8_t)57, (uint8_t)BAD};

#undef BAD

#define N 32
#define INTERMEDIATE_SZ (9UL) /* Computed by ceil(log_(58^5) (256^32-1)) */
#define BINARY_SZ ((ulong)N / 4UL)

/* Contains the unique values less than 58^5 such that:
     2^(32*(7-j)) = sum_k table[j][k]*58^(5*(7-k))

   The second dimension of this table is actually ceil(log_(58^5)
   (2^(32*(BINARY_SZ-1))), but that's almost always INTERMEDIATE_SZ-1 */

__device__ uint const enc_table_32[8][8] = {
    {513735U, 77223048U, 437087610U, 300156666U, 605448490U, 214625350U, 141436834U, 379377856U},
    {0U, 78508U, 646269101U, 118408823U, 91512303U, 209184527U, 413102373U, 153715680U},
    {0U, 0U, 11997U, 486083817U, 3737691U, 294005210U, 247894721U, 289024608U},
    {0U, 0U, 0U, 1833U, 324463681U, 385795061U, 551597588U, 21339008U},
    {0U, 0U, 0U, 0U, 280U, 127692781U, 389432875U, 357132832U},
    {0U, 0U, 0U, 0U, 0U, 42U, 537767569U, 410450016U},
    {0U, 0U, 0U, 0U, 0U, 0U, 6U, 356826688U},
    {0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U}};

/* Contains the unique values less than 2^32 such that:
     58^(5*(8-j)) = sum_k table[j][k]*2^(32*(7-k)) */

// __device__ uint const dec_table_32[INTERMEDIATE_SZ][BINARY_SZ] = {
//     {1277U, 2650397687U, 3801011509U, 2074386530U, 3248244966U, 687255411U, 2959155456U, 0U},
//     {0U, 8360U, 1184754854U, 3047609191U, 3418394749U, 132556120U, 1199103528U, 0U},
//     {0U, 0U, 54706U, 2996985344U, 1834629191U, 3964963911U, 485140318U, 1073741824U},
//     {0U, 0U, 0U, 357981U, 1476998812U, 3337178590U, 1483338760U, 4194304000U},
//     {0U, 0U, 0U, 0U, 2342503U, 3052466824U, 2595180627U, 17825792U},
//     {0U, 0U, 0U, 0U, 0U, 15328518U, 1933902296U, 4063920128U},
//     {0U, 0U, 0U, 0U, 0U, 0U, 100304420U, 3355157504U},
//     {0U, 0U, 0U, 0U, 0U, 0U, 0U, 656356768U},
//     {0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U}};

////////

/* Declares conversion functions to/from base58 for a specific size of
   binary data.

   To use this template, define:

     N: the length of the binary data (in bytes) to convert.  N must be
         32 or 64 in the current implementation.
     INTERMEDIATE_SZ: ceil(log_(58^5) ( (256^N) - 1)). In an ideal
         world, this could be computed from N, but there's no way the
         preprocessor can do math like that.
     BINARY_SIZE: N/4.  Define it yourself to facilitate declaring the
         required tables.

   INTERMEDIATE_SZ and BINARY_SZ should expand to ulongs while N should
   be an integer literal.

   Expects that enc_table_N, dec_table_N, and FD_BASE58_ENCODED_N_SZ
   exist (substituting the numeric value of N).

   This file is safe for inclusion multiple times. */

#define BYTE_CNT ((ulong)N)
#define SUFFIX(s) FD_EXPAND_THEN_CONCAT3(s, _, N)
#define ENCODED_SZ() FD_EXPAND_THEN_CONCAT3(FD_BASE58_ENCODED_, N, _SZ)
#define RAW58_SZ (INTERMEDIATE_SZ * 5UL)

#if FD_HAS_AVX
#define INTERMEDIATE_SZ_W_PADDING FD_ULONG_ALIGN_UP(INTERMEDIATE_SZ, 4UL)
#else
#define INTERMEDIATE_SZ_W_PADDING INTERMEDIATE_SZ
#endif

__device__ ulong fd_base58_encode_32(uint8_t *bytes,
                                    uint8_t *out,
                                    bool case_insensitive)
{
    ulong in_leading_0s = 0UL;
    for (; in_leading_0s < BYTE_CNT; in_leading_0s++)
        if (bytes[in_leading_0s])
            break;

    /* X = sum_i bytes[i] * 2^(8*(BYTE_CNT-1-i)) */

    /* Convert N to 32-bit limbs:
       X = sum_i binary[i] * 2^(32*(BINARY_SZ-1-i)) */
    uint binary[BINARY_SZ];
    for (ulong i = 0UL; i < BINARY_SZ; i++)
    {
        uint u32;
        memcpy(&u32, &bytes[i * sizeof(uint)], 4);
        binary[i] = ((u32 & 0x000000FF) << 24) |
                    ((u32 & 0x0000FF00) << 8) |
                    ((u32 & 0x00FF0000) >> 8) |
                    ((u32 & 0xFF000000) >> 24);
    }

    ulong R1div = 656356768UL; /* = 58^5 */

    /* Convert to the intermediate format:
         X = sum_i intermediate[i] * 58^(5*(INTERMEDIATE_SZ-1-i))
       Initially, we don't require intermediate[i] < 58^5, but we do want
       to make sure the sums don't overflow. */

    ulong intermediate[INTERMEDIATE_SZ_W_PADDING] = {0};

    /* The worst case is if binary[7] is (2^32)-1. In that case
       intermediate[8] will be be just over 2^63, which is fine. */

    for (ulong i = 0UL; i < BINARY_SZ; i++)
        for (ulong j = 0UL; j < INTERMEDIATE_SZ - 1UL; j++)
            intermediate[j + 1UL] += (ulong)binary[i] * (ulong)enc_table_32[i][j];

    /* Now we make sure each term is less than 58^5. Again, we have to be
       a bit careful of overflow.

       For N==32, in the worst case, as before, intermediate[8] will be
       just over 2^63 and intermediate[7] will be just over 2^62.6.  In
       the first step, we'll add floor(intermediate[8]/58^5) to
       intermediate[7].  58^5 is pretty big though, so intermediate[7]
       barely budges, and this is still fine.

       For N==64, in the worst case, the biggest entry in intermediate at
       this point is 2^63.87, and in the worst case, we add (2^64-1)/58^5,
       which is still about 2^63.87. */

    for (ulong i = INTERMEDIATE_SZ - 1UL; i > 0UL; i--)
    {
        intermediate[i - 1UL] += (intermediate[i] / R1div);
        intermediate[i] %= R1div;
    }

    /* Convert intermediate form to base 58.  This form of conversion
       exposes tons of ILP, but it's more than the CPU can take advantage
       of.
         X = sum_i raw_base58[i] * 58^(RAW58_SZ-1-i) */

    uint8_t raw_base58[RAW58_SZ];
    for (ulong i = 0UL; i < INTERMEDIATE_SZ; i++)
    {
        /* We know intermediate[ i ] < 58^5 < 2^32 for all i, so casting to
           a uint is safe.  GCC doesn't seem to be able to realize this, so
           when it converts ulong/ulong to a magic multiplication, it
           generates the single-op 64b x 64b -> 128b mul instruction.  This
           hurts the CPU's ability to take advantage of the ILP here. */
        uint v = (uint)intermediate[i];
        raw_base58[5UL * i + 4UL] = (uint8_t)((v / 1U) % 58U);
        raw_base58[5UL * i + 3UL] = (uint8_t)((v / 58U) % 58U);
        raw_base58[5UL * i + 2UL] = (uint8_t)((v / 3364U) % 58U);
        raw_base58[5UL * i + 1UL] = (uint8_t)((v / 195112U) % 58U);
        raw_base58[5UL * i + 0UL] = (uint8_t)(v / 11316496U); /* We know this one is less than 58 */
    }

    /* Finally, actually convert to the string.  We have to ignore all the
       leading zeros in raw_base58 and instead insert in_leading_0s
       leading '1' characters.  We can show that raw_base58 actually has
       at least in_leading_0s, so we'll do this by skipping the first few
       leading zeros in raw_base58. */

    ulong raw_leading_0s = 0UL;
    for (; raw_leading_0s < RAW58_SZ; raw_leading_0s++)
        if (raw_base58[raw_leading_0s])
            break;

    /* It's not immediately obvious that raw_leading_0s >= in_leading_0s,
       but it's true.  In base b, X has floor(log_b X)+1 digits.  That
       means in_leading_0s = N-1-floor(log_256 X) and raw_leading_0s =
       RAW58_SZ-1-floor(log_58 X).  Let X<256^N be given and consider:

       raw_leading_0s - in_leading_0s =
         =  RAW58_SZ-N + floor( log_256 X ) - floor( log_58 X )
         >= RAW58_SZ-N - 1 + ( log_256 X - log_58 X ) .

       log_256 X - log_58 X is monotonically decreasing for X>0, so it
       achieves it minimum at the maximum possible value for X, i.e.
       256^N-1.
         >= RAW58_SZ-N-1 + log_256(256^N-1) - log_58(256^N-1)

       When N==32, RAW58_SZ is 45, so this gives skip >= 0.29
       When N==64, RAW58_SZ is 90, so this gives skip >= 1.59.

       Regardless, raw_leading_0s - in_leading_0s >= 0. */

    const uint8_t *b58_chars;
    if (case_insensitive)
    {
        b58_chars = base58_chars_ci;
    }
    else
    {
        b58_chars = base58_chars;
    }

    ulong skip = raw_leading_0s - in_leading_0s;
    ulong encoded_length = RAW58_SZ - skip;
    
    for (ulong i = 0UL; i < encoded_length; i++)
        out[i] = b58_chars[raw_base58[skip + i]];
    
    out[encoded_length] = '\0';

    return encoded_length;
}

#undef RAW58_SZ
#undef ENCODED_SZ
#undef SUFFIX

#undef BINARY_SZ
#undef BYTE_CNT
#undef INTERMEDIATE_SZ
#undef N