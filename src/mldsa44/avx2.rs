//! AVX2 4-lane (+ optional SHA-NI) ML-DSA-44 backend.
//!
//! Architecture:
//! - 4-way parallel Keccak-f[1600] (`keccak_f1600_x4` in `[__m256i; 25]`) for:
//!   - Batched 4-key `H(xi || 0x04 || 0x04)` -> `(rho, rho')`
//!   - 4-lane `ExpandS(rho')` (`s1[0..4]`, `s2[0..4]`)
//!   - 4-lane row-streaming `ExpandA(rho)` (`A[i][0..4]` per row) with AVX2 `rej_uniform`
//! - 8x i32 AVX2 NTT, INTT (with fused final `F` scaling), 4-term fused-accumulator
//!   pointwise MAC, canonical reduction, and `Power2Round` packing
//! - Dual-path hoisted SIMD-0759 SHA-256 bump sweep:
//!   - SHA-NI path (`avx2,sha,ssse3,sse4.1`): 2-way interleaved Block 0 (hoisted rounds 0..9)
//!     and 4-way interleaved Block 1 (precomputed `TYPED_SIGNER_W1_K`), plus 2-way interleaved
//!     SHA-NI for `pk_hash`.
//!   - Pure AVX2 fallback (`avx2`): 8-way SIMD SHA-256 sweeping 8 bumps simultaneously
//!     (hoisted rounds 0..10 + precomputed `TYPED_SIGNER_W1_K`).

#![allow(clippy::missing_safety_doc)]

use super::params::BumpMode;
use crate::fast::MatchTargets;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::params::{
    verify_bump, F_INTT_FROM_PW, KECCAK_RC, Q, QINV, SHA256_IV, SHA256_K, TYPED_SIGNER_STATE_R2,
    TYPED_SIGNER_W1_K, ZETAS,
};

#[cfg(target_arch = "x86_64")]
use rand::{rngs::StdRng, RngCore, SeedableRng};

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn has_sha_ni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("sha")
            && is_x86_feature_detected!("ssse3")
            && is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ─── Compile-time precomputed tables (NTT, INTT, SHA-256) ───────────────────

#[cfg(target_arch = "x86_64")]
const fn mont_mul_const(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let t = (prod as i32).wrapping_mul(QINV) as i64;
    ((prod - t * (Q as i64)) >> 32) as i32
}

/// `ZETAS[k].wrapping_mul(QINV)` for 1-instruction `t = mullo(a, z_qinv)`.
#[cfg(target_arch = "x86_64")]
const ZETAS_QINV: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = ZETAS[i].wrapping_mul(QINV);
        i += 1;
    }
    out
};

/// `-ZETAS[k]` for INTT.
#[cfg(target_arch = "x86_64")]
const NEG_ZETAS: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = -ZETAS[i];
        i += 1;
    }
    out
};

/// `(-ZETAS[k]).wrapping_mul(QINV)` for INTT.
#[cfg(target_arch = "x86_64")]
const NEG_ZETAS_QINV: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = (-ZETAS[i]).wrapping_mul(QINV);
        i += 1;
    }
    out
};

/// Fused final-layer INTT scaling constants:
/// - `F_INTT = F_INTT_FROM_PW = 41_978`
/// - `F_INTT_ZETA1 = mont_mul(-ZETAS[1], F_INTT_FROM_PW)`
#[cfg(target_arch = "x86_64")]
const F_INTT_QINV: i32 = F_INTT_FROM_PW.wrapping_mul(QINV);
#[cfg(target_arch = "x86_64")]
const F_INTT_ZETA1: i32 = mont_mul_const(-ZETAS[1], F_INTT_FROM_PW);
#[cfg(target_arch = "x86_64")]
const F_INTT_ZETA1_QINV: i32 = F_INTT_ZETA1.wrapping_mul(QINV);

/// Forward NTT `len = 4` twiddle vectors (16 pairs of vectors, `[z0*4, z1*4]`).
#[cfg(target_arch = "x86_64")]
const NTT_L4_Z: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let z0 = ZETAS[32 + 2 * b];
        let z1 = ZETAS[32 + 2 * b + 1];
        out[b] = [z0, z0, z0, z0, z1, z1, z1, z1];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const NTT_L4_ZQ: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let mut i = 0;
        while i < 8 {
            out[b][i] = NTT_L4_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Forward NTT `len = 2` twiddle vectors (`[z0, z0, z1, z1, z2, z2, z3, z3]`).
#[cfg(target_arch = "x86_64")]
const NTT_L2_Z: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let z0 = ZETAS[64 + 4 * b];
        let z1 = ZETAS[64 + 4 * b + 1];
        let z2 = ZETAS[64 + 4 * b + 2];
        let z3 = ZETAS[64 + 4 * b + 3];
        out[b] = [z0, z0, z1, z1, z2, z2, z3, z3];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const NTT_L2_ZQ: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let mut i = 0;
        while i < 8 {
            out[b][i] = NTT_L2_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Forward NTT `len = 1` twiddle vectors matching `shuffle_ps::<0x88/0xDD>` order:
/// `[z0, z2, z1, z3, z4, z6, z5, z7]`.
#[cfg(target_arch = "x86_64")]
const NTT_L1_Z: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let base = 128 + 8 * b;
        out[b] = [
            ZETAS[base],
            ZETAS[base + 2],
            ZETAS[base + 1],
            ZETAS[base + 3],
            ZETAS[base + 4],
            ZETAS[base + 6],
            ZETAS[base + 5],
            ZETAS[base + 7],
        ];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const NTT_L1_ZQ: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let mut i = 0;
        while i < 8 {
            out[b][i] = NTT_L1_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Inverse NTT `len = 1` twiddle vectors (`-ZETAS[255 - g]` in `shuffle_ps` order).
#[cfg(target_arch = "x86_64")]
const INTT_L1_Z: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let g = 8 * b;
        out[b] = [
            -ZETAS[255 - g],
            -ZETAS[255 - (g + 2)],
            -ZETAS[255 - (g + 1)],
            -ZETAS[255 - (g + 3)],
            -ZETAS[255 - (g + 4)],
            -ZETAS[255 - (g + 6)],
            -ZETAS[255 - (g + 5)],
            -ZETAS[255 - (g + 7)],
        ];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const INTT_L1_ZQ: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let mut i = 0;
        while i < 8 {
            out[b][i] = INTT_L1_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Inverse NTT `len = 2` twiddle vectors (`-ZETAS[127 - g]`).
#[cfg(target_arch = "x86_64")]
const INTT_L2_Z: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let g = 4 * b;
        let z0 = -ZETAS[127 - g];
        let z1 = -ZETAS[127 - (g + 1)];
        let z2 = -ZETAS[127 - (g + 2)];
        let z3 = -ZETAS[127 - (g + 3)];
        out[b] = [z0, z0, z1, z1, z2, z2, z3, z3];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const INTT_L2_ZQ: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let mut i = 0;
        while i < 8 {
            out[b][i] = INTT_L2_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Inverse NTT `len = 4` twiddle vectors (`-ZETAS[63 - g]`).
#[cfg(target_arch = "x86_64")]
const INTT_L4_Z: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let g = 2 * b;
        let z0 = -ZETAS[63 - g];
        let z1 = -ZETAS[63 - (g + 1)];
        out[b] = [z0, z0, z0, z0, z1, z1, z1, z1];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const INTT_L4_ZQ: [[i32; 8]; 16] = {
    let mut out = [[0i32; 8]; 16];
    let mut b = 0;
    while b < 16 {
        let mut i = 0;
        while i < 8 {
            out[b][i] = INTT_L4_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Nibble-to-eta2 lookup table (`2 - (n % 5)` for `n < 15`, unused for 15).
#[cfg(target_arch = "x86_64")]
const ETA2_LUT: [i32; 16] = [2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 0];

/// 16-byte aligned SHA-256 round constants grouped in 4s for SHA-NI loads.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
struct ShaK4([[u32; 4]; 16]);

#[cfg(target_arch = "x86_64")]
static SHA256_K4: ShaK4 = {
    let mut out = [[0u32; 4]; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = [
            SHA256_K[4 * i],
            SHA256_K[4 * i + 1],
            SHA256_K[4 * i + 2],
            SHA256_K[4 * i + 3],
        ];
        i += 1;
    }
    ShaK4(out)
};

/// 16-byte aligned precomputed `W1[r] + K[r]` for Block 1 of typed-signer SHA-256.
#[cfg(target_arch = "x86_64")]
static TYPED_SIGNER_W1_K4: ShaK4 = {
    let mut out = [[0u32; 4]; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = [
            TYPED_SIGNER_W1_K[4 * i],
            TYPED_SIGNER_W1_K[4 * i + 1],
            TYPED_SIGNER_W1_K[4 * i + 2],
            TYPED_SIGNER_W1_K[4 * i + 3],
        ];
        i += 1;
    }
    ShaK4(out)
};

// ─── 4-Way Parallel Keccak-f[1600] in AVX2 ──────────────────────────────────

#[cfg(target_arch = "x86_64")]
macro_rules! rol64_x4 {
    ($x:expr, 1) => {{
        let v = $x;
        _mm256_or_si256(_mm256_add_epi64(v, v), _mm256_srli_epi64::<63>(v))
    }};
    ($x:expr, 2) => {{
        let v = $x;
        let v2 = _mm256_add_epi64(v, v);
        _mm256_or_si256(_mm256_add_epi64(v2, v2), _mm256_srli_epi64::<62>(v))
    }};
    ($x:expr, $n:literal) => {
        _mm256_or_si256(
            _mm256_slli_epi64::<$n>($x),
            _mm256_srli_epi64::<{ 64 - $n }>($x),
        )
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn keccak_round_x4(
    a: &[__m256i; 25],
    e: &mut [__m256i; 25],
    rc: u64,
    rot8: __m256i,
    rot56: __m256i,
) {
    // Theta
    let c0 = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_xor_si256(a[0], a[5]), _mm256_xor_si256(a[10], a[15])),
        a[20],
    );
    let c1 = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_xor_si256(a[1], a[6]), _mm256_xor_si256(a[11], a[16])),
        a[21],
    );
    let c2 = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_xor_si256(a[2], a[7]), _mm256_xor_si256(a[12], a[17])),
        a[22],
    );
    let c3 = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_xor_si256(a[3], a[8]), _mm256_xor_si256(a[13], a[18])),
        a[23],
    );
    let c4 = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_xor_si256(a[4], a[9]), _mm256_xor_si256(a[14], a[19])),
        a[24],
    );

    let d0 = _mm256_xor_si256(c4, rol64_x4!(c1, 1));
    let d1 = _mm256_xor_si256(c0, rol64_x4!(c2, 1));
    let d2 = _mm256_xor_si256(c1, rol64_x4!(c3, 1));
    let d3 = _mm256_xor_si256(c2, rol64_x4!(c4, 1));
    let d4 = _mm256_xor_si256(c3, rol64_x4!(c0, 1));

    // Row 0 (y' = 0)
    let b0 = _mm256_xor_si256(a[0], d0);
    let b1 = rol64_x4!(_mm256_xor_si256(a[6], d1), 44);
    let b2 = rol64_x4!(_mm256_xor_si256(a[12], d2), 43);
    let b3 = rol64_x4!(_mm256_xor_si256(a[18], d3), 21);
    let b4 = rol64_x4!(_mm256_xor_si256(a[24], d4), 14);
    e[0] = _mm256_xor_si256(
        _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2)),
        _mm256_set1_epi64x(rc as i64),
    );
    e[1] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
    e[2] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
    e[3] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
    e[4] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));

    // Row 1 (y' = 1)
    let b0 = rol64_x4!(_mm256_xor_si256(a[3], d3), 28);
    let b1 = rol64_x4!(_mm256_xor_si256(a[9], d4), 20);
    let b2 = rol64_x4!(_mm256_xor_si256(a[10], d0), 3);
    let b3 = rol64_x4!(_mm256_xor_si256(a[16], d1), 45);
    let b4 = rol64_x4!(_mm256_xor_si256(a[22], d2), 61);
    e[5] = _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2));
    e[6] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
    e[7] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
    e[8] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
    e[9] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));

    // Row 2 (y' = 2)
    let b0 = rol64_x4!(_mm256_xor_si256(a[1], d1), 1);
    let b1 = rol64_x4!(_mm256_xor_si256(a[7], d2), 6);
    let b2 = rol64_x4!(_mm256_xor_si256(a[13], d3), 25);
    let b3 = _mm256_shuffle_epi8(_mm256_xor_si256(a[19], d4), rot8);
    let b4 = rol64_x4!(_mm256_xor_si256(a[20], d0), 18);
    e[10] = _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2));
    e[11] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
    e[12] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
    e[13] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
    e[14] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));

    // Row 3 (y' = 3)
    let b0 = rol64_x4!(_mm256_xor_si256(a[4], d4), 27);
    let b1 = rol64_x4!(_mm256_xor_si256(a[5], d0), 36);
    let b2 = rol64_x4!(_mm256_xor_si256(a[11], d1), 10);
    let b3 = rol64_x4!(_mm256_xor_si256(a[17], d2), 15);
    let b4 = _mm256_shuffle_epi8(_mm256_xor_si256(a[23], d3), rot56);
    e[15] = _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2));
    e[16] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
    e[17] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
    e[18] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
    e[19] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));

    // Row 4 (y' = 4)
    let b0 = rol64_x4!(_mm256_xor_si256(a[2], d2), 62);
    let b1 = rol64_x4!(_mm256_xor_si256(a[8], d3), 55);
    let b2 = rol64_x4!(_mm256_xor_si256(a[14], d4), 39);
    let b3 = rol64_x4!(_mm256_xor_si256(a[15], d0), 41);
    let b4 = rol64_x4!(_mm256_xor_si256(a[21], d1), 2);
    e[20] = _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2));
    e[21] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
    e[22] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
    e[23] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
    e[24] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn keccak_f1600_x4(state: &mut [__m256i; 25]) {
    // Byte-rotate masks for rot-left by 8 and 56 bits (moves shifts off Zen 2 FP2!)
    let rot8 = _mm256_setr_epi8(
        7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9, 10, 11, 12, 13, 14, 7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9,
        10, 11, 12, 13, 14,
    );
    let rot56 = _mm256_setr_epi8(
        1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11,
        12, 13, 14, 15, 8,
    );

    let mut a = *state;
    let mut e = [_mm256_setzero_si256(); 25];
    let mut r = 0;
    while r < 24 {
        keccak_round_x4(&a, &mut e, KECCAK_RC[r], rot8, rot56);
        keccak_round_x4(&e, &mut a, KECCAK_RC[r + 1], rot8, rot56);
        r += 2;
    }
    *state = a;
}

/// Transpose 4×4 `u64` words from `state[word_off..word_off+4]` into 4 lane buffers.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x4_u64_store(
    w0: __m256i,
    w1: __m256i,
    w2: __m256i,
    w3: __m256i,
    p0: *mut u8,
    p1: *mut u8,
    p2: *mut u8,
    p3: *mut u8,
) {
    let t0 = _mm256_unpacklo_epi64(w0, w1);
    let t1 = _mm256_unpackhi_epi64(w0, w1);
    let t2 = _mm256_unpacklo_epi64(w2, w3);
    let t3 = _mm256_unpackhi_epi64(w2, w3);

    let l0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
    let l1 = _mm256_permute2x128_si256::<0x20>(t1, t3);
    let l2 = _mm256_permute2x128_si256::<0x31>(t0, t2);
    let l3 = _mm256_permute2x128_si256::<0x31>(t1, t3);

    _mm256_storeu_si256(p0 as *mut __m256i, l0);
    _mm256_storeu_si256(p1 as *mut __m256i, l1);
    _mm256_storeu_si256(p2 as *mut __m256i, l2);
    _mm256_storeu_si256(p3 as *mut __m256i, l3);
}

/// Extract 136 bytes (SHAKE256 rate = 17 u64s) per lane into `out[0..4][0..136]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn extract_shake256_x4(st: &[__m256i; 25], out: &mut [[u8; 144]; 4]) {
    let p0 = out[0].as_mut_ptr();
    let p1 = out[1].as_mut_ptr();
    let p2 = out[2].as_mut_ptr();
    let p3 = out[3].as_mut_ptr();
    transpose_4x4_u64_store(st[0], st[1], st[2], st[3], p0, p1, p2, p3);
    transpose_4x4_u64_store(
        st[4],
        st[5],
        st[6],
        st[7],
        p0.add(32),
        p1.add(32),
        p2.add(32),
        p3.add(32),
    );
    transpose_4x4_u64_store(
        st[8],
        st[9],
        st[10],
        st[11],
        p0.add(64),
        p1.add(64),
        p2.add(64),
        p3.add(64),
    );
    transpose_4x4_u64_store(
        st[12],
        st[13],
        st[14],
        st[15],
        p0.add(96),
        p1.add(96),
        p2.add(96),
        p3.add(96),
    );
    let mut last = [0u64; 4];
    _mm256_storeu_si256(last.as_mut_ptr() as *mut __m256i, st[16]);
    *(p0.add(128) as *mut u64) = last[0];
    *(p1.add(128) as *mut u64) = last[1];
    *(p2.add(128) as *mut u64) = last[2];
    *(p3.add(128) as *mut u64) = last[3];
}

/// Extract 168 bytes (SHAKE128 rate = 21 u64s) per lane into `out[0..4][0..168]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn extract_shake128_x4(st: &[__m256i; 25], out: &mut [[u8; 176]; 4]) {
    let p0 = out[0].as_mut_ptr();
    let p1 = out[1].as_mut_ptr();
    let p2 = out[2].as_mut_ptr();
    let p3 = out[3].as_mut_ptr();
    transpose_4x4_u64_store(st[0], st[1], st[2], st[3], p0, p1, p2, p3);
    transpose_4x4_u64_store(
        st[4],
        st[5],
        st[6],
        st[7],
        p0.add(32),
        p1.add(32),
        p2.add(32),
        p3.add(32),
    );
    transpose_4x4_u64_store(
        st[8],
        st[9],
        st[10],
        st[11],
        p0.add(64),
        p1.add(64),
        p2.add(64),
        p3.add(64),
    );
    transpose_4x4_u64_store(
        st[12],
        st[13],
        st[14],
        st[15],
        p0.add(96),
        p1.add(96),
        p2.add(96),
        p3.add(96),
    );
    transpose_4x4_u64_store(
        st[16],
        st[17],
        st[18],
        st[19],
        p0.add(128),
        p1.add(128),
        p2.add(128),
        p3.add(128),
    );
    let mut last = [0u64; 4];
    _mm256_storeu_si256(last.as_mut_ptr() as *mut __m256i, st[20]);
    *(p0.add(160) as *mut u64) = last[0];
    *(p1.add(160) as *mut u64) = last[1];
    *(p2.add(160) as *mut u64) = last[2];
    *(p3.add(160) as *mut u64) = last[3];
}

// ─── AVX2 Rejection Sampling (ExpandA & ExpandS) ────────────────────────────

/// Vectorized `rej_uniform` on a 168-byte SHAKE128 block when `ctr <= 200`
/// (guaranteed `ctr + 8 <= 256` on all 7 iterations, used for squeezes 1..4 of ExpandA).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rej_uniform_full_block_avx2(out: &mut [i32; 256], mut ctr: usize, buf: &[u8; 176]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8,
        -1, 9, 10, 11, -1,
    );
    let mask23 = _mm256_set1_epi32(0x007F_FFFF);
    let vq = _mm256_set1_epi32(Q);

    let mut off = 0usize;
    while off < 168 {
        let ptr = buf.as_ptr().add(off);
        let lo = _mm_loadu_si128(ptr as *const __m128i);
        let hi = _mm_loadu_si128(ptr.add(12) as *const __m128i);
        let raw = _mm256_set_m128i(hi, lo);
        let vals = _mm256_and_si256(_mm256_shuffle_epi8(raw, shuf), mask23);
        let cmp = _mm256_cmpgt_epi32(vq, vals);
        let good = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        if good == 0xFF {
            _mm256_storeu_si256(out.as_mut_ptr().add(ctr) as *mut __m256i, vals);
            ctr += 8;
        } else {
            let mut tmp = [0i32; 8];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, vals);
            for lane in 0..8 {
                if tmp[lane] < Q {
                    out[ctr] = tmp[lane];
                    ctr += 1;
                }
            }
        }
        off += 24;
    }
    ctr
}

/// Vectorized `rej_uniform` on `len` bytes (multiple of 24) of a SHAKE128 block.
/// `buf` must have length >= `len + 4` for safe 16-byte loads.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rej_uniform_partial_avx2(
    out: &mut [i32; 256],
    mut ctr: usize,
    buf: &[u8; 176],
    start_off: usize,
    end_off: usize,
) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8,
        -1, 9, 10, 11, -1,
    );
    let mask23 = _mm256_set1_epi32(0x007F_FFFF);
    let vq = _mm256_set1_epi32(Q);

    let mut off = start_off;
    while off < end_off && ctr < 256 {
        let ptr = buf.as_ptr().add(off);
        let lo = _mm_loadu_si128(ptr as *const __m128i);
        let hi = _mm_loadu_si128(ptr.add(12) as *const __m128i);
        let raw = _mm256_set_m128i(hi, lo);
        let vals = _mm256_and_si256(_mm256_shuffle_epi8(raw, shuf), mask23);
        let cmp = _mm256_cmpgt_epi32(vq, vals);
        let good = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        if good == 0xFF && ctr + 8 <= 256 {
            _mm256_storeu_si256(out.as_mut_ptr().add(ctr) as *mut __m256i, vals);
            ctr += 8;
        } else {
            let mut tmp = [0i32; 8];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, vals);
            for lane in 0..8 {
                if tmp[lane] < Q {
                    out[ctr] = tmp[lane];
                    ctr += 1;
                    if ctr == 256 {
                        return 256;
                    }
                }
            }
        }
        off += 24;
    }
    ctr
}

/// Branchless `rej_eta2` on the first 127 bytes (254 nibbles) of squeeze 1:
/// since `ctr` starts at 0 and advances by at most 2 per byte, `ctr <= 254 < 256`
/// is guaranteed on every write — zero branches and zero branch mispredictions!
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn rej_eta2_first127_branchless(out: &mut [i32; 256], buf: &[u8; 144]) -> usize {
    let mut ctr = 0usize;
    let mut i = 0usize;
    while i < 127 {
        let b = *buf.get_unchecked(i);
        let t0 = (b & 0x0F) as usize;
        let t1 = (b >> 4) as usize;
        *out.get_unchecked_mut(ctr) = *ETA2_LUT.get_unchecked(t0);
        ctr += (t0 < 15) as usize;
        *out.get_unchecked_mut(ctr) = *ETA2_LUT.get_unchecked(t1);
        ctr += (t1 < 15) as usize;
        i += 1;
    }
    ctr
}

/// Fast `rej_eta2` on `buf[start..end]` (tail after byte 127 and squeeze 2+).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rej_eta2_slice(out: &mut [i32; 256], mut ctr: usize, buf: &[u8]) -> usize {
    let mut i = 0usize;
    let len = buf.len();
    while i < len && ctr < 256 {
        let b = buf[i];
        let t0 = (b & 0x0F) as usize;
        let t1 = (b >> 4) as usize;
        if t0 < 15 {
            out[ctr] = ETA2_LUT[t0];
            ctr += 1;
            if ctr == 256 {
                break;
            }
        }
        if t1 < 15 {
            out[ctr] = ETA2_LUT[t1];
            ctr += 1;
        }
        i += 1;
    }
    ctr
}

/// Expand 4 polynomials `s[0..4]` from `rho'` with nonces `nonce_base..nonce_base+4`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn expand_s_4_avx2(rhop: &[u8; 64], nonce_base: u64, polys: &mut [[i32; 256]; 4]) {
    let mut st = [_mm256_setzero_si256(); 25];
    let rp = rhop.as_ptr() as *const u64;
    for w in 0..8 {
        st[w] = _mm256_set1_epi64x(*rp.add(w) as i64);
    }
    // Byte 64..65 = nonce (u16 LE), byte 66 = 0x1F
    st[8] = _mm256_setr_epi64x(
        (nonce_base | (0x1Fu64 << 16)) as i64,
        ((nonce_base + 1) | (0x1Fu64 << 16)) as i64,
        ((nonce_base + 2) | (0x1Fu64 << 16)) as i64,
        ((nonce_base + 3) | (0x1Fu64 << 16)) as i64,
    );
    st[16] = _mm256_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    let mut bufs = [[0u8; 144]; 4];
    let mut ctrs = [0usize; 4];

    // Squeeze 1: branchless on first 127 bytes (<= 254 nibbles), then 9-byte tail.
    keccak_f1600_x4(&mut st);
    extract_shake256_x4(&st, &mut bufs);
    for l in 0..4 {
        let c0 = rej_eta2_first127_branchless(&mut polys[l], &bufs[l]);
        ctrs[l] = rej_eta2_slice(&mut polys[l], c0, &bufs[l][127..136]);
    }

    // Squeeze 2+: almost always only first 32 bytes (64 nibbles) are needed!
    while (ctrs[0] & ctrs[1] & ctrs[2] & ctrs[3]) != 256 {
        keccak_f1600_x4(&mut st);
        transpose_4x4_u64_store(
            st[0],
            st[1],
            st[2],
            st[3],
            bufs[0].as_mut_ptr(),
            bufs[1].as_mut_ptr(),
            bufs[2].as_mut_ptr(),
            bufs[3].as_mut_ptr(),
        );
        for l in 0..4 {
            if ctrs[l] < 256 {
                ctrs[l] = rej_eta2_slice(&mut polys[l], ctrs[l], &bufs[l][..32]);
            }
        }
        if (ctrs[0] & ctrs[1] & ctrs[2] & ctrs[3]) == 256 {
            break;
        }
        // Rare fallback: extract remaining 104 bytes of this squeeze
        extract_shake256_x4(&st, &mut bufs);
        for l in 0..4 {
            if ctrs[l] < 256 {
                ctrs[l] = rej_eta2_slice(&mut polys[l], ctrs[l], &bufs[l][32..136]);
            }
        }
    }
}

/// Expand 1 row `i` (all 4 columns `j = 0..4`) of `A_hat` from `rho`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn expand_a_row_avx2(rho: &[u8; 32], row: u64, a_row: &mut [[i32; 256]; 4]) {
    let mut st = [_mm256_setzero_si256(); 25];
    let rp = rho.as_ptr() as *const u64;
    st[0] = _mm256_set1_epi64x(*rp as i64);
    st[1] = _mm256_set1_epi64x(*rp.add(1) as i64);
    st[2] = _mm256_set1_epi64x(*rp.add(2) as i64);
    st[3] = _mm256_set1_epi64x(*rp.add(3) as i64);
    // Byte 32 = col j, byte 33 = row i, byte 34 = 0x1F (SHAKE128)
    let base = (row << 8) | (0x1Fu64 << 16);
    st[4] = _mm256_setr_epi64x(
        base as i64,
        (base | 1) as i64,
        (base | 2) as i64,
        (base | 3) as i64,
    );
    st[20] = _mm256_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    let mut bufs = [[0u8; 176]; 4];
    let mut ctrs = [0usize; 4];

    // Squeezes 1..4: max 224 coeffs, so all 4 lanes always consume all 168 bytes.
    for _ in 0..4usize {
        keccak_f1600_x4(&mut st);
        extract_shake128_x4(&st, &mut bufs);
        for j in 0..4 {
            ctrs[j] = rej_uniform_full_block_avx2(&mut a_row[j], ctrs[j], &bufs[j]);
        }
    }

    // Squeeze 5: transpose first 128 bytes (42 coeffs >= 32 needed, >99.999% sufficient).
    keccak_f1600_x4(&mut st);
    {
        let p0 = bufs[0].as_mut_ptr();
        let p1 = bufs[1].as_mut_ptr();
        let p2 = bufs[2].as_mut_ptr();
        let p3 = bufs[3].as_mut_ptr();
        transpose_4x4_u64_store(st[0], st[1], st[2], st[3], p0, p1, p2, p3);
        transpose_4x4_u64_store(
            st[4], st[5], st[6], st[7],
            p0.add(32), p1.add(32), p2.add(32), p3.add(32),
        );
        transpose_4x4_u64_store(
            st[8], st[9], st[10], st[11],
            p0.add(64), p1.add(64), p2.add(64), p3.add(64),
        );
        transpose_4x4_u64_store(
            st[12], st[13], st[14], st[15],
            p0.add(96), p1.add(96), p2.add(96), p3.add(96),
        );
    }
    for j in 0..4 {
        ctrs[j] = rej_uniform_partial_avx2(&mut a_row[j], ctrs[j], &bufs[j], 0, 120);
    }
    if (ctrs[0] & ctrs[1] & ctrs[2] & ctrs[3]) == 256 {
        return;
    }

    // Rare fallback: remaining 48 bytes of squeeze 5, then squeeze 6+ if ever needed.
    extract_shake128_x4(&st, &mut bufs);
    for j in 0..4 {
        if ctrs[j] < 256 {
            ctrs[j] = rej_uniform_partial_avx2(&mut a_row[j], ctrs[j], &bufs[j], 120, 168);
        }
    }
    while (ctrs[0] & ctrs[1] & ctrs[2] & ctrs[3]) != 256 {
        keccak_f1600_x4(&mut st);
        extract_shake128_x4(&st, &mut bufs);
        for j in 0..4 {
            if ctrs[j] < 256 {
                ctrs[j] = rej_uniform_partial_avx2(&mut a_row[j], ctrs[j], &bufs[j], 0, 168);
            }
        }
    }
}

// ─── AVX2 8x i32 NTT, INTT, Pointwise MAC, Power2Round ──────────────────────

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn movehdup_i32(x: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(x)))
}

/// Montgomery multiply 8× `i32` where `z` has identical even/odd 32-bit pairs
/// (true for all broadcast twiddles and for `len = 4` and `len = 2`!).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mont_mul_paired(a: __m256i, z: __m256i, z_qinv: __m256i, vq: __m256i) -> __m256i {
    let t = _mm256_mullo_epi32(a, z_qinv);
    let a_od = movehdup_i32(a);
    let t_od = movehdup_i32(t);
    let p_ev = _mm256_mul_epi32(a, z);
    let p_od = _mm256_mul_epi32(a_od, z);
    let q_ev = _mm256_mul_epi32(t, vq);
    let q_od = _mm256_mul_epi32(t_od, vq);
    let r_ev = _mm256_srli_epi64::<32>(_mm256_sub_epi64(p_ev, q_ev));
    let r_od = _mm256_sub_epi64(p_od, q_od);
    _mm256_blend_epi32::<0xAA>(r_ev, r_od)
}

/// Montgomery multiply 8× `i32` with 8 distinct twiddles (`len = 1`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mont_mul_full(a: __m256i, z: __m256i, z_qinv: __m256i, vq: __m256i) -> __m256i {
    let t = _mm256_mullo_epi32(a, z_qinv);
    let a_od = movehdup_i32(a);
    let z_od = movehdup_i32(z);
    let t_od = movehdup_i32(t);
    let p_ev = _mm256_mul_epi32(a, z);
    let p_od = _mm256_mul_epi32(a_od, z_od);
    let q_ev = _mm256_mul_epi32(t, vq);
    let q_od = _mm256_mul_epi32(t_od, vq);
    let r_ev = _mm256_srli_epi64::<32>(_mm256_sub_epi64(p_ev, q_ev));
    let r_od = _mm256_sub_epi64(p_od, q_od);
    _mm256_blend_epi32::<0xAA>(r_ev, r_od)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ct_butterfly_paired(
    a: &mut __m256i,
    b: &mut __m256i,
    z: __m256i,
    z_qinv: __m256i,
    vq: __m256i,
) {
    let t = mont_mul_paired(*b, z, z_qinv, vq);
    *b = _mm256_sub_epi32(*a, t);
    *a = _mm256_add_epi32(*a, t);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn gs_butterfly_paired(
    a: &mut __m256i,
    b: &mut __m256i,
    z: __m256i,
    z_qinv: __m256i,
    vq: __m256i,
) {
    let sum = _mm256_add_epi32(*a, *b);
    let diff = _mm256_sub_epi32(*a, *b);
    *a = sum;
    *b = mont_mul_paired(diff, z, z_qinv, vq);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ntt_l421_pair(a: __m256i, b: __m256i, pair_id: usize, vq: __m256i) -> (__m256i, __m256i) {
    // len = 4
    let mut lo = _mm256_permute2x128_si256::<0x20>(a, b);
    let mut hi = _mm256_permute2x128_si256::<0x31>(a, b);
    let z4v = _mm256_loadu_si256(NTT_L4_Z[pair_id].as_ptr() as *const __m256i);
    let zq4v = _mm256_loadu_si256(NTT_L4_ZQ[pair_id].as_ptr() as *const __m256i);
    ct_butterfly_paired(&mut lo, &mut hi, z4v, zq4v, vq);

    // len = 2
    let mut u0 = _mm256_unpacklo_epi64(lo, hi);
    let mut u1 = _mm256_unpackhi_epi64(lo, hi);
    let z2v = _mm256_loadu_si256(NTT_L2_Z[pair_id].as_ptr() as *const __m256i);
    let zq2v = _mm256_loadu_si256(NTT_L2_ZQ[pair_id].as_ptr() as *const __m256i);
    ct_butterfly_paired(&mut u0, &mut u1, z2v, zq2v, vq);

    // len = 1
    let e = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
        _mm256_castsi256_ps(u0),
        _mm256_castsi256_ps(u1),
    ));
    let o = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
        _mm256_castsi256_ps(u0),
        _mm256_castsi256_ps(u1),
    ));
    let z1v = _mm256_loadu_si256(NTT_L1_Z[pair_id].as_ptr() as *const __m256i);
    let zq1v = _mm256_loadu_si256(NTT_L1_ZQ[pair_id].as_ptr() as *const __m256i);
    let t = mont_mul_full(o, z1v, zq1v, vq);
    let o_new = _mm256_sub_epi32(e, t);
    let e_new = _mm256_add_epi32(e, t);

    // Unshuffle back to natural order
    let t0 = _mm256_unpacklo_epi32(e_new, o_new);
    let t1 = _mm256_unpackhi_epi32(e_new, o_new);
    let lo2 = _mm256_unpacklo_epi64(t0, t1);
    let hi2 = _mm256_unpackhi_epi64(t0, t1);
    (
        _mm256_permute2x128_si256::<0x20>(lo2, hi2),
        _mm256_permute2x128_si256::<0x31>(lo2, hi2),
    )
}

/// Forward AVX2 NTT (Cooley-Tukey, standard FIPS 204 order).
/// Fuses layers `(128, 64, 32)` in registers and `(16, 8, 4, 2, 1)` in registers,
/// broadcasting twiddles on demand to keep all 8 data vectors spill-free in YMM registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ntt_avx2(poly: &mut [i32; 256]) {
    let vq = _mm256_set1_epi32(Q);
    let p = poly.as_mut_ptr() as *mut __m256i;

    // Pass 1: fused layers len = 128, 64, 32 (4 iterations × 8 vectors = 32 vectors).
    for j in 0..4usize {
        let mut v0 = _mm256_loadu_si256(p.add(j));
        let mut v1 = _mm256_loadu_si256(p.add(j + 4));
        let mut v2 = _mm256_loadu_si256(p.add(j + 8));
        let mut v3 = _mm256_loadu_si256(p.add(j + 12));
        let mut v4 = _mm256_loadu_si256(p.add(j + 16));
        let mut v5 = _mm256_loadu_si256(p.add(j + 20));
        let mut v6 = _mm256_loadu_si256(p.add(j + 24));
        let mut v7 = _mm256_loadu_si256(p.add(j + 28));

        // len = 128
        let z = _mm256_set1_epi32(ZETAS[1]);
        let zq = _mm256_set1_epi32(ZETAS_QINV[1]);
        ct_butterfly_paired(&mut v0, &mut v4, z, zq, vq);
        ct_butterfly_paired(&mut v1, &mut v5, z, zq, vq);
        ct_butterfly_paired(&mut v2, &mut v6, z, zq, vq);
        ct_butterfly_paired(&mut v3, &mut v7, z, zq, vq);

        // len = 64
        let z = _mm256_set1_epi32(ZETAS[2]);
        let zq = _mm256_set1_epi32(ZETAS_QINV[2]);
        ct_butterfly_paired(&mut v0, &mut v2, z, zq, vq);
        ct_butterfly_paired(&mut v1, &mut v3, z, zq, vq);
        let z = _mm256_set1_epi32(ZETAS[3]);
        let zq = _mm256_set1_epi32(ZETAS_QINV[3]);
        ct_butterfly_paired(&mut v4, &mut v6, z, zq, vq);
        ct_butterfly_paired(&mut v5, &mut v7, z, zq, vq);

        // len = 32
        ct_butterfly_paired(&mut v0, &mut v1, _mm256_set1_epi32(ZETAS[4]), _mm256_set1_epi32(ZETAS_QINV[4]), vq);
        ct_butterfly_paired(&mut v2, &mut v3, _mm256_set1_epi32(ZETAS[5]), _mm256_set1_epi32(ZETAS_QINV[5]), vq);
        ct_butterfly_paired(&mut v4, &mut v5, _mm256_set1_epi32(ZETAS[6]), _mm256_set1_epi32(ZETAS_QINV[6]), vq);
        ct_butterfly_paired(&mut v6, &mut v7, _mm256_set1_epi32(ZETAS[7]), _mm256_set1_epi32(ZETAS_QINV[7]), vq);

        _mm256_storeu_si256(p.add(j), v0);
        _mm256_storeu_si256(p.add(j + 4), v1);
        _mm256_storeu_si256(p.add(j + 8), v2);
        _mm256_storeu_si256(p.add(j + 12), v3);
        _mm256_storeu_si256(p.add(j + 16), v4);
        _mm256_storeu_si256(p.add(j + 20), v5);
        _mm256_storeu_si256(p.add(j + 24), v6);
        _mm256_storeu_si256(p.add(j + 28), v7);
    }

    // Pass 2: fused layers len = 16, 8, 4, 2, 1 (8 blocks of 4 contiguous vectors).
    for blk in 0..8usize {
        let base = 4 * blk;
        let mut v0 = _mm256_loadu_si256(p.add(base));
        let mut v1 = _mm256_loadu_si256(p.add(base + 1));
        let mut v2 = _mm256_loadu_si256(p.add(base + 2));
        let mut v3 = _mm256_loadu_si256(p.add(base + 3));

        // len = 16
        let z16 = _mm256_set1_epi32(ZETAS[8 + blk]);
        let zq16 = _mm256_set1_epi32(ZETAS_QINV[8 + blk]);
        ct_butterfly_paired(&mut v0, &mut v2, z16, zq16, vq);
        ct_butterfly_paired(&mut v1, &mut v3, z16, zq16, vq);

        // len = 8
        ct_butterfly_paired(
            &mut v0,
            &mut v1,
            _mm256_set1_epi32(ZETAS[16 + 2 * blk]),
            _mm256_set1_epi32(ZETAS_QINV[16 + 2 * blk]),
            vq,
        );
        ct_butterfly_paired(
            &mut v2,
            &mut v3,
            _mm256_set1_epi32(ZETAS[16 + 2 * blk + 1]),
            _mm256_set1_epi32(ZETAS_QINV[16 + 2 * blk + 1]),
            vq,
        );

        let (v0, v1) = ntt_l421_pair(v0, v1, 2 * blk, vq);
        let (v2, v3) = ntt_l421_pair(v2, v3, 2 * blk + 1, vq);

        _mm256_storeu_si256(p.add(base), v0);
        _mm256_storeu_si256(p.add(base + 1), v1);
        _mm256_storeu_si256(p.add(base + 2), v2);
        _mm256_storeu_si256(p.add(base + 3), v3);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn intt_l124_pair(a: __m256i, b: __m256i, pair_id: usize, vq: __m256i) -> (__m256i, __m256i) {
    let lo = _mm256_permute2x128_si256::<0x20>(a, b);
    let hi = _mm256_permute2x128_si256::<0x31>(a, b);
    let u0 = _mm256_unpacklo_epi64(lo, hi);
    let u1 = _mm256_unpackhi_epi64(lo, hi);
    let e = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
        _mm256_castsi256_ps(u0),
        _mm256_castsi256_ps(u1),
    ));
    let o = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
        _mm256_castsi256_ps(u0),
        _mm256_castsi256_ps(u1),
    ));

    // len = 1
    let z1v = _mm256_loadu_si256(INTT_L1_Z[pair_id].as_ptr() as *const __m256i);
    let zq1v = _mm256_loadu_si256(INTT_L1_ZQ[pair_id].as_ptr() as *const __m256i);
    let e_new = _mm256_add_epi32(e, o);
    let o_new = mont_mul_full(_mm256_sub_epi32(e, o), z1v, zq1v, vq);

    // len = 2
    let mut u0 = _mm256_unpacklo_epi32(e_new, o_new);
    let mut u1 = _mm256_unpackhi_epi32(e_new, o_new);
    let z2v = _mm256_loadu_si256(INTT_L2_Z[pair_id].as_ptr() as *const __m256i);
    let zq2v = _mm256_loadu_si256(INTT_L2_ZQ[pair_id].as_ptr() as *const __m256i);
    gs_butterfly_paired(&mut u0, &mut u1, z2v, zq2v, vq);

    // len = 4
    let mut lo2 = _mm256_unpacklo_epi64(u0, u1);
    let mut hi2 = _mm256_unpackhi_epi64(u0, u1);
    let z4v = _mm256_loadu_si256(INTT_L4_Z[pair_id].as_ptr() as *const __m256i);
    let zq4v = _mm256_loadu_si256(INTT_L4_ZQ[pair_id].as_ptr() as *const __m256i);
    gs_butterfly_paired(&mut lo2, &mut hi2, z4v, zq4v, vq);

    (
        _mm256_permute2x128_si256::<0x20>(lo2, hi2),
        _mm256_permute2x128_si256::<0x31>(lo2, hi2),
    )
}

/// Inverse AVX2 NTT (Gentleman-Sande) with fused final `F_INTT_FROM_PW` scaling
/// (cancels both `256` and the `R^{-1}` factor from pointwise multiply!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn intt_from_pw_avx2(poly: &mut [i32; 256]) {
    let vq = _mm256_set1_epi32(Q);
    let p = poly.as_mut_ptr() as *mut __m256i;

    // Pass 1: fused layers len = 1, 2, 4, 8, 16 (8 blocks of 4 contiguous vectors).
    for blk in 0..8usize {
        let base = 4 * blk;
        let v0 = _mm256_loadu_si256(p.add(base));
        let v1 = _mm256_loadu_si256(p.add(base + 1));
        let v2 = _mm256_loadu_si256(p.add(base + 2));
        let v3 = _mm256_loadu_si256(p.add(base + 3));

        let (mut v0, mut v1) = intt_l124_pair(v0, v1, 2 * blk, vq);
        let (mut v2, mut v3) = intt_l124_pair(v2, v3, 2 * blk + 1, vq);

        // len = 8 (`k` goes 31 down to 16 -> `31 - (2*blk + 0/1)`)
        gs_butterfly_paired(
            &mut v0,
            &mut v1,
            _mm256_set1_epi32(NEG_ZETAS[31 - 2 * blk]),
            _mm256_set1_epi32(NEG_ZETAS_QINV[31 - 2 * blk]),
            vq,
        );
        gs_butterfly_paired(
            &mut v2,
            &mut v3,
            _mm256_set1_epi32(NEG_ZETAS[31 - (2 * blk + 1)]),
            _mm256_set1_epi32(NEG_ZETAS_QINV[31 - (2 * blk + 1)]),
            vq,
        );

        // len = 16 (`k` goes 15 down to 8 -> `15 - blk`)
        let z16 = _mm256_set1_epi32(NEG_ZETAS[15 - blk]);
        let zq16 = _mm256_set1_epi32(NEG_ZETAS_QINV[15 - blk]);
        gs_butterfly_paired(&mut v0, &mut v2, z16, zq16, vq);
        gs_butterfly_paired(&mut v1, &mut v3, z16, zq16, vq);

        _mm256_storeu_si256(p.add(base), v0);
        _mm256_storeu_si256(p.add(base + 1), v1);
        _mm256_storeu_si256(p.add(base + 2), v2);
        _mm256_storeu_si256(p.add(base + 3), v3);
    }

    // Pass 2: fused layers len = 32, 64, 128 + final `* F_INTT_FROM_PW` scaling!
    for j in 0..4usize {
        let mut v0 = _mm256_loadu_si256(p.add(j));
        let mut v1 = _mm256_loadu_si256(p.add(j + 4));
        let mut v2 = _mm256_loadu_si256(p.add(j + 8));
        let mut v3 = _mm256_loadu_si256(p.add(j + 12));
        let mut v4 = _mm256_loadu_si256(p.add(j + 16));
        let mut v5 = _mm256_loadu_si256(p.add(j + 20));
        let mut v6 = _mm256_loadu_si256(p.add(j + 24));
        let mut v7 = _mm256_loadu_si256(p.add(j + 28));

        // len = 32
        gs_butterfly_paired(&mut v0, &mut v1, _mm256_set1_epi32(NEG_ZETAS[7]), _mm256_set1_epi32(NEG_ZETAS_QINV[7]), vq);
        gs_butterfly_paired(&mut v2, &mut v3, _mm256_set1_epi32(NEG_ZETAS[6]), _mm256_set1_epi32(NEG_ZETAS_QINV[6]), vq);
        gs_butterfly_paired(&mut v4, &mut v5, _mm256_set1_epi32(NEG_ZETAS[5]), _mm256_set1_epi32(NEG_ZETAS_QINV[5]), vq);
        gs_butterfly_paired(&mut v6, &mut v7, _mm256_set1_epi32(NEG_ZETAS[4]), _mm256_set1_epi32(NEG_ZETAS_QINV[4]), vq);

        // len = 64
        let z = _mm256_set1_epi32(NEG_ZETAS[3]);
        let zq = _mm256_set1_epi32(NEG_ZETAS_QINV[3]);
        gs_butterfly_paired(&mut v0, &mut v2, z, zq, vq);
        gs_butterfly_paired(&mut v1, &mut v3, z, zq, vq);
        let z = _mm256_set1_epi32(NEG_ZETAS[2]);
        let zq = _mm256_set1_epi32(NEG_ZETAS_QINV[2]);
        gs_butterfly_paired(&mut v4, &mut v6, z, zq, vq);
        gs_butterfly_paired(&mut v5, &mut v7, z, zq, vq);

        // len = 128 fused with final * F_INTT_FROM_PW
        let vf = _mm256_set1_epi32(F_INTT_FROM_PW);
        let vfq = _mm256_set1_epi32(F_INTT_QINV);
        let vfz1 = _mm256_set1_epi32(F_INTT_ZETA1);
        let vfz1q = _mm256_set1_epi32(F_INTT_ZETA1_QINV);

        let s0 = _mm256_add_epi32(v0, v4);
        let d0 = _mm256_sub_epi32(v0, v4);
        v0 = mont_mul_paired(s0, vf, vfq, vq);
        v4 = mont_mul_paired(d0, vfz1, vfz1q, vq);

        let s1 = _mm256_add_epi32(v1, v5);
        let d1 = _mm256_sub_epi32(v1, v5);
        v1 = mont_mul_paired(s1, vf, vfq, vq);
        v5 = mont_mul_paired(d1, vfz1, vfz1q, vq);

        let s2 = _mm256_add_epi32(v2, v6);
        let d2 = _mm256_sub_epi32(v2, v6);
        v2 = mont_mul_paired(s2, vf, vfq, vq);
        v6 = mont_mul_paired(d2, vfz1, vfz1q, vq);

        let s3 = _mm256_add_epi32(v3, v7);
        let d3 = _mm256_sub_epi32(v3, v7);
        v3 = mont_mul_paired(s3, vf, vfq, vq);
        v7 = mont_mul_paired(d3, vfz1, vfz1q, vq);

        _mm256_storeu_si256(p.add(j), v0);
        _mm256_storeu_si256(p.add(j + 4), v1);
        _mm256_storeu_si256(p.add(j + 8), v2);
        _mm256_storeu_si256(p.add(j + 12), v3);
        _mm256_storeu_si256(p.add(j + 16), v4);
        _mm256_storeu_si256(p.add(j + 20), v5);
        _mm256_storeu_si256(p.add(j + 24), v6);
        _mm256_storeu_si256(p.add(j + 28), v7);
    }
}

/// Fused 4-term pointwise MAC: `out[k] = mont_red(sum_{j=0..4} a_row[j][k] * s1_hat[j][k])`.
/// Accumulates all 4 64-bit products before doing a single Montgomery reduction!
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pointwise_acc_4_avx2(
    a_row: &[[i32; 256]; 4],
    s1_hat: &[[i32; 256]; 4],
    out: &mut [i32; 256],
) {
    let vq = _mm256_set1_epi32(Q);
    let vqinv = _mm256_set1_epi32(QINV);

    let pa0 = a_row[0].as_ptr() as *const __m256i;
    let pa1 = a_row[1].as_ptr() as *const __m256i;
    let pa2 = a_row[2].as_ptr() as *const __m256i;
    let pa3 = a_row[3].as_ptr() as *const __m256i;

    let ps0 = s1_hat[0].as_ptr() as *const __m256i;
    let ps1 = s1_hat[1].as_ptr() as *const __m256i;
    let ps2 = s1_hat[2].as_ptr() as *const __m256i;
    let ps3 = s1_hat[3].as_ptr() as *const __m256i;

    let po = out.as_mut_ptr() as *mut __m256i;

    for k in 0..32usize {
        let a0 = _mm256_loadu_si256(pa0.add(k));
        let s0 = _mm256_loadu_si256(ps0.add(k));
        let mut acc_ev = _mm256_mul_epi32(a0, s0);
        let mut acc_od = _mm256_mul_epi32(movehdup_i32(a0), movehdup_i32(s0));

        let a1 = _mm256_loadu_si256(pa1.add(k));
        let s1 = _mm256_loadu_si256(ps1.add(k));
        acc_ev = _mm256_add_epi64(acc_ev, _mm256_mul_epi32(a1, s1));
        acc_od = _mm256_add_epi64(acc_od, _mm256_mul_epi32(movehdup_i32(a1), movehdup_i32(s1)));

        let a2 = _mm256_loadu_si256(pa2.add(k));
        let s2 = _mm256_loadu_si256(ps2.add(k));
        acc_ev = _mm256_add_epi64(acc_ev, _mm256_mul_epi32(a2, s2));
        acc_od = _mm256_add_epi64(acc_od, _mm256_mul_epi32(movehdup_i32(a2), movehdup_i32(s2)));

        let a3 = _mm256_loadu_si256(pa3.add(k));
        let s3 = _mm256_loadu_si256(ps3.add(k));
        acc_ev = _mm256_add_epi64(acc_ev, _mm256_mul_epi32(a3, s3));
        acc_od = _mm256_add_epi64(acc_od, _mm256_mul_epi32(movehdup_i32(a3), movehdup_i32(s3)));

        let t_ev = _mm256_mul_epi32(acc_ev, vqinv);
        let t_od = _mm256_mul_epi32(acc_od, vqinv);
        let q_ev = _mm256_mul_epi32(t_ev, vq);
        let q_od = _mm256_mul_epi32(t_od, vq);
        let r_ev = _mm256_srli_epi64::<32>(_mm256_sub_epi64(acc_ev, q_ev));
        let r_od = _mm256_sub_epi64(acc_od, q_od);
        _mm256_storeu_si256(po.add(k), _mm256_blend_epi32::<0xAA>(r_ev, r_od));
    }
}

/// Add `s2`, canonicalize to `[0, Q-1]`, compute `Power2Round_hi = (t + 4095) >> 13`,
/// and pack 256 × 10-bit coefficients into 320 bytes at `out[0..320]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn poly_add_s2_power2round_pack_avx2(
    t: &[i32; 256],
    s2: &[i32; 256],
    out: &mut [u8],
) {
    let vq = _mm256_set1_epi32(Q);
    let vhalf = _mm256_set1_epi32((1 << 12) - 1); // 4095
    let pt = t.as_ptr() as *const __m256i;
    let ps = s2.as_ptr() as *const __m256i;

    let mut tmp = [0u32; 8];
    for k in 0..32usize {
        let mut v = _mm256_add_epi32(_mm256_loadu_si256(pt.add(k)), _mm256_loadu_si256(ps.add(k)));
        // Canonicalize from (-Q, 2Q) -> [0, Q - 1]
        let neg = _mm256_srai_epi32::<31>(v);
        v = _mm256_add_epi32(v, _mm256_and_si256(neg, vq));
        let sub = _mm256_sub_epi32(v, vq);
        let sub_neg = _mm256_srai_epi32::<31>(sub);
        v = _mm256_add_epi32(sub, _mm256_and_si256(sub_neg, vq));
        // Power2Round_hi: (v + 4095) >> 13
        let t1 = _mm256_srli_epi32::<13>(_mm256_add_epi32(v, vhalf));
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, t1);

        let dst = &mut out[10 * k..10 * k + 10];
        let c0 = tmp[0];
        let c1 = tmp[1];
        let c2 = tmp[2];
        let c3 = tmp[3];
        dst[0] = c0 as u8;
        dst[1] = ((c0 >> 8) | (c1 << 2)) as u8;
        dst[2] = ((c1 >> 6) | (c2 << 4)) as u8;
        dst[3] = ((c2 >> 4) | (c3 << 6)) as u8;
        dst[4] = (c3 >> 2) as u8;

        let c4 = tmp[4];
        let c5 = tmp[5];
        let c6 = tmp[6];
        let c7 = tmp[7];
        dst[5] = c4 as u8;
        dst[6] = ((c4 >> 8) | (c5 << 2)) as u8;
        dst[7] = ((c5 >> 6) | (c6 << 4)) as u8;
        dst[8] = ((c6 >> 4) | (c7 << 6)) as u8;
        dst[9] = (c7 >> 2) as u8;
    }
}

/// Generate 4 padded 1,344-byte ML-DSA-44 public keys (1,312 bytes + SHA-256 padding)
/// from 4 32-byte seeds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn keygen_pks_padded_4x(seeds: &[[u8; 32]; 4]) -> [[u8; 1344]; 4] {
    // 1. Batched 4-key H(xi || 0x04 || 0x04) via 1 single keccak_f1600_x4!
    let mut st = [_mm256_setzero_si256(); 25];
    for w in 0..4usize {
        let off = 8 * w;
        let l0 = u64::from_le_bytes(seeds[0][off..off + 8].try_into().unwrap());
        let l1 = u64::from_le_bytes(seeds[1][off..off + 8].try_into().unwrap());
        let l2 = u64::from_le_bytes(seeds[2][off..off + 8].try_into().unwrap());
        let l3 = u64::from_le_bytes(seeds[3][off..off + 8].try_into().unwrap());
        st[w] = _mm256_setr_epi64x(l0 as i64, l1 as i64, l2 as i64, l3 as i64);
    }
    // Byte 32 = k (4), byte 33 = l (4), byte 34 = 0x1F (SHAKE256)
    st[4] = _mm256_set1_epi64x(0x0000_0000_001F_0404u64 as i64);
    st[16] = _mm256_set1_epi64x(0x8000_0000_0000_0000u64 as i64);
    keccak_f1600_x4(&mut st);

    let mut rhos = [[0u8; 32]; 4];
    let mut rhops = [[0u8; 64]; 4];
    transpose_4x4_u64_store(
        st[0],
        st[1],
        st[2],
        st[3],
        rhos[0].as_mut_ptr(),
        rhos[1].as_mut_ptr(),
        rhos[2].as_mut_ptr(),
        rhos[3].as_mut_ptr(),
    );
    transpose_4x4_u64_store(
        st[4],
        st[5],
        st[6],
        st[7],
        rhops[0].as_mut_ptr(),
        rhops[1].as_mut_ptr(),
        rhops[2].as_mut_ptr(),
        rhops[3].as_mut_ptr(),
    );
    transpose_4x4_u64_store(
        st[8],
        st[9],
        st[10],
        st[11],
        rhops[0].as_mut_ptr().add(32),
        rhops[1].as_mut_ptr().add(32),
        rhops[2].as_mut_ptr().add(32),
        rhops[3].as_mut_ptr().add(32),
    );

    let mut pks = [[0u8; 1344]; 4];
    let mut s1 = [[0i32; 256]; 4];
    let mut s2 = [[0i32; 256]; 4];
    let mut a_row = [[0i32; 256]; 4];
    let mut t_poly = [0i32; 256];

    for key in 0..4usize {
        pks[key][0..32].copy_from_slice(&rhos[key]);
        // SHA-256 padding for 1,312-byte message (1312 * 8 = 10496 = 0x2900)
        pks[key][1312] = 0x80;
        pks[key][1342] = 0x29;
        pks[key][1343] = 0x00;

        // ExpandS(rho'): s1[0..4] (nonces 0..3) and s2[0..4] (nonces 4..7)
        expand_s_4_avx2(&rhops[key], 0, &mut s1);
        expand_s_4_avx2(&rhops[key], 4, &mut s2);

        // Forward NTT on s1[0..4]
        for j in 0..4usize {
            ntt_avx2(&mut s1[j]);
        }

        // Stream ExpandA row-by-row -> pointwise MAC -> INTT -> +s2 -> Power2Round -> pack
        for i in 0..4usize {
            expand_a_row_avx2(&rhos[key], i as u64, &mut a_row);
            pointwise_acc_4_avx2(&a_row, &s1, &mut t_poly);
            intt_from_pw_avx2(&mut t_poly);
            poly_add_s2_power2round_pack_avx2(
                &t_poly,
                &s2[i],
                &mut pks[key][32 + 320 * i..32 + 320 * (i + 1)],
            );
        }
    }

    pks
}

// ─── SHA-NI Path (2-way Interleaved pk_hash + Hoisted 2x/4x Bump Sweep) ────

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn shani_iv() -> (__m128i, __m128i) {
    // abef = [F, E, B, A] = [H5, H4, H1, H0]
    // cdgh = [H, G, D, C] = [H7, H6, H3, H2]
    let abef = _mm_set_epi32(
        SHA256_IV[0] as i32,
        SHA256_IV[1] as i32,
        SHA256_IV[4] as i32,
        SHA256_IV[5] as i32,
    );
    let cdgh = _mm_set_epi32(
        SHA256_IV[2] as i32,
        SHA256_IV[3] as i32,
        SHA256_IV[6] as i32,
        SHA256_IV[7] as i32,
    );
    (abef, cdgh)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn shani_store_digest(abef: __m128i, cdgh: __m128i, out: &mut [u8; 32]) {
    let bswap_rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let t0 = _mm_shuffle_epi8(_mm_unpackhi_epi64(cdgh, abef), bswap_rev);
    let t1 = _mm_shuffle_epi8(_mm_unpacklo_epi64(cdgh, abef), bswap_rev);
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, t0);
    _mm_storeu_si128(out.as_mut_ptr().add(16) as *mut __m128i, t1);
}

/// 2-way interleaved SHA-NI compression of two 21-block padded public keys (1,344 bytes each).
/// Fits cleanly in 12 XMM registers (zero spills) while hiding Zen 2's `sha256rnds2` latency.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn sha256_pk_2x_shani(pk0: &[u8; 1344], pk1: &[u8; 1344]) -> ([u8; 32], [u8; 32]) {
    let bswap32 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    let (mut abef0, mut cdgh0) = shani_iv();
    let (mut abef1, mut cdgh1) = (abef0, cdgh0);
    let kptr = SHA256_K4.0.as_ptr() as *const __m128i;

    macro_rules! rnd4_pair {
        ($m0:expr, $m1:expr, $ki:expr) => {{
            let kv = _mm_load_si128(kptr.add($ki));
            let w0 = _mm_add_epi32($m0, kv);
            let w1 = _mm_add_epi32($m1, kv);
            cdgh0 = _mm_sha256rnds2_epu32(cdgh0, abef0, w0);
            cdgh1 = _mm_sha256rnds2_epu32(cdgh1, abef1, w1);
            let w0h = _mm_shuffle_epi32::<0x0E>(w0);
            let w1h = _mm_shuffle_epi32::<0x0E>(w1);
            abef0 = _mm_sha256rnds2_epu32(abef0, cdgh0, w0h);
            abef1 = _mm_sha256rnds2_epu32(abef1, cdgh1, w1h);
        }};
    }

    macro_rules! sched_step {
        ($ma0:expr, $ma1:expr, $ma2:expr, $ma3:expr, $mb0:expr, $mb1:expr, $mb2:expr, $mb3:expr) => {{
            let ta = _mm_sha256msg1_epu32($ma0, $ma1);
            let tb = _mm_sha256msg1_epu32($mb0, $mb1);
            let sa = _mm_add_epi32(ta, _mm_alignr_epi8::<4>($ma3, $ma2));
            let sb = _mm_add_epi32(tb, _mm_alignr_epi8::<4>($mb3, $mb2));
            $ma0 = _mm_sha256msg2_epu32(sa, $ma3);
            $mb0 = _mm_sha256msg2_epu32(sb, $mb3);
        }};
    }

    for blk in 0..21usize {
        let p0 = pk0.as_ptr().add(64 * blk);
        let p1 = pk1.as_ptr().add(64 * blk);

        let abef0_save = abef0;
        let cdgh0_save = cdgh0;
        let abef1_save = abef1;
        let cdgh1_save = cdgh1;

        let mut a0 = _mm_shuffle_epi8(_mm_loadu_si128(p0 as *const __m128i), bswap32);
        let mut a1 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(16) as *const __m128i), bswap32);
        let mut a2 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(32) as *const __m128i), bswap32);
        let mut a3 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(48) as *const __m128i), bswap32);

        let mut b0 = _mm_shuffle_epi8(_mm_loadu_si128(p1 as *const __m128i), bswap32);
        let mut b1 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(16) as *const __m128i), bswap32);
        let mut b2 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(32) as *const __m128i), bswap32);
        let mut b3 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(48) as *const __m128i), bswap32);

        // Rounds 0..15
        rnd4_pair!(a0, b0, 0);
        rnd4_pair!(a1, b1, 1);
        rnd4_pair!(a2, b2, 2);
        rnd4_pair!(a3, b3, 3);

        // Rounds 16..63 (3 groups of 16 rounds)
        for g in 0..3usize {
            let base = 4 + 4 * g;
            sched_step!(a0, a1, a2, a3, b0, b1, b2, b3);
            rnd4_pair!(a0, b0, base);
            sched_step!(a1, a2, a3, a0, b1, b2, b3, b0);
            rnd4_pair!(a1, b1, base + 1);
            sched_step!(a2, a3, a0, a1, b2, b3, b0, b1);
            rnd4_pair!(a2, b2, base + 2);
            sched_step!(a3, a0, a1, a2, b3, b0, b1, b2);
            rnd4_pair!(a3, b3, base + 3);
        }

        abef0 = _mm_add_epi32(abef0, abef0_save);
        cdgh0 = _mm_add_epi32(cdgh0, cdgh0_save);
        abef1 = _mm_add_epi32(abef1, abef1_save);
        cdgh1 = _mm_add_epi32(cdgh1, cdgh1_save);
    }

    let mut out0 = [0u8; 32];
    let mut out1 = [0u8; 32];
    shani_store_digest(abef0, cdgh0, &mut out0);
    shani_store_digest(abef1, cdgh1, &mut out1);
    (out0, out1)
}

/// Hoisted per-`pk_hash` state for SHA-NI SIMD-0759 typed-signer bump sweep.
#[cfg(target_arch = "x86_64")]
struct HoistedShaniState {
    abef_iv: __m128i,
    cdgh_iv: __m128i,
    abef_r10: __m128i,
    cdgh_r10: __m128i,
    msg0_16_19_base: __m128i, // [W16, W17, W18_base, W19] (W18 = W18_base + (bump<<16))
    msg1_m1: __m128i,
    msg2_base: __m128i, // [W8, W9, W10, pk_hash[31]<<24]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn shani_hoist_pk_hash(pk_hash: &[u8; 32]) -> HoistedShaniState {
    let kptr = SHA256_K4.0.as_ptr() as *const __m128i;
    let w0: u32 = u32::from_be_bytes(*b"type");
    let w1: u32 = u32::from_be_bytes(*b"d-si");
    let w2: u32 = u32::from_be_bytes(*b"gner");
    let w3: u32 = u32::from_be_bytes([0x01, pk_hash[0], pk_hash[1], pk_hash[2]]);
    let w4: u32 = u32::from_be_bytes([pk_hash[3], pk_hash[4], pk_hash[5], pk_hash[6]]);
    let w5: u32 = u32::from_be_bytes([pk_hash[7], pk_hash[8], pk_hash[9], pk_hash[10]]);
    let w6: u32 = u32::from_be_bytes([pk_hash[11], pk_hash[12], pk_hash[13], pk_hash[14]]);
    let w7: u32 = u32::from_be_bytes([pk_hash[15], pk_hash[16], pk_hash[17], pk_hash[18]]);
    let w8: u32 = u32::from_be_bytes([pk_hash[19], pk_hash[20], pk_hash[21], pk_hash[22]]);
    let w9: u32 = u32::from_be_bytes([pk_hash[23], pk_hash[24], pk_hash[25], pk_hash[26]]);
    let w10: u32 = u32::from_be_bytes([pk_hash[27], pk_hash[28], pk_hash[29], pk_hash[30]]);
    let w11_base: u32 = (pk_hash[31] as u32) << 24;

    let msg0 = _mm_setr_epi32(w0 as i32, w1 as i32, w2 as i32, w3 as i32);
    let msg1 = _mm_setr_epi32(w4 as i32, w5 as i32, w6 as i32, w7 as i32);
    let msg2_base = _mm_setr_epi32(w8 as i32, w9 as i32, w10 as i32, w11_base as i32);
    let zero = _mm_setzero_si128();

    let (abef_iv, cdgh_iv) = shani_iv();
    let mut abef = abef_iv;
    let mut cdgh = cdgh_iv;

    // Rounds 0..3
    let wk0 = _mm_add_epi32(msg0, _mm_load_si128(kptr));
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk0);
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk0));

    // Rounds 4..7
    let wk1 = _mm_add_epi32(msg1, _mm_load_si128(kptr.add(1)));
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk1);
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk1));

    // Rounds 8..9 (only reads lanes 0 and 1 of msg2_base: W8 and W9)
    let wk2 = _mm_add_epi32(msg2_base, _mm_load_si128(kptr.add(2)));
    let cdgh_r10 = _mm_sha256rnds2_epu32(cdgh, abef, wk2);

    // Precompute W[16..19] for bump == 0 (only W[18] adds `bump << 16` linearly!)
    let msg0_m1 = _mm_sha256msg1_epu32(msg0, msg1);
    let msg0_16_19_base = _mm_sha256msg2_epu32(
        _mm_add_epi32(msg0_m1, _mm_alignr_epi8::<4>(zero, msg2_base)),
        zero,
    );
    let msg1_m1 = _mm_sha256msg1_epu32(msg1, msg2_base);

    HoistedShaniState {
        abef_iv,
        cdgh_iv,
        abef_r10: abef,
        cdgh_r10,
        msg0_16_19_base,
        msg1_m1,
        msg2_base,
    }
}

/// Run hoisted Block 0 for 2 bumps interleaved in SHA-NI -> returns `(mid0, mid1)`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn shani_block0_2x(
    h: &HoistedShaniState,
    bump0: u8,
    bump1: u8,
) -> ((__m128i, __m128i), (__m128i, __m128i)) {
    let kptr = SHA256_K4.0.as_ptr() as *const __m128i;
    let zero = _mm_setzero_si128();

    let b0_hi = ((bump0 as u32) << 16) as i32;
    let b1_hi = ((bump1 as u32) << 16) as i32;

    let mut a2 = _mm_or_si128(h.msg2_base, _mm_setr_epi32(0, 0, 0, b0_hi));
    let mut b2 = _mm_or_si128(h.msg2_base, _mm_setr_epi32(0, 0, 0, b1_hi));

    // Rounds 10..11 (finishes the 8..11 chunk)
    let k2 = _mm_load_si128(kptr.add(2));
    let wa2 = _mm_shuffle_epi32::<0x0E>(_mm_add_epi32(a2, k2));
    let wb2 = _mm_shuffle_epi32::<0x0E>(_mm_add_epi32(b2, k2));
    let mut abef0 = _mm_sha256rnds2_epu32(h.abef_r10, h.cdgh_r10, wa2);
    let mut abef1 = _mm_sha256rnds2_epu32(h.abef_r10, h.cdgh_r10, wb2);
    let mut cdgh0 = h.cdgh_r10;
    let mut cdgh1 = h.cdgh_r10;

    // Rounds 12..15 (W[12..15] == 0!)
    let k3 = _mm_load_si128(kptr.add(3));
    let k3h = _mm_shuffle_epi32::<0x0E>(k3);
    cdgh0 = _mm_sha256rnds2_epu32(cdgh0, abef0, k3);
    cdgh1 = _mm_sha256rnds2_epu32(cdgh1, abef1, k3);
    abef0 = _mm_sha256rnds2_epu32(abef0, cdgh0, k3h);
    abef1 = _mm_sha256rnds2_epu32(abef1, cdgh1, k3h);

    macro_rules! rnd4_pair {
        ($m0:expr, $m1:expr, $ki:expr) => {{
            let kv = _mm_load_si128(kptr.add($ki));
            let w0 = _mm_add_epi32($m0, kv);
            let w1 = _mm_add_epi32($m1, kv);
            cdgh0 = _mm_sha256rnds2_epu32(cdgh0, abef0, w0);
            cdgh1 = _mm_sha256rnds2_epu32(cdgh1, abef1, w1);
            let w0h = _mm_shuffle_epi32::<0x0E>(w0);
            let w1h = _mm_shuffle_epi32::<0x0E>(w1);
            abef0 = _mm_sha256rnds2_epu32(abef0, cdgh0, w0h);
            abef1 = _mm_sha256rnds2_epu32(abef1, cdgh1, w1h);
        }};
    }

    // Rounds 16..19: W[16..19] = msg0_16_19_base + [0, 0, bump<<16, 0] (1 instruction!)
    let mut a0 = _mm_add_epi32(h.msg0_16_19_base, _mm_setr_epi32(0, 0, b0_hi, 0));
    let mut b0 = _mm_add_epi32(h.msg0_16_19_base, _mm_setr_epi32(0, 0, b1_hi, 0));
    rnd4_pair!(a0, b0, 4);

    // Rounds 20..23 using hoisted msg1_m1 and msg3 == 0
    let mut a1 = _mm_sha256msg2_epu32(
        _mm_add_epi32(h.msg1_m1, _mm_alignr_epi8::<4>(a0, zero)),
        a0,
    );
    let mut b1 = _mm_sha256msg2_epu32(
        _mm_add_epi32(h.msg1_m1, _mm_alignr_epi8::<4>(b0, zero)),
        b0,
    );
    rnd4_pair!(a1, b1, 5);

    // Rounds 24..27
    let ta2 = _mm_sha256msg1_epu32(a2, zero);
    let tb2 = _mm_sha256msg1_epu32(b2, zero);
    a2 = _mm_sha256msg2_epu32(_mm_add_epi32(ta2, _mm_alignr_epi8::<4>(a1, a0)), a1);
    b2 = _mm_sha256msg2_epu32(_mm_add_epi32(tb2, _mm_alignr_epi8::<4>(b1, b0)), b1);
    rnd4_pair!(a2, b2, 6);

    // Rounds 28..31
    let ta3 = _mm_sha256msg1_epu32(zero, a0);
    let tb3 = _mm_sha256msg1_epu32(zero, b0);
    let mut a3 = _mm_sha256msg2_epu32(_mm_add_epi32(ta3, _mm_alignr_epi8::<4>(a2, a1)), a2);
    let mut b3 = _mm_sha256msg2_epu32(_mm_add_epi32(tb3, _mm_alignr_epi8::<4>(b2, b1)), b2);
    rnd4_pair!(a3, b3, 7);

    macro_rules! sched_step {
        ($ma0:expr, $ma1:expr, $ma2:expr, $ma3:expr, $mb0:expr, $mb1:expr, $mb2:expr, $mb3:expr) => {{
            let ta = _mm_sha256msg1_epu32($ma0, $ma1);
            let tb = _mm_sha256msg1_epu32($mb0, $mb1);
            let sa = _mm_add_epi32(ta, _mm_alignr_epi8::<4>($ma3, $ma2));
            let sb = _mm_add_epi32(tb, _mm_alignr_epi8::<4>($mb3, $mb2));
            $ma0 = _mm_sha256msg2_epu32(sa, $ma3);
            $mb0 = _mm_sha256msg2_epu32(sb, $mb3);
        }};
    }

    // Rounds 32..63 (2 groups of 16 rounds)
    for g in 0..2usize {
        let base = 8 + 4 * g;
        sched_step!(a0, a1, a2, a3, b0, b1, b2, b3);
        rnd4_pair!(a0, b0, base);
        sched_step!(a1, a2, a3, a0, b1, b2, b3, b0);
        rnd4_pair!(a1, b1, base + 1);
        sched_step!(a2, a3, a0, a1, b2, b3, b0, b1);
        rnd4_pair!(a2, b2, base + 2);
        sched_step!(a3, a0, a1, a2, b3, b0, b1, b2);
        rnd4_pair!(a3, b3, base + 3);
    }

    (
        (
            _mm_add_epi32(abef0, h.abef_iv),
            _mm_add_epi32(cdgh0, h.cdgh_iv),
        ),
        (
            _mm_add_epi32(abef1, h.abef_iv),
            _mm_add_epi32(cdgh1, h.cdgh_iv),
        ),
    )
}

/// Compute 4 typed-signer candidate addresses in SHA-NI:
/// 2× (2-way interleaved hoisted Block 0) + 4-way interleaved precomputed Block 1!
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn shani_derive_4_bumps(
    h: &HoistedShaniState,
    bumps: [u8; 4],
    addrs: &mut [[u8; 32]; 4],
) {
    let ((m0_a, m0_c), (m1_a, m1_c)) = shani_block0_2x(h, bumps[0], bumps[1]);
    let ((m2_a, m2_c), (m3_a, m3_c)) = shani_block0_2x(h, bumps[2], bumps[3]);

    let (mut a0, mut c0) = (m0_a, m0_c);
    let (mut a1, mut c1) = (m1_a, m1_c);
    let (mut a2, mut c2) = (m2_a, m2_c);
    let (mut a3, mut c3) = (m3_a, m3_c);

    let w1ptr = TYPED_SIGNER_W1_K4.0.as_ptr() as *const __m128i;

    // 4-way interleaved Block 1 (zero message schedule, pure precomputed W1[r] + K[r]!)
    for i in 0..16usize {
        let wlo = _mm_load_si128(w1ptr.add(i));
        let whi = _mm_shuffle_epi32::<0x0E>(wlo);

        c0 = _mm_sha256rnds2_epu32(c0, a0, wlo);
        c1 = _mm_sha256rnds2_epu32(c1, a1, wlo);
        c2 = _mm_sha256rnds2_epu32(c2, a2, wlo);
        c3 = _mm_sha256rnds2_epu32(c3, a3, wlo);

        a0 = _mm_sha256rnds2_epu32(a0, c0, whi);
        a1 = _mm_sha256rnds2_epu32(a1, c1, whi);
        a2 = _mm_sha256rnds2_epu32(a2, c2, whi);
        a3 = _mm_sha256rnds2_epu32(a3, c3, whi);
    }

    a0 = _mm_add_epi32(a0, m0_a);
    c0 = _mm_add_epi32(c0, m0_c);
    a1 = _mm_add_epi32(a1, m1_a);
    c1 = _mm_add_epi32(c1, m1_c);
    a2 = _mm_add_epi32(a2, m2_a);
    c2 = _mm_add_epi32(c2, m2_c);
    a3 = _mm_add_epi32(a3, m3_a);
    c3 = _mm_add_epi32(c3, m3_c);

    shani_store_digest(a0, c0, &mut addrs[0]);
    shani_store_digest(a1, c1, &mut addrs[1]);
    shani_store_digest(a2, c2, &mut addrs[2]);
    shani_store_digest(a3, c3, &mut addrs[3]);
}

// ─── Pure AVX2 8-Way SHA-256 Fallback (No SHA-NI) ───────────────────────────

#[cfg(target_arch = "x86_64")]
macro_rules! rotr32_x8 {
    ($x:expr, $n:literal) => {
        _mm256_or_si256(
            _mm256_srli_epi32::<$n>($x),
            _mm256_slli_epi32::<{ 32 - $n }>($x),
        )
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sha256_round_x8(
    a: __m256i,
    b: __m256i,
    c: __m256i,
    d: &mut __m256i,
    e: __m256i,
    f: __m256i,
    g: __m256i,
    h: &mut __m256i,
    wk: __m256i,
) {
    let ep1 = _mm256_xor_si256(
        _mm256_xor_si256(rotr32_x8!(e, 6), rotr32_x8!(e, 11)),
        rotr32_x8!(e, 25),
    );
    let ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
    let t1 = _mm256_add_epi32(
        _mm256_add_epi32(*h, ep1),
        _mm256_add_epi32(ch, wk),
    );
    let ep0 = _mm256_xor_si256(
        _mm256_xor_si256(rotr32_x8!(a, 2), rotr32_x8!(a, 13)),
        rotr32_x8!(a, 22),
    );
    let maj = _mm256_xor_si256(
        _mm256_and_si256(a, b),
        _mm256_and_si256(c, _mm256_xor_si256(a, b)),
    );
    let t2 = _mm256_add_epi32(ep0, maj);
    *d = _mm256_add_epi32(*d, t1);
    *h = _mm256_add_epi32(t1, t2);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sha256_sched_x8(w: &mut [__m256i; 16], i: usize) -> __m256i {
    let w15 = w[(i + 1) & 15];
    let w2 = w[(i + 14) & 15];
    let s0 = _mm256_xor_si256(
        _mm256_xor_si256(rotr32_x8!(w15, 7), rotr32_x8!(w15, 18)),
        _mm256_srli_epi32::<3>(w15),
    );
    let s1 = _mm256_xor_si256(
        _mm256_xor_si256(rotr32_x8!(w2, 17), rotr32_x8!(w2, 19)),
        _mm256_srli_epi32::<10>(w2),
    );
    let val = _mm256_add_epi32(
        _mm256_add_epi32(w[i & 15], s0),
        _mm256_add_epi32(w[(i + 9) & 15], s1),
    );
    w[i & 15] = val;
    val
}

/// Transpose 8×8 `u32` words in AVX2, byte-swap to big-endian, and store 8 × 32-byte digests.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_8x8_u32_be_store(mut r: [__m256i; 8], out: &mut [[u8; 32]; 8]) {
    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9,
        8, 15, 14, 13, 12,
    );
    for x in &mut r {
        *x = _mm256_shuffle_epi8(*x, bswap);
    }

    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let s0 = _mm256_unpacklo_epi64(t0, t2);
    let s1 = _mm256_unpackhi_epi64(t0, t2);
    let s2 = _mm256_unpacklo_epi64(t1, t3);
    let s3 = _mm256_unpackhi_epi64(t1, t3);
    let s4 = _mm256_unpacklo_epi64(t4, t6);
    let s5 = _mm256_unpackhi_epi64(t4, t6);
    let s6 = _mm256_unpacklo_epi64(t5, t7);
    let s7 = _mm256_unpackhi_epi64(t5, t7);

    _mm256_storeu_si256(
        out[0].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x20>(s0, s4),
    );
    _mm256_storeu_si256(
        out[1].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x20>(s1, s5),
    );
    _mm256_storeu_si256(
        out[2].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x20>(s2, s6),
    );
    _mm256_storeu_si256(
        out[3].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x20>(s3, s7),
    );
    _mm256_storeu_si256(
        out[4].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x31>(s0, s4),
    );
    _mm256_storeu_si256(
        out[5].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x31>(s1, s5),
    );
    _mm256_storeu_si256(
        out[6].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x31>(s2, s6),
    );
    _mm256_storeu_si256(
        out[7].as_mut_ptr() as *mut __m256i,
        _mm256_permute2x128_si256::<0x31>(s3, s7),
    );
}

/// 4-way parallel AVX2 SHA-256 of 4 padded 1,344-byte public keys (fallback when SHA-NI absent).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sha256_pk_4x_avx2(pks: &[[u8; 1344]; 4]) -> [[u8; 32]; 4] {
    let mut h = [
        _mm256_set1_epi32(SHA256_IV[0] as i32),
        _mm256_set1_epi32(SHA256_IV[1] as i32),
        _mm256_set1_epi32(SHA256_IV[2] as i32),
        _mm256_set1_epi32(SHA256_IV[3] as i32),
        _mm256_set1_epi32(SHA256_IV[4] as i32),
        _mm256_set1_epi32(SHA256_IV[5] as i32),
        _mm256_set1_epi32(SHA256_IV[6] as i32),
        _mm256_set1_epi32(SHA256_IV[7] as i32),
    ];

    let mut w = [_mm256_setzero_si256(); 16];

    for blk in 0..21usize {
        let base = 64 * blk;
        for j in 0..16usize {
            let o = base + 4 * j;
            let v0 = u32::from_be_bytes([pks[0][o], pks[0][o + 1], pks[0][o + 2], pks[0][o + 3]]);
            let v1 = u32::from_be_bytes([pks[1][o], pks[1][o + 1], pks[1][o + 2], pks[1][o + 3]]);
            let v2 = u32::from_be_bytes([pks[2][o], pks[2][o + 1], pks[2][o + 2], pks[2][o + 3]]);
            let v3 = u32::from_be_bytes([pks[3][o], pks[3][o + 1], pks[3][o + 2], pks[3][o + 3]]);
            w[j] = _mm256_setr_epi32(v0 as i32, v1 as i32, v2 as i32, v3 as i32, 0, 0, 0, 0);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hv] = h;

        macro_rules! rnd {
            ($r:expr, $wv:expr) => {{
                let wk = _mm256_add_epi32($wv, _mm256_set1_epi32(SHA256_K[$r] as i32));
                sha256_round_x8(a, b, c, &mut d, e, f, g, &mut hv, wk);
                let tmp = hv;
                hv = g;
                g = f;
                f = e;
                e = d;
                d = c;
                c = b;
                b = a;
                a = tmp;
            }};
        }

        for r in 0..16usize {
            rnd!(r, w[r]);
        }
        for r in 16..64usize {
            let wr = sha256_sched_x8(&mut w, r);
            rnd!(r, wr);
        }

        h[0] = _mm256_add_epi32(h[0], a);
        h[1] = _mm256_add_epi32(h[1], b);
        h[2] = _mm256_add_epi32(h[2], c);
        h[3] = _mm256_add_epi32(h[3], d);
        h[4] = _mm256_add_epi32(h[4], e);
        h[5] = _mm256_add_epi32(h[5], f);
        h[6] = _mm256_add_epi32(h[6], g);
        h[7] = _mm256_add_epi32(h[7], hv);
    }

    let mut all = [[0u8; 32]; 8];
    transpose_8x8_u32_be_store(h, &mut all);
    [all[0], all[1], all[2], all[3]]
}

/// Hoisted per-`pk_hash` state for pure AVX2 8-way SHA-256 bump sweep.
#[cfg(target_arch = "x86_64")]
struct HoistedAvx2State {
    w0_10: [u32; 11],
    w11_base: u32,
    state_r10: [u32; 8], // SHA-256 state (a..h) after rounds 0..10 (11 rounds!)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn avx2_hoist_pk_hash(pk_hash: &[u8; 32]) -> HoistedAvx2State {
    let w0_10 = [
        u32::from_be_bytes(*b"type"),
        u32::from_be_bytes(*b"d-si"),
        u32::from_be_bytes(*b"gner"),
        u32::from_be_bytes([0x01, pk_hash[0], pk_hash[1], pk_hash[2]]),
        u32::from_be_bytes([pk_hash[3], pk_hash[4], pk_hash[5], pk_hash[6]]),
        u32::from_be_bytes([pk_hash[7], pk_hash[8], pk_hash[9], pk_hash[10]]),
        u32::from_be_bytes([pk_hash[11], pk_hash[12], pk_hash[13], pk_hash[14]]),
        u32::from_be_bytes([pk_hash[15], pk_hash[16], pk_hash[17], pk_hash[18]]),
        u32::from_be_bytes([pk_hash[19], pk_hash[20], pk_hash[21], pk_hash[22]]),
        u32::from_be_bytes([pk_hash[23], pk_hash[24], pk_hash[25], pk_hash[26]]),
        u32::from_be_bytes([pk_hash[27], pk_hash[28], pk_hash[29], pk_hash[30]]),
    ];
    let w11_base = (pk_hash[31] as u32) << 24;

    // Start from compile-time TYPED_SIGNER_STATE_R2 (after rounds 0..2), run scalar rounds 3..10.
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = TYPED_SIGNER_STATE_R2;
    for r in 3..11usize {
        let ep1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(ep1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[r])
            .wrapping_add(w0_10[r]);
        let ep0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = ep0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }

    HoistedAvx2State {
        w0_10,
        w11_base,
        state_r10: [a, b, c, d, e, f, g, h],
    }
}

/// Pure AVX2 8-way SHA-256 sweeping 8 bumps simultaneously in `__m256i`
/// (hoisted Block-0 rounds 0..10 + precomputed `TYPED_SIGNER_W1_K`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_derive_8_bumps(
    hoist: &HoistedAvx2State,
    bumps: [u8; 8],
    addrs: &mut [[u8; 32]; 8],
) {
    let mut w = [_mm256_setzero_si256(); 16];
    for i in 0..11usize {
        w[i] = _mm256_set1_epi32(hoist.w0_10[i] as i32);
    }
    w[11] = _mm256_setr_epi32(
        (hoist.w11_base | ((bumps[0] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[1] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[2] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[3] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[4] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[5] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[6] as u32) << 16)) as i32,
        (hoist.w11_base | ((bumps[7] as u32) << 16)) as i32,
    );

    let mut a = _mm256_set1_epi32(hoist.state_r10[0] as i32);
    let mut b = _mm256_set1_epi32(hoist.state_r10[1] as i32);
    let mut c = _mm256_set1_epi32(hoist.state_r10[2] as i32);
    let mut d = _mm256_set1_epi32(hoist.state_r10[3] as i32);
    let mut e = _mm256_set1_epi32(hoist.state_r10[4] as i32);
    let mut f = _mm256_set1_epi32(hoist.state_r10[5] as i32);
    let mut g = _mm256_set1_epi32(hoist.state_r10[6] as i32);
    let mut h = _mm256_set1_epi32(hoist.state_r10[7] as i32);

    macro_rules! step {
        ($wk:expr) => {{
            sha256_round_x8(a, b, c, &mut d, e, f, g, &mut h, $wk);
            let tmp = h;
            h = g;
            g = f;
            f = e;
            e = d;
            d = c;
            c = b;
            b = a;
            a = tmp;
        }};
    }

    // Block 0: round 11 (W[11]) and rounds 12..15 (W[12..15] == 0!)
    step!(_mm256_add_epi32(w[11], _mm256_set1_epi32(SHA256_K[11] as i32)));
    for r in 12..16usize {
        step!(_mm256_set1_epi32(SHA256_K[r] as i32));
    }
    // Block 0: rounds 16..63
    for r in 16..64usize {
        let wr = sha256_sched_x8(&mut w, r);
        step!(_mm256_add_epi32(wr, _mm256_set1_epi32(SHA256_K[r] as i32)));
    }

    let mid = [
        _mm256_add_epi32(a, _mm256_set1_epi32(SHA256_IV[0] as i32)),
        _mm256_add_epi32(b, _mm256_set1_epi32(SHA256_IV[1] as i32)),
        _mm256_add_epi32(c, _mm256_set1_epi32(SHA256_IV[2] as i32)),
        _mm256_add_epi32(d, _mm256_set1_epi32(SHA256_IV[3] as i32)),
        _mm256_add_epi32(e, _mm256_set1_epi32(SHA256_IV[4] as i32)),
        _mm256_add_epi32(f, _mm256_set1_epi32(SHA256_IV[5] as i32)),
        _mm256_add_epi32(g, _mm256_set1_epi32(SHA256_IV[6] as i32)),
        _mm256_add_epi32(h, _mm256_set1_epi32(SHA256_IV[7] as i32)),
    ];

    // Block 1: pure precomputed TYPED_SIGNER_W1_K[0..64] (zero message schedule!)
    [a, b, c, d, e, f, g, h] = mid;
    for r in 0..64usize {
        step!(_mm256_set1_epi32(TYPED_SIGNER_W1_K[r] as i32));
    }

    let out_state = [
        _mm256_add_epi32(a, mid[0]),
        _mm256_add_epi32(b, mid[1]),
        _mm256_add_epi32(c, mid[2]),
        _mm256_add_epi32(d, mid[3]),
        _mm256_add_epi32(e, mid[4]),
        _mm256_add_epi32(f, mid[5]),
        _mm256_add_epi32(g, mid[6]),
        _mm256_add_epi32(h, mid[7]),
    ];
    transpose_8x8_u32_be_store(out_state, addrs);
}

// ─── Public 4-Key KeyGen -> pk_hash API ─────────────────────────────────────

/// Compute `pk_hash = SHA-256(public_key)` for 4 ML-DSA-44 seeds in parallel
/// using AVX2 (+ SHA-NI when available).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn keygen_pk_hash_4x(seeds: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
    if has_sha_ni() {
        keygen_pk_hash_4x_shani(seeds)
    } else {
        keygen_pk_hash_4x_avx2_only(seeds)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn keygen_pk_hash_4x_shani(seeds: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
    let pks = keygen_pks_padded_4x(seeds);
    let (h0, h1) = sha256_pk_2x_shani(&pks[0], &pks[1]);
    let (h2, h3) = sha256_pk_2x_shani(&pks[2], &pks[3]);
    [h0, h1, h2, h3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn keygen_pk_hash_4x_avx2_only(seeds: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
    let pks = keygen_pks_padded_4x(seeds);
    sha256_pk_4x_avx2(&pks)
}

// ─── Worker Entry Points (Vanity & Doppler) ─────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn grind_vanity_shani<FActive, FStop, FAttempts, FMatch>(
    targets: &MatchTargets,
    mode: BumpMode,
    active_mask: FActive,
    should_stop: FStop,
    add_attempts: FAttempts,
    mut on_match: FMatch,
) where
    FActive: Fn() -> u64,
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32], u64),
{
    let mut rng = StdRng::from_entropy();
    let mut seeds = [[0u8; 32]; 4];
    let mut addrs = [[0u8; 32]; 4];
    let hot_bumps = mode.hot_bump_count();
    let attempts_per_batch: u64 = match mode {
        BumpMode::Any => 4 * 256,
        BumpMode::Canonical => 4,
    };

    while !should_stop() {
        let mut active = active_mask();
        if active == 0 {
            break;
        }
        for s in &mut seeds {
            rng.fill_bytes(s);
        }
        let pk_hashes = keygen_pk_hash_4x_shani(&seeds);

        for k in 0..4usize {
            let hoist = shani_hoist_pk_hash(&pk_hashes[k]);
            let mut b: i32 = 255;
            let stop_b: i32 = 256 - (hot_bumps as i32);
            'bump_loop: while b >= stop_b {
                let bumps = [b as u8, (b - 1) as u8, (b - 2) as u8, (b - 3) as u8];
                shani_derive_4_bumps(&hoist, bumps, &mut addrs);
                for lane in 0..4usize {
                    let m = targets.match_mask_active(&addrs[lane], active);
                    if m != 0 {
                        if let Some(verified) = verify_bump(&pk_hashes[k], bumps[lane], mode) {
                            on_match(&seeds[k], bumps[lane], &verified, m);
                            if should_stop() {
                                add_attempts(attempts_per_batch);
                                return;
                            }
                            active = active_mask();
                            if active == 0 {
                                add_attempts(attempts_per_batch);
                                return;
                            }
                            if mode == BumpMode::Canonical {
                                break 'bump_loop;
                            }
                        }
                    }
                }
                b -= 4;
            }
        }

        add_attempts(attempts_per_batch);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn grind_vanity_avx2_only<FActive, FStop, FAttempts, FMatch>(
    targets: &MatchTargets,
    mode: BumpMode,
    active_mask: FActive,
    should_stop: FStop,
    add_attempts: FAttempts,
    mut on_match: FMatch,
) where
    FActive: Fn() -> u64,
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32], u64),
{
    let mut rng = StdRng::from_entropy();
    let mut seeds = [[0u8; 32]; 4];
    let mut addrs = [[0u8; 32]; 8];
    let hot_bumps = mode.hot_bump_count();
    let attempts_per_batch: u64 = match mode {
        BumpMode::Any => 4 * 256,
        BumpMode::Canonical => 4,
    };

    while !should_stop() {
        let mut active = active_mask();
        if active == 0 {
            break;
        }
        for s in &mut seeds {
            rng.fill_bytes(s);
        }
        let pk_hashes = keygen_pk_hash_4x_avx2_only(&seeds);

        for k in 0..4usize {
            let hoist = avx2_hoist_pk_hash(&pk_hashes[k]);
            let mut b: i32 = 255;
            let stop_b: i32 = 256 - (hot_bumps as i32);
            'bump_loop: while b >= stop_b {
                let bumps = [
                    b as u8,
                    (b - 1) as u8,
                    (b - 2) as u8,
                    (b - 3) as u8,
                    (b - 4) as u8,
                    (b - 5) as u8,
                    (b - 6) as u8,
                    (b - 7) as u8,
                ];
                avx2_derive_8_bumps(&hoist, bumps, &mut addrs);
                for lane in 0..8usize {
                    let m = targets.match_mask_active(&addrs[lane], active);
                    if m != 0 {
                        if let Some(verified) = verify_bump(&pk_hashes[k], bumps[lane], mode) {
                            on_match(&seeds[k], bumps[lane], &verified, m);
                            if should_stop() {
                                add_attempts(attempts_per_batch);
                                return;
                            }
                            active = active_mask();
                            if active == 0 {
                                add_attempts(attempts_per_batch);
                                return;
                            }
                            if mode == BumpMode::Canonical {
                                break 'bump_loop;
                            }
                        }
                    }
                }
                b -= 8;
            }
        }

        add_attempts(attempts_per_batch);
    }
}

/// Branchless fast Doppler segment counter (bit-for-bit identical to `doppler_count_segments`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn doppler_count_fast(addr: &[u8; 32]) -> u32 {
    let w0 = u64::from_le_bytes(addr[0..8].try_into().unwrap());
    let w1 = u64::from_le_bytes(addr[8..16].try_into().unwrap());
    let w2 = u64::from_le_bytes(addr[16..24].try_into().unwrap());
    let w3 = u64::from_le_bytes(addr[24..32].try_into().unwrap());
    ((w0 as i32 as i64 as u64 == w0) as u32)
        + ((w1 as i32 as i64 as u64 == w1) as u32)
        + ((w2 as i32 as i64 as u64 == w2) as u32)
        + ((w3 as i32 as i64 as u64 == w3) as u32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,sha,ssse3,sse4.1")]
unsafe fn grind_doppler_shani<FStop, FAttempts, FMatch>(
    segments: u32,
    mode: BumpMode,
    should_stop: FStop,
    add_attempts: FAttempts,
    mut on_match: FMatch,
) where
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32]),
{
    let mut rng = StdRng::from_entropy();
    let mut seeds = [[0u8; 32]; 4];
    let mut addrs = [[0u8; 32]; 4];
    let hot_bumps = mode.hot_bump_count();
    let attempts_per_batch: u64 = match mode {
        BumpMode::Any => 4 * 256,
        BumpMode::Canonical => 4,
    };

    while !should_stop() {
        for s in &mut seeds {
            rng.fill_bytes(s);
        }
        let pk_hashes = keygen_pk_hash_4x_shani(&seeds);

        for k in 0..4usize {
            let hoist = shani_hoist_pk_hash(&pk_hashes[k]);
            let mut b: i32 = 255;
            let stop_b: i32 = 256 - (hot_bumps as i32);
            'bump_loop: while b >= stop_b {
                let bumps = [b as u8, (b - 1) as u8, (b - 2) as u8, (b - 3) as u8];
                shani_derive_4_bumps(&hoist, bumps, &mut addrs);
                for lane in 0..4usize {
                    if doppler_count_fast(&addrs[lane]) >= segments {
                        if let Some(verified) = verify_bump(&pk_hashes[k], bumps[lane], mode) {
                            on_match(&seeds[k], bumps[lane], &verified);
                            if should_stop() {
                                add_attempts(attempts_per_batch);
                                return;
                            }
                            if mode == BumpMode::Canonical {
                                break 'bump_loop;
                            }
                        }
                    }
                }
                b -= 4;
            }
        }

        add_attempts(attempts_per_batch);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn grind_doppler_avx2_only<FStop, FAttempts, FMatch>(
    segments: u32,
    mode: BumpMode,
    should_stop: FStop,
    add_attempts: FAttempts,
    mut on_match: FMatch,
) where
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32]),
{
    let mut rng = StdRng::from_entropy();
    let mut seeds = [[0u8; 32]; 4];
    let mut addrs = [[0u8; 32]; 8];
    let hot_bumps = mode.hot_bump_count();
    let attempts_per_batch: u64 = match mode {
        BumpMode::Any => 4 * 256,
        BumpMode::Canonical => 4,
    };

    while !should_stop() {
        for s in &mut seeds {
            rng.fill_bytes(s);
        }
        let pk_hashes = keygen_pk_hash_4x_avx2_only(&seeds);

        for k in 0..4usize {
            let hoist = avx2_hoist_pk_hash(&pk_hashes[k]);
            let mut b: i32 = 255;
            let stop_b: i32 = 256 - (hot_bumps as i32);
            'bump_loop: while b >= stop_b {
                let bumps = [
                    b as u8,
                    (b - 1) as u8,
                    (b - 2) as u8,
                    (b - 3) as u8,
                    (b - 4) as u8,
                    (b - 5) as u8,
                    (b - 6) as u8,
                    (b - 7) as u8,
                ];
                avx2_derive_8_bumps(&hoist, bumps, &mut addrs);
                for lane in 0..8usize {
                    if doppler_count_fast(&addrs[lane]) >= segments {
                        if let Some(verified) = verify_bump(&pk_hashes[k], bumps[lane], mode) {
                            on_match(&seeds[k], bumps[lane], &verified);
                            if should_stop() {
                                add_attempts(attempts_per_batch);
                                return;
                            }
                            if mode == BumpMode::Canonical {
                                break 'bump_loop;
                            }
                        }
                    }
                }
                b -= 8;
            }
        }

        add_attempts(attempts_per_batch);
    }
}

#[allow(clippy::missing_safety_doc)]
pub unsafe fn grind_vanity_worker<FActive, FStop, FAttempts, FMatch>(
    targets: &MatchTargets,
    mode: BumpMode,
    active_mask: FActive,
    should_stop: FStop,
    add_attempts: FAttempts,
    on_match: FMatch,
) where
    FActive: Fn() -> u64,
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32], u64),
{
    #[cfg(target_arch = "x86_64")]
    {
        if has_sha_ni() {
            grind_vanity_shani(targets, mode, active_mask, should_stop, add_attempts, on_match);
        } else {
            grind_vanity_avx2_only(
                targets,
                mode,
                active_mask,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (targets, mode, active_mask, should_stop, add_attempts, on_match);
        unreachable!("avx2 backend called on non-x86_64 target");
    }
}

#[allow(clippy::missing_safety_doc)]
pub unsafe fn grind_doppler_worker<FStop, FAttempts, FMatch>(
    segments: u32,
    mode: BumpMode,
    should_stop: FStop,
    add_attempts: FAttempts,
    on_match: FMatch,
) where
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32]),
{
    #[cfg(target_arch = "x86_64")]
    {
        if has_sha_ni() {
            grind_doppler_shani(segments, mode, should_stop, add_attempts, on_match);
        } else {
            grind_doppler_avx2_only(segments, mode, should_stop, add_attempts, on_match);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (segments, mode, should_stop, add_attempts, on_match);
        unreachable!("avx2 backend called on non-x86_64 target");
    }
}

// ─── Comprehensive Unit Tests & Microbenchmark ──────────────────────────────

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::mldsa44::params::{
        derive_address_raw, doppler_count_segments, is_off_curve, NIST_ACVP_KATS,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    #[test]
    fn kat_keygen_pk_hash_4x_both_paths() {
        if !available() {
            eprintln!("skipping AVX2 test: AVX2 not available");
            return;
        }
        let seeds = [
            NIST_ACVP_KATS[0].0,
            NIST_ACVP_KATS[1].0,
            NIST_ACVP_KATS[2].0,
            NIST_ACVP_KATS[3].0,
        ];
        let expected = [
            NIST_ACVP_KATS[0].1,
            NIST_ACVP_KATS[1].1,
            NIST_ACVP_KATS[2].1,
            NIST_ACVP_KATS[3].1,
        ];

        // Pure AVX2 path (always runnable on AVX2 CPUs)
        let got_avx2 = unsafe { keygen_pk_hash_4x_avx2_only(&seeds) };
        for i in 0..4 {
            assert_eq!(got_avx2[i], expected[i], "AVX2-only KAT tcId {} mismatch", i + 1);
        }

        // SHA-NI path (when supported on host CPU)
        if has_sha_ni() {
            let got_shani = unsafe { keygen_pk_hash_4x_shani(&seeds) };
            for i in 0..4 {
                assert_eq!(got_shani[i], expected[i], "SHA-NI KAT tcId {} mismatch", i + 1);
            }
        }

        // Dispatch path
        let got_disp = unsafe { keygen_pk_hash_4x(&seeds) };
        assert_eq!(got_disp, expected);
    }

    #[test]
    fn bump_sweep_shani_and_avx2_match_reference_all_256() {
        if !available() {
            return;
        }
        for (idx, &(seed, pk_hash, _)) in NIST_ACVP_KATS.iter().enumerate() {
            let _ = seed;
            // Pure AVX2 8-way SHA-256
            unsafe {
                let hoist = avx2_hoist_pk_hash(&pk_hash);
                let mut addrs = [[0u8; 32]; 8];
                let mut b: i32 = 255;
                while b >= 0 {
                    let bumps = [
                        b as u8,
                        (b - 1) as u8,
                        (b - 2) as u8,
                        (b - 3) as u8,
                        (b - 4) as u8,
                        (b - 5) as u8,
                        (b - 6) as u8,
                        (b - 7) as u8,
                    ];
                    avx2_derive_8_bumps(&hoist, bumps, &mut addrs);
                    for lane in 0..8 {
                        let ref_addr = derive_address_raw(&pk_hash, bumps[lane]);
                        assert_eq!(
                            addrs[lane], ref_addr,
                            "AVX2 8-way mismatch on KAT {} bump {}",
                            idx + 1,
                            bumps[lane]
                        );
                    }
                    b -= 8;
                }
            }

            // SHA-NI 2x/4x interleaved
            if has_sha_ni() {
                unsafe {
                    let hoist = shani_hoist_pk_hash(&pk_hash);
                    let mut addrs = [[0u8; 32]; 4];
                    let mut b: i32 = 255;
                    while b >= 0 {
                        let bumps = [b as u8, (b - 1) as u8, (b - 2) as u8, (b - 3) as u8];
                        shani_derive_4_bumps(&hoist, bumps, &mut addrs);
                        for lane in 0..4 {
                            let ref_addr = derive_address_raw(&pk_hash, bumps[lane]);
                            assert_eq!(
                                addrs[lane], ref_addr,
                                "SHA-NI mismatch on KAT {} bump {}",
                                idx + 1,
                                bumps[lane]
                            );
                        }
                        b -= 4;
                    }
                }
            }
        }
    }

    #[test]
    fn worker_vanity_finds_prefix_a_verified_off_curve() {
        if !available() {
            return;
        }
        let targets = MatchTargets::new(&[("a", "")], false);
        for mode in [BumpMode::Any, BumpMode::Canonical] {
            let stop = AtomicBool::new(false);
            let attempts = AtomicU64::new(0);
            let mut found: Option<([u8; 32], u8, [u8; 32], u64)> = None;

            unsafe {
                grind_vanity_worker(
                    &targets,
                    mode,
                    || 1u64,
                    || stop.load(Ordering::Relaxed),
                    |n| {
                        attempts.fetch_add(n, Ordering::Relaxed);
                    },
                    |seed, bump, addr, mask| {
                        found = Some((*seed, bump, *addr, mask));
                        stop.store(true, Ordering::Relaxed);
                    },
                );
            }

            let (seed, bump, addr, mask) = found.expect("must find prefix 'a' match");
            assert_eq!(mask, 1);
            assert!(attempts.load(Ordering::Relaxed) > 0);
            assert!(is_off_curve(&addr), "matched addr must be off-curve");
            assert_ne!(targets.match_mask(&addr), 0);
            let pk_hash = unsafe { keygen_pk_hash_4x(&[seed; 4])[0] };
            assert_eq!(verify_bump(&pk_hash, bump, mode), Some(addr));
        }
    }

    #[test]
    fn worker_doppler_finds_seg1_verified_off_curve() {
        if !available() {
            return;
        }
        use rayon::prelude::*;
        use std::sync::Mutex;

        // Verify doppler_count_fast == doppler_count_segments on edge cases
        let mut edge = [0x42u8; 32];
        assert_eq!(doppler_count_fast(&edge), doppler_count_segments(&edge));
        edge[3] = 0x7F;
        edge[4..8].copy_from_slice(&[0x00; 4]);
        assert_eq!(doppler_count_fast(&edge), 1);
        assert_eq!(doppler_count_segments(&edge), 1);
        edge[11] = 0x80;
        edge[12..16].copy_from_slice(&[0xFF; 4]);
        assert_eq!(doppler_count_fast(&edge), 2);
        assert_eq!(doppler_count_segments(&edge), 2);

        // Find a genuine segments=1 off-curve ML-DSA-44 Doppler address using parallel workers
        type DopplerHit = ([u8; 32], u8, [u8; 32]);
        let stop = AtomicBool::new(false);
        let attempts = AtomicU64::new(0);
        let found: Mutex<Option<DopplerHit>> = Mutex::new(None);
        let nthreads = rayon::current_num_threads();

        (0..nthreads).into_par_iter().for_each(|_| unsafe {
            grind_doppler_worker(
                1,
                BumpMode::Any,
                || stop.load(Ordering::Relaxed),
                |n| {
                    attempts.fetch_add(n, Ordering::Relaxed);
                },
                |seed, bump, addr| {
                    let mut guard = found.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some((*seed, bump, *addr));
                        stop.store(true, Ordering::Relaxed);
                    }
                },
            );
        });

        let (seed, bump, addr) = found
            .into_inner()
            .unwrap()
            .expect("must find segments=1 Doppler match");
        assert!(attempts.load(Ordering::Relaxed) > 0);
        assert!(doppler_count_segments(&addr) >= 1);
        assert!(is_off_curve(&addr));
        let pk_hash = unsafe { keygen_pk_hash_4x(&[seed; 4])[0] };
        assert_eq!(verify_bump(&pk_hash, bump, BumpMode::Any), Some(addr));
    }

    #[test]
    fn bench_avx2_throughput() {
        if !available() {
            return;
        }
        use rayon::prelude::*;

        let seeds = [
            NIST_ACVP_KATS[0].0,
            NIST_ACVP_KATS[1].0,
            NIST_ACVP_KATS[2].0,
            NIST_ACVP_KATS[3].0,
        ];

        // 1. Single-core pure KeyGen (4 keys/batch)
        let batches_1c = 2_000usize; // 8,000 keys
        let t0 = Instant::now();
        let mut sink = 0u8;
        for _ in 0..batches_1c {
            let h = unsafe { keygen_pk_hash_4x(&seeds) };
            sink ^= h[0][0];
        }
        let dt_kg = t0.elapsed().as_secs_f64();
        let kg_1c = (batches_1c * 4) as f64 / dt_kg;

        // 2. Single-core Canonical mode (4 keys * 8 hot bumps, reported as 4 canonical addrs/batch)
        let targets = MatchTargets::new(&[("zzzzzzzz", "")], false);
        let batches_can = 1_500u64;
        let done_can = AtomicU64::new(0);
        let t1 = Instant::now();
        unsafe {
            grind_vanity_worker(
                &targets,
                BumpMode::Canonical,
                || 1u64,
                || done_can.load(Ordering::Relaxed) >= batches_can * 4,
                |n| {
                    done_can.fetch_add(n, Ordering::Relaxed);
                },
                |_, _, _, _| {},
            );
        }
        let dt_can = t1.elapsed().as_secs_f64();
        let can_1c = done_can.load(Ordering::Relaxed) as f64 / dt_can;

        // 3. Single-core Any mode (4 keys * 256 bumps = 1,024 addrs/batch)
        let batches_any = 1_000u64;
        let done_any = AtomicU64::new(0);
        let t2 = Instant::now();
        unsafe {
            grind_vanity_worker(
                &targets,
                BumpMode::Any,
                || 1u64,
                || done_any.load(Ordering::Relaxed) >= batches_any * 4 * 256,
                |n| {
                    done_any.fetch_add(n, Ordering::Relaxed);
                },
                |_, _, _, _| {},
            );
        }
        let dt_any = t2.elapsed().as_secs_f64();
        let any_1c = done_any.load(Ordering::Relaxed) as f64 / dt_any;

        // 4. Multi-core (all rayon threads) Any mode + KeyGen
        let nthreads = rayon::current_num_threads();
        let total_mc_kg = AtomicU64::new(0);
        let t3 = Instant::now();
        (0..nthreads).into_par_iter().for_each(|_| {
            let mut local_sink = 0u8;
            for _ in 0..1_000usize {
                let h = unsafe { keygen_pk_hash_4x(&seeds) };
                local_sink ^= h[0][0];
            }
            std::hint::black_box(local_sink);
            total_mc_kg.fetch_add(4_000, Ordering::Relaxed);
        });
        let dt_mc_kg = t3.elapsed().as_secs_f64();
        let kg_mc = total_mc_kg.load(Ordering::Relaxed) as f64 / dt_mc_kg;

        let total_mc_any = AtomicU64::new(0);
        let stop_mc = AtomicBool::new(false);
        let t4 = Instant::now();
        (0..nthreads).into_par_iter().for_each(|_| {
            let local_done = AtomicU64::new(0);
            unsafe {
                grind_vanity_worker(
                    &targets,
                    BumpMode::Any,
                    || 1u64,
                    || local_done.load(Ordering::Relaxed) >= 500 * 4 * 256 || stop_mc.load(Ordering::Relaxed),
                    |n| {
                        local_done.fetch_add(n, Ordering::Relaxed);
                        total_mc_any.fetch_add(n, Ordering::Relaxed);
                    },
                    |_, _, _, _| {},
                );
            }
        });
        let dt_mc_any = t4.elapsed().as_secs_f64();
        let any_mc = total_mc_any.load(Ordering::Relaxed) as f64 / dt_mc_any;

        // Per-stage micro-breakdown
        let n_k = 100_000usize;
        let mut st = unsafe { [_mm256_setzero_si256(); 25] };
        let tk = Instant::now();
        for _ in 0..n_k {
            unsafe { keccak_f1600_x4(&mut st) };
        }
        let ns_keccak = tk.elapsed().as_nanos() as f64 / n_k as f64;

        let mut poly = [1i32; 256];
        let tn = Instant::now();
        for _ in 0..n_k {
            unsafe {
                ntt_avx2(&mut poly);
                intt_from_pw_avx2(&mut poly);
            }
        }
        let ns_ntt_pair = tn.elapsed().as_nanos() as f64 / n_k as f64;

        let pk_hash = NIST_ACVP_KATS[0].1;
        let ts_shani = Instant::now();
        let mut addrs4 = [[0u8; 32]; 4];
        for _ in 0..10_000usize {
            unsafe {
                let hoist = shani_hoist_pk_hash(&pk_hash);
                let mut b: i32 = 255;
                while b >= 0 {
                    shani_derive_4_bumps(
                        &hoist,
                        [b as u8, (b - 1) as u8, (b - 2) as u8, (b - 3) as u8],
                        &mut addrs4,
                    );
                    b -= 4;
                }
            }
            sink ^= addrs4[0][0];
        }
        let ns_shani_256 = ts_shani.elapsed().as_nanos() as f64 / 10_000.0;

        let ts_avx2 = Instant::now();
        let mut addrs8 = [[0u8; 32]; 8];
        for _ in 0..10_000usize {
            unsafe {
                let hoist = avx2_hoist_pk_hash(&pk_hash);
                let mut b: i32 = 255;
                while b >= 0 {
                    avx2_derive_8_bumps(
                        &hoist,
                        [
                            b as u8,
                            (b - 1) as u8,
                            (b - 2) as u8,
                            (b - 3) as u8,
                            (b - 4) as u8,
                            (b - 5) as u8,
                            (b - 6) as u8,
                            (b - 7) as u8,
                        ],
                        &mut addrs8,
                    );
                    b -= 8;
                }
            }
            sink ^= addrs8[0][0];
        }
        let ns_avx2_256 = ts_avx2.elapsed().as_nanos() as f64 / 10_000.0;

        println!(
            "\n=== ML-DSA-44 AVX2 (sha_ni={}) Benchmark (sink={}) ===",
            has_sha_ni(),
            sink
        );
        println!(
            "  Micro: keccak_x4={:.1}ns (24.25x={:.0}ns), NTT+INTT={:.1}ns (4x={:.0}ns)",
            ns_keccak,
            ns_keccak * 24.25,
            ns_ntt_pair,
            ns_ntt_pair * 4.0
        );
        println!(
            "  Micro: 256-bump sweep SHA-NI={:.0}ns ({:.1}ns/bump), AVX2-8x={:.0}ns ({:.1}ns/bump)",
            ns_shani_256,
            ns_shani_256 / 256.0,
            ns_avx2_256,
            ns_avx2_256 / 256.0
        );
        println!("  1-core KeyGen+pk_hash: {:>10.0} keygen/s", kg_1c);
        println!("  1-core Canonical:      {:>10.0} addr/s", can_1c);
        println!("  1-core Any (256 bump): {:>10.0} addr/s ({:.2} M/s)", any_1c, any_1c / 1e6);
        println!("  {}-thr KeyGen+pk_hash: {:>10.0} keygen/s ({:.2} M/s)", nthreads, kg_mc, kg_mc / 1e6);
        println!("  {}-thr Any (256 bump): {:>10.0} addr/s ({:.2} M/s)", nthreads, any_mc, any_mc / 1e6);
    }
}
