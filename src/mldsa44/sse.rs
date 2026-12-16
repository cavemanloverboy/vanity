//! x86-64 SSE4.1/SSSE3 (+ optional SHA-NI) ML-DSA-44 backend.
//!
//! Runtime-dispatched fallback between `avx2` and `scalar` for x86-64 CPUs with
//! `sse4.1 + ssse3` (e.g., Westmere/Nehalem, Sandy/Ivy Bridge, older Xeons, or
//! constrained VMs).
//!
//! Architecture:
//! - 2-way parallel Keccak-f[1600] (`[__m128i; 25]`) with SSSE3 `_mm_shuffle_epi8`
//!   byte-rotations for 8-bit and 56-bit shifts and vectorized 2×2 `u64` transpose.
//! - Branchless `ExpandS` (`rej_eta2_first127_branchless` + fast-path squeeze 2)
//!   and SSE4.1/SSSE3 `ExpandA` 24-bit unpack + rejection sampling (unrolled squeezes
//!   1..4 + fast-path squeeze 5).
//! - 4× `i32` SSE4.1 NTT & Gentleman-Sande INTT with fused register passes and fused
//!   final `F_INTT_FROM_PW` scaling.
//! - 4-term fused-accumulator pointwise MAC (`_mm_mul_epi32` + `_mm_add_epi64`)
//!   with single Montgomery reduction + `reduce32` per 4 products.
//! - Dual-path SHA-256 `pk_hash` + hoisted SIMD-0759 typed-signer bump sweep:
//!   - SHA-NI path (`sha,sse4.1,ssse3`): 2-way interleaved SHA-NI `pk_hash`, plus
//!     2-way interleaved hoisted Block 0 + 4-way interleaved precomputed Block 1.
//!   - Pure SSE4.1/SSSE3 fallback: 4-way SSE4.1 SHA-256 (16-word rolling schedule,
//!     hoisted Block-0 rounds 0..10, precomputed `TYPED_SIGNER_W1_K`, SIMD `w0`
//!     prefix pre-filter, and 4×4 vectorized transpose).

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
        is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("ssse3")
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
            && is_x86_feature_detected!("sse4.1")
            && is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ─── Compile-time precomputed tables ────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
const fn mont_mul_const(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let t = (prod as i32).wrapping_mul(QINV) as i64;
    ((prod - t * (Q as i64)) >> 32) as i32
}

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

#[cfg(target_arch = "x86_64")]
const F_INTT_QINV: i32 = F_INTT_FROM_PW.wrapping_mul(QINV);
#[cfg(target_arch = "x86_64")]
const F_INTT_ZETA1: i32 = mont_mul_const(-ZETAS[1], F_INTT_FROM_PW);
#[cfg(target_arch = "x86_64")]
const F_INTT_ZETA1_QINV: i32 = F_INTT_ZETA1.wrapping_mul(QINV);

/// Forward NTT `len = 2` twiddle vectors (`[z0, z0, z1, z1]`, 32 blocks of 8 coeffs).
#[cfg(target_arch = "x86_64")]
const NTT_L2_Z: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let z0 = ZETAS[64 + 2 * b];
        let z1 = ZETAS[64 + 2 * b + 1];
        out[b] = [z0, z0, z1, z1];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const NTT_L2_ZQ: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let mut i = 0;
        while i < 4 {
            out[b][i] = NTT_L2_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Forward NTT `len = 1` twiddle vectors (`[z0, z1, z2, z3]`).
#[cfg(target_arch = "x86_64")]
const NTT_L1_Z: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let base = 128 + 4 * b;
        out[b] = [
            ZETAS[base],
            ZETAS[base + 1],
            ZETAS[base + 2],
            ZETAS[base + 3],
        ];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const NTT_L1_ZQ: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let mut i = 0;
        while i < 4 {
            out[b][i] = NTT_L1_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Inverse NTT `len = 1` twiddle vectors (`-ZETAS[255 - g]`).
#[cfg(target_arch = "x86_64")]
const INTT_L1_Z: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let g = 4 * b;
        out[b] = [
            -ZETAS[255 - g],
            -ZETAS[255 - (g + 1)],
            -ZETAS[255 - (g + 2)],
            -ZETAS[255 - (g + 3)],
        ];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const INTT_L1_ZQ: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let mut i = 0;
        while i < 4 {
            out[b][i] = INTT_L1_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

/// Inverse NTT `len = 2` twiddle vectors (`-ZETAS[127 - g]`).
#[cfg(target_arch = "x86_64")]
const INTT_L2_Z: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let g = 2 * b;
        let z0 = -ZETAS[127 - g];
        let z1 = -ZETAS[127 - (g + 1)];
        out[b] = [z0, z0, z1, z1];
        b += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
const INTT_L2_ZQ: [[i32; 4]; 32] = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let mut i = 0;
        while i < 4 {
            out[b][i] = INTT_L2_Z[b][i].wrapping_mul(QINV);
            i += 1;
        }
        b += 1;
    }
    out
};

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

// ─── 2-Way Parallel Keccak-f[1600] in SSE4.1/SSSE3 ──────────────────────────

#[cfg(target_arch = "x86_64")]
macro_rules! rol64_x2 {
    ($x:expr, 1) => {{
        let v = $x;
        _mm_or_si128(_mm_add_epi64(v, v), _mm_srli_epi64::<63>(v))
    }};
    ($x:expr, 2) => {{
        let v = $x;
        let v2 = _mm_add_epi64(v, v);
        _mm_or_si128(_mm_add_epi64(v2, v2), _mm_srli_epi64::<62>(v))
    }};
    ($x:expr, $n:literal) => {{
        let v = $x;
        _mm_or_si128(_mm_slli_epi64::<$n>(v), _mm_srli_epi64::<{ 64 - $n }>(v))
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn keccak_round_x2(
    a: &[__m128i; 25],
    e: &mut [__m128i; 25],
    rc: u64,
    rot8: __m128i,
    rot56: __m128i,
) {
    let c0 = _mm_xor_si128(
        _mm_xor_si128(_mm_xor_si128(a[0], a[5]), _mm_xor_si128(a[10], a[15])),
        a[20],
    );
    let c1 = _mm_xor_si128(
        _mm_xor_si128(_mm_xor_si128(a[1], a[6]), _mm_xor_si128(a[11], a[16])),
        a[21],
    );
    let c2 = _mm_xor_si128(
        _mm_xor_si128(_mm_xor_si128(a[2], a[7]), _mm_xor_si128(a[12], a[17])),
        a[22],
    );
    let c3 = _mm_xor_si128(
        _mm_xor_si128(_mm_xor_si128(a[3], a[8]), _mm_xor_si128(a[13], a[18])),
        a[23],
    );
    let c4 = _mm_xor_si128(
        _mm_xor_si128(_mm_xor_si128(a[4], a[9]), _mm_xor_si128(a[14], a[19])),
        a[24],
    );

    let d0 = _mm_xor_si128(c4, rol64_x2!(c1, 1));
    let d1 = _mm_xor_si128(c0, rol64_x2!(c2, 1));
    let d2 = _mm_xor_si128(c1, rol64_x2!(c3, 1));
    let d3 = _mm_xor_si128(c2, rol64_x2!(c4, 1));
    let d4 = _mm_xor_si128(c3, rol64_x2!(c0, 1));

    // Row 0
    let b0 = _mm_xor_si128(a[0], d0);
    let b1 = rol64_x2!(_mm_xor_si128(a[6], d1), 44);
    let b2 = rol64_x2!(_mm_xor_si128(a[12], d2), 43);
    let b3 = rol64_x2!(_mm_xor_si128(a[18], d3), 21);
    let b4 = rol64_x2!(_mm_xor_si128(a[24], d4), 14);
    e[0] = _mm_xor_si128(
        _mm_xor_si128(b0, _mm_andnot_si128(b1, b2)),
        _mm_set1_epi64x(rc as i64),
    );
    e[1] = _mm_xor_si128(b1, _mm_andnot_si128(b2, b3));
    e[2] = _mm_xor_si128(b2, _mm_andnot_si128(b3, b4));
    e[3] = _mm_xor_si128(b3, _mm_andnot_si128(b4, b0));
    e[4] = _mm_xor_si128(b4, _mm_andnot_si128(b0, b1));

    // Row 1
    let b0 = rol64_x2!(_mm_xor_si128(a[3], d3), 28);
    let b1 = rol64_x2!(_mm_xor_si128(a[9], d4), 20);
    let b2 = rol64_x2!(_mm_xor_si128(a[10], d0), 3);
    let b3 = rol64_x2!(_mm_xor_si128(a[16], d1), 45);
    let b4 = rol64_x2!(_mm_xor_si128(a[22], d2), 61);
    e[5] = _mm_xor_si128(b0, _mm_andnot_si128(b1, b2));
    e[6] = _mm_xor_si128(b1, _mm_andnot_si128(b2, b3));
    e[7] = _mm_xor_si128(b2, _mm_andnot_si128(b3, b4));
    e[8] = _mm_xor_si128(b3, _mm_andnot_si128(b4, b0));
    e[9] = _mm_xor_si128(b4, _mm_andnot_si128(b0, b1));

    // Row 2
    let b0 = rol64_x2!(_mm_xor_si128(a[1], d1), 1);
    let b1 = rol64_x2!(_mm_xor_si128(a[7], d2), 6);
    let b2 = rol64_x2!(_mm_xor_si128(a[13], d3), 25);
    let b3 = _mm_shuffle_epi8(_mm_xor_si128(a[19], d4), rot8);
    let b4 = rol64_x2!(_mm_xor_si128(a[20], d0), 18);
    e[10] = _mm_xor_si128(b0, _mm_andnot_si128(b1, b2));
    e[11] = _mm_xor_si128(b1, _mm_andnot_si128(b2, b3));
    e[12] = _mm_xor_si128(b2, _mm_andnot_si128(b3, b4));
    e[13] = _mm_xor_si128(b3, _mm_andnot_si128(b4, b0));
    e[14] = _mm_xor_si128(b4, _mm_andnot_si128(b0, b1));

    // Row 3
    let b0 = rol64_x2!(_mm_xor_si128(a[4], d4), 27);
    let b1 = rol64_x2!(_mm_xor_si128(a[5], d0), 36);
    let b2 = rol64_x2!(_mm_xor_si128(a[11], d1), 10);
    let b3 = rol64_x2!(_mm_xor_si128(a[17], d2), 15);
    let b4 = _mm_shuffle_epi8(_mm_xor_si128(a[23], d3), rot56);
    e[15] = _mm_xor_si128(b0, _mm_andnot_si128(b1, b2));
    e[16] = _mm_xor_si128(b1, _mm_andnot_si128(b2, b3));
    e[17] = _mm_xor_si128(b2, _mm_andnot_si128(b3, b4));
    e[18] = _mm_xor_si128(b3, _mm_andnot_si128(b4, b0));
    e[19] = _mm_xor_si128(b4, _mm_andnot_si128(b0, b1));

    // Row 4
    let b0 = rol64_x2!(_mm_xor_si128(a[2], d2), 62);
    let b1 = rol64_x2!(_mm_xor_si128(a[8], d3), 55);
    let b2 = rol64_x2!(_mm_xor_si128(a[14], d4), 39);
    let b3 = rol64_x2!(_mm_xor_si128(a[15], d0), 41);
    let b4 = rol64_x2!(_mm_xor_si128(a[21], d1), 2);
    e[20] = _mm_xor_si128(b0, _mm_andnot_si128(b1, b2));
    e[21] = _mm_xor_si128(b1, _mm_andnot_si128(b2, b3));
    e[22] = _mm_xor_si128(b2, _mm_andnot_si128(b3, b4));
    e[23] = _mm_xor_si128(b3, _mm_andnot_si128(b4, b0));
    e[24] = _mm_xor_si128(b4, _mm_andnot_si128(b0, b1));
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn keccak_f1600_x2(st: &mut [__m128i; 25]) {
    let rot8 = _mm_setr_epi8(7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9, 10, 11, 12, 13, 14);
    let rot56 = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8);
    let mut a = *st;
    let mut e = [_mm_setzero_si128(); 25];
    let mut r = 0usize;
    while r < 24 {
        keccak_round_x2(&a, &mut e, KECCAK_RC[r], rot8, rot56);
        keccak_round_x2(&e, &mut a, KECCAK_RC[r + 1], rot8, rot56);
        r += 2;
    }
    *st = a;
}

/// Transpose 2×2 `u64` words from `(w0, w1)` and store 16 bytes to each lane buffer.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn transpose_2x2_u64_store(w0: __m128i, w1: __m128i, p0: *mut u8, p1: *mut u8) {
    _mm_storeu_si128(p0 as *mut __m128i, _mm_unpacklo_epi64(w0, w1));
    _mm_storeu_si128(p1 as *mut __m128i, _mm_unpackhi_epi64(w0, w1));
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn extract_shake256_x2(st: &[__m128i; 25], out0: &mut [u8; 144], out1: &mut [u8; 144]) {
    let p0 = out0.as_mut_ptr();
    let p1 = out1.as_mut_ptr();
    for i in 0..8usize {
        transpose_2x2_u64_store(st[2 * i], st[2 * i + 1], p0.add(16 * i), p1.add(16 * i));
    }
    *(p0.add(128) as *mut u64) = _mm_cvtsi128_si64(st[16]) as u64;
    *(p1.add(128) as *mut u64) = _mm_extract_epi64::<1>(st[16]) as u64;
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn extract_shake128_x2(st: &[__m128i; 25], out0: &mut [u8; 176], out1: &mut [u8; 176]) {
    let p0 = out0.as_mut_ptr();
    let p1 = out1.as_mut_ptr();
    for i in 0..10usize {
        transpose_2x2_u64_store(st[2 * i], st[2 * i + 1], p0.add(16 * i), p1.add(16 * i));
    }
    *(p0.add(160) as *mut u64) = _mm_cvtsi128_si64(st[20]) as u64;
    *(p1.add(160) as *mut u64) = _mm_extract_epi64::<1>(st[20]) as u64;
}

// ─── 4× i32 SSE4.1 NTT, INTT, Pointwise MAC, Power2Round & Pack ─────────────

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn movehdup_i32_sse(x: __m128i) -> __m128i {
    _mm_castps_si128(_mm_movehdup_ps(_mm_castsi128_ps(x)))
}

/// 4× `i32` Montgomery multiply when `z[0]==z[1]` and `z[2]==z[3]` (all broadcast and len=2 twiddles).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn mont_mul_4x_paired(a: __m128i, z: __m128i, z_qinv: __m128i, vq: __m128i) -> __m128i {
    let t = _mm_mullo_epi32(a, z_qinv);
    let a_od = movehdup_i32_sse(a);
    let t_od = movehdup_i32_sse(t);
    let r_ev = _mm_sub_epi64(_mm_mul_epi32(a, z), _mm_mul_epi32(t, vq));
    let r_od = _mm_sub_epi64(_mm_mul_epi32(a_od, z), _mm_mul_epi32(t_od, vq));
    _mm_blend_epi16::<0xCC>(_mm_srli_epi64::<32>(r_ev), r_od)
}

/// 4× `i32` Montgomery multiply with 4 distinct twiddles (`len = 1`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn mont_mul_4x_full(a: __m128i, z: __m128i, z_qinv: __m128i, vq: __m128i) -> __m128i {
    let t = _mm_mullo_epi32(a, z_qinv);
    let a_od = movehdup_i32_sse(a);
    let z_od = movehdup_i32_sse(z);
    let t_od = movehdup_i32_sse(t);
    let r_ev = _mm_sub_epi64(_mm_mul_epi32(a, z), _mm_mul_epi32(t, vq));
    let r_od = _mm_sub_epi64(_mm_mul_epi32(a_od, z_od), _mm_mul_epi32(t_od, vq));
    _mm_blend_epi16::<0xCC>(_mm_srli_epi64::<32>(r_ev), r_od)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn ct_bf_sse(a: &mut __m128i, b: &mut __m128i, z: __m128i, zq: __m128i, vq: __m128i) {
    let t = mont_mul_4x_paired(*b, z, zq, vq);
    *b = _mm_sub_epi32(*a, t);
    *a = _mm_add_epi32(*a, t);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn gs_bf_sse(a: &mut __m128i, b: &mut __m128i, z: __m128i, zq: __m128i, vq: __m128i) {
    let sum = _mm_add_epi32(*a, *b);
    let diff = _mm_sub_epi32(*a, *b);
    *a = sum;
    *b = mont_mul_4x_paired(diff, z, zq, vq);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn ntt_l21_pair_sse(v0: __m128i, v1: __m128i, b: usize, vq: __m128i) -> (__m128i, __m128i) {
    // len = 2
    let lo = _mm_unpacklo_epi64(v0, v1);
    let hi = _mm_unpackhi_epi64(v0, v1);
    let z2 = _mm_loadu_si128(NTT_L2_Z[b].as_ptr() as *const __m128i);
    let zq2 = _mm_loadu_si128(NTT_L2_ZQ[b].as_ptr() as *const __m128i);
    let t2 = mont_mul_4x_paired(hi, z2, zq2, vq);
    let s0 = _mm_add_epi32(lo, t2);
    let s1 = _mm_sub_epi32(lo, t2);
    let r0 = _mm_unpacklo_epi64(s0, s1);
    let r1 = _mm_unpackhi_epi64(s0, s1);

    // len = 1
    let ev = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(r0), _mm_castsi128_ps(r1)));
    let od = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(r0), _mm_castsi128_ps(r1)));
    let z1 = _mm_loadu_si128(NTT_L1_Z[b].as_ptr() as *const __m128i);
    let zq1 = _mm_loadu_si128(NTT_L1_ZQ[b].as_ptr() as *const __m128i);
    let t1 = mont_mul_4x_full(od, z1, zq1, vq);
    let pe = _mm_add_epi32(ev, t1);
    let po = _mm_sub_epi32(ev, t1);
    (_mm_unpacklo_epi32(pe, po), _mm_unpackhi_epi32(pe, po))
}

/// Forward SSE4.1 NTT with fused register passes:
/// - Pass 1: fused `(len=128, 64, 32)` (8 vectors live in XMMs, 8 iterations)
/// - Pass 2: fused `(len=16, 8)` (4 vectors live in XMMs, 16 iterations)
/// - Pass 3: fused `(len=4, 2, 1)` (2 vectors live in XMMs, 32 iterations)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn ntt_sse(a: &mut [i32; 256]) {
    let vq = _mm_set1_epi32(Q);
    let p = a.as_mut_ptr() as *mut __m128i;

    // Pass 1: fused len = 128, 64, 32
    for j in 0..8usize {
        let mut v0 = _mm_loadu_si128(p.add(j));
        let mut v1 = _mm_loadu_si128(p.add(j + 8));
        let mut v2 = _mm_loadu_si128(p.add(j + 16));
        let mut v3 = _mm_loadu_si128(p.add(j + 24));
        let mut v4 = _mm_loadu_si128(p.add(j + 32));
        let mut v5 = _mm_loadu_si128(p.add(j + 40));
        let mut v6 = _mm_loadu_si128(p.add(j + 48));
        let mut v7 = _mm_loadu_si128(p.add(j + 56));

        // len = 128
        let z = _mm_set1_epi32(ZETAS[1]);
        let zq = _mm_set1_epi32(ZETAS_QINV[1]);
        ct_bf_sse(&mut v0, &mut v4, z, zq, vq);
        ct_bf_sse(&mut v1, &mut v5, z, zq, vq);
        ct_bf_sse(&mut v2, &mut v6, z, zq, vq);
        ct_bf_sse(&mut v3, &mut v7, z, zq, vq);

        // len = 64
        let z = _mm_set1_epi32(ZETAS[2]);
        let zq = _mm_set1_epi32(ZETAS_QINV[2]);
        ct_bf_sse(&mut v0, &mut v2, z, zq, vq);
        ct_bf_sse(&mut v1, &mut v3, z, zq, vq);
        let z = _mm_set1_epi32(ZETAS[3]);
        let zq = _mm_set1_epi32(ZETAS_QINV[3]);
        ct_bf_sse(&mut v4, &mut v6, z, zq, vq);
        ct_bf_sse(&mut v5, &mut v7, z, zq, vq);

        // len = 32
        ct_bf_sse(&mut v0, &mut v1, _mm_set1_epi32(ZETAS[4]), _mm_set1_epi32(ZETAS_QINV[4]), vq);
        ct_bf_sse(&mut v2, &mut v3, _mm_set1_epi32(ZETAS[5]), _mm_set1_epi32(ZETAS_QINV[5]), vq);
        ct_bf_sse(&mut v4, &mut v5, _mm_set1_epi32(ZETAS[6]), _mm_set1_epi32(ZETAS_QINV[6]), vq);
        ct_bf_sse(&mut v6, &mut v7, _mm_set1_epi32(ZETAS[7]), _mm_set1_epi32(ZETAS_QINV[7]), vq);

        _mm_storeu_si128(p.add(j), v0);
        _mm_storeu_si128(p.add(j + 8), v1);
        _mm_storeu_si128(p.add(j + 16), v2);
        _mm_storeu_si128(p.add(j + 24), v3);
        _mm_storeu_si128(p.add(j + 32), v4);
        _mm_storeu_si128(p.add(j + 40), v5);
        _mm_storeu_si128(p.add(j + 48), v6);
        _mm_storeu_si128(p.add(j + 56), v7);
    }

    // Pass 2: fused len = 16, 8, 4, 2, 1 in 8 contiguous blocks of 8 vectors (32 coeffs)
    for blk in 0..8usize {
        let base = 8 * blk;
        // Sub-pass len=16, len=8 on (0,2,4,6) and (1,3,5,7) -> then len=4,2,1 on adjacent pairs
        let z16 = _mm_set1_epi32(ZETAS[8 + blk]);
        let zq16 = _mm_set1_epi32(ZETAS_QINV[8 + blk]);
        let z8_0 = _mm_set1_epi32(ZETAS[16 + 2 * blk]);
        let zq8_0 = _mm_set1_epi32(ZETAS_QINV[16 + 2 * blk]);
        let z8_1 = _mm_set1_epi32(ZETAS[16 + 2 * blk + 1]);
        let zq8_1 = _mm_set1_epi32(ZETAS_QINV[16 + 2 * blk + 1]);

        let mut v0 = _mm_loadu_si128(p.add(base));
        let mut v1 = _mm_loadu_si128(p.add(base + 1));
        let mut v2 = _mm_loadu_si128(p.add(base + 2));
        let mut v3 = _mm_loadu_si128(p.add(base + 3));
        let mut v4 = _mm_loadu_si128(p.add(base + 4));
        let mut v5 = _mm_loadu_si128(p.add(base + 5));
        let mut v6 = _mm_loadu_si128(p.add(base + 6));
        let mut v7 = _mm_loadu_si128(p.add(base + 7));

        // len = 16
        ct_bf_sse(&mut v0, &mut v4, z16, zq16, vq);
        ct_bf_sse(&mut v1, &mut v5, z16, zq16, vq);
        ct_bf_sse(&mut v2, &mut v6, z16, zq16, vq);
        ct_bf_sse(&mut v3, &mut v7, z16, zq16, vq);

        // len = 8
        ct_bf_sse(&mut v0, &mut v2, z8_0, zq8_0, vq);
        ct_bf_sse(&mut v1, &mut v3, z8_0, zq8_0, vq);
        ct_bf_sse(&mut v4, &mut v6, z8_1, zq8_1, vq);
        ct_bf_sse(&mut v5, &mut v7, z8_1, zq8_1, vq);

        // len = 4, 2, 1 on each pair
        let b0 = 4 * blk;
        ct_bf_sse(&mut v0, &mut v1, _mm_set1_epi32(ZETAS[32 + b0]), _mm_set1_epi32(ZETAS_QINV[32 + b0]), vq);
        let (o0, o1) = ntt_l21_pair_sse(v0, v1, b0, vq);
        _mm_storeu_si128(p.add(base), o0);
        _mm_storeu_si128(p.add(base + 1), o1);

        ct_bf_sse(&mut v2, &mut v3, _mm_set1_epi32(ZETAS[32 + b0 + 1]), _mm_set1_epi32(ZETAS_QINV[32 + b0 + 1]), vq);
        let (o2, o3) = ntt_l21_pair_sse(v2, v3, b0 + 1, vq);
        _mm_storeu_si128(p.add(base + 2), o2);
        _mm_storeu_si128(p.add(base + 3), o3);

        ct_bf_sse(&mut v4, &mut v5, _mm_set1_epi32(ZETAS[32 + b0 + 2]), _mm_set1_epi32(ZETAS_QINV[32 + b0 + 2]), vq);
        let (o4, o5) = ntt_l21_pair_sse(v4, v5, b0 + 2, vq);
        _mm_storeu_si128(p.add(base + 4), o4);
        _mm_storeu_si128(p.add(base + 5), o5);

        ct_bf_sse(&mut v6, &mut v7, _mm_set1_epi32(ZETAS[32 + b0 + 3]), _mm_set1_epi32(ZETAS_QINV[32 + b0 + 3]), vq);
        let (o6, o7) = ntt_l21_pair_sse(v6, v7, b0 + 3, vq);
        _mm_storeu_si128(p.add(base + 6), o6);
        _mm_storeu_si128(p.add(base + 7), o7);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn intt_l12_pair_sse(v0: __m128i, v1: __m128i, b: usize, vq: __m128i) -> (__m128i, __m128i) {
    let ev = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1)));
    let od = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1)));
    let z1 = _mm_loadu_si128(INTT_L1_Z[b].as_ptr() as *const __m128i);
    let zq1 = _mm_loadu_si128(INTT_L1_ZQ[b].as_ptr() as *const __m128i);
    let pe = _mm_add_epi32(ev, od);
    let po = mont_mul_4x_full(_mm_sub_epi32(ev, od), z1, zq1, vq);
    let r0 = _mm_unpacklo_epi32(pe, po);
    let r1 = _mm_unpackhi_epi32(pe, po);

    let lo = _mm_unpacklo_epi64(r0, r1);
    let hi = _mm_unpackhi_epi64(r0, r1);
    let z2 = _mm_loadu_si128(INTT_L2_Z[b].as_ptr() as *const __m128i);
    let zq2 = _mm_loadu_si128(INTT_L2_ZQ[b].as_ptr() as *const __m128i);
    let s0 = _mm_add_epi32(lo, hi);
    let s1 = mont_mul_4x_paired(_mm_sub_epi32(lo, hi), z2, zq2, vq);
    (_mm_unpacklo_epi64(s0, s1), _mm_unpackhi_epi64(s0, s1))
}

/// Inverse SSE4.1 NTT (Gentleman-Sande) with fused register passes and fused final `F_INTT_FROM_PW`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn invntt_from_pw_sse(a: &mut [i32; 256]) {
    let vq = _mm_set1_epi32(Q);
    let p = a.as_mut_ptr() as *mut __m128i;

    // Pass 1: fused len = 1, 2, 4, 8, 16 in 8 contiguous blocks of 8 vectors (32 coeffs)
    for blk in 0..8usize {
        let base = 8 * blk;
        let b0 = 4 * blk;

        let (mut v0, mut v1) = intt_l12_pair_sse(
            _mm_loadu_si128(p.add(base)),
            _mm_loadu_si128(p.add(base + 1)),
            b0,
            vq,
        );
        gs_bf_sse(&mut v0, &mut v1, _mm_set1_epi32(NEG_ZETAS[63 - b0]), _mm_set1_epi32(NEG_ZETAS_QINV[63 - b0]), vq);

        let (mut v2, mut v3) = intt_l12_pair_sse(
            _mm_loadu_si128(p.add(base + 2)),
            _mm_loadu_si128(p.add(base + 3)),
            b0 + 1,
            vq,
        );
        gs_bf_sse(&mut v2, &mut v3, _mm_set1_epi32(NEG_ZETAS[63 - (b0 + 1)]), _mm_set1_epi32(NEG_ZETAS_QINV[63 - (b0 + 1)]), vq);

        let (mut v4, mut v5) = intt_l12_pair_sse(
            _mm_loadu_si128(p.add(base + 4)),
            _mm_loadu_si128(p.add(base + 5)),
            b0 + 2,
            vq,
        );
        gs_bf_sse(&mut v4, &mut v5, _mm_set1_epi32(NEG_ZETAS[63 - (b0 + 2)]), _mm_set1_epi32(NEG_ZETAS_QINV[63 - (b0 + 2)]), vq);

        let (mut v6, mut v7) = intt_l12_pair_sse(
            _mm_loadu_si128(p.add(base + 6)),
            _mm_loadu_si128(p.add(base + 7)),
            b0 + 3,
            vq,
        );
        gs_bf_sse(&mut v6, &mut v7, _mm_set1_epi32(NEG_ZETAS[63 - (b0 + 3)]), _mm_set1_epi32(NEG_ZETAS_QINV[63 - (b0 + 3)]), vq);

        // len = 8
        let z8_0 = _mm_set1_epi32(NEG_ZETAS[31 - 2 * blk]);
        let zq8_0 = _mm_set1_epi32(NEG_ZETAS_QINV[31 - 2 * blk]);
        gs_bf_sse(&mut v0, &mut v2, z8_0, zq8_0, vq);
        gs_bf_sse(&mut v1, &mut v3, z8_0, zq8_0, vq);

        let z8_1 = _mm_set1_epi32(NEG_ZETAS[31 - (2 * blk + 1)]);
        let zq8_1 = _mm_set1_epi32(NEG_ZETAS_QINV[31 - (2 * blk + 1)]);
        gs_bf_sse(&mut v4, &mut v6, z8_1, zq8_1, vq);
        gs_bf_sse(&mut v5, &mut v7, z8_1, zq8_1, vq);

        // len = 16
        let z16 = _mm_set1_epi32(NEG_ZETAS[15 - blk]);
        let zq16 = _mm_set1_epi32(NEG_ZETAS_QINV[15 - blk]);
        gs_bf_sse(&mut v0, &mut v4, z16, zq16, vq);
        gs_bf_sse(&mut v1, &mut v5, z16, zq16, vq);
        gs_bf_sse(&mut v2, &mut v6, z16, zq16, vq);
        gs_bf_sse(&mut v3, &mut v7, z16, zq16, vq);

        _mm_storeu_si128(p.add(base), v0);
        _mm_storeu_si128(p.add(base + 1), v1);
        _mm_storeu_si128(p.add(base + 2), v2);
        _mm_storeu_si128(p.add(base + 3), v3);
        _mm_storeu_si128(p.add(base + 4), v4);
        _mm_storeu_si128(p.add(base + 5), v5);
        _mm_storeu_si128(p.add(base + 6), v6);
        _mm_storeu_si128(p.add(base + 7), v7);
    }

    // Pass 2: fused len = 32, 64, 128 + final * F_INTT_FROM_PW
    let vf = _mm_set1_epi32(F_INTT_FROM_PW);
    let vfq = _mm_set1_epi32(F_INTT_QINV);
    let vfz1 = _mm_set1_epi32(F_INTT_ZETA1);
    let vfz1q = _mm_set1_epi32(F_INTT_ZETA1_QINV);

    for j in 0..8usize {
        let mut v0 = _mm_loadu_si128(p.add(j));
        let mut v1 = _mm_loadu_si128(p.add(j + 8));
        let mut v2 = _mm_loadu_si128(p.add(j + 16));
        let mut v3 = _mm_loadu_si128(p.add(j + 24));
        let mut v4 = _mm_loadu_si128(p.add(j + 32));
        let mut v5 = _mm_loadu_si128(p.add(j + 40));
        let mut v6 = _mm_loadu_si128(p.add(j + 48));
        let mut v7 = _mm_loadu_si128(p.add(j + 56));

        // len = 32
        gs_bf_sse(&mut v0, &mut v1, _mm_set1_epi32(NEG_ZETAS[7]), _mm_set1_epi32(NEG_ZETAS_QINV[7]), vq);
        gs_bf_sse(&mut v2, &mut v3, _mm_set1_epi32(NEG_ZETAS[6]), _mm_set1_epi32(NEG_ZETAS_QINV[6]), vq);
        gs_bf_sse(&mut v4, &mut v5, _mm_set1_epi32(NEG_ZETAS[5]), _mm_set1_epi32(NEG_ZETAS_QINV[5]), vq);
        gs_bf_sse(&mut v6, &mut v7, _mm_set1_epi32(NEG_ZETAS[4]), _mm_set1_epi32(NEG_ZETAS_QINV[4]), vq);

        // len = 64
        let z = _mm_set1_epi32(NEG_ZETAS[3]);
        let zq = _mm_set1_epi32(NEG_ZETAS_QINV[3]);
        gs_bf_sse(&mut v0, &mut v2, z, zq, vq);
        gs_bf_sse(&mut v1, &mut v3, z, zq, vq);
        let z = _mm_set1_epi32(NEG_ZETAS[2]);
        let zq = _mm_set1_epi32(NEG_ZETAS_QINV[2]);
        gs_bf_sse(&mut v4, &mut v6, z, zq, vq);
        gs_bf_sse(&mut v5, &mut v7, z, zq, vq);

        // len = 128 fused with final * F_INTT_FROM_PW
        macro_rules! final_pair {
            ($a:ident, $b:ident) => {{
                let s = _mm_add_epi32($a, $b);
                let d = _mm_sub_epi32($a, $b);
                $a = mont_mul_4x_paired(s, vf, vfq, vq);
                $b = mont_mul_4x_paired(d, vfz1, vfz1q, vq);
            }};
        }
        final_pair!(v0, v4);
        final_pair!(v1, v5);
        final_pair!(v2, v6);
        final_pair!(v3, v7);

        _mm_storeu_si128(p.add(j), v0);
        _mm_storeu_si128(p.add(j + 8), v1);
        _mm_storeu_si128(p.add(j + 16), v2);
        _mm_storeu_si128(p.add(j + 24), v3);
        _mm_storeu_si128(p.add(j + 32), v4);
        _mm_storeu_si128(p.add(j + 40), v5);
        _mm_storeu_si128(p.add(j + 48), v6);
        _mm_storeu_si128(p.add(j + 56), v7);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn pointwise_mac4_reduce_sse(
    a_row: &[[i32; 256]; 4],
    s1_hat: &[[i32; 256]; 4],
    out: &mut [i32; 256],
) {
    let vq = _mm_set1_epi32(Q);
    let vqinv = _mm_set1_epi32(QINV);

    let pa0 = a_row[0].as_ptr() as *const __m128i;
    let pa1 = a_row[1].as_ptr() as *const __m128i;
    let pa2 = a_row[2].as_ptr() as *const __m128i;
    let pa3 = a_row[3].as_ptr() as *const __m128i;
    let ps0 = s1_hat[0].as_ptr() as *const __m128i;
    let ps1 = s1_hat[1].as_ptr() as *const __m128i;
    let ps2 = s1_hat[2].as_ptr() as *const __m128i;
    let ps3 = s1_hat[3].as_ptr() as *const __m128i;
    let op = out.as_mut_ptr() as *mut __m128i;

    for k in 0..64usize {
        let a0 = _mm_loadu_si128(pa0.add(k));
        let s0 = _mm_loadu_si128(ps0.add(k));
        let mut acc_ev = _mm_mul_epi32(a0, s0);
        let mut acc_od = _mm_mul_epi32(movehdup_i32_sse(a0), movehdup_i32_sse(s0));

        let a1 = _mm_loadu_si128(pa1.add(k));
        let s1 = _mm_loadu_si128(ps1.add(k));
        acc_ev = _mm_add_epi64(acc_ev, _mm_mul_epi32(a1, s1));
        acc_od = _mm_add_epi64(
            acc_od,
            _mm_mul_epi32(movehdup_i32_sse(a1), movehdup_i32_sse(s1)),
        );

        let a2 = _mm_loadu_si128(pa2.add(k));
        let s2 = _mm_loadu_si128(ps2.add(k));
        acc_ev = _mm_add_epi64(acc_ev, _mm_mul_epi32(a2, s2));
        acc_od = _mm_add_epi64(
            acc_od,
            _mm_mul_epi32(movehdup_i32_sse(a2), movehdup_i32_sse(s2)),
        );

        let a3 = _mm_loadu_si128(pa3.add(k));
        let s3 = _mm_loadu_si128(ps3.add(k));
        acc_ev = _mm_add_epi64(acc_ev, _mm_mul_epi32(a3, s3));
        acc_od = _mm_add_epi64(
            acc_od,
            _mm_mul_epi32(movehdup_i32_sse(a3), movehdup_i32_sse(s3)),
        );

        let t_ev = _mm_mul_epi32(acc_ev, vqinv);
        let t_od = _mm_mul_epi32(acc_od, vqinv);
        let r_ev = _mm_srli_epi64::<32>(_mm_sub_epi64(acc_ev, _mm_mul_epi32(t_ev, vq)));
        let r_od = _mm_sub_epi64(acc_od, _mm_mul_epi32(t_od, vq));
        _mm_storeu_si128(op.add(k), _mm_blend_epi16::<0xCC>(r_ev, r_od));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn add_s2_round_pack_t1_sse(t: &[i32; 256], s2: &[i32; 256], out: &mut [u8]) {
    let vq = _mm_set1_epi32(Q);
    let v4095 = _mm_set1_epi32(4095);
    let tp = t.as_ptr() as *const __m128i;
    let sp = s2.as_ptr() as *const __m128i;
    let op = out.as_mut_ptr();

    for i in 0..64usize {
        let mut v = _mm_add_epi32(_mm_loadu_si128(tp.add(i)), _mm_loadu_si128(sp.add(i)));
        // Canonicalize from (-Q, 2Q) -> [0, Q - 1]
        let neg = _mm_srai_epi32::<31>(v);
        v = _mm_add_epi32(v, _mm_and_si128(neg, vq));
        let sub = _mm_sub_epi32(v, vq);
        let sub_neg = _mm_srai_epi32::<31>(sub);
        v = _mm_add_epi32(sub, _mm_and_si128(sub_neg, vq));
        let t1 = _mm_srli_epi32::<13>(_mm_add_epi32(v, v4095));

        let c0 = _mm_cvtsi128_si32(t1) as u32;
        let c1 = _mm_extract_epi32::<1>(t1) as u32;
        let c2 = _mm_extract_epi32::<2>(t1) as u32;
        let c3 = _mm_extract_epi32::<3>(t1) as u32;

        let o = 5 * i;
        *op.add(o) = c0 as u8;
        *op.add(o + 1) = ((c0 >> 8) | (c1 << 2)) as u8;
        *op.add(o + 2) = ((c1 >> 6) | (c2 << 4)) as u8;
        *op.add(o + 3) = ((c2 >> 4) | (c3 << 6)) as u8;
        *op.add(o + 4) = (c3 >> 2) as u8;
    }
}

// ─── Vectorized SSE4.1/SSSE3 ExpandS & ExpandA ──────────────────────────────

/// Branchless `rej_eta2` on the first 127 bytes (254 nibbles) of squeeze 1.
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

/// Vectorized SSE4.1/SSSE3 `rej_uniform` on a full 168-byte SHAKE128 block (`ctr <= 200`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn rej_uniform_full_block_sse(out: &mut [i32; 256], mut ctr: usize, buf: &[u8; 176]) -> usize {
    let shuf = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let mask23 = _mm_set1_epi32(0x007F_FFFF);
    let vq = _mm_set1_epi32(Q);

    let mut off = 0usize;
    while off < 168 {
        let raw = _mm_loadu_si128(buf.as_ptr().add(off) as *const __m128i);
        let vals = _mm_and_si128(_mm_shuffle_epi8(raw, shuf), mask23);
        let cmp = _mm_cmpgt_epi32(vq, vals);
        let good = _mm_movemask_ps(_mm_castsi128_ps(cmp));
        if good == 0xF {
            _mm_storeu_si128(out.as_mut_ptr().add(ctr) as *mut __m128i, vals);
            ctr += 4;
        } else {
            let mut tmp = [0i32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, vals);
            for lane in 0..4 {
                if tmp[lane] < Q {
                    out[ctr] = tmp[lane];
                    ctr += 1;
                }
            }
        }
        off += 12;
    }
    ctr
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn rej_uniform_partial_sse(
    out: &mut [i32; 256],
    mut ctr: usize,
    buf: &[u8; 176],
    start_off: usize,
    end_off: usize,
) -> usize {
    let shuf = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let mask23 = _mm_set1_epi32(0x007F_FFFF);
    let vq = _mm_set1_epi32(Q);

    let mut off = start_off;
    while off < end_off && ctr < 256 {
        let raw = _mm_loadu_si128(buf.as_ptr().add(off) as *const __m128i);
        let vals = _mm_and_si128(_mm_shuffle_epi8(raw, shuf), mask23);
        let cmp = _mm_cmpgt_epi32(vq, vals);
        let good = _mm_movemask_ps(_mm_castsi128_ps(cmp));
        if good == 0xF && ctr + 4 <= 256 {
            _mm_storeu_si128(out.as_mut_ptr().add(ctr) as *mut __m128i, vals);
            ctr += 4;
        } else {
            let mut tmp = [0i32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, vals);
            for lane in 0..4 {
                if tmp[lane] < Q {
                    out[ctr] = tmp[lane];
                    ctr += 1;
                    if ctr == 256 {
                        return 256;
                    }
                }
            }
        }
        off += 12;
    }
    ctr
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn expand_seeds_2x(seeds: &[[u8; 32]; 2]) -> ([[u8; 32]; 2], [[u8; 64]; 2]) {
    let mut st = [_mm_setzero_si128(); 25];
    for i in 0..4 {
        let v0 = u64::from_le_bytes(seeds[0][8 * i..8 * i + 8].try_into().unwrap()) as i64;
        let v1 = u64::from_le_bytes(seeds[1][8 * i..8 * i + 8].try_into().unwrap()) as i64;
        st[i] = _mm_set_epi64x(v1, v0);
    }
    st[4] = _mm_set1_epi64x(0x001F_0404i64);
    st[16] = _mm_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    keccak_f1600_x2(&mut st);

    let mut rhos = [[0u8; 32]; 2];
    let mut rhops = [[0u8; 64]; 2];
    for i in 0..2 {
        transpose_2x2_u64_store(
            st[2 * i],
            st[2 * i + 1],
            rhos[0].as_mut_ptr().add(16 * i),
            rhos[1].as_mut_ptr().add(16 * i),
        );
    }
    for i in 0..4 {
        transpose_2x2_u64_store(
            st[4 + 2 * i],
            st[4 + 2 * i + 1],
            rhops[0].as_mut_ptr().add(16 * i),
            rhops[1].as_mut_ptr().add(16 * i),
        );
    }
    (rhos, rhops)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn expand_s_pair(
    rho_prime: &[u8; 64],
    nonce0: u16,
    nonce1: u16,
    out0: &mut [i32; 256],
    out1: &mut [i32; 256],
) {
    let mut st = [_mm_setzero_si128(); 25];
    let rp = rho_prime.as_ptr() as *const u64;
    for i in 0..8 {
        st[i] = _mm_set1_epi64x(*rp.add(i) as i64);
    }
    let w8_0 = ((nonce0 as u64) | (0x1Fu64 << 16)) as i64;
    let w8_1 = ((nonce1 as u64) | (0x1Fu64 << 16)) as i64;
    st[8] = _mm_set_epi64x(w8_1, w8_0);
    st[16] = _mm_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    let mut buf0 = [0u8; 144];
    let mut buf1 = [0u8; 144];

    // Squeeze 1: branchless on first 127 bytes, then 9-byte tail.
    keccak_f1600_x2(&mut st);
    extract_shake256_x2(&st, &mut buf0, &mut buf1);
    let mut c0 = rej_eta2_first127_branchless(out0, &buf0);
    c0 = rej_eta2_slice(out0, c0, &buf0[127..136]);
    let mut c1 = rej_eta2_first127_branchless(out1, &buf1);
    c1 = rej_eta2_slice(out1, c1, &buf1[127..136]);

    // Squeeze 2+: fast path transposes first 32 bytes (64 nibbles)
    while (c0 & c1) != 256 {
        keccak_f1600_x2(&mut st);
        transpose_2x2_u64_store(st[0], st[1], buf0.as_mut_ptr(), buf1.as_mut_ptr());
        transpose_2x2_u64_store(
            st[2],
            st[3],
            buf0.as_mut_ptr().add(16),
            buf1.as_mut_ptr().add(16),
        );
        if c0 < 256 {
            c0 = rej_eta2_slice(out0, c0, &buf0[..32]);
        }
        if c1 < 256 {
            c1 = rej_eta2_slice(out1, c1, &buf1[..32]);
        }
        if (c0 & c1) == 256 {
            break;
        }
        extract_shake256_x2(&st, &mut buf0, &mut buf1);
        if c0 < 256 {
            c0 = rej_eta2_slice(out0, c0, &buf0[32..136]);
        }
        if c1 < 256 {
            c1 = rej_eta2_slice(out1, c1, &buf1[32..136]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn expand_a_pair(
    rho: &[u8; 32],
    row: u8,
    j0: u8,
    j1: u8,
    out0: &mut [i32; 256],
    out1: &mut [i32; 256],
) {
    let mut st = [_mm_setzero_si128(); 25];
    let rp = rho.as_ptr() as *const u64;
    for i in 0..4 {
        st[i] = _mm_set1_epi64x(*rp.add(i) as i64);
    }
    let w4_0 = ((j0 as u64) | ((row as u64) << 8) | (0x1Fu64 << 16)) as i64;
    let w4_1 = ((j1 as u64) | ((row as u64) << 8) | (0x1Fu64 << 16)) as i64;
    st[4] = _mm_set_epi64x(w4_1, w4_0);
    st[20] = _mm_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    let mut buf0 = [0u8; 176];
    let mut buf1 = [0u8; 176];
    let mut c0 = 0usize;
    let mut c1 = 0usize;

    // Squeezes 1..4: max 224 coeffs, consume full 168-byte blocks unconditionally.
    for _ in 0..4usize {
        keccak_f1600_x2(&mut st);
        extract_shake128_x2(&st, &mut buf0, &mut buf1);
        c0 = rej_uniform_full_block_sse(out0, c0, &buf0);
        c1 = rej_uniform_full_block_sse(out1, c1, &buf1);
    }

    // Squeeze 5: fast path transposes first 128 bytes (42 candidates >= 32 needed)
    keccak_f1600_x2(&mut st);
    for i in 0..8usize {
        transpose_2x2_u64_store(
            st[2 * i],
            st[2 * i + 1],
            buf0.as_mut_ptr().add(16 * i),
            buf1.as_mut_ptr().add(16 * i),
        );
    }
    c0 = rej_uniform_partial_sse(out0, c0, &buf0, 0, 120);
    c1 = rej_uniform_partial_sse(out1, c1, &buf1, 0, 120);
    if (c0 & c1) == 256 {
        return;
    }

    // Rare tail of squeeze 5 + squeeze 6+
    extract_shake128_x2(&st, &mut buf0, &mut buf1);
    if c0 < 256 {
        c0 = rej_uniform_partial_sse(out0, c0, &buf0, 120, 168);
    }
    if c1 < 256 {
        c1 = rej_uniform_partial_sse(out1, c1, &buf1, 120, 168);
    }
    while (c0 & c1) != 256 {
        keccak_f1600_x2(&mut st);
        extract_shake128_x2(&st, &mut buf0, &mut buf1);
        if c0 < 256 {
            c0 = rej_uniform_partial_sse(out0, c0, &buf0, 0, 168);
        }
        if c1 < 256 {
            c1 = rej_uniform_partial_sse(out1, c1, &buf1, 0, 168);
        }
    }
}

/// Generate 2 padded 1,344-byte ML-DSA-44 public keys (1,312 bytes + SHA-256 padding).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn keygen_pks_padded_2x(seeds: &[[u8; 32]; 2]) -> [[u8; 1344]; 2] {
    let (rhos, rhops) = expand_seeds_2x(seeds);
    let mut pks = [[0u8; 1344]; 2];
    let mut s1_hat = [[0i32; 256]; 4];
    let mut s2 = [[0i32; 256]; 4];
    let mut a_row = [[0i32; 256]; 4];
    let mut t_row = [0i32; 256];

    for key in 0..2usize {
        pks[key][0..32].copy_from_slice(&rhos[key]);
        pks[key][1312] = 0x80;
        pks[key][1342] = 0x29;
        pks[key][1343] = 0x00;

        {
            let (s1_01, s1_23) = s1_hat.split_at_mut(2);
            let (s1_0, s1_1) = s1_01.split_at_mut(1);
            let (s1_2, s1_3) = s1_23.split_at_mut(1);
            expand_s_pair(&rhops[key], 0, 1, &mut s1_0[0], &mut s1_1[0]);
            expand_s_pair(&rhops[key], 2, 3, &mut s1_2[0], &mut s1_3[0]);
        }
        for j in 0..4 {
            ntt_sse(&mut s1_hat[j]);
        }
        {
            let (s2_01, s2_23) = s2.split_at_mut(2);
            let (s2_0, s2_1) = s2_01.split_at_mut(1);
            let (s2_2, s2_3) = s2_23.split_at_mut(1);
            expand_s_pair(&rhops[key], 4, 5, &mut s2_0[0], &mut s2_1[0]);
            expand_s_pair(&rhops[key], 6, 7, &mut s2_2[0], &mut s2_3[0]);
        }

        for row in 0..4usize {
            {
                let (a01, a23) = a_row.split_at_mut(2);
                let (a0, a1) = a01.split_at_mut(1);
                let (a2, a3) = a23.split_at_mut(1);
                expand_a_pair(&rhos[key], row as u8, 0, 1, &mut a0[0], &mut a1[0]);
                expand_a_pair(&rhos[key], row as u8, 2, 3, &mut a2[0], &mut a3[0]);
            }
            pointwise_mac4_reduce_sse(&a_row, &s1_hat, &mut t_row);
            invntt_from_pw_sse(&mut t_row);
            add_s2_round_pack_t1_sse(
                &t_row,
                &s2[row],
                &mut pks[key][32 + 320 * row..32 + 320 * (row + 1)],
            );
        }
    }

    pks
}

// ─── SHA-NI Fast Path (2-way Interleaved pk_hash + Hoisted 2x/4x Bump Sweep) ─

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn shani_iv() -> (__m128i, __m128i) {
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
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn shani_store_digest(abef: __m128i, cdgh: __m128i, out: &mut [u8; 32]) {
    let bswap_rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let t0 = _mm_shuffle_epi8(_mm_unpackhi_epi64(cdgh, abef), bswap_rev);
    let t1 = _mm_shuffle_epi8(_mm_unpacklo_epi64(cdgh, abef), bswap_rev);
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, t0);
    _mm_storeu_si128(out.as_mut_ptr().add(16) as *mut __m128i, t1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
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

        rnd4_pair!(a0, b0, 0);
        rnd4_pair!(a1, b1, 1);
        rnd4_pair!(a2, b2, 2);
        rnd4_pair!(a3, b3, 3);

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

#[cfg(target_arch = "x86_64")]
struct HoistedShaniState {
    abef_iv: __m128i,
    cdgh_iv: __m128i,
    abef_r10: __m128i,
    cdgh_r10: __m128i,
    msg0_16_19_base: __m128i,
    msg1_m1: __m128i,
    msg2_base: __m128i,
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,sse4.1,ssse3")]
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

    let wk0 = _mm_add_epi32(msg0, _mm_load_si128(kptr));
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk0);
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk0));

    let wk1 = _mm_add_epi32(msg1, _mm_load_si128(kptr.add(1)));
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk1);
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk1));

    let wk2 = _mm_add_epi32(msg2_base, _mm_load_si128(kptr.add(2)));
    let cdgh_r10 = _mm_sha256rnds2_epu32(cdgh, abef, wk2);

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

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,sse4.1,ssse3")]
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

    let k2 = _mm_load_si128(kptr.add(2));
    let wa2 = _mm_shuffle_epi32::<0x0E>(_mm_add_epi32(a2, k2));
    let wb2 = _mm_shuffle_epi32::<0x0E>(_mm_add_epi32(b2, k2));
    let mut abef0 = _mm_sha256rnds2_epu32(h.abef_r10, h.cdgh_r10, wa2);
    let mut abef1 = _mm_sha256rnds2_epu32(h.abef_r10, h.cdgh_r10, wb2);
    let mut cdgh0 = h.cdgh_r10;
    let mut cdgh1 = h.cdgh_r10;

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

    let mut a0 = _mm_add_epi32(h.msg0_16_19_base, _mm_setr_epi32(0, 0, b0_hi, 0));
    let mut b0 = _mm_add_epi32(h.msg0_16_19_base, _mm_setr_epi32(0, 0, b1_hi, 0));
    rnd4_pair!(a0, b0, 4);

    let mut a1 = _mm_sha256msg2_epu32(
        _mm_add_epi32(h.msg1_m1, _mm_alignr_epi8::<4>(a0, zero)),
        a0,
    );
    let mut b1 = _mm_sha256msg2_epu32(
        _mm_add_epi32(h.msg1_m1, _mm_alignr_epi8::<4>(b0, zero)),
        b0,
    );
    rnd4_pair!(a1, b1, 5);

    let ta2 = _mm_sha256msg1_epu32(a2, zero);
    let tb2 = _mm_sha256msg1_epu32(b2, zero);
    a2 = _mm_sha256msg2_epu32(_mm_add_epi32(ta2, _mm_alignr_epi8::<4>(a1, a0)), a1);
    b2 = _mm_sha256msg2_epu32(_mm_add_epi32(tb2, _mm_alignr_epi8::<4>(b1, b0)), b1);
    rnd4_pair!(a2, b2, 6);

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
        (_mm_add_epi32(abef0, h.abef_iv), _mm_add_epi32(cdgh0, h.cdgh_iv)),
        (_mm_add_epi32(abef1, h.abef_iv), _mm_add_epi32(cdgh1, h.cdgh_iv)),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sha,sse4.1,ssse3")]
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

// ─── Pure SSE4.1/SSSE3 4-Way SHA-256 (Fallback When SHA-NI Absent) ──────────

#[cfg(target_arch = "x86_64")]
macro_rules! rotr32_sse4 {
    ($x:expr, $r:literal) => {{
        let v = $x;
        _mm_or_si128(_mm_srli_epi32::<$r>(v), _mm_slli_epi32::<{ 32 - $r }>(v))
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn sha256_sig0_sse4(x: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_xor_si128(rotr32_sse4!(x, 7), rotr32_sse4!(x, 18)),
        _mm_srli_epi32::<3>(x),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn sha256_sig1_sse4(x: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_xor_si128(rotr32_sse4!(x, 17), rotr32_sse4!(x, 19)),
        _mm_srli_epi32::<10>(x),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn sha256_ep0_sse4(x: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_xor_si128(rotr32_sse4!(x, 2), rotr32_sse4!(x, 13)),
        rotr32_sse4!(x, 22),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn sha256_ep1_sse4(x: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_xor_si128(rotr32_sse4!(x, 6), rotr32_sse4!(x, 11)),
        rotr32_sse4!(x, 25),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn sha256_round_x4(
    a: __m128i,
    b: __m128i,
    c: __m128i,
    d: &mut __m128i,
    e: __m128i,
    f: __m128i,
    g: __m128i,
    h: &mut __m128i,
    wk: __m128i,
) {
    let h_wk = _mm_add_epi32(*h, wk);
    let ch = _mm_xor_si128(_mm_and_si128(e, f), _mm_andnot_si128(e, g));
    let t1 = _mm_add_epi32(_mm_add_epi32(h_wk, ch), sha256_ep1_sse4(e));
    let maj = _mm_xor_si128(
        _mm_and_si128(a, b),
        _mm_and_si128(c, _mm_xor_si128(a, b)),
    );
    let t2 = _mm_add_epi32(sha256_ep0_sse4(a), maj);
    *d = _mm_add_epi32(*d, t1);
    *h = _mm_add_epi32(t1, t2);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn transpose_4x8_u32_be_store(d: [__m128i; 8], out: &mut [[u8; 32]; 4]) {
    let bswap = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    let w0 = _mm_shuffle_epi8(d[0], bswap);
    let w1 = _mm_shuffle_epi8(d[1], bswap);
    let w2 = _mm_shuffle_epi8(d[2], bswap);
    let w3 = _mm_shuffle_epi8(d[3], bswap);
    let w4 = _mm_shuffle_epi8(d[4], bswap);
    let w5 = _mm_shuffle_epi8(d[5], bswap);
    let w6 = _mm_shuffle_epi8(d[6], bswap);
    let w7 = _mm_shuffle_epi8(d[7], bswap);

    let a0 = _mm_unpacklo_epi32(w0, w1);
    let a1 = _mm_unpackhi_epi32(w0, w1);
    let a2 = _mm_unpacklo_epi32(w2, w3);
    let a3 = _mm_unpackhi_epi32(w2, w3);

    _mm_storeu_si128(out[0].as_mut_ptr() as *mut __m128i, _mm_unpacklo_epi64(a0, a2));
    _mm_storeu_si128(out[1].as_mut_ptr() as *mut __m128i, _mm_unpackhi_epi64(a0, a2));
    _mm_storeu_si128(out[2].as_mut_ptr() as *mut __m128i, _mm_unpacklo_epi64(a1, a3));
    _mm_storeu_si128(out[3].as_mut_ptr() as *mut __m128i, _mm_unpackhi_epi64(a1, a3));

    let b0 = _mm_unpacklo_epi32(w4, w5);
    let b1 = _mm_unpackhi_epi32(w4, w5);
    let b2 = _mm_unpacklo_epi32(w6, w7);
    let b3 = _mm_unpackhi_epi32(w6, w7);

    _mm_storeu_si128(out[0].as_mut_ptr().add(16) as *mut __m128i, _mm_unpacklo_epi64(b0, b2));
    _mm_storeu_si128(out[1].as_mut_ptr().add(16) as *mut __m128i, _mm_unpackhi_epi64(b0, b2));
    _mm_storeu_si128(out[2].as_mut_ptr().add(16) as *mut __m128i, _mm_unpacklo_epi64(b1, b3));
    _mm_storeu_si128(out[3].as_mut_ptr().add(16) as *mut __m128i, _mm_unpackhi_epi64(b1, b3));
}

/// Pure SSE4.1/SSSE3 2-way parallel SHA-256 of two 1,344-byte padded public keys.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sha256_pk_2x_sse4(pk0: &[u8; 1344], pk1: &[u8; 1344]) -> ([u8; 32], [u8; 32]) {
    let mut h = [
        _mm_set1_epi32(SHA256_IV[0] as i32),
        _mm_set1_epi32(SHA256_IV[1] as i32),
        _mm_set1_epi32(SHA256_IV[2] as i32),
        _mm_set1_epi32(SHA256_IV[3] as i32),
        _mm_set1_epi32(SHA256_IV[4] as i32),
        _mm_set1_epi32(SHA256_IV[5] as i32),
        _mm_set1_epi32(SHA256_IV[6] as i32),
        _mm_set1_epi32(SHA256_IV[7] as i32),
    ];
    let mut w = [_mm_setzero_si128(); 16];

    for blk in 0..21usize {
        let base = 64 * blk;
        for j in 0..16usize {
            let o = base + 4 * j;
            let v0 = u32::from_be_bytes([pk0[o], pk0[o + 1], pk0[o + 2], pk0[o + 3]]);
            let v1 = u32::from_be_bytes([pk1[o], pk1[o + 1], pk1[o + 2], pk1[o + 3]]);
            w[j] = _mm_setr_epi32(v0 as i32, v1 as i32, 0, 0);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hv] = h;
        macro_rules! rnd {
            ($r:expr, $wv:expr) => {{
                let wk = _mm_add_epi32($wv, _mm_set1_epi32(SHA256_K[$r] as i32));
                sha256_round_x4(a, b, c, &mut d, e, f, g, &mut hv, wk);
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
            let nw = _mm_add_epi32(
                _mm_add_epi32(sha256_sig1_sse4(w[(r - 2) & 15]), w[(r - 7) & 15]),
                _mm_add_epi32(sha256_sig0_sse4(w[(r - 15) & 15]), w[r & 15]),
            );
            w[r & 15] = nw;
            rnd!(r, nw);
        }

        h[0] = _mm_add_epi32(h[0], a);
        h[1] = _mm_add_epi32(h[1], b);
        h[2] = _mm_add_epi32(h[2], c);
        h[3] = _mm_add_epi32(h[3], d);
        h[4] = _mm_add_epi32(h[4], e);
        h[5] = _mm_add_epi32(h[5], f);
        h[6] = _mm_add_epi32(h[6], g);
        h[7] = _mm_add_epi32(h[7], hv);
    }

    let mut all = [[0u8; 32]; 4];
    transpose_4x8_u32_be_store(h, &mut all);
    (all[0], all[1])
}

#[cfg(target_arch = "x86_64")]
struct HoistedSse4 {
    state_r10: [u32; 8],
    w10: u32,
    w11_hi: u32,
    w16: u32,
    w17: u32,
    w18_base: u32,
    w19: u32,
    w20_base: u32,
    w21: u32,
    w22_base: u32,
    w23: u32,
    w24_base: u32,
    w25_base: u32,
}

#[cfg(target_arch = "x86_64")]
impl HoistedSse4 {
    #[inline]
    fn new(pk_hash: &[u8; 32]) -> Self {
        let sig0 = |x: u32| x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let sig1 = |x: u32| x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10);
        let ep0 = |x: u32| x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22);
        let ep1 = |x: u32| x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25);

        let w0 = u32::from_be_bytes(*b"type");
        let w1 = u32::from_be_bytes(*b"d-si");
        let w2 = u32::from_be_bytes(*b"gner");
        let w3 = u32::from_be_bytes([0x01, pk_hash[0], pk_hash[1], pk_hash[2]]);
        let w4 = u32::from_be_bytes([pk_hash[3], pk_hash[4], pk_hash[5], pk_hash[6]]);
        let w5 = u32::from_be_bytes([pk_hash[7], pk_hash[8], pk_hash[9], pk_hash[10]]);
        let w6 = u32::from_be_bytes([pk_hash[11], pk_hash[12], pk_hash[13], pk_hash[14]]);
        let w7 = u32::from_be_bytes([pk_hash[15], pk_hash[16], pk_hash[17], pk_hash[18]]);
        let w8 = u32::from_be_bytes([pk_hash[19], pk_hash[20], pk_hash[21], pk_hash[22]]);
        let w9 = u32::from_be_bytes([pk_hash[23], pk_hash[24], pk_hash[25], pk_hash[26]]);
        let w10 = u32::from_be_bytes([pk_hash[27], pk_hash[28], pk_hash[29], pk_hash[30]]);
        let w11_hi = (pk_hash[31] as u32) << 24;

        let w16 = w9.wrapping_add(sig0(w1)).wrapping_add(w0);
        let w17 = w10.wrapping_add(sig0(w2)).wrapping_add(w1);
        let w18_base = sig1(w16).wrapping_add(sig0(w3)).wrapping_add(w2);
        let w19 = sig1(w17).wrapping_add(sig0(w4)).wrapping_add(w3);
        let w20_base = sig0(w5).wrapping_add(w4);
        let w21 = sig1(w19).wrapping_add(sig0(w6)).wrapping_add(w5);
        let w22_base = sig0(w7).wrapping_add(w6);
        let w23 = sig1(w21)
            .wrapping_add(w16)
            .wrapping_add(sig0(w8))
            .wrapping_add(w7);
        let w24_base = w17.wrapping_add(sig0(w9)).wrapping_add(w8);
        let w25_base = sig1(w23).wrapping_add(sig0(w10)).wrapping_add(w9);

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = TYPED_SIGNER_STATE_R2;
        for &wk in &[
            w3.wrapping_add(SHA256_K[3]),
            w4.wrapping_add(SHA256_K[4]),
            w5.wrapping_add(SHA256_K[5]),
            w6.wrapping_add(SHA256_K[6]),
            w7.wrapping_add(SHA256_K[7]),
            w8.wrapping_add(SHA256_K[8]),
            w9.wrapping_add(SHA256_K[9]),
            w10.wrapping_add(SHA256_K[10]),
        ] {
            let ch = (e & f) ^ ((!e) & g);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t1 = h.wrapping_add(ep1(e)).wrapping_add(ch).wrapping_add(wk);
            let t2 = ep0(a).wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        Self {
            state_r10: [a, b, c, d, e, f, g, h],
            w10,
            w11_hi,
            w16,
            w17,
            w18_base,
            w19,
            w20_base,
            w21,
            w22_base,
            w23,
            w24_base,
            w25_base,
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn eval_4x_words(&self, bumps: [u8; 4]) -> [__m128i; 8] {
        let zero = _mm_setzero_si128();
        let w11 = _mm_setr_epi32(
            (self.w11_hi | ((bumps[0] as u32) << 16)) as i32,
            (self.w11_hi | ((bumps[1] as u32) << 16)) as i32,
            (self.w11_hi | ((bumps[2] as u32) << 16)) as i32,
            (self.w11_hi | ((bumps[3] as u32) << 16)) as i32,
        );
        let w18 = _mm_add_epi32(_mm_set1_epi32(self.w18_base as i32), w11);
        let w20 = _mm_add_epi32(sha256_sig1_sse4(w18), _mm_set1_epi32(self.w20_base as i32));
        let w22 = _mm_add_epi32(sha256_sig1_sse4(w20), _mm_set1_epi32(self.w22_base as i32));
        let w24 = _mm_add_epi32(sha256_sig1_sse4(w22), _mm_set1_epi32(self.w24_base as i32));
        let w25 = _mm_add_epi32(_mm_set1_epi32(self.w25_base as i32), w18);

        let mut w = [
            _mm_set1_epi32(self.w16 as i32),
            _mm_set1_epi32(self.w17 as i32),
            w18,
            _mm_set1_epi32(self.w19 as i32),
            w20,
            _mm_set1_epi32(self.w21 as i32),
            w22,
            _mm_set1_epi32(self.w23 as i32),
            w24,
            w25,
            _mm_set1_epi32(self.w10 as i32),
            w11,
            zero,
            zero,
            zero,
            zero,
        ];

        let mut a = _mm_set1_epi32(self.state_r10[0] as i32);
        let mut b = _mm_set1_epi32(self.state_r10[1] as i32);
        let mut c = _mm_set1_epi32(self.state_r10[2] as i32);
        let mut d = _mm_set1_epi32(self.state_r10[3] as i32);
        let mut e = _mm_set1_epi32(self.state_r10[4] as i32);
        let mut f = _mm_set1_epi32(self.state_r10[5] as i32);
        let mut g = _mm_set1_epi32(self.state_r10[6] as i32);
        let mut h = _mm_set1_epi32(self.state_r10[7] as i32);

        macro_rules! step {
            ($wk:expr) => {{
                sha256_round_x4(a, b, c, &mut d, e, f, g, &mut h, $wk);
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

        step!(_mm_add_epi32(w11, _mm_set1_epi32(SHA256_K[11] as i32)));
        for r in 12..16usize {
            step!(_mm_set1_epi32(SHA256_K[r] as i32));
        }
        for r in 16..26usize {
            step!(_mm_add_epi32(w[r & 15], _mm_set1_epi32(SHA256_K[r] as i32)));
        }
        for r in 26..64usize {
            let nw = _mm_add_epi32(
                _mm_add_epi32(sha256_sig1_sse4(w[(r - 2) & 15]), w[(r - 7) & 15]),
                _mm_add_epi32(sha256_sig0_sse4(w[(r - 15) & 15]), w[r & 15]),
            );
            w[r & 15] = nw;
            step!(_mm_add_epi32(nw, _mm_set1_epi32(SHA256_K[r] as i32)));
        }

        let h0 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[0] as i32), a);
        let h1 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[1] as i32), b);
        let h2 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[2] as i32), c);
        let h3 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[3] as i32), d);
        let h4 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[4] as i32), e);
        let h5 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[5] as i32), f);
        let h6 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[6] as i32), g);
        let h7 = _mm_add_epi32(_mm_set1_epi32(SHA256_IV[7] as i32), h);

        a = h0;
        b = h1;
        c = h2;
        d = h3;
        e = h4;
        f = h5;
        g = h6;
        h = h7;

        for r in 0..64usize {
            step!(_mm_set1_epi32(TYPED_SIGNER_W1_K[r] as i32));
        }

        [
            _mm_add_epi32(h0, a),
            _mm_add_epi32(h1, b),
            _mm_add_epi32(h2, c),
            _mm_add_epi32(h3, d),
            _mm_add_epi32(h4, e),
            _mm_add_epi32(h5, f),
            _mm_add_epi32(h6, g),
            _mm_add_epi32(h7, h),
        ]
    }

    #[cfg(test)]
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn eval_4x(&self, bumps: [u8; 4]) -> [[u8; 32]; 4] {
        let words = self.eval_4x_words(bumps);
        let mut out = [[0u8; 32]; 4];
        transpose_4x8_u32_be_store(words, &mut out);
        out
    }
}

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
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn doppler_match_mask_4x_sse(words: &[__m128i; 8], segments: u32) -> i32 {
    let mut cnt = _mm_setzero_si128();
    for s in 0..4 {
        let fill = _mm_srai_epi32::<31>(_mm_slli_epi32::<24>(words[2 * s]));
        let eq = _mm_cmpeq_epi32(words[2 * s + 1], fill);
        cnt = _mm_sub_epi32(cnt, eq); // eq is -1 when matched -> subtract -1 adds 1
    }
    let thresh = _mm_set1_epi32(segments as i32 - 1);
    let ge = _mm_cmpgt_epi32(cnt, thresh);
    _mm_movemask_ps(_mm_castsi128_ps(ge))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn prefix_u32_filter_mask_4x_sse(w0: __m128i, ranges: &[(u32, u32)]) -> i32 {
    let sign = _mm_set1_epi32(i32::MIN);
    let mut hit = 0i32;
    for &(lo, span) in ranges {
        let diff = _mm_sub_epi32(w0, _mm_set1_epi32(lo as i32));
        // Unsigned diff <= span  <=>  !(diff > span)  <=>  !((diff ^ MIN) >s (span ^ MIN))
        let gt = _mm_cmpgt_epi32(
            _mm_xor_si128(diff, sign),
            _mm_set1_epi32((span ^ 0x8000_0000) as i32),
        );
        hit |= (!_mm_movemask_ps(_mm_castsi128_ps(gt))) & 0xF;
    }
    hit
}

// ─── Batched 2-Key ML-DSA-44 KeyGen -> pk_hash ──────────────────────────────

/// Compute `SHA-256(pk)` for 2 independent ML-DSA-44 seeds in parallel using
/// SSE4.1/SSSE3 (+ SHA-NI when available).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
pub unsafe fn keygen_pk_hash_2x(seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    if has_sha_ni() {
        keygen_pk_hash_2x_shani(seeds)
    } else {
        keygen_pk_hash_2x_sse4_only(seeds)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn keygen_pk_hash_2x_shani(seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    let pks = keygen_pks_padded_2x(seeds);
    let (h0, h1) = sha256_pk_2x_shani(&pks[0], &pks[1]);
    [h0, h1]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn keygen_pk_hash_2x_sse4_only(seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    let pks = keygen_pks_padded_2x(seeds);
    let (h0, h1) = sha256_pk_2x_sse4(&pks[0], &pks[1]);
    [h0, h1]
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn keygen_pk_hash_2x(_seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    unreachable!("SSE backend called on non-x86_64 target")
}

// ─── Worker Entry Points ────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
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
    let mut seeds = [[0u8; 32]; 2];
    let mut addrs = [[0u8; 32]; 4];
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;
    let count = mode.hot_bump_count();

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);
        let pk_hashes = keygen_pk_hash_2x_shani(&seeds);

        for k in 0..2usize {
            let hoist = shani_hoist_pk_hash(&pk_hashes[k]);
            let mut i = 0usize;
            'bump_loop: while i < count {
                let bumps = [
                    (255 - i) as u8,
                    (255 - (i + 1)) as u8,
                    (255 - (i + 2)) as u8,
                    (255 - (i + 3)) as u8,
                ];
                shani_derive_4_bumps(&hoist, bumps, &mut addrs);
                for l in 0..4usize {
                    let m = targets.match_mask_active(&addrs[l], active);
                    if m != 0 {
                        if let Some(verified) = verify_bump(&pk_hashes[k], bumps[l], mode) {
                            on_match(&seeds[k], bumps[l], &verified, m);
                            if mode == BumpMode::Canonical {
                                break 'bump_loop;
                            }
                        }
                    }
                }
                i += 4;
            }
        }

        local_attempts += per_batch;
        if local_attempts >= flush_threshold {
            add_attempts(local_attempts);
            local_attempts = 0;
        }
    }

    if local_attempts > 0 {
        add_attempts(local_attempts);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn grind_vanity_sse4_only<FActive, FStop, FAttempts, FMatch>(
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
    let mut seeds = [[0u8; 32]; 2];
    let mut addrs = [[0u8; 32]; 4];
    let mut filter_buf = [(0u32, 0u32); 32];
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;
    let count = mode.hot_bump_count();

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        let u32_filter_len = targets.fill_active_u32_filter(active, &mut filter_buf);

        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);
        let pk_hashes = keygen_pk_hash_2x_sse4_only(&seeds);

        for k in 0..2usize {
            let hoisted = HoistedSse4::new(&pk_hashes[k]);
            let mut i = 0usize;
            'bump_loop: while i < count {
                let bumps = [
                    (255 - i) as u8,
                    (255 - (i + 1)) as u8,
                    (255 - (i + 2)) as u8,
                    (255 - (i + 3)) as u8,
                ];
                let words = hoisted.eval_4x_words(bumps);
                let check_mask = match u32_filter_len {
                    Some(nf) => prefix_u32_filter_mask_4x_sse(words[0], &filter_buf[..nf]),
                    None => 0xF,
                };
                if check_mask != 0 {
                    transpose_4x8_u32_be_store(words, &mut addrs);
                    for l in 0..4usize {
                        if (check_mask >> l) & 1 == 0 {
                            continue;
                        }
                        let m = targets.match_mask_active(&addrs[l], active);
                        if m != 0 {
                            if let Some(verified) = verify_bump(&pk_hashes[k], bumps[l], mode) {
                                on_match(&seeds[k], bumps[l], &verified, m);
                                if mode == BumpMode::Canonical {
                                    break 'bump_loop;
                                }
                            }
                        }
                    }
                }
                i += 4;
            }
        }

        local_attempts += per_batch;
        if local_attempts >= flush_threshold {
            add_attempts(local_attempts);
            local_attempts = 0;
        }
    }

    if local_attempts > 0 {
        add_attempts(local_attempts);
    }
}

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
            grind_vanity_sse4_only(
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
        unreachable!("SSE backend called on non-x86_64 target");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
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
    let mut seeds = [[0u8; 32]; 2];
    let mut addrs = [[0u8; 32]; 4];
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;
    let count = mode.hot_bump_count();

    while !should_stop() {
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);
        let pk_hashes = keygen_pk_hash_2x_shani(&seeds);

        for k in 0..2usize {
            let hoist = shani_hoist_pk_hash(&pk_hashes[k]);
            let mut i = 0usize;
            'bump_loop: while i < count {
                let bumps = [
                    (255 - i) as u8,
                    (255 - (i + 1)) as u8,
                    (255 - (i + 2)) as u8,
                    (255 - (i + 3)) as u8,
                ];
                shani_derive_4_bumps(&hoist, bumps, &mut addrs);
                for l in 0..4usize {
                    if doppler_count_fast(&addrs[l]) >= segments {
                        if let Some(verified) = verify_bump(&pk_hashes[k], bumps[l], mode) {
                            on_match(&seeds[k], bumps[l], &verified);
                            if mode == BumpMode::Canonical {
                                break 'bump_loop;
                            }
                        }
                    }
                }
                i += 4;
            }
        }

        local_attempts += per_batch;
        if local_attempts >= flush_threshold {
            add_attempts(local_attempts);
            local_attempts = 0;
        }
    }

    if local_attempts > 0 {
        add_attempts(local_attempts);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn grind_doppler_sse4_only<FStop, FAttempts, FMatch>(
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
    let mut seeds = [[0u8; 32]; 2];
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;
    let count = mode.hot_bump_count();

    while !should_stop() {
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);
        let pk_hashes = keygen_pk_hash_2x_sse4_only(&seeds);

        for k in 0..2usize {
            let hoisted = HoistedSse4::new(&pk_hashes[k]);
            let mut i = 0usize;
            'bump_loop: while i < count {
                let bumps = [
                    (255 - i) as u8,
                    (255 - (i + 1)) as u8,
                    (255 - (i + 2)) as u8,
                    (255 - (i + 3)) as u8,
                ];
                let words = hoisted.eval_4x_words(bumps);
                let mut hit = doppler_match_mask_4x_sse(&words, segments);
                while hit != 0 {
                    let l = hit.trailing_zeros() as usize;
                    hit &= hit - 1;
                    if let Some(verified) = verify_bump(&pk_hashes[k], bumps[l], mode) {
                        on_match(&seeds[k], bumps[l], &verified);
                        if mode == BumpMode::Canonical {
                            break 'bump_loop;
                        }
                    }
                }
                i += 4;
            }
        }

        local_attempts += per_batch;
        if local_attempts >= flush_threshold {
            add_attempts(local_attempts);
            local_attempts = 0;
        }
    }

    if local_attempts > 0 {
        add_attempts(local_attempts);
    }
}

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
            grind_doppler_sse4_only(segments, mode, should_stop, add_attempts, on_match);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (segments, mode, should_stop, add_attempts, on_match);
        unreachable!("SSE backend called on non-x86_64 target");
    }
}

// ─── Tests & Microbenchmark ─────────────────────────────────────────────────

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::mldsa44::params::{
        derive_address_raw, doppler_count_segments, is_off_curve, sha256_pk_hash, NIST_ACVP_KATS,
    };
    use crate::mldsa44::scalar;
    use std::hint::black_box;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    #[test]
    fn kat_sse_matches_nist_acvp() {
        if !available() {
            return;
        }
        // Pure SSE4.1 path
        let s01 = unsafe { keygen_pk_hash_2x_sse4_only(&[NIST_ACVP_KATS[0].0, NIST_ACVP_KATS[1].0]) };
        let s23 = unsafe { keygen_pk_hash_2x_sse4_only(&[NIST_ACVP_KATS[2].0, NIST_ACVP_KATS[3].0]) };
        assert_eq!(s01[0], NIST_ACVP_KATS[0].1, "sse4-only tcId 1");
        assert_eq!(s01[1], NIST_ACVP_KATS[1].1, "sse4-only tcId 2");
        assert_eq!(s23[0], NIST_ACVP_KATS[2].1, "sse4-only tcId 3");
        assert_eq!(s23[1], NIST_ACVP_KATS[3].1, "sse4-only tcId 4");

        // SHA-NI path (when present)
        if has_sha_ni() {
            let h01 = unsafe { keygen_pk_hash_2x_shani(&[NIST_ACVP_KATS[0].0, NIST_ACVP_KATS[1].0]) };
            let h23 = unsafe { keygen_pk_hash_2x_shani(&[NIST_ACVP_KATS[2].0, NIST_ACVP_KATS[3].0]) };
            assert_eq!(h01[0], NIST_ACVP_KATS[0].1, "sse+shani tcId 1");
            assert_eq!(h01[1], NIST_ACVP_KATS[1].1, "sse+shani tcId 2");
            assert_eq!(h23[0], NIST_ACVP_KATS[2].1, "sse+shani tcId 3");
            assert_eq!(h23[1], NIST_ACVP_KATS[3].1, "sse+shani tcId 4");
        }

        // Dispatch path
        let d01 = unsafe { keygen_pk_hash_2x(&[NIST_ACVP_KATS[0].0, NIST_ACVP_KATS[1].0]) };
        let d23 = unsafe { keygen_pk_hash_2x(&[NIST_ACVP_KATS[2].0, NIST_ACVP_KATS[3].0]) };
        assert_eq!(d01[0], NIST_ACVP_KATS[0].1, "sse dispatch tcId 1");
        assert_eq!(d01[1], NIST_ACVP_KATS[1].1, "sse dispatch tcId 2");
        assert_eq!(d23[0], NIST_ACVP_KATS[2].1, "sse dispatch tcId 3");
        assert_eq!(d23[1], NIST_ACVP_KATS[3].1, "sse dispatch tcId 4");
    }

    #[test]
    fn hoisted_sse4_and_shani_match_derive_address_raw_all_256_bumps() {
        if !available() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0xCAFE_BABE_1234_5678);
        for _ in 0..4 {
            let mut pk_hash = [0u8; 32];
            rng.fill_bytes(&mut pk_hash);
            let h = HoistedSse4::new(&pk_hash);
            for base in (0..256).step_by(4) {
                let bumps = [base as u8, (base + 1) as u8, (base + 2) as u8, (base + 3) as u8];
                let words = unsafe { h.eval_4x_words(bumps) };
                let got = unsafe { h.eval_4x(bumps) };
                let dm = unsafe { doppler_match_mask_4x_sse(&words, 1) };
                for k in 0..4 {
                    let expected = derive_address_raw(&pk_hash, bumps[k]);
                    assert_eq!(got[k], expected, "sse4 bump {}", bumps[k]);
                    assert_eq!(
                        ((dm >> k) & 1) == 1,
                        doppler_count_segments(&expected) >= 1,
                        "sse4 doppler mask bump {}",
                        bumps[k]
                    );
                }
            }
            if has_sha_ni() {
                unsafe {
                    let hs = shani_hoist_pk_hash(&pk_hash);
                    let mut addrs = [[0u8; 32]; 4];
                    for base in (0..256).step_by(4) {
                        let bumps = [
                            base as u8,
                            (base + 1) as u8,
                            (base + 2) as u8,
                            (base + 3) as u8,
                        ];
                        shani_derive_4_bumps(&hs, bumps, &mut addrs);
                        for k in 0..4 {
                            assert_eq!(
                                addrs[k],
                                derive_address_raw(&pk_hash, bumps[k]),
                                "shani bump {}",
                                bumps[k]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sse_grind_vanity_worker_finds_verified_match() {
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
                        if found.is_none() {
                            found = Some((*seed, bump, *addr, mask));
                            stop.store(true, Ordering::Relaxed);
                        }
                    },
                );
            }

            let (seed, bump, addr, mask) = found.expect("must find prefix 'a' match");
            assert_eq!(mask, 1);
            assert!(is_off_curve(&addr));
            let pk = scalar::keygen_pk(&seed);
            let pk_hash = sha256_pk_hash(&pk);
            assert_eq!(verify_bump(&pk_hash, bump, mode), Some(addr));
            assert_ne!(targets.match_mask_active(&addr, 1), 0);
        }

        // Also explicitly verify the pure SSE4.1 worker (no SHA-NI)
        let stop = AtomicBool::new(false);
        let mut found: Option<([u8; 32], u8, [u8; 32], u64)> = None;
        unsafe {
            grind_vanity_sse4_only(
                &targets,
                BumpMode::Any,
                || 1u64,
                || stop.load(Ordering::Relaxed),
                |_| {},
                |seed, bump, addr, mask| {
                    if found.is_none() {
                        found = Some((*seed, bump, *addr, mask));
                        stop.store(true, Ordering::Relaxed);
                    }
                },
            );
        }
        let (seed, bump, addr, mask) = found.expect("pure sse4 worker must find match");
        assert_eq!(mask, 1);
        assert!(is_off_curve(&addr));
        assert_eq!(verify_bump(&scalar::keygen_pk_hash(&seed), bump, BumpMode::Any), Some(addr));
    }

    #[test]
    fn sse_grind_doppler_worker_finds_verified_match() {
        if !available() {
            return;
        }
        use rayon::prelude::*;
        use std::sync::Mutex;

        type DopplerHit = ([u8; 32], u8, [u8; 32]);
        let stop = AtomicBool::new(false);
        let found: Mutex<Option<DopplerHit>> = Mutex::new(None);
        let nthreads = rayon::current_num_threads();

        (0..nthreads).into_par_iter().for_each(|_| unsafe {
            grind_doppler_worker(
                1,
                BumpMode::Any,
                || stop.load(Ordering::Relaxed),
                |_| {},
                |seed, bump, addr| {
                    let mut guard = found.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some((*seed, bump, *addr));
                        stop.store(true, Ordering::Relaxed);
                    }
                },
            );
        });

        let (seed, bump, addr) = found.into_inner().unwrap().expect("must find doppler match");
        assert!(doppler_count_segments(&addr) >= 1);
        assert!(is_off_curve(&addr));
        assert_eq!(
            verify_bump(&scalar::keygen_pk_hash(&seed), bump, BumpMode::Any),
            Some(addr)
        );
    }

    #[test]
    fn bench_sse_throughput() {
        if !available() {
            return;
        }
        use rayon::prelude::*;

        let seeds = [NIST_ACVP_KATS[0].0, NIST_ACVP_KATS[1].0];
        let mut sink = 0u8;

        // Micro-benchmarks
        let n_k = 50_000usize;
        let mut st = unsafe { [_mm_setzero_si128(); 25] };
        let t = Instant::now();
        for _ in 0..n_k {
            unsafe { keccak_f1600_x2(black_box(&mut st)) };
        }
        let ns_keccak_x2 = t.elapsed().as_nanos() as f64 / n_k as f64;

        let mut poly = [1i32; 256];
        let t = Instant::now();
        for _ in 0..n_k {
            unsafe {
                ntt_sse(black_box(&mut poly));
                invntt_from_pw_sse(black_box(&mut poly));
            }
        }
        let ns_ntt_pair = t.elapsed().as_nanos() as f64 / n_k as f64;

        let pk_hash = NIST_ACVP_KATS[0].1;
        let mut addrs4 = [[0u8; 32]; 4];
        let n_sw = 5_000usize;
        let ns_shani_256 = if has_sha_ni() {
            let t = Instant::now();
            for _ in 0..n_sw {
                unsafe {
                    let hoist = shani_hoist_pk_hash(black_box(&pk_hash));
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
            t.elapsed().as_nanos() as f64 / n_sw as f64
        } else {
            0.0
        };

        let t = Instant::now();
        for _ in 0..n_sw {
            unsafe {
                let hoist = HoistedSse4::new(black_box(&pk_hash));
                let mut b: i32 = 255;
                while b >= 0 {
                    let a = hoist.eval_4x([b as u8, (b - 1) as u8, (b - 2) as u8, (b - 3) as u8]);
                    sink ^= a[0][0];
                    b -= 4;
                }
            }
        }
        let ns_sse4_256 = t.elapsed().as_nanos() as f64 / n_sw as f64;

        // 1-core KeyGen + pk_hash
        let batches_kg = 2_000usize; // 4,000 keys
        let t = Instant::now();
        for _ in 0..batches_kg {
            let h = unsafe { keygen_pk_hash_2x(black_box(&seeds)) };
            sink ^= h[0][0];
        }
        let kg_1c = (batches_kg * 2) as f64 / t.elapsed().as_secs_f64();

        // 1-core Canonical & Any
        let targets = MatchTargets::new(&[("zzzzzzzz", "")], false);
        let done_can = AtomicU64::new(0);
        let t = Instant::now();
        unsafe {
            grind_vanity_worker(
                &targets,
                BumpMode::Canonical,
                || 1u64,
                || done_can.load(Ordering::Relaxed) >= 4_000,
                |n| {
                    done_can.fetch_add(n, Ordering::Relaxed);
                },
                |_, _, _, _| {},
            );
        }
        let can_1c = done_can.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        let done_any = AtomicU64::new(0);
        let t = Instant::now();
        unsafe {
            grind_vanity_worker(
                &targets,
                BumpMode::Any,
                || 1u64,
                || done_any.load(Ordering::Relaxed) >= 1_024_000,
                |n| {
                    done_any.fetch_add(n, Ordering::Relaxed);
                },
                |_, _, _, _| {},
            );
        }
        let any_1c = done_any.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        // Multi-core Canonical & Any
        let nthreads = rayon::current_num_threads();
        let total_mc_can = AtomicU64::new(0);
        let t = Instant::now();
        (0..nthreads).into_par_iter().for_each(|_| {
            let local_done = AtomicU64::new(0);
            unsafe {
                grind_vanity_worker(
                    &targets,
                    BumpMode::Canonical,
                    || 1u64,
                    || local_done.load(Ordering::Relaxed) >= 2_000,
                    |n| {
                        local_done.fetch_add(n, Ordering::Relaxed);
                        total_mc_can.fetch_add(n, Ordering::Relaxed);
                    },
                    |_, _, _, _| {},
                );
            }
        });
        let can_mc = total_mc_can.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        let total_mc_any = AtomicU64::new(0);
        let t = Instant::now();
        (0..nthreads).into_par_iter().for_each(|_| {
            let local_done = AtomicU64::new(0);
            unsafe {
                grind_vanity_worker(
                    &targets,
                    BumpMode::Any,
                    || 1u64,
                    || local_done.load(Ordering::Relaxed) >= 512_000,
                    |n| {
                        local_done.fetch_add(n, Ordering::Relaxed);
                        total_mc_any.fetch_add(n, Ordering::Relaxed);
                    },
                    |_, _, _, _| {},
                );
            }
        });
        let any_mc = total_mc_any.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        println!(
            "\n=== ML-DSA-44 SSE4.1 (sha_ni={}) Benchmark (sink={}) ===",
            has_sha_ni(),
            sink
        );
        println!(
            "  Micro: keccak_x2={:.1}ns (48.5x/key={:.0}ns), NTT+INTT={:.1}ns (4x={:.0}ns)",
            ns_keccak_x2,
            ns_keccak_x2 * 48.5,
            ns_ntt_pair,
            ns_ntt_pair * 4.0
        );
        println!(
            "  Micro: 256-bump sweep SHA-NI={:.0}ns ({:.1}ns/b), SSE4-4x={:.0}ns ({:.1}ns/b)",
            ns_shani_256,
            ns_shani_256 / 256.0,
            ns_sse4_256,
            ns_sse4_256 / 256.0
        );
        println!("  1-core KeyGen+pk_hash: {:>10.0} keygen/s ({:.2} us/key)", kg_1c, 1e6 / kg_1c);
        println!("  1-core Canonical:      {:>10.0} keygen/s ({:.2} us/key)", can_1c, 1e6 / can_1c);
        println!("  1-core Any (256 bump): {:>10.0} addr/s ({:.2} M/s)", any_1c, any_1c / 1e6);
        println!("  {}-thr Canonical:      {:>10.0} keygen/s ({:.2} M/s)", nthreads, can_mc, can_mc / 1e6);
        println!("  {}-thr Any (256 bump): {:>10.0} addr/s ({:.2} M/s)", nthreads, any_mc, any_mc / 1e6);
    }
}
