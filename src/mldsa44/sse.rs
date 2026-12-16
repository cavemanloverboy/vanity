//! x86-64 SSE4.1/SSSE3 (+ optional SHA-NI) ML-DSA-44 backend.
//!
//! Runtime-dispatched fallback between `avx2` and `scalar` for x86-64 CPUs with
//! `sse4.1 + ssse3` (e.g., Westmere/Nehalem, Sandy/Ivy Bridge, older Xeons, or
//! constrained VMs).
//!
//! Architecture:
//! - 2-way parallel Keccak-f[1600] (`[__m128i; 25]`) with SSSE3 `_mm_shuffle_epi8`
//!   byte-rotations for 8-bit and 56-bit shifts.
//! - 4x `i32` SSE4.1 NTT & INTT (with fused final `F_INTT_FROM_PW` scaling).
//! - 4-term fused-accumulator pointwise MAC (`_mm_mul_epi32` + `_mm_add_epi64`)
//!   with single Montgomery reduction + `reduce32` per 4 products.
//! - 4-way SSE4.1/SSSE3 hoisted SHA-256 bump sweep (hoisted Block-0 rounds 0..10
//!   + precomputed `TYPED_SIGNER_W1_K`), plus optional SHA-NI fast path when
//!   `sha` is also detected.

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
    e[0] = _mm_xor_si128(_mm_xor_si128(b0, _mm_andnot_si128(b1, b2)), _mm_set1_epi64x(rc as i64));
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
    let b3 = _mm_shuffle_epi8(_mm_xor_si128(a[19], d4), rot8); // rol 8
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
    let b4 = _mm_shuffle_epi8(_mm_xor_si128(a[23], d3), rot56); // rol 56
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
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn keccak_f1600_x2(st: &mut [__m128i; 25]) {
    let rot8 = _mm_setr_epi8(7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9, 10, 11, 12, 13, 14);
    let rot56 = _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8);
    let mut tmp = [_mm_setzero_si128(); 25];
    for r in (0..24).step_by(2) {
        keccak_round_x2(st, &mut tmp, KECCAK_RC[r], rot8, rot56);
        keccak_round_x2(&tmp, st, KECCAK_RC[r + 1], rot8, rot56);
    }
}

// ─── 4x i32 SSE4.1 NTT, INTT, Pointwise MAC, Power2Round & Pack ─────────────

/// 4x `i32` Montgomery multiply by precomputed `(z, z_qinv)` in SSE4.1.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn mont_mul_4x_pre(a: __m128i, z: __m128i, z_qinv: __m128i, vq: __m128i) -> __m128i {
    let t = _mm_mullo_epi32(a, z_qinv);

    // Even lanes (0, 2)
    let p_ev = _mm_mul_epi32(a, z);
    let t_ev = _mm_mul_epi32(t, vq);
    let r_ev = _mm_sub_epi64(p_ev, t_ev); // result in upper 32 bits of each 64-bit lane

    // Odd lanes (1, 3)
    let a_od = _mm_srli_epi64::<32>(a);
    let z_od = _mm_srli_epi64::<32>(z);
    let t_od = _mm_srli_epi64::<32>(t);
    let p_od = _mm_mul_epi32(a_od, z_od);
    let tq_od = _mm_mul_epi32(t_od, vq);
    let r_od = _mm_sub_epi64(p_od, tq_od); // result in upper 32 bits of each 64-bit lane

    // Combine: even lanes from upper 32 bits of r_ev -> shift right 32; odd lanes already in upper 32 bits of r_od
    _mm_blend_epi16::<0xCC>(_mm_srli_epi64::<32>(r_ev), r_od)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn mont_mul_4x_scalar(a: __m128i, z: i32, z_qinv: i32, vq: __m128i) -> __m128i {
    let vz = _mm_set1_epi32(z);
    let vzq = _mm_set1_epi32(z_qinv);
    let t = _mm_mullo_epi32(a, vzq);

    let p_ev = _mm_mul_epi32(a, vz);
    let t_ev = _mm_mul_epi32(t, vq);
    let r_ev = _mm_sub_epi64(p_ev, t_ev);

    let a_od = _mm_srli_epi64::<32>(a);
    let t_od = _mm_srli_epi64::<32>(t);
    let p_od = _mm_mul_epi32(a_od, vz);
    let tq_od = _mm_mul_epi32(t_od, vq);
    let r_od = _mm_sub_epi64(p_od, tq_od);

    _mm_blend_epi16::<0xCC>(_mm_srli_epi64::<32>(r_ev), r_od)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn ntt_sse(a: &mut [i32; 256]) {
    let vq = _mm_set1_epi32(Q);
    let p = a.as_mut_ptr();
    let mut k = 0usize;

    let mut len = 128usize;
    while len >= 4 {
        let mut start = 0usize;
        while start < 256 {
            k += 1;
            let z = ZETAS[k];
            let zq = ZETAS_QINV[k];
            let mut j = start;
            while j < start + len {
                let u = _mm_loadu_si128(p.add(j) as *const __m128i);
                let v = _mm_loadu_si128(p.add(j + len) as *const __m128i);
                let t = mont_mul_4x_scalar(v, z, zq, vq);
                _mm_storeu_si128(p.add(j) as *mut __m128i, _mm_add_epi32(u, t));
                _mm_storeu_si128(p.add(j + len) as *mut __m128i, _mm_sub_epi32(u, t));
                j += 4;
            }
            start += 2 * len;
        }
        len >>= 1;
    }

    // Fused layers len = 2 and len = 1 in blocks of 8 coefficients.
    for b in 0..32 {
        let base = 8 * b;
        let v0 = _mm_loadu_si128(p.add(base) as *const __m128i);
        let v1 = _mm_loadu_si128(p.add(base + 4) as *const __m128i);

        // len = 2
        let lo = _mm_unpacklo_epi64(v0, v1); // [a0, a1, a4, a5]
        let hi = _mm_unpackhi_epi64(v0, v1); // [a2, a3, a6, a7]
        let z2 = _mm_loadu_si128(NTT_L2_Z[b].as_ptr() as *const __m128i);
        let zq2 = _mm_loadu_si128(NTT_L2_ZQ[b].as_ptr() as *const __m128i);
        let t2 = mont_mul_4x_pre(hi, z2, zq2, vq);
        let s0 = _mm_add_epi32(lo, t2);
        let s1 = _mm_sub_epi32(lo, t2);
        let r0 = _mm_unpacklo_epi64(s0, s1); // [a0', a1', a2', a3']
        let r1 = _mm_unpackhi_epi64(s0, s1); // [a4', a5', a6', a7']

        // len = 1
        let ev = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(r0), _mm_castsi128_ps(r1)));
        let od = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(r0), _mm_castsi128_ps(r1)));
        let z1 = _mm_loadu_si128(NTT_L1_Z[b].as_ptr() as *const __m128i);
        let zq1 = _mm_loadu_si128(NTT_L1_ZQ[b].as_ptr() as *const __m128i);
        let t1 = mont_mul_4x_pre(od, z1, zq1, vq);
        let pe = _mm_add_epi32(ev, t1);
        let po = _mm_sub_epi32(ev, t1);
        let out0 = _mm_unpacklo_epi32(pe, po);
        let out1 = _mm_unpackhi_epi32(pe, po);

        _mm_storeu_si128(p.add(base) as *mut __m128i, out0);
        _mm_storeu_si128(p.add(base + 4) as *mut __m128i, out1);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn invntt_from_pw_sse(a: &mut [i32; 256]) {
    let vq = _mm_set1_epi32(Q);
    let p = a.as_mut_ptr();

    // Fused layers len = 1 and len = 2
    for b in 0..32 {
        let base = 8 * b;
        let v0 = _mm_loadu_si128(p.add(base) as *const __m128i);
        let v1 = _mm_loadu_si128(p.add(base + 4) as *const __m128i);

        let ev = _mm_castps_si128(_mm_shuffle_ps::<0x88>(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1)));
        let od = _mm_castps_si128(_mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1)));
        let z1 = _mm_loadu_si128(INTT_L1_Z[b].as_ptr() as *const __m128i);
        let zq1 = _mm_loadu_si128(INTT_L1_ZQ[b].as_ptr() as *const __m128i);
        let pe = _mm_add_epi32(ev, od);
        let po = mont_mul_4x_pre(_mm_sub_epi32(ev, od), z1, zq1, vq);
        let r0 = _mm_unpacklo_epi32(pe, po);
        let r1 = _mm_unpackhi_epi32(pe, po);

        let lo = _mm_unpacklo_epi64(r0, r1);
        let hi = _mm_unpackhi_epi64(r0, r1);
        let z2 = _mm_loadu_si128(INTT_L2_Z[b].as_ptr() as *const __m128i);
        let zq2 = _mm_loadu_si128(INTT_L2_ZQ[b].as_ptr() as *const __m128i);
        let s0 = _mm_add_epi32(lo, hi);
        let s1 = mont_mul_4x_pre(_mm_sub_epi32(lo, hi), z2, zq2, vq);
        let out0 = _mm_unpacklo_epi64(s0, s1);
        let out1 = _mm_unpackhi_epi64(s0, s1);

        _mm_storeu_si128(p.add(base) as *mut __m128i, out0);
        _mm_storeu_si128(p.add(base + 4) as *mut __m128i, out1);
    }

    let mut k = 64usize;
    let mut len = 4usize;
    while len <= 64 {
        let mut start = 0usize;
        while start < 256 {
            k -= 1;
            let z = NEG_ZETAS[k];
            let zq = NEG_ZETAS_QINV[k];
            let mut j = start;
            while j < start + len {
                let u = _mm_loadu_si128(p.add(j) as *const __m128i);
                let v = _mm_loadu_si128(p.add(j + len) as *const __m128i);
                _mm_storeu_si128(p.add(j) as *mut __m128i, _mm_add_epi32(u, v));
                _mm_storeu_si128(
                    p.add(j + len) as *mut __m128i,
                    mont_mul_4x_scalar(_mm_sub_epi32(u, v), z, zq, vq),
                );
                j += 4;
            }
            start += 2 * len;
        }
        len <<= 1;
    }

    let mut j = 0usize;
    while j < 128 {
        let u = _mm_loadu_si128(p.add(j) as *const __m128i);
        let v = _mm_loadu_si128(p.add(j + 128) as *const __m128i);
        let lo = mont_mul_4x_scalar(_mm_add_epi32(u, v), F_INTT_FROM_PW, F_INTT_QINV, vq);
        let hi = mont_mul_4x_scalar(_mm_sub_epi32(u, v), F_INTT_ZETA1, F_INTT_ZETA1_QINV, vq);
        _mm_storeu_si128(p.add(j) as *mut __m128i, lo);
        _mm_storeu_si128(p.add(j + 128) as *mut __m128i, hi);
        j += 4;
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
    let vbias = _mm_set1_epi32(1 << 22);

    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i < 256 {
        let mut acc_ev = _mm_setzero_si128();
        let mut acc_od = _mm_setzero_si128();
        for j in 0..4 {
            let av = _mm_loadu_si128(a_row[j].as_ptr().add(i) as *const __m128i);
            let sv = _mm_loadu_si128(s1_hat[j].as_ptr().add(i) as *const __m128i);
            acc_ev = _mm_add_epi64(acc_ev, _mm_mul_epi32(av, sv));
            acc_od = _mm_add_epi64(
                acc_od,
                _mm_mul_epi32(_mm_srli_epi64::<32>(av), _mm_srli_epi64::<32>(sv)),
            );
        }

        // Single Montgomery reduction on (acc_ev, acc_od)
        let t_ev = _mm_mullo_epi32(acc_ev, vqinv);
        let t_od = _mm_mullo_epi32(acc_od, vqinv);
        let r_ev = _mm_sub_epi64(acc_ev, _mm_mul_epi32(t_ev, vq));
        let r_od = _mm_sub_epi64(acc_od, _mm_mul_epi32(t_od, vq));
        let res = _mm_blend_epi16::<0xCC>(_mm_srli_epi64::<32>(r_ev), r_od);

        // reduce32(res)
        let qk = _mm_srai_epi32::<23>(_mm_add_epi32(res, vbias));
        let reduced = _mm_sub_epi32(res, _mm_mullo_epi32(qk, vq));
        _mm_storeu_si128(op.add(i) as *mut __m128i, reduced);
        i += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn add_s2_round_pack_t1_sse(t: &[i32; 256], s2: &[i32; 256], out: &mut [u8; 320]) {
    let vq = _mm_set1_epi32(Q);
    let v4095 = _mm_set1_epi32(4095);
    let tp = t.as_ptr();
    let sp = s2.as_ptr();
    let op = out.as_mut_ptr();

    for i in 0..64 {
        let base = 4 * i;
        let sum = _mm_add_epi32(
            _mm_loadu_si128(tp.add(base) as *const __m128i),
            _mm_loadu_si128(sp.add(base) as *const __m128i),
        );
        let mask = _mm_srai_epi32::<31>(sum);
        let r = _mm_add_epi32(sum, _mm_and_si128(mask, vq));
        let t1 = _mm_srai_epi32::<13>(_mm_add_epi32(r, v4095));

        let c0 = _mm_extract_epi32::<0>(t1) as u32;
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

// ─── 2-Way ExpandSeed, ExpandS, ExpandA ─────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn rej_eta2_lane(lane_u64: &[u64; 17], out: &mut [i32; 256], count: &mut usize) {
    let mut c = *count;
    if c >= 256 {
        return;
    }
    let op = out.as_mut_ptr();
    for &lw_init in lane_u64.iter() {
        let mut lw = lw_init;
        for _ in 0..16 {
            let nib = (lw & 0x0F) as usize;
            lw >>= 4;
            if nib < 15 {
                *op.add(c) = *ETA2_LUT.get_unchecked(nib);
                c += 1;
                if c == 256 {
                    *count = 256;
                    return;
                }
            }
        }
    }
    *count = c;
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn rej_uniform_lane(lane_u64: &[u64; 21], out: &mut [i32; 256], count: &mut usize) {
    let mut c = *count;
    if c >= 256 {
        return;
    }
    let op = out.as_mut_ptr();
    macro_rules! try_emit {
        ($val:expr) => {
            let v = ($val) as u32 & 0x7F_FFFF;
            if v < Q as u32 {
                *op.add(c) = v as i32;
                c += 1;
                if c == 256 {
                    *count = 256;
                    return;
                }
            }
        };
    }
    for g in 0..7 {
        let w0 = *lane_u64.get_unchecked(3 * g);
        let w1 = *lane_u64.get_unchecked(3 * g + 1);
        let w2 = *lane_u64.get_unchecked(3 * g + 2);
        try_emit!(w0);
        try_emit!(w0 >> 24);
        try_emit!((w0 >> 48) | (w1 << 16));
        try_emit!(w1 >> 8);
        try_emit!(w1 >> 32);
        try_emit!((w1 >> 56) | (w2 << 8));
        try_emit!(w2 >> 16);
        try_emit!(w2 >> 40);
    }
    *count = c;
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn expand_seeds_2x(seeds: &[[u8; 32]; 2]) -> ([[u64; 4]; 2], [[u64; 8]; 2]) {
    let mut st = [_mm_setzero_si128(); 25];
    for i in 0..4 {
        let v0 = u64::from_le_bytes(seeds[0][8 * i..8 * i + 8].try_into().unwrap()) as i64;
        let v1 = u64::from_le_bytes(seeds[1][8 * i..8 * i + 8].try_into().unwrap()) as i64;
        st[i] = _mm_set_epi64x(v1, v0);
    }
    st[4] = _mm_set1_epi64x(0x001F_0404i64);
    st[16] = _mm_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    keccak_f1600_x2(&mut st);

    let mut rho = [[0u64; 4]; 2];
    let mut rhop = [[0u64; 8]; 2];
    for i in 0..4 {
        rho[0][i] = _mm_cvtsi128_si64(st[i]) as u64;
        rho[1][i] = _mm_extract_epi64::<1>(st[i]) as u64;
    }
    for i in 0..8 {
        rhop[0][i] = _mm_cvtsi128_si64(st[4 + i]) as u64;
        rhop[1][i] = _mm_extract_epi64::<1>(st[4 + i]) as u64;
    }
    (rho, rhop)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn expand_s_pair(
    rho_prime: &[u64; 8],
    nonce0: u16,
    nonce1: u16,
    out0: &mut [i32; 256],
    out1: &mut [i32; 256],
) {
    let mut st = [_mm_setzero_si128(); 25];
    for i in 0..8 {
        st[i] = _mm_set1_epi64x(rho_prime[i] as i64);
    }
    let w8_0 = ((nonce0 as u64) | (0x1Fu64 << 16)) as i64;
    let w8_1 = ((nonce1 as u64) | (0x1Fu64 << 16)) as i64;
    st[8] = _mm_set_epi64x(w8_1, w8_0);
    st[16] = _mm_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    let mut c0 = 0usize;
    let mut c1 = 0usize;
    let mut lane0 = [0u64; 17];
    let mut lane1 = [0u64; 17];

    while c0 < 256 || c1 < 256 {
        keccak_f1600_x2(&mut st);
        for i in 0..17 {
            lane0[i] = _mm_cvtsi128_si64(st[i]) as u64;
            lane1[i] = _mm_extract_epi64::<1>(st[i]) as u64;
        }
        rej_eta2_lane(&lane0, out0, &mut c0);
        rej_eta2_lane(&lane1, out1, &mut c1);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn expand_a_pair(
    rho: &[u64; 4],
    row: u8,
    j0: u8,
    j1: u8,
    out0: &mut [i32; 256],
    out1: &mut [i32; 256],
) {
    let mut st = [_mm_setzero_si128(); 25];
    for i in 0..4 {
        st[i] = _mm_set1_epi64x(rho[i] as i64);
    }
    let w4_0 = ((j0 as u64) | ((row as u64) << 8) | (0x1Fu64 << 16)) as i64;
    let w4_1 = ((j1 as u64) | ((row as u64) << 8) | (0x1Fu64 << 16)) as i64;
    st[4] = _mm_set_epi64x(w4_1, w4_0);
    st[20] = _mm_set1_epi64x(0x8000_0000_0000_0000u64 as i64);

    let mut c0 = 0usize;
    let mut c1 = 0usize;
    let mut lane0 = [0u64; 21];
    let mut lane1 = [0u64; 21];

    while c0 < 256 || c1 < 256 {
        keccak_f1600_x2(&mut st);
        for i in 0..21 {
            lane0[i] = _mm_cvtsi128_si64(st[i]) as u64;
            lane1[i] = _mm_extract_epi64::<1>(st[i]) as u64;
        }
        rej_uniform_lane(&lane0, out0, &mut c0);
        rej_uniform_lane(&lane1, out1, &mut c1);
    }
}

// ─── 4-Way SSE4.1/SSSE3 Hoisted SHA-256 Bump Sweeper ────────────────────────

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
    #[target_feature(enable = "sse4.1")]
    unsafe fn eval_4x(&self, bumps: [u8; 4]) -> [[u8; 32]; 4] {
        let mut w = [_mm_setzero_si128(); 64];
        w[10] = _mm_set1_epi32(self.w10 as i32);
        let w11 = _mm_setr_epi32(
            (self.w11_hi | ((bumps[0] as u32) << 16)) as i32,
            (self.w11_hi | ((bumps[1] as u32) << 16)) as i32,
            (self.w11_hi | ((bumps[2] as u32) << 16)) as i32,
            (self.w11_hi | ((bumps[3] as u32) << 16)) as i32,
        );
        w[11] = w11;
        w[16] = _mm_set1_epi32(self.w16 as i32);
        w[17] = _mm_set1_epi32(self.w17 as i32);
        w[18] = _mm_add_epi32(_mm_set1_epi32(self.w18_base as i32), w11);
        w[19] = _mm_set1_epi32(self.w19 as i32);
        w[20] = _mm_add_epi32(sha256_sig1_sse4(w[18]), _mm_set1_epi32(self.w20_base as i32));
        w[21] = _mm_set1_epi32(self.w21 as i32);
        w[22] = _mm_add_epi32(sha256_sig1_sse4(w[20]), _mm_set1_epi32(self.w22_base as i32));
        w[23] = _mm_set1_epi32(self.w23 as i32);
        w[24] = _mm_add_epi32(sha256_sig1_sse4(w[22]), _mm_set1_epi32(self.w24_base as i32));
        w[25] = _mm_add_epi32(_mm_set1_epi32(self.w25_base as i32), w[18]);

        for t in 26..64 {
            w[t] = _mm_add_epi32(
                _mm_add_epi32(sha256_sig1_sse4(w[t - 2]), w[t - 7]),
                _mm_add_epi32(sha256_sig0_sse4(w[t - 15]), w[t - 16]),
            );
        }

        let mut a = _mm_set1_epi32(self.state_r10[0] as i32);
        let mut b = _mm_set1_epi32(self.state_r10[1] as i32);
        let mut c = _mm_set1_epi32(self.state_r10[2] as i32);
        let mut d = _mm_set1_epi32(self.state_r10[3] as i32);
        let mut e = _mm_set1_epi32(self.state_r10[4] as i32);
        let mut f = _mm_set1_epi32(self.state_r10[5] as i32);
        let mut g = _mm_set1_epi32(self.state_r10[6] as i32);
        let mut h = _mm_set1_epi32(self.state_r10[7] as i32);

        macro_rules! round_x4 {
            ($wk:expr) => {{
                let ch = _mm_xor_si128(_mm_and_si128(e, f), _mm_andnot_si128(e, g));
                let maj = _mm_xor_si128(
                    _mm_xor_si128(_mm_and_si128(a, b), _mm_and_si128(a, c)),
                    _mm_and_si128(b, c),
                );
                let t1 = _mm_add_epi32(_mm_add_epi32(h, sha256_ep1_sse4(e)), _mm_add_epi32(ch, $wk));
                let t2 = _mm_add_epi32(sha256_ep0_sse4(a), maj);
                h = g;
                g = f;
                f = e;
                e = _mm_add_epi32(d, t1);
                d = c;
                c = b;
                b = a;
                a = _mm_add_epi32(t1, t2);
            }};
        }

        round_x4!(_mm_add_epi32(w11, _mm_set1_epi32(SHA256_K[11] as i32)));
        round_x4!(_mm_set1_epi32(SHA256_K[12] as i32));
        round_x4!(_mm_set1_epi32(SHA256_K[13] as i32));
        round_x4!(_mm_set1_epi32(SHA256_K[14] as i32));
        round_x4!(_mm_set1_epi32(SHA256_K[15] as i32));
        for r in 16..64 {
            round_x4!(_mm_add_epi32(w[r], _mm_set1_epi32(SHA256_K[r] as i32)));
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

        for r in 0..64 {
            round_x4!(_mm_set1_epi32(TYPED_SIGNER_W1_K[r] as i32));
        }

        let d_vecs = [
            _mm_add_epi32(h0, a),
            _mm_add_epi32(h1, b),
            _mm_add_epi32(h2, c),
            _mm_add_epi32(h3, d),
            _mm_add_epi32(h4, e),
            _mm_add_epi32(h5, f),
            _mm_add_epi32(h6, g),
            _mm_add_epi32(h7, h),
        ];

        let mut out = [[0u8; 32]; 4];
        for wi in 0..8 {
            let mut lanes = [0u32; 4];
            _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, d_vecs[wi]);
            for l in 0..4 {
                out[l][4 * wi..4 * wi + 4].copy_from_slice(&lanes[l].to_be_bytes());
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn doppler_count_addr(addr: &[u8; 32]) -> u32 {
    let mut m = 0u32;
    for s in 0..4 {
        let o = s * 8;
        let fill = if addr[o + 3] & 0x80 != 0 { 0xFF } else { 0x00 };
        if addr[o + 4] == fill
            && addr[o + 5] == fill
            && addr[o + 6] == fill
            && addr[o + 7] == fill
        {
            m += 1;
        }
    }
    m
}

// ─── Batched 2-Key ML-DSA-44 KeyGen -> pk_hash ──────────────────────────────

/// Compute `SHA-256(pk)` for 2 independent ML-DSA-44 seeds in parallel using SSE4.1/SSSE3.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
pub unsafe fn keygen_pk_hash_2x(seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    let (rho, rhop) = expand_seeds_2x(seeds);
    let mut out = [[0u8; 32]; 2];

    for key in 0..2 {
        let mut s1_hat = [[0i32; 256]; 4];
        let mut s2 = [[0i32; 256]; 4];

        {
            let (s1_01, s1_23) = s1_hat.split_at_mut(2);
            let (s1_0, s1_1) = s1_01.split_at_mut(1);
            let (s1_2, s1_3) = s1_23.split_at_mut(1);
            expand_s_pair(&rhop[key], 0, 1, &mut s1_0[0], &mut s1_1[0]);
            expand_s_pair(&rhop[key], 2, 3, &mut s1_2[0], &mut s1_3[0]);
        }
        for j in 0..4 {
            ntt_sse(&mut s1_hat[j]);
        }
        {
            let (s2_01, s2_23) = s2.split_at_mut(2);
            let (s2_0, s2_1) = s2_01.split_at_mut(1);
            let (s2_2, s2_3) = s2_23.split_at_mut(1);
            expand_s_pair(&rhop[key], 4, 5, &mut s2_0[0], &mut s2_1[0]);
            expand_s_pair(&rhop[key], 6, 7, &mut s2_2[0], &mut s2_3[0]);
        }

        let mut rho_bytes = [0u8; 32];
        for i in 0..4 {
            rho_bytes[8 * i..8 * i + 8].copy_from_slice(&rho[key][i].to_le_bytes());
        }
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut hasher, &rho_bytes);

        let mut a_row = [[0i32; 256]; 4];
        let mut t_row = [0i32; 256];
        let mut t1_packed = [0u8; 320];

        for row in 0..4 {
            {
                let (a01, a23) = a_row.split_at_mut(2);
                let (a0, a1) = a01.split_at_mut(1);
                let (a2, a3) = a23.split_at_mut(1);
                expand_a_pair(&rho[key], row as u8, 0, 1, &mut a0[0], &mut a1[0]);
                expand_a_pair(&rho[key], row as u8, 2, 3, &mut a2[0], &mut a3[0]);
            }
            pointwise_mac4_reduce_sse(&a_row, &s1_hat, &mut t_row);
            invntt_from_pw_sse(&mut t_row);
            add_s2_round_pack_t1_sse(&t_row, &s2[row], &mut t1_packed);
            sha2::Digest::update(&mut hasher, &t1_packed);
        }

        out[key] = sha2::Digest::finalize(hasher).into();
    }

    out
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn keygen_pk_hash_2x(_seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    unreachable!("SSE backend called on non-x86_64 target")
}

// ─── Worker Entry Points ────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
pub unsafe fn grind_vanity_worker<FActive, FStop, FAttempts, FMatch>(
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
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 8192 } else { 32 };
    let mut local_attempts = 0u64;
    let count = mode.hot_bump_count();

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);
        let pk_hashes = keygen_pk_hash_2x(&seeds);

        for k in 0..2 {
            let hoisted = HoistedSse4::new(&pk_hashes[k]);
            let mut i = 0usize;
            'bump_loop: while i < count {
                let bumps = [
                    (255 - i) as u8,
                    (255 - (i + 1)) as u8,
                    (255 - (i + 2)) as u8,
                    (255 - (i + 3)) as u8,
                ];
                let addrs = hoisted.eval_4x(bumps);
                for l in 0..4 {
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

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn grind_vanity_worker<FActive, FStop, FAttempts, FMatch>(
    _targets: &MatchTargets,
    _mode: BumpMode,
    _active_mask: FActive,
    _should_stop: FStop,
    _add_attempts: FAttempts,
    _on_match: FMatch,
) where
    FActive: Fn() -> u64,
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32], u64),
{
    unreachable!("SSE backend called on non-x86_64 target")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
pub unsafe fn grind_doppler_worker<FStop, FAttempts, FMatch>(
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
    let flush_threshold: u64 = if mode == BumpMode::Any { 8192 } else { 32 };
    let mut local_attempts = 0u64;
    let count = mode.hot_bump_count();

    while !should_stop() {
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);
        let pk_hashes = keygen_pk_hash_2x(&seeds);

        for k in 0..2 {
            let hoisted = HoistedSse4::new(&pk_hashes[k]);
            let mut i = 0usize;
            'bump_loop: while i < count {
                let bumps = [
                    (255 - i) as u8,
                    (255 - (i + 1)) as u8,
                    (255 - (i + 2)) as u8,
                    (255 - (i + 3)) as u8,
                ];
                let addrs = hoisted.eval_4x(bumps);
                for l in 0..4 {
                    if doppler_count_addr(&addrs[l]) >= segments {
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

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn grind_doppler_worker<FStop, FAttempts, FMatch>(
    _segments: u32,
    _mode: BumpMode,
    _should_stop: FStop,
    _add_attempts: FAttempts,
    _on_match: FMatch,
) where
    FStop: Fn() -> bool,
    FAttempts: Fn(u64),
    FMatch: FnMut(&[u8; 32], u8, &[u8; 32]),
{
    unreachable!("SSE backend called on non-x86_64 target")
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::mldsa44::params::{derive_address_raw, is_off_curve, sha256_pk_hash, NIST_ACVP_KATS};
    use crate::mldsa44::scalar;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    #[test]
    fn kat_sse_matches_nist_acvp() {
        if !available() {
            return;
        }
        let h01 = unsafe { keygen_pk_hash_2x(&[NIST_ACVP_KATS[0].0, NIST_ACVP_KATS[1].0]) };
        let h23 = unsafe { keygen_pk_hash_2x(&[NIST_ACVP_KATS[2].0, NIST_ACVP_KATS[3].0]) };
        assert_eq!(h01[0], NIST_ACVP_KATS[0].1, "sse tcId 1");
        assert_eq!(h01[1], NIST_ACVP_KATS[1].1, "sse tcId 2");
        assert_eq!(h23[0], NIST_ACVP_KATS[2].1, "sse tcId 3");
        assert_eq!(h23[1], NIST_ACVP_KATS[3].1, "sse tcId 4");
    }

    #[test]
    fn hoisted_sse4_matches_derive_address_raw_all_256_bumps() {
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
                let got = unsafe { h.eval_4x(bumps) };
                for k in 0..4 {
                    assert_eq!(got[k], derive_address_raw(&pk_hash, bumps[k]));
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
    }
}
