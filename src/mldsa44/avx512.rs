//! AVX-512 8-lane ML-DSA-44 backend (`avx512f,avx512bw,avx512vl`, no IFMA required).
//!
//! Architecture:
//! - 8-lane parallel Keccak-f[1600] (`[__m512i; 25]`) using `VPTERNLOGQ` (`0x96` XOR3,
//!   `0xD2` Chi) and `VPROLQ` (single-instruction 64-bit rotate), register-resident in 32 ZMMs
//!   with zero stack spills.
//!   - `H(ξ || 4 || 4)`: 1 call processes 8 independent seeds simultaneously.
//!   - `ExpandS(ρ')`: 1 call generates all 8 secret polys (`s1[0..4]` + `s2[0..4]`) per key,
//!     compacted via `VPERMD` + `VPCOMPRESSD` (zero branch mispredictions).
//!   - `ExpandA(ρ)`: 2 calls generate 2 matrix rows (8 entries) at a time with vectorized
//!     24-bit unpack (`VPERMD` + `VPSHUFB`) + `VPCOMPRESSD` rejection sampling.
//! - 16×i32 register-resident AVX-512 NTT, pointwise MAC, `reduce32`, and Gentleman-Sande INTT
//!   (all 256 coefficients kept live in 16 ZMM registers, Shoup/QINV-precomputed Montgomery
//!   multiplies via `VPMULDQ` + `VPMULLD`, 100% SIMD lane utilization on every layer).
//! - 8-way AVX-512VL SHA-256 (`__m256i` with `VPTERNLOGD` + `VPRORD`) for parallel `pk_hash`.
//! - 16-way AVX-512 hoisted SHA-256 (`__m512i` with `VPTERNLOGD` `0xCA`/`0xE8`/`0x96` + `VPRORD`)
//!   for SIMD-0759 typed-signer bump sweeps (16 bumps/call for `Any`, 2 keys × 8 bumps/call for
//!   `Canonical`) with SIMD Doppler short-circuit and lazy off-curve verification.

#![allow(clippy::missing_safety_doc)]

use super::params::BumpMode;
use crate::fast::MatchTargets;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use rand::{rngs::StdRng, RngCore, SeedableRng};

#[cfg(target_arch = "x86_64")]
use super::params::{
    verify_bump, F_INTT_FROM_PW, KECCAK_RC, L, N, PK_BYTES, Q, QINV, SHA256_IV, SHA256_K,
    TYPED_SIGNER_STATE_R2, TYPED_SIGNER_W1_K, ZETAS,
};

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ─── Compile-time aligned AVX-512 twiddle & permutation tables ────────────────

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Aligned16([i32; 16]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Aligned64Bytes([u8; 64]);

#[cfg(target_arch = "x86_64")]
const fn build_zetas_qinv() -> [i32; 256] {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = ZETAS[i].wrapping_mul(QINV);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const ZETAS_QINV: [i32; 256] = build_zetas_qinv();

#[cfg(target_arch = "x86_64")]
const fn mul_qinv_table(src: &[Aligned16; 8]) -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let mut j = 0;
        while j < 16 {
            out[i].0[j] = src[i].0[j].wrapping_mul(QINV);
            j += 1;
        }
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_ntt_zetas_l4() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let za = ZETAS[16 + 2 * i];
        let zb = ZETAS[16 + 2 * i + 1];
        out[i] = Aligned16([
            za, za, za, za, za, za, za, za, zb, zb, zb, zb, zb, zb, zb, zb,
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_ntt_zetas_l5() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let z0 = ZETAS[32 + 4 * i];
        let z1 = ZETAS[32 + 4 * i + 1];
        let z2 = ZETAS[32 + 4 * i + 2];
        let z3 = ZETAS[32 + 4 * i + 3];
        // Layout after shuffle_i32x4::<0x88/0xDD>: [A0/A1, B0/B1, A2/A3, B2/B3]
        out[i] = Aligned16([
            z0, z0, z0, z0, z2, z2, z2, z2, z1, z1, z1, z1, z3, z3, z3, z3,
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_ntt_zetas_l6() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let b = 64 + 8 * i;
        out[i] = Aligned16([
            ZETAS[b],
            ZETAS[b],
            ZETAS[b + 1],
            ZETAS[b + 1],
            ZETAS[b + 4],
            ZETAS[b + 4],
            ZETAS[b + 5],
            ZETAS[b + 5],
            ZETAS[b + 2],
            ZETAS[b + 2],
            ZETAS[b + 3],
            ZETAS[b + 3],
            ZETAS[b + 6],
            ZETAS[b + 6],
            ZETAS[b + 7],
            ZETAS[b + 7],
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_ntt_zetas_l7() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let b = 128 + 16 * i;
        out[i] = Aligned16([
            ZETAS[b],
            ZETAS[b + 2],
            ZETAS[b + 1],
            ZETAS[b + 3],
            ZETAS[b + 8],
            ZETAS[b + 10],
            ZETAS[b + 9],
            ZETAS[b + 11],
            ZETAS[b + 4],
            ZETAS[b + 6],
            ZETAS[b + 5],
            ZETAS[b + 7],
            ZETAS[b + 12],
            ZETAS[b + 14],
            ZETAS[b + 13],
            ZETAS[b + 15],
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_intt_zetas_l0() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let b = 255 - 16 * i;
        out[i] = Aligned16([
            ZETAS[b],
            ZETAS[b - 2],
            ZETAS[b - 1],
            ZETAS[b - 3],
            ZETAS[b - 4],
            ZETAS[b - 6],
            ZETAS[b - 5],
            ZETAS[b - 7],
            ZETAS[b - 8],
            ZETAS[b - 10],
            ZETAS[b - 9],
            ZETAS[b - 11],
            ZETAS[b - 12],
            ZETAS[b - 14],
            ZETAS[b - 13],
            ZETAS[b - 15],
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_intt_zetas_l1() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let b = 127 - 8 * i;
        out[i] = Aligned16([
            ZETAS[b],
            ZETAS[b],
            ZETAS[b - 1],
            ZETAS[b - 1],
            ZETAS[b - 2],
            ZETAS[b - 2],
            ZETAS[b - 3],
            ZETAS[b - 3],
            ZETAS[b - 4],
            ZETAS[b - 4],
            ZETAS[b - 5],
            ZETAS[b - 5],
            ZETAS[b - 6],
            ZETAS[b - 6],
            ZETAS[b - 7],
            ZETAS[b - 7],
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_intt_zetas_l2() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let b = 63 - 4 * i;
        let z0 = ZETAS[b];
        let z1 = ZETAS[b - 1];
        let z2 = ZETAS[b - 2];
        let z3 = ZETAS[b - 3];
        out[i] = Aligned16([
            z0, z0, z0, z0, z1, z1, z1, z1, z2, z2, z2, z2, z3, z3, z3, z3,
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
const fn build_intt_zetas_l3() -> [Aligned16; 8] {
    let mut out = [const { Aligned16([0; 16]) }; 8];
    let mut i = 0;
    while i < 8 {
        let b = 31 - 2 * i;
        let za = ZETAS[b];
        let zb = ZETAS[b - 1];
        out[i] = Aligned16([
            za, za, za, za, zb, zb, zb, zb, za, za, za, za, zb, zb, zb, zb,
        ]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_L4: [Aligned16; 8] = build_ntt_zetas_l4();
#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_L5: [Aligned16; 8] = build_ntt_zetas_l5();
#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_L6: [Aligned16; 8] = build_ntt_zetas_l6();
#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_L7: [Aligned16; 8] = build_ntt_zetas_l7();

#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_QINV_L4: [Aligned16; 8] = mul_qinv_table(&NTT_ZETAS_L4);
#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_QINV_L5: [Aligned16; 8] = mul_qinv_table(&NTT_ZETAS_L5);
#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_QINV_L6: [Aligned16; 8] = mul_qinv_table(&NTT_ZETAS_L6);
#[cfg(target_arch = "x86_64")]
static NTT_ZETAS_QINV_L7: [Aligned16; 8] = mul_qinv_table(&NTT_ZETAS_L7);

#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_L0: [Aligned16; 8] = build_intt_zetas_l0();
#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_L1: [Aligned16; 8] = build_intt_zetas_l1();
#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_L2: [Aligned16; 8] = build_intt_zetas_l2();
#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_L3: [Aligned16; 8] = build_intt_zetas_l3();

#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_QINV_L0: [Aligned16; 8] = mul_qinv_table(&INTT_ZETAS_L0);
#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_QINV_L1: [Aligned16; 8] = mul_qinv_table(&INTT_ZETAS_L1);
#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_QINV_L2: [Aligned16; 8] = mul_qinv_table(&INTT_ZETAS_L2);
#[cfg(target_arch = "x86_64")]
static INTT_ZETAS_QINV_L3: [Aligned16; 8] = mul_qinv_table(&INTT_ZETAS_L3);

/// Forward NTT final unpermute indices (`VPERMT2D`) from `(new_lo7, new_hi7)` back to
/// canonical `(v[2i], v[2i+1])`.
#[cfg(target_arch = "x86_64")]
static NTT_UNPERM_A: Aligned16 =
    Aligned16([0, 16, 2, 18, 1, 17, 3, 19, 8, 24, 10, 26, 9, 25, 11, 27]);
#[cfg(target_arch = "x86_64")]
static NTT_UNPERM_B: Aligned16 =
    Aligned16([4, 20, 6, 22, 5, 21, 7, 23, 12, 28, 14, 30, 13, 29, 15, 31]);

/// Inverse NTT initial permute indices (`VPERMT2D`) from canonical `(v[2i], v[2i+1])`
/// into `(lo1, hi1)` ordered so Layer 1 (`len = 2`) uses `VPUNPCKLDQ`/`VPUNPCKHDQ`.
#[cfg(target_arch = "x86_64")]
static INTT_PERM_EVEN: Aligned16 =
    Aligned16([0, 4, 2, 6, 8, 12, 10, 14, 16, 20, 18, 22, 24, 28, 26, 30]);
#[cfg(target_arch = "x86_64")]
static INTT_PERM_ODD: Aligned16 =
    Aligned16([1, 5, 3, 7, 9, 13, 11, 15, 17, 21, 19, 23, 25, 29, 27, 31]);

/// `CoeffFromHalfByte` LUT for `eta = 2`: `b in 0..15 -> 2 - (b % 5)`.
#[cfg(target_arch = "x86_64")]
static ETA2_LUT_16: Aligned16 =
    Aligned16([2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 0]);

/// `VPERMD` indices to group 48 bytes (12 dwords) into four 128-bit lanes of 12 bytes each.
#[cfg(target_arch = "x86_64")]
static REJ_UNIFORM_DWORD_IDX: Aligned16 =
    Aligned16([0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0]);

/// `VPSHUFB` mask to unpack 12 bytes in each 128-bit lane into 4 × 24-bit little-endian `u32`s.
#[cfg(target_arch = "x86_64")]
static REJ_UNIFORM_BYTE_SHUF: Aligned64Bytes = Aligned64Bytes([
    0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF, // lane 0
    0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF, // lane 1
    0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF, // lane 2
    0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF, // lane 3
]);

/// `VPSHUFB` mask for 32-bit big-endian <-> little-endian byte swap across 512 bits.
#[cfg(target_arch = "x86_64")]
static BSWAP32_MASK_64: Aligned64Bytes = Aligned64Bytes([
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, // lane 0
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, // lane 1
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, // lane 2
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, // lane 3
]);

/// Mapping from transposed 16-address output slot `0..16` back to original SHA-256 SIMD lane.
#[cfg(target_arch = "x86_64")]
const TRANSPOSE16_SLOT_TO_LANE: [usize; 16] =
    [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15];

// ─── 1. 8-Lane AVX-512 Keccak-f[1600] ───────────────────────────────────────

/// 8-lane parallel Keccak-f[1600] over 25 ZMM registers.
///
/// Peak live registers: 25 state + 5 column parity (`c0..c4`) + 2 scratch = 32 ZMMs
/// (zero stack spills). Uses `VPTERNLOGQ` (`0x96` XOR3, `0xD2` Chi) and `VPROLQ`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline(never)]
pub unsafe fn keccak_f1600_x8(st: &mut [__m512i; 25]) {
    #[inline(always)]
    unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0x96>(a, b, c)
    }
    #[inline(always)]
    unsafe fn chi(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0xD2>(a, b, c)
    }
    #[inline(always)]
    unsafe fn rol<const R: i32>(x: __m512i) -> __m512i {
        _mm512_rol_epi64::<R>(x)
    }

    let mut a0 = st[0];
    let mut a1 = st[1];
    let mut a2 = st[2];
    let mut a3 = st[3];
    let mut a4 = st[4];
    let mut a5 = st[5];
    let mut a6 = st[6];
    let mut a7 = st[7];
    let mut a8 = st[8];
    let mut a9 = st[9];
    let mut a10 = st[10];
    let mut a11 = st[11];
    let mut a12 = st[12];
    let mut a13 = st[13];
    let mut a14 = st[14];
    let mut a15 = st[15];
    let mut a16 = st[16];
    let mut a17 = st[17];
    let mut a18 = st[18];
    let mut a19 = st[19];
    let mut a20 = st[20];
    let mut a21 = st[21];
    let mut a22 = st[22];
    let mut a23 = st[23];
    let mut a24 = st[24];

    for &rc in &KECCAK_RC {
        // ── Theta ──
        let c0 = xor3(xor3(a0, a5, a10), a15, a20);
        let c1 = xor3(xor3(a1, a6, a11), a16, a21);
        let c2 = xor3(xor3(a2, a7, a12), a17, a22);
        let c3 = xor3(xor3(a3, a8, a13), a18, a23);
        let c4 = xor3(xor3(a4, a9, a14), a19, a24);

        let d0 = _mm512_xor_si512(c4, rol::<1>(c1));
        a0 = _mm512_xor_si512(a0, d0);
        a5 = _mm512_xor_si512(a5, d0);
        a10 = _mm512_xor_si512(a10, d0);
        a15 = _mm512_xor_si512(a15, d0);
        a20 = _mm512_xor_si512(a20, d0);

        let d1 = _mm512_xor_si512(c0, rol::<1>(c2));
        a1 = _mm512_xor_si512(a1, d1);
        a6 = _mm512_xor_si512(a6, d1);
        a11 = _mm512_xor_si512(a11, d1);
        a16 = _mm512_xor_si512(a16, d1);
        a21 = _mm512_xor_si512(a21, d1);

        let d2 = _mm512_xor_si512(c1, rol::<1>(c3));
        a2 = _mm512_xor_si512(a2, d2);
        a7 = _mm512_xor_si512(a7, d2);
        a12 = _mm512_xor_si512(a12, d2);
        a17 = _mm512_xor_si512(a17, d2);
        a22 = _mm512_xor_si512(a22, d2);

        let d3 = _mm512_xor_si512(c2, rol::<1>(c4));
        a3 = _mm512_xor_si512(a3, d3);
        a8 = _mm512_xor_si512(a8, d3);
        a13 = _mm512_xor_si512(a13, d3);
        a18 = _mm512_xor_si512(a18, d3);
        a23 = _mm512_xor_si512(a23, d3);

        let d4 = _mm512_xor_si512(c3, rol::<1>(c0));
        a4 = _mm512_xor_si512(a4, d4);
        a9 = _mm512_xor_si512(a9, d4);
        a14 = _mm512_xor_si512(a14, d4);
        a19 = _mm512_xor_si512(a19, d4);
        a24 = _mm512_xor_si512(a24, d4);

        // ── Rho + Pi (in-place backward walk of the 24-cycle, 1 temp ZMM) ──
        let t = rol::<1>(a1);
        a1 = rol::<44>(a6);
        a6 = rol::<20>(a9);
        a9 = rol::<61>(a22);
        a22 = rol::<39>(a14);
        a14 = rol::<18>(a20);
        a20 = rol::<62>(a2);
        a2 = rol::<43>(a12);
        a12 = rol::<25>(a13);
        a13 = rol::<8>(a19);
        a19 = rol::<56>(a23);
        a23 = rol::<41>(a15);
        a15 = rol::<27>(a4);
        a4 = rol::<14>(a24);
        a24 = rol::<2>(a21);
        a21 = rol::<55>(a8);
        a8 = rol::<45>(a16);
        a16 = rol::<36>(a5);
        a5 = rol::<28>(a3);
        a3 = rol::<21>(a18);
        a18 = rol::<15>(a17);
        a17 = rol::<10>(a11);
        a11 = rol::<6>(a7);
        a7 = rol::<3>(a10);
        a10 = t;

        // ── Chi (in-place per row, 2 temp ZMMs) ──
        let b0 = a0;
        let b1 = a1;
        a0 = chi(b0, b1, a2);
        a1 = chi(b1, a2, a3);
        a2 = chi(a2, a3, a4);
        a3 = chi(a3, a4, b0);
        a4 = chi(a4, b0, b1);

        let b0 = a5;
        let b1 = a6;
        a5 = chi(b0, b1, a7);
        a6 = chi(b1, a7, a8);
        a7 = chi(a7, a8, a9);
        a8 = chi(a8, a9, b0);
        a9 = chi(a9, b0, b1);

        let b0 = a10;
        let b1 = a11;
        a10 = chi(b0, b1, a12);
        a11 = chi(b1, a12, a13);
        a12 = chi(a12, a13, a14);
        a13 = chi(a13, a14, b0);
        a14 = chi(a14, b0, b1);

        let b0 = a15;
        let b1 = a16;
        a15 = chi(b0, b1, a17);
        a16 = chi(b1, a17, a18);
        a17 = chi(a17, a18, a19);
        a18 = chi(a18, a19, b0);
        a19 = chi(a19, b0, b1);

        let b0 = a20;
        let b1 = a21;
        a20 = chi(b0, b1, a22);
        a21 = chi(b1, a22, a23);
        a22 = chi(a22, a23, a24);
        a23 = chi(a23, a24, b0);
        a24 = chi(a24, b0, b1);

        // ── Iota ──
        a0 = _mm512_xor_si512(a0, _mm512_set1_epi64(rc as i64));
    }

    st[0] = a0;
    st[1] = a1;
    st[2] = a2;
    st[3] = a3;
    st[4] = a4;
    st[5] = a5;
    st[6] = a6;
    st[7] = a7;
    st[8] = a8;
    st[9] = a9;
    st[10] = a10;
    st[11] = a11;
    st[12] = a12;
    st[13] = a13;
    st[14] = a14;
    st[15] = a15;
    st[16] = a16;
    st[17] = a17;
    st[18] = a18;
    st[19] = a19;
    st[20] = a20;
    st[21] = a21;
    st[22] = a22;
    st[23] = a23;
    st[24] = a24;
}

// ─── 2. 16×i32 Register-Resident AVX-512 Montgomery, NTT, INTT, MAC ─────────

/// 16-wide Montgomery multiplication `a * b * 2^{-32} mod Q` when `b[2i] == b[2i+1]`
/// and `b_qinv = b.wrapping_mul(QINV)` is precomputed.
///
/// Computing `t = mullo(a, b_qinv)` breaks the serial `p -> t` dependency chain
/// and avoids 64-bit masking overhead (11 instructions, 100% SIMD width).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mont_mul_16_bcast_qinv(
    a: __m512i,
    b: __m512i,
    b_qinv: __m512i,
    q: __m512i,
) -> __m512i {
    let a_odd = _mm512_srli_epi64(a, 32);
    let p_even = _mm512_mul_epi32(a, b);
    let p_odd = _mm512_mul_epi32(a_odd, b);
    let t = _mm512_mullo_epi32(a, b_qinv);
    let t_odd = _mm512_srli_epi64(t, 32);
    let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t, q));
    let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, q));
    _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(r_even, 32), r_odd)
}

/// General 16-wide Montgomery multiplication `a * b * 2^{-32} mod Q` with
/// precomputed `b_qinv = b.wrapping_mul(QINV)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mont_mul_16_qinv(
    a: __m512i,
    b: __m512i,
    b_qinv: __m512i,
    q: __m512i,
) -> __m512i {
    let a_odd = _mm512_srli_epi64(a, 32);
    let b_odd = _mm512_srli_epi64(b, 32);
    let p_even = _mm512_mul_epi32(a, b);
    let p_odd = _mm512_mul_epi32(a_odd, b_odd);
    let t = _mm512_mullo_epi32(a, b_qinv);
    let t_odd = _mm512_srli_epi64(t, 32);
    let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t, q));
    let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, q));
    _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(r_even, 32), r_odd)
}

/// 16-wide signed centered reduction `a - ((a + 2^22) >> 23) * Q`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn reduce32_16(a: __m512i, q: __m512i) -> __m512i {
    let c22 = _mm512_set1_epi32(1 << 22);
    let t = _mm512_srai_epi32(_mm512_add_epi32(a, c22), 23);
    _mm512_sub_epi32(a, _mm512_mullo_epi32(t, q))
}

/// FIPS 204 Algorithm 41: forward NTT (Cooley-Tukey) completely register-resident
/// in 16 ZMM registers (`v0..v15`) with zero stack spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline(never)]
pub unsafe fn ntt_avx512(poly: &mut [i32; N]) {
    let q = _mm512_set1_epi32(Q);
    let ptr = poly.as_mut_ptr() as *mut __m512i;

    let mut v0 = _mm512_loadu_si512(ptr.add(0));
    let mut v1 = _mm512_loadu_si512(ptr.add(1));
    let mut v2 = _mm512_loadu_si512(ptr.add(2));
    let mut v3 = _mm512_loadu_si512(ptr.add(3));
    let mut v4 = _mm512_loadu_si512(ptr.add(4));
    let mut v5 = _mm512_loadu_si512(ptr.add(5));
    let mut v6 = _mm512_loadu_si512(ptr.add(6));
    let mut v7 = _mm512_loadu_si512(ptr.add(7));
    let mut v8 = _mm512_loadu_si512(ptr.add(8));
    let mut v9 = _mm512_loadu_si512(ptr.add(9));
    let mut v10 = _mm512_loadu_si512(ptr.add(10));
    let mut v11 = _mm512_loadu_si512(ptr.add(11));
    let mut v12 = _mm512_loadu_si512(ptr.add(12));
    let mut v13 = _mm512_loadu_si512(ptr.add(13));
    let mut v14 = _mm512_loadu_si512(ptr.add(14));
    let mut v15 = _mm512_loadu_si512(ptr.add(15));

    macro_rules! ct_bf {
        ($a:ident, $b:ident, $z:expr, $zq:expr) => {{
            let t = mont_mul_16_bcast_qinv($b, $z, $zq, q);
            $b = _mm512_sub_epi32($a, t);
            $a = _mm512_add_epi32($a, t);
        }};
    }

    // Layer 0 (len = 128): k = 1
    {
        let z = _mm512_set1_epi32(ZETAS[1]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[1]);
        ct_bf!(v0, v8, z, zq);
        ct_bf!(v1, v9, z, zq);
        ct_bf!(v2, v10, z, zq);
        ct_bf!(v3, v11, z, zq);
        ct_bf!(v4, v12, z, zq);
        ct_bf!(v5, v13, z, zq);
        ct_bf!(v6, v14, z, zq);
        ct_bf!(v7, v15, z, zq);
    }

    // Layer 1 (len = 64): k = 2, 3
    {
        let z = _mm512_set1_epi32(ZETAS[2]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[2]);
        ct_bf!(v0, v4, z, zq);
        ct_bf!(v1, v5, z, zq);
        ct_bf!(v2, v6, z, zq);
        ct_bf!(v3, v7, z, zq);

        let z = _mm512_set1_epi32(ZETAS[3]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[3]);
        ct_bf!(v8, v12, z, zq);
        ct_bf!(v9, v13, z, zq);
        ct_bf!(v10, v14, z, zq);
        ct_bf!(v11, v15, z, zq);
    }

    // Layer 2 (len = 32): k = 4..7
    {
        let z = _mm512_set1_epi32(ZETAS[4]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[4]);
        ct_bf!(v0, v2, z, zq);
        ct_bf!(v1, v3, z, zq);

        let z = _mm512_set1_epi32(ZETAS[5]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[5]);
        ct_bf!(v4, v6, z, zq);
        ct_bf!(v5, v7, z, zq);

        let z = _mm512_set1_epi32(ZETAS[6]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[6]);
        ct_bf!(v8, v10, z, zq);
        ct_bf!(v9, v11, z, zq);

        let z = _mm512_set1_epi32(ZETAS[7]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[7]);
        ct_bf!(v12, v14, z, zq);
        ct_bf!(v13, v15, z, zq);
    }

    // Layer 3 (len = 16): k = 8..15
    ct_bf!(v0, v1, _mm512_set1_epi32(ZETAS[8]), _mm512_set1_epi32(ZETAS_QINV[8]));
    ct_bf!(v2, v3, _mm512_set1_epi32(ZETAS[9]), _mm512_set1_epi32(ZETAS_QINV[9]));
    ct_bf!(v4, v5, _mm512_set1_epi32(ZETAS[10]), _mm512_set1_epi32(ZETAS_QINV[10]));
    ct_bf!(v6, v7, _mm512_set1_epi32(ZETAS[11]), _mm512_set1_epi32(ZETAS_QINV[11]));
    ct_bf!(v8, v9, _mm512_set1_epi32(ZETAS[12]), _mm512_set1_epi32(ZETAS_QINV[12]));
    ct_bf!(v10, v11, _mm512_set1_epi32(ZETAS[13]), _mm512_set1_epi32(ZETAS_QINV[13]));
    ct_bf!(v12, v13, _mm512_set1_epi32(ZETAS[14]), _mm512_set1_epi32(ZETAS_QINV[14]));
    ct_bf!(v14, v15, _mm512_set1_epi32(ZETAS[15]), _mm512_set1_epi32(ZETAS_QINV[15]));

    // Layers 4..7 (len = 8, 4, 2, 1): fused pair butterflies, storing each pair as it finishes
    // so register pressure never exceeds 24 ZMMs.
    let unperm_a = _mm512_load_si512(NTT_UNPERM_A.0.as_ptr() as *const __m512i);
    let unperm_b = _mm512_load_si512(NTT_UNPERM_B.0.as_ptr() as *const __m512i);

    macro_rules! ntt_tail_pair {
        ($va:ident, $vb:ident, $idx:expr) => {{
            let lo4 = _mm512_shuffle_i64x2::<0x44>($va, $vb);
            let hi4 = _mm512_shuffle_i64x2::<0xEE>($va, $vb);
            let z4 = _mm512_load_si512(NTT_ZETAS_L4[$idx].0.as_ptr() as *const __m512i);
            let zq4 = _mm512_load_si512(NTT_ZETAS_QINV_L4[$idx].0.as_ptr() as *const __m512i);
            let t4 = mont_mul_16_bcast_qinv(hi4, z4, zq4, q);
            let nlo4 = _mm512_add_epi32(lo4, t4);
            let nhi4 = _mm512_sub_epi32(lo4, t4);

            let lo5 = _mm512_shuffle_i32x4::<0x88>(nlo4, nhi4);
            let hi5 = _mm512_shuffle_i32x4::<0xDD>(nlo4, nhi4);
            let z5 = _mm512_load_si512(NTT_ZETAS_L5[$idx].0.as_ptr() as *const __m512i);
            let zq5 = _mm512_load_si512(NTT_ZETAS_QINV_L5[$idx].0.as_ptr() as *const __m512i);
            let t5 = mont_mul_16_bcast_qinv(hi5, z5, zq5, q);
            let nlo5 = _mm512_add_epi32(lo5, t5);
            let nhi5 = _mm512_sub_epi32(lo5, t5);

            let lo6 = _mm512_unpacklo_epi64(nlo5, nhi5);
            let hi6 = _mm512_unpackhi_epi64(nlo5, nhi5);
            let z6 = _mm512_load_si512(NTT_ZETAS_L6[$idx].0.as_ptr() as *const __m512i);
            let zq6 = _mm512_load_si512(NTT_ZETAS_QINV_L6[$idx].0.as_ptr() as *const __m512i);
            let t6 = mont_mul_16_bcast_qinv(hi6, z6, zq6, q);
            let nlo6 = _mm512_add_epi32(lo6, t6);
            let nhi6 = _mm512_sub_epi32(lo6, t6);

            let lo7 = _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(
                _mm512_castsi512_ps(nlo6),
                _mm512_castsi512_ps(nhi6),
            ));
            let hi7 = _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(
                _mm512_castsi512_ps(nlo6),
                _mm512_castsi512_ps(nhi6),
            ));
            let z7 = _mm512_load_si512(NTT_ZETAS_L7[$idx].0.as_ptr() as *const __m512i);
            let zq7 = _mm512_load_si512(NTT_ZETAS_QINV_L7[$idx].0.as_ptr() as *const __m512i);
            let t7 = mont_mul_16_qinv(hi7, z7, zq7, q);
            let nlo7 = _mm512_add_epi32(lo7, t7);
            let nhi7 = _mm512_sub_epi32(lo7, t7);

            _mm512_storeu_si512(
                ptr.add(2 * $idx),
                _mm512_permutex2var_epi32(nlo7, unperm_a, nhi7),
            );
            _mm512_storeu_si512(
                ptr.add(2 * $idx + 1),
                _mm512_permutex2var_epi32(nlo7, unperm_b, nhi7),
            );
        }};
    }

    ntt_tail_pair!(v0, v1, 0);
    ntt_tail_pair!(v2, v3, 1);
    ntt_tail_pair!(v4, v5, 2);
    ntt_tail_pair!(v6, v7, 3);
    ntt_tail_pair!(v8, v9, 4);
    ntt_tail_pair!(v10, v11, 5);
    ntt_tail_pair!(v12, v13, 6);
    ntt_tail_pair!(v14, v15, 7);
}

/// FIPS 204 Algorithm 42: inverse NTT (Gentleman-Sande) completely register-resident
/// in 16 ZMM registers (`v0..v15`) with zero stack spills, fused with final scaling
/// by `scale` (`F_INTT_FROM_PW = 41978` for pointwise-product domain, or
/// `F_INTT_PLAIN` for plain round-trip).
///
/// Requires `|poly[i]| <= 0.51 * Q` on input; outputs `|poly[i]| < 0.51 * Q`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline(never)]
pub unsafe fn intt_avx512_scaled(poly: &mut [i32; N], scale: i32) {
    let q = _mm512_set1_epi32(Q);
    let ptr = poly.as_mut_ptr() as *mut __m512i;

    let perm_even = _mm512_load_si512(INTT_PERM_EVEN.0.as_ptr() as *const __m512i);
    let perm_odd = _mm512_load_si512(INTT_PERM_ODD.0.as_ptr() as *const __m512i);

    // Layers 0..3 (len = 1, 2, 4, 8): load and process each pair directly into v0..v15.
    macro_rules! intt_head_pair {
        ($idx:expr) => {{
            let a = _mm512_loadu_si512(ptr.add(2 * $idx));
            let b = _mm512_loadu_si512(ptr.add(2 * $idx + 1));

            let lo1 = _mm512_permutex2var_epi32(a, perm_even, b);
            let hi1 = _mm512_permutex2var_epi32(a, perm_odd, b);
            let z1 = _mm512_load_si512(INTT_ZETAS_L0[$idx].0.as_ptr() as *const __m512i);
            let zq1 = _mm512_load_si512(INTT_ZETAS_QINV_L0[$idx].0.as_ptr() as *const __m512i);
            let sum1 = _mm512_add_epi32(lo1, hi1);
            let dif1 = mont_mul_16_qinv(_mm512_sub_epi32(hi1, lo1), z1, zq1, q);

            let lo2 = _mm512_unpacklo_epi32(sum1, dif1);
            let hi2 = _mm512_unpackhi_epi32(sum1, dif1);
            let z2 = _mm512_load_si512(INTT_ZETAS_L1[$idx].0.as_ptr() as *const __m512i);
            let zq2 = _mm512_load_si512(INTT_ZETAS_QINV_L1[$idx].0.as_ptr() as *const __m512i);
            let sum2 = _mm512_add_epi32(lo2, hi2);
            let dif2 = mont_mul_16_bcast_qinv(_mm512_sub_epi32(hi2, lo2), z2, zq2, q);

            let lo3 = _mm512_unpacklo_epi64(sum2, dif2);
            let hi3 = _mm512_unpackhi_epi64(sum2, dif2);
            let z3 = _mm512_load_si512(INTT_ZETAS_L2[$idx].0.as_ptr() as *const __m512i);
            let zq3 = _mm512_load_si512(INTT_ZETAS_QINV_L2[$idx].0.as_ptr() as *const __m512i);
            let sum3 = _mm512_add_epi32(lo3, hi3);
            let dif3 = mont_mul_16_bcast_qinv(_mm512_sub_epi32(hi3, lo3), z3, zq3, q);

            let lo4 = _mm512_shuffle_i32x4::<0x88>(sum3, dif3);
            let hi4 = _mm512_shuffle_i32x4::<0xDD>(sum3, dif3);
            let z4 = _mm512_load_si512(INTT_ZETAS_L3[$idx].0.as_ptr() as *const __m512i);
            let zq4 = _mm512_load_si512(INTT_ZETAS_QINV_L3[$idx].0.as_ptr() as *const __m512i);
            let sum4 = _mm512_add_epi32(lo4, hi4);
            let dif4 = mont_mul_16_bcast_qinv(_mm512_sub_epi32(hi4, lo4), z4, zq4, q);

            (
                _mm512_shuffle_i32x4::<0x88>(sum4, dif4),
                _mm512_shuffle_i32x4::<0xDD>(sum4, dif4),
            )
        }};
    }

    let (mut v0, mut v1) = intt_head_pair!(0);
    let (mut v2, mut v3) = intt_head_pair!(1);
    let (mut v4, mut v5) = intt_head_pair!(2);
    let (mut v6, mut v7) = intt_head_pair!(3);
    let (mut v8, mut v9) = intt_head_pair!(4);
    let (mut v10, mut v11) = intt_head_pair!(5);
    let (mut v12, mut v13) = intt_head_pair!(6);
    let (mut v14, mut v15) = intt_head_pair!(7);

    macro_rules! gs_bf {
        ($a:ident, $b:ident, $z:expr, $zq:expr) => {{
            let t = $a;
            $a = _mm512_add_epi32(t, $b);
            $b = mont_mul_16_bcast_qinv(_mm512_sub_epi32($b, t), $z, $zq, q);
        }};
    }

    // Layer 4 (len = 16): k = 15 down to 8
    gs_bf!(v0, v1, _mm512_set1_epi32(ZETAS[15]), _mm512_set1_epi32(ZETAS_QINV[15]));
    gs_bf!(v2, v3, _mm512_set1_epi32(ZETAS[14]), _mm512_set1_epi32(ZETAS_QINV[14]));
    gs_bf!(v4, v5, _mm512_set1_epi32(ZETAS[13]), _mm512_set1_epi32(ZETAS_QINV[13]));
    gs_bf!(v6, v7, _mm512_set1_epi32(ZETAS[12]), _mm512_set1_epi32(ZETAS_QINV[12]));
    gs_bf!(v8, v9, _mm512_set1_epi32(ZETAS[11]), _mm512_set1_epi32(ZETAS_QINV[11]));
    gs_bf!(v10, v11, _mm512_set1_epi32(ZETAS[10]), _mm512_set1_epi32(ZETAS_QINV[10]));
    gs_bf!(v12, v13, _mm512_set1_epi32(ZETAS[9]), _mm512_set1_epi32(ZETAS_QINV[9]));
    gs_bf!(v14, v15, _mm512_set1_epi32(ZETAS[8]), _mm512_set1_epi32(ZETAS_QINV[8]));

    // Layer 5 (len = 32): k = 7 down to 4
    {
        let z = _mm512_set1_epi32(ZETAS[7]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[7]);
        gs_bf!(v0, v2, z, zq);
        gs_bf!(v1, v3, z, zq);

        let z = _mm512_set1_epi32(ZETAS[6]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[6]);
        gs_bf!(v4, v6, z, zq);
        gs_bf!(v5, v7, z, zq);

        let z = _mm512_set1_epi32(ZETAS[5]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[5]);
        gs_bf!(v8, v10, z, zq);
        gs_bf!(v9, v11, z, zq);

        let z = _mm512_set1_epi32(ZETAS[4]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[4]);
        gs_bf!(v12, v14, z, zq);
        gs_bf!(v13, v15, z, zq);
    }

    // Layer 6 (len = 64): k = 3, 2
    {
        let z = _mm512_set1_epi32(ZETAS[3]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[3]);
        gs_bf!(v0, v4, z, zq);
        gs_bf!(v1, v5, z, zq);
        gs_bf!(v2, v6, z, zq);
        gs_bf!(v3, v7, z, zq);

        let z = _mm512_set1_epi32(ZETAS[2]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[2]);
        gs_bf!(v8, v12, z, zq);
        gs_bf!(v9, v13, z, zq);
        gs_bf!(v10, v14, z, zq);
        gs_bf!(v11, v15, z, zq);
    }

    // Layer 7 (len = 128): k = 1, fused with final scaling by `scale` and direct store
    {
        let z = _mm512_set1_epi32(ZETAS[1]);
        let zq = _mm512_set1_epi32(ZETAS_QINV[1]);
        let f = _mm512_set1_epi32(scale);
        let fq = _mm512_set1_epi32(scale.wrapping_mul(QINV));

        macro_rules! final_pair {
            ($a:ident, $b:ident, $j:expr) => {{
                let t = $a;
                let s = _mm512_add_epi32(t, $b);
                let d = mont_mul_16_bcast_qinv(_mm512_sub_epi32($b, t), z, zq, q);
                _mm512_storeu_si512(ptr.add($j), mont_mul_16_bcast_qinv(s, f, fq, q));
                _mm512_storeu_si512(ptr.add($j + 8), mont_mul_16_bcast_qinv(d, f, fq, q));
            }};
        }

        final_pair!(v0, v8, 0);
        final_pair!(v1, v9, 1);
        final_pair!(v2, v10, 2);
        final_pair!(v3, v11, 3);
        final_pair!(v4, v12, 4);
        final_pair!(v5, v13, 5);
        final_pair!(v6, v14, 6);
        final_pair!(v7, v15, 7);
    }
}

/// Inverse NTT from pointwise-product domain (`scale = F_INTT_FROM_PW = 41978`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub unsafe fn intt_avx512(poly: &mut [i32; N]) {
    intt_avx512_scaled(poly, F_INTT_FROM_PW);
}

/// Vectorized pointwise 4-way dot product `out = reduce32(sum_{s=0..4} a_row[s] * s1_hat[s])`
/// using precomputed `s1_hat_qinv[s] = s1_hat[s] * QINV`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn pointwise_mac4_reduce(
    a_row: &[[i32; N + 16]; L],
    s1_hat: &[[i32; N]; L],
    s1_hat_qinv: &[[i32; N]; L],
    out: &mut [i32; N],
) {
    let q = _mm512_set1_epi32(Q);
    let out_ptr = out.as_mut_ptr() as *mut __m512i;

    for r in 0..16 {
        let off = r * 16;
        let mut acc = mont_mul_16_qinv(
            _mm512_loadu_si512(a_row[0].as_ptr().add(off) as *const __m512i),
            _mm512_loadu_si512(s1_hat[0].as_ptr().add(off) as *const __m512i),
            _mm512_loadu_si512(s1_hat_qinv[0].as_ptr().add(off) as *const __m512i),
            q,
        );
        for s in 1..L {
            let p = mont_mul_16_qinv(
                _mm512_loadu_si512(a_row[s].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(s1_hat[s].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(s1_hat_qinv[s].as_ptr().add(off) as *const __m512i),
                q,
            );
            acc = _mm512_add_epi32(acc, p);
        }
        _mm512_storeu_si512(out_ptr.add(r), reduce32_16(acc, q));
    }
}

// ─── 3. Vectorized Rejection Sampling (`VPCOMPRESSD`) & Power2Round Pack ────

/// Vectorized `RejNTTPoly` (FIPS 204 Algorithm 30) over one 168-byte SHAKE128 block.
///
/// `block_bytes` MUST be at least 208 bytes long (168 valid bytes + 40 bytes readable padding).
/// `out` MUST have 16 extra padding elements (`N + 16 = 272`) for unclipped `VPCOMPRESSD`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn rej_uniform_avx512(
    block_bytes: *const u8,
    out: &mut [i32; N + 16],
    cnt: &mut usize,
) {
    let idx_dwords = _mm512_load_si512(REJ_UNIFORM_DWORD_IDX.0.as_ptr() as *const __m512i);
    let shuf_bytes = _mm512_load_si512(REJ_UNIFORM_BYTE_SHUF.0.as_ptr() as *const __m512i);
    let mask23 = _mm512_set1_epi32(0x7F_FFFF);
    let q_vec = _mm512_set1_epi32(Q);

    let mut c = *cnt;
    let dst = out.as_mut_ptr();

    // 3 full chunks of 48 bytes (16 × 24-bit candidates each)
    for chunk in 0..3 {
        if c >= N {
            break;
        }
        let raw = _mm512_loadu_si512(block_bytes.add(chunk * 48) as *const __m512i);
        let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
        let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
        let m = _mm512_cmplt_epu32_mask(vals, q_vec);
        _mm512_mask_compressstoreu_epi32(dst.add(c), m, vals);
        c += m.count_ones() as usize;
    }

    // 4th chunk: remaining 24 bytes (8 × 24-bit candidates at offset 144)
    if c < N {
        let raw = _mm512_loadu_si512(block_bytes.add(144) as *const __m512i);
        let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
        let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
        let m = _mm512_cmplt_epu32_mask(vals, q_vec) & 0x00FF;
        _mm512_mask_compressstoreu_epi32(dst.add(c), m, vals);
        c += m.count_ones() as usize;
    }

    *cnt = c;
}

/// Vectorized `RejBoundedPoly` (`eta = 2`) over 17 `u64` words (136-byte SHAKE256 rate).
/// Uses `VPERMD` LUT + `VPCOMPRESSD` (zero branch mispredictions).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn rej_eta2_avx512(
    lane_words: &[[u64; 8]; 17],
    lane: usize,
    out: &mut [i32; N + 16],
    cnt: &mut usize,
) {
    let m0f = _mm_set1_epi8(0x0F);
    let v15 = _mm512_set1_epi32(15);
    let lut = _mm512_load_si512(ETA2_LUT_16.0.as_ptr() as *const __m512i);

    let mut c = *cnt;
    let dst = out.as_mut_ptr();

    for w in 0..17 {
        if c >= N {
            break;
        }
        let v = _mm_cvtsi64_si128(lane_words[w][lane] as i64);
        let lo = _mm_and_si128(v, m0f);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
        let nib16 = _mm_unpacklo_epi8(lo, hi);
        let nib = _mm512_cvtepu8_epi32(nib16);
        let m = _mm512_cmplt_epu32_mask(nib, v15);
        let vals = _mm512_permutexvar_epi32(nib, lut);
        _mm512_mask_compressstoreu_epi32(dst.add(c), m, vals);
        c += m.count_ones() as usize;
    }

    *cnt = c;
}

/// Compute `t1 = Power2Round_hi(caddq(t + s2))` in AVX-512 and pack 256 × 10-bit
/// coefficients into 320 bytes (`SimpleBitPack(t1, 10)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn add_s2_round_pack_t1_avx512(
    t: &[i32; N],
    s2: &[i32; N + 16],
    out: &mut [u8; 320],
) {
    let zero = _mm512_setzero_si512();
    let q = _mm512_set1_epi32(Q);
    let c4095 = _mm512_set1_epi32(4095);
    let mut tmp = [0u16; 16];

    for blk in 0..16 {
        let off = blk * 16;
        let tv = _mm512_loadu_si512(t.as_ptr().add(off) as *const __m512i);
        let sv = _mm512_loadu_si512(s2.as_ptr().add(off) as *const __m512i);
        let sum = _mm512_add_epi32(tv, sv);
        let neg = _mm512_cmplt_epi32_mask(sum, zero);
        let r = _mm512_mask_add_epi32(sum, neg, sum, q);
        let t1 = _mm512_srli_epi32(_mm512_add_epi32(r, c4095), 13);
        let t1_16 = _mm512_cvtepi32_epi16(t1);
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, t1_16);

        // Pack 4 groups of 4 × 10-bit values into 20 bytes
        let out_base = blk * 20;
        for g in 0..4 {
            let c0 = tmp[4 * g] as u32;
            let c1 = tmp[4 * g + 1] as u32;
            let c2 = tmp[4 * g + 2] as u32;
            let c3 = tmp[4 * g + 3] as u32;
            let o = out_base + 5 * g;
            out[o] = c0 as u8;
            out[o + 1] = ((c0 >> 8) | (c1 << 2)) as u8;
            out[o + 2] = ((c1 >> 6) | (c2 << 4)) as u8;
            out[o + 3] = ((c2 >> 4) | (c3 << 6)) as u8;
            out[o + 4] = (c3 >> 2) as u8;
        }
    }
}

// ─── 4. 8-Lane ML-DSA-44 Public Key Generation ──────────────────────────────

/// Expand all 8 secret polynomials (`s1[0..4]` in indices `0..4`, `s2[0..4]` in `4..8`)
/// for one key simultaneously using 8-lane Keccak-f[1600].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn expand_s_x8(rho_prime: &[u64; 8], polys: &mut [[i32; N + 16]; 8]) {
    let mut st = [_mm512_setzero_si512(); 25];
    for w in 0..8 {
        st[w] = _mm512_set1_epi64(rho_prime[w] as i64);
    }
    let nonces: [u64; 8] = [
        0x001F_0000,
        0x001F_0001,
        0x001F_0002,
        0x001F_0003,
        0x001F_0004,
        0x001F_0005,
        0x001F_0006,
        0x001F_0007,
    ];
    st[8] = _mm512_loadu_si512(nonces.as_ptr() as *const __m512i);
    st[16] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let mut counts = [0usize; 8];
    let mut raw = [[0u64; 8]; 17];

    loop {
        keccak_f1600_x8(&mut st);
        for w in 0..17 {
            _mm512_storeu_si512(raw[w].as_mut_ptr() as *mut __m512i, st[w]);
        }
        let mut all_done = true;
        for lane in 0..8 {
            if counts[lane] < N {
                rej_eta2_avx512(&raw, lane, &mut polys[lane], &mut counts[lane]);
                if counts[lane] < N {
                    all_done = false;
                }
            }
        }
        if all_done {
            break;
        }
    }
}

/// Expand 2 rows (8 entries) of `A_hat` starting at `row_base` (`0` or `2`)
/// simultaneously using 8-lane Keccak-f[1600] + `VPCOMPRESSD` rejection sampling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn expand_a_2rows_x8(
    rho: &[u64; 4],
    row_base: u64,
    a_polys: &mut [[i32; N + 16]; 8],
) {
    let mut st = [_mm512_setzero_si512(); 25];
    for w in 0..4 {
        st[w] = _mm512_set1_epi64(rho[w] as i64);
    }
    let r0 = row_base << 8;
    let r1 = (row_base + 1) << 8;
    let lane4: [u64; 8] = [
        0x001F_0000 | r0,
        0x001F_0001 | r0,
        0x001F_0002 | r0,
        0x001F_0003 | r0,
        0x001F_0000 | r1,
        0x001F_0001 | r1,
        0x001F_0002 | r1,
        0x001F_0003 | r1,
    ];
    st[4] = _mm512_loadu_si512(lane4.as_ptr() as *const __m512i);
    st[20] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let mut counts = [0usize; 8];
    let mut raw = [[0u64; 8]; 21];
    // 26 u64s = 208 bytes so 64-byte load at offset 144 is always in-bounds.
    let mut lane_blk = [0u64; 26];

    loop {
        keccak_f1600_x8(&mut st);
        for w in 0..21 {
            _mm512_storeu_si512(raw[w].as_mut_ptr() as *mut __m512i, st[w]);
        }
        let mut all_done = true;
        for lane in 0..8 {
            if counts[lane] < N {
                for w in 0..21 {
                    lane_blk[w] = raw[w][lane];
                }
                rej_uniform_avx512(
                    lane_blk.as_ptr() as *const u8,
                    &mut a_polys[lane],
                    &mut counts[lane],
                );
                if counts[lane] < N {
                    all_done = false;
                }
            }
        }
        if all_done {
            break;
        }
    }
}

/// Generate 8 complete 1,312-byte FIPS 204 ML-DSA-44 public keys in parallel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn keygen_pk_8x(seeds: &[[u8; 32]; 8]) -> [[u8; PK_BYTES]; 8] {
    // Step 1: H(ξ || 4 || 4, 128) for all 8 seeds in ONE 8-lane Keccak-f[1600].
    let mut st = [_mm512_setzero_si512(); 25];
    let mut word_buf = [0u64; 8];
    for w in 0..4 {
        for k in 0..8 {
            word_buf[k] = u64::from_le_bytes(seeds[k][8 * w..8 * w + 8].try_into().unwrap());
        }
        st[w] = _mm512_loadu_si512(word_buf.as_ptr() as *const __m512i);
    }
    st[4] = _mm512_set1_epi64(0x001F_0404u64 as i64);
    st[16] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);
    keccak_f1600_x8(&mut st);

    let mut rhos = [[0u64; 4]; 8];
    let mut rho_primes = [[0u64; 8]; 8];
    for w in 0..4 {
        _mm512_storeu_si512(word_buf.as_mut_ptr() as *mut __m512i, st[w]);
        for k in 0..8 {
            rhos[k][w] = word_buf[k];
        }
    }
    for w in 0..8 {
        _mm512_storeu_si512(word_buf.as_mut_ptr() as *mut __m512i, st[4 + w]);
        for k in 0..8 {
            rho_primes[k][w] = word_buf[k];
        }
    }

    let qinv_v = _mm512_set1_epi32(QINV);
    let mut pks = [[0u8; PK_BYTES]; 8];
    let mut s_polys = [[0i32; N + 16]; 8];
    let mut s1_hat = [[0i32; N]; L];
    let mut s1_hat_qinv = [[0i32; N]; L];
    let mut a_2rows = [[0i32; N + 16]; 8];
    let mut t_row = [0i32; N];

    for key in 0..8 {
        // Write ρ into pk[0..32]
        for w in 0..4 {
            pks[key][8 * w..8 * w + 8].copy_from_slice(&rhos[key][w].to_le_bytes());
        }

        // ExpandS(ρ') -> all 8 secret polys (s1[0..4] + s2[0..4]) simultaneously
        expand_s_x8(&rho_primes[key], &mut s_polys);

        // Forward NTT of s1[0..4] + precompute s1_hat * QINV once for all 4 rows of A
        for j in 0..L {
            s1_hat[j].copy_from_slice(&s_polys[j][..N]);
            ntt_avx512(&mut s1_hat[j]);
            let src = s1_hat[j].as_ptr() as *const __m512i;
            let dst = s1_hat_qinv[j].as_mut_ptr() as *mut __m512i;
            for r in 0..16 {
                let x = _mm512_loadu_si512(src.add(r));
                _mm512_storeu_si512(dst.add(r), _mm512_mullo_epi32(x, qinv_v));
            }
        }

        // ExpandA in 2 batches of 2 rows (8 entries each)
        for batch in 0..2 {
            let row_base = batch * 2;
            expand_a_2rows_x8(&rhos[key], row_base as u64, &mut a_2rows);

            for local_r in 0..2 {
                let row = row_base + local_r;
                let a_slice: &[[i32; N + 16]; L] = (&a_2rows[local_r * L..(local_r + 1) * L])
                    .try_into()
                    .unwrap();
                pointwise_mac4_reduce(a_slice, &s1_hat, &s1_hat_qinv, &mut t_row);
                intt_avx512(&mut t_row);

                let dst: &mut [u8; 320] = (&mut pks[key][32 + row * 320..32 + (row + 1) * 320])
                    .try_into()
                    .unwrap();
                add_s2_round_pack_t1_avx512(&t_row, &s_polys[L + row], dst);
            }
        }
    }

    pks
}

// ─── 5. 8-Way AVX-512VL SHA-256 for Parallel `pk_hash` ──────────────────────

/// 8×8 `u32` transpose in `__m256i` (symmetric: its own inverse).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn transpose_8x8_u32(r: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);

    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// 8-way AVX-512VL SHA-256 block compression (`VPTERNLOGD` + `VPRORD`, zero spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn sha256_compress_8way(state: &mut [__m256i; 8], w: &mut [__m256i; 16]) {
    #[inline(always)]
    unsafe fn ror<const N: i32>(x: __m256i) -> __m256i {
        _mm256_ror_epi32::<N>(x)
    }
    #[inline(always)]
    unsafe fn xor3(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        _mm256_ternarylogic_epi32::<0x96>(a, b, c)
    }
    #[inline(always)]
    unsafe fn ch(e: __m256i, f: __m256i, g: __m256i) -> __m256i {
        _mm256_ternarylogic_epi32::<0xCA>(e, f, g)
    }
    #[inline(always)]
    unsafe fn maj(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        _mm256_ternarylogic_epi32::<0xE8>(a, b, c)
    }

    macro_rules! round8 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $r:expr) => {{
            let wr = if $r < 16 {
                w[$r]
            } else {
                let w15 = w[($r - 15) & 15];
                let w2 = w[($r - 2) & 15];
                let s0 = xor3(ror::<7>(w15), ror::<18>(w15), _mm256_srli_epi32(w15, 3));
                let s1 = xor3(ror::<17>(w2), ror::<19>(w2), _mm256_srli_epi32(w2, 10));
                let nw = _mm256_add_epi32(
                    _mm256_add_epi32(w[$r & 15], s0),
                    _mm256_add_epi32(w[($r - 7) & 15], s1),
                );
                w[$r & 15] = nw;
                nw
            };
            let ep1 = xor3(ror::<6>($e), ror::<11>($e), ror::<25>($e));
            let t1 = _mm256_add_epi32(
                _mm256_add_epi32($h, ep1),
                _mm256_add_epi32(
                    ch($e, $f, $g),
                    _mm256_add_epi32(wr, _mm256_set1_epi32(SHA256_K[$r] as i32)),
                ),
            );
            let ep0 = xor3(ror::<2>($a), ror::<13>($a), ror::<22>($a));
            let t2 = _mm256_add_epi32(ep0, maj($a, $b, $c));
            $d = _mm256_add_epi32($d, t1);
            $h = _mm256_add_epi32(t1, t2);
        }};
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    for base in (0..64).step_by(8) {
        round8!(a, b, c, d, e, f, g, h, base);
        round8!(h, a, b, c, d, e, f, g, base + 1);
        round8!(g, h, a, b, c, d, e, f, base + 2);
        round8!(f, g, h, a, b, c, d, e, base + 3);
        round8!(e, f, g, h, a, b, c, d, base + 4);
        round8!(d, e, f, g, h, a, b, c, base + 5);
        round8!(c, d, e, f, g, h, a, b, base + 6);
        round8!(b, c, d, e, f, g, h, a, base + 7);
    }

    state[0] = _mm256_add_epi32(state[0], a);
    state[1] = _mm256_add_epi32(state[1], b);
    state[2] = _mm256_add_epi32(state[2], c);
    state[3] = _mm256_add_epi32(state[3], d);
    state[4] = _mm256_add_epi32(state[4], e);
    state[5] = _mm256_add_epi32(state[5], f);
    state[6] = _mm256_add_epi32(state[6], g);
    state[7] = _mm256_add_epi32(state[7], h);
}

/// Compute `pk_hash = SHA-256(pk)` for 8 × 1,312-byte public keys simultaneously
/// using 8-way AVX-512VL SHA-256 (21 blocks, 100% SIMD lane utilization).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn sha256_pk_hash_8x(pks: &[[u8; PK_BYTES]; 8]) -> [[u8; 32]; 8] {
    let bswap = _mm256_load_si256(BSWAP32_MASK_64.0.as_ptr() as *const __m256i);
    let mut state = [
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

    // 20 full 64-byte blocks (bytes 0..1280)
    for blk in 0..20 {
        let off = blk * 64;
        let lo = transpose_8x8_u32([
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[0].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[1].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[2].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[3].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[4].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[5].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[6].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[7].as_ptr().add(off) as *const __m256i),
                bswap,
            ),
        ]);
        let hi = transpose_8x8_u32([
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[0].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[1].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[2].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[3].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[4].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[5].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[6].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
            _mm256_shuffle_epi8(
                _mm256_loadu_si256(pks[7].as_ptr().add(off + 32) as *const __m256i),
                bswap,
            ),
        ]);
        w[0..8].copy_from_slice(&lo);
        w[8..16].copy_from_slice(&hi);
        sha256_compress_8way(&mut state, &mut w);
    }

    // Final block (block 20): last 32 bytes (1280..1312) || 0x80 || 0*23 || (1312*8 = 0x2900)
    let lo = transpose_8x8_u32([
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[0].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[1].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[2].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[3].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[4].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[5].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[6].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
        _mm256_shuffle_epi8(
            _mm256_loadu_si256(pks[7].as_ptr().add(1280) as *const __m256i),
            bswap,
        ),
    ]);
    w[0..8].copy_from_slice(&lo);
    let zero = _mm256_setzero_si256();
    w[8] = _mm256_set1_epi32(0x8000_0000u32 as i32);
    w[9] = zero;
    w[10] = zero;
    w[11] = zero;
    w[12] = zero;
    w[13] = zero;
    w[14] = zero;
    w[15] = _mm256_set1_epi32(0x0000_2900);
    sha256_compress_8way(&mut state, &mut w);

    // Transpose 8×8 state back to 8 × 32-byte big-endian digests
    let out_rows = transpose_8x8_u32(state);
    let mut out = [[0u8; 32]; 8];
    for k in 0..8 {
        let be = _mm256_shuffle_epi8(out_rows[k], bswap);
        _mm256_storeu_si256(out[k].as_mut_ptr() as *mut __m256i, be);
    }
    out
}

/// 8-lane AVX-512 ML-DSA-44 KeyGen -> 8 × `pk_hash = SHA-256(pk)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn keygen_pk_hash_8x(seeds: &[[u8; 32]; 8]) -> [[u8; 32]; 8] {
    let pks = keygen_pk_8x(seeds);
    sha256_pk_hash_8x(&pks)
}

// ─── 6. 16-Way AVX-512 Hoisted SHA-256 Typed-Signer Bump Sweep ──────────────

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn sha256_sig0_scalar(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn sha256_sig1_scalar(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

/// Scalar per-`pk_hash` hoisted SHA-256 Block-0 state after rounds `0..=10`
/// and bump-independent schedule terms.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct HoistedKey {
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
impl HoistedKey {
    #[inline]
    fn new(pk_hash: &[u8; 32]) -> Self {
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

        let w16 = w9.wrapping_add(sha256_sig0_scalar(w1)).wrapping_add(w0);
        let w17 = w10.wrapping_add(sha256_sig0_scalar(w2)).wrapping_add(w1);
        let w18_base = sha256_sig1_scalar(w16)
            .wrapping_add(sha256_sig0_scalar(w3))
            .wrapping_add(w2);
        let w19 = sha256_sig1_scalar(w17)
            .wrapping_add(sha256_sig0_scalar(w4))
            .wrapping_add(w3);
        let w20_base = sha256_sig0_scalar(w5).wrapping_add(w4);
        let w21 = sha256_sig1_scalar(w19)
            .wrapping_add(sha256_sig0_scalar(w6))
            .wrapping_add(w5);
        let w22_base = sha256_sig0_scalar(w7).wrapping_add(w6);
        let w23 = sha256_sig1_scalar(w21)
            .wrapping_add(w16)
            .wrapping_add(sha256_sig0_scalar(w8))
            .wrapping_add(w7);
        let w24_base = w17.wrapping_add(sha256_sig0_scalar(w9)).wrapping_add(w8);
        let w25_base = sha256_sig1_scalar(w23)
            .wrapping_add(sha256_sig0_scalar(w10))
            .wrapping_add(w9);

        macro_rules! sround {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
                let ep1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ ((!$e) & $g);
                let t1 = $h.wrapping_add(ep1).wrapping_add(ch).wrapping_add($wk);
                let ep0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
                let t2 = ep0.wrapping_add(maj);
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(t2);
            }};
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = TYPED_SIGNER_STATE_R2;
        sround!(a, b, c, d, e, f, g, h, w3.wrapping_add(SHA256_K[3]));
        sround!(h, a, b, c, d, e, f, g, w4.wrapping_add(SHA256_K[4]));
        sround!(g, h, a, b, c, d, e, f, w5.wrapping_add(SHA256_K[5]));
        sround!(f, g, h, a, b, c, d, e, w6.wrapping_add(SHA256_K[6]));
        sround!(e, f, g, h, a, b, c, d, w7.wrapping_add(SHA256_K[7]));
        sround!(d, e, f, g, h, a, b, c, w8.wrapping_add(SHA256_K[8]));
        sround!(c, d, e, f, g, h, a, b, w9.wrapping_add(SHA256_K[9]));
        sround!(b, c, d, e, f, g, h, a, w10.wrapping_add(SHA256_K[10]));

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
}

/// Vectorized 16-lane hoisted SHA-256 inputs (supports either 1 key × 16 bumps
/// or 2 keys × 8 bumps simultaneously at 100% SIMD utilization).
#[cfg(target_arch = "x86_64")]
struct HoistedBatch16 {
    state_r10: [__m512i; 8],
    w10: __m512i,
    w11_hi: __m512i,
    w16: __m512i,
    w17: __m512i,
    w18_base: __m512i,
    w19: __m512i,
    w20_base: __m512i,
    w21: __m512i,
    w22_base: __m512i,
    w23: __m512i,
    w24_base: __m512i,
    w25_base: __m512i,
}

#[cfg(target_arch = "x86_64")]
impl HoistedBatch16 {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn from_single(k: &HoistedKey) -> Self {
        Self {
            state_r10: [
                _mm512_set1_epi32(k.state_r10[0] as i32),
                _mm512_set1_epi32(k.state_r10[1] as i32),
                _mm512_set1_epi32(k.state_r10[2] as i32),
                _mm512_set1_epi32(k.state_r10[3] as i32),
                _mm512_set1_epi32(k.state_r10[4] as i32),
                _mm512_set1_epi32(k.state_r10[5] as i32),
                _mm512_set1_epi32(k.state_r10[6] as i32),
                _mm512_set1_epi32(k.state_r10[7] as i32),
            ],
            w10: _mm512_set1_epi32(k.w10 as i32),
            w11_hi: _mm512_set1_epi32(k.w11_hi as i32),
            w16: _mm512_set1_epi32(k.w16 as i32),
            w17: _mm512_set1_epi32(k.w17 as i32),
            w18_base: _mm512_set1_epi32(k.w18_base as i32),
            w19: _mm512_set1_epi32(k.w19 as i32),
            w20_base: _mm512_set1_epi32(k.w20_base as i32),
            w21: _mm512_set1_epi32(k.w21 as i32),
            w22_base: _mm512_set1_epi32(k.w22_base as i32),
            w23: _mm512_set1_epi32(k.w23 as i32),
            w24_base: _mm512_set1_epi32(k.w24_base as i32),
            w25_base: _mm512_set1_epi32(k.w25_base as i32),
        }
    }

    /// Pack key `lo` into lanes `0..8` and key `hi` into lanes `8..16`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn from_pair(lo: &HoistedKey, hi: &HoistedKey) -> Self {
        #[inline(always)]
        unsafe fn pack2(a: u32, b: u32) -> __m512i {
            let va = _mm256_set1_epi32(a as i32);
            let vb = _mm256_set1_epi32(b as i32);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(va), vb)
        }
        Self {
            state_r10: [
                pack2(lo.state_r10[0], hi.state_r10[0]),
                pack2(lo.state_r10[1], hi.state_r10[1]),
                pack2(lo.state_r10[2], hi.state_r10[2]),
                pack2(lo.state_r10[3], hi.state_r10[3]),
                pack2(lo.state_r10[4], hi.state_r10[4]),
                pack2(lo.state_r10[5], hi.state_r10[5]),
                pack2(lo.state_r10[6], hi.state_r10[6]),
                pack2(lo.state_r10[7], hi.state_r10[7]),
            ],
            w10: pack2(lo.w10, hi.w10),
            w11_hi: pack2(lo.w11_hi, hi.w11_hi),
            w16: pack2(lo.w16, hi.w16),
            w17: pack2(lo.w17, hi.w17),
            w18_base: pack2(lo.w18_base, hi.w18_base),
            w19: pack2(lo.w19, hi.w19),
            w20_base: pack2(lo.w20_base, hi.w20_base),
            w21: pack2(lo.w21, hi.w21),
            w22_base: pack2(lo.w22_base, hi.w22_base),
            w23: pack2(lo.w23, hi.w23),
            w24_base: pack2(lo.w24_base, hi.w24_base),
            w25_base: pack2(lo.w25_base, hi.w25_base),
        }
    }
}

/// 16-way AVX-512 hoisted SHA-256 for SIMD-0759 typed-signer addresses.
///
/// Resumes Block 0 at round 11 with a 16-word rolling ZMM schedule (fitting 8 state +
/// 16 schedule + temps inside 32 ZMMs with zero spills), uses `VPTERNLOGD`
/// (`0xCA` Ch, `0xE8` Maj, `0x96` XOR3) and `VPRORD`, and runs Block 1 with compile-time
/// `TYPED_SIGNER_W1_K[64]`. Returns the 8 big-endian digest words across 16 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline(never)]
unsafe fn sha256_16way_typed_signer(
    batch: &HoistedBatch16,
    bumps_shifted: __m512i,
) -> [__m512i; 8] {
    #[inline(always)]
    unsafe fn ror<const N: i32>(x: __m512i) -> __m512i {
        _mm512_ror_epi32::<N>(x)
    }
    #[inline(always)]
    unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi32::<0x96>(a, b, c)
    }
    #[inline(always)]
    unsafe fn ch(e: __m512i, f: __m512i, g: __m512i) -> __m512i {
        _mm512_ternarylogic_epi32::<0xCA>(e, f, g)
    }
    #[inline(always)]
    unsafe fn maj(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi32::<0xE8>(a, b, c)
    }
    #[inline(always)]
    unsafe fn sig0(x: __m512i) -> __m512i {
        xor3(ror::<7>(x), ror::<18>(x), _mm512_srli_epi32(x, 3))
    }
    #[inline(always)]
    unsafe fn sig1(x: __m512i) -> __m512i {
        xor3(ror::<17>(x), ror::<19>(x), _mm512_srli_epi32(x, 10))
    }

    macro_rules! round16 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let ep1 = xor3(ror::<6>($e), ror::<11>($e), ror::<25>($e));
            let t1 = _mm512_add_epi32(
                _mm512_add_epi32($h, ep1),
                _mm512_add_epi32(ch($e, $f, $g), $wk),
            );
            let ep0 = xor3(ror::<2>($a), ror::<13>($a), ror::<22>($a));
            let t2 = _mm512_add_epi32(ep0, maj($a, $b, $c));
            $d = _mm512_add_epi32($d, t1);
            $h = _mm512_add_epi32(t1, t2);
        }};
    }

    macro_rules! round16_sched {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $r:expr) => {{
            let wr = if $r < 26 {
                $w[$r & 15]
            } else {
                let nw = _mm512_add_epi32(
                    _mm512_add_epi32(sig1($w[($r - 2) & 15]), $w[($r - 7) & 15]),
                    _mm512_add_epi32(sig0($w[($r - 15) & 15]), $w[$r & 15]),
                );
                #[allow(unused_assignments)]
                if $r < 62 {
                    $w[$r & 15] = nw;
                }
                nw
            };
            round16!(
                $a,
                $b,
                $c,
                $d,
                $e,
                $f,
                $g,
                $h,
                _mm512_add_epi32(wr, _mm512_set1_epi32(SHA256_K[$r] as i32))
            );
        }};
    }

    macro_rules! rounds8_wk {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $base:expr) => {{
            round16!($a, $b, $c, $d, $e, $f, $g, $h, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base] as i32));
            round16!($h, $a, $b, $c, $d, $e, $f, $g, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 1] as i32));
            round16!($g, $h, $a, $b, $c, $d, $e, $f, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 2] as i32));
            round16!($f, $g, $h, $a, $b, $c, $d, $e, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 3] as i32));
            round16!($e, $f, $g, $h, $a, $b, $c, $d, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 4] as i32));
            round16!($d, $e, $f, $g, $h, $a, $b, $c, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 5] as i32));
            round16!($c, $d, $e, $f, $g, $h, $a, $b, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 6] as i32));
            round16!($b, $c, $d, $e, $f, $g, $h, $a, _mm512_set1_epi32(TYPED_SIGNER_W1_K[$base + 7] as i32));
        }};
    }

    // 16-entry rolling message schedule buffer:
    //   w[0..10]  = W[16..26]
    //   w[10]     = W[10]
    //   w[11]     = W[11]
    //   w[12..16] = W[12..16] = 0
    let zero = _mm512_setzero_si512();
    let w11 = _mm512_or_si512(batch.w11_hi, bumps_shifted);
    let w18 = _mm512_add_epi32(batch.w18_base, w11);
    let w20 = _mm512_add_epi32(sig1(w18), batch.w20_base);
    let w22 = _mm512_add_epi32(sig1(w20), batch.w22_base);
    let w24 = _mm512_add_epi32(sig1(w22), batch.w24_base);
    let w25 = _mm512_add_epi32(batch.w25_base, w18);

    let mut w = [
        batch.w16,
        batch.w17,
        w18,
        batch.w19,
        w20,
        batch.w21,
        w22,
        batch.w23,
        w24,
        w25,
        batch.w10,
        w11,
        zero,
        zero,
        zero,
        zero,
    ];

    // Block 0: resume at round 11
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = batch.state_r10;
    round16!(
        a,
        b,
        c,
        d,
        e,
        f,
        g,
        h,
        _mm512_add_epi32(w11, _mm512_set1_epi32(SHA256_K[11] as i32))
    );
    round16!(h, a, b, c, d, e, f, g, _mm512_set1_epi32(SHA256_K[12] as i32));
    round16!(g, h, a, b, c, d, e, f, _mm512_set1_epi32(SHA256_K[13] as i32));
    round16!(f, g, h, a, b, c, d, e, _mm512_set1_epi32(SHA256_K[14] as i32));
    round16!(e, f, g, h, a, b, c, d, _mm512_set1_epi32(SHA256_K[15] as i32));
    // Re-align after 5 rounds back to canonical (a..h)
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (d, e, f, g, h, a, b, c);

    macro_rules! rounds8_sched {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $base:expr) => {{
            round16_sched!($a, $b, $c, $d, $e, $f, $g, $h, $w, $base);
            round16_sched!($h, $a, $b, $c, $d, $e, $f, $g, $w, $base + 1);
            round16_sched!($g, $h, $a, $b, $c, $d, $e, $f, $w, $base + 2);
            round16_sched!($f, $g, $h, $a, $b, $c, $d, $e, $w, $base + 3);
            round16_sched!($e, $f, $g, $h, $a, $b, $c, $d, $w, $base + 4);
            round16_sched!($d, $e, $f, $g, $h, $a, $b, $c, $w, $base + 5);
            round16_sched!($c, $d, $e, $f, $g, $h, $a, $b, $w, $base + 6);
            round16_sched!($b, $c, $d, $e, $f, $g, $h, $a, $w, $base + 7);
        }};
    }

    // Rounds 16..63 using the 16-word rolling window (compile-time indices -> 16 ZMMs, 0 spills)
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 16);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 24);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 32);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 40);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 48);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 56);

    let h0 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[0] as i32), a);
    let h1 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[1] as i32), b);
    let h2 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[2] as i32), c);
    let h3 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[3] as i32), d);
    let h4 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[4] as i32), e);
    let h5 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[5] as i32), f);
    let h6 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[6] as i32), g);
    let h7 = _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[7] as i32), h);

    // Block 1: fully precomputed schedule + K in TYPED_SIGNER_W1_K
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) =
        (h0, h1, h2, h3, h4, h5, h6, h7);
    for base in (0..64).step_by(8) {
        rounds8_wk!(a, b, c, d, e, f, g, h, base);
    }

    [
        _mm512_add_epi32(h0, a),
        _mm512_add_epi32(h1, b),
        _mm512_add_epi32(h2, c),
        _mm512_add_epi32(h3, d),
        _mm512_add_epi32(h4, e),
        _mm512_add_epi32(h5, f),
        _mm512_add_epi32(h6, g),
        _mm512_add_epi32(h7, h),
    ]
}

/// Transpose 8 × `__m512i` big-endian SHA-256 digest words into 16 contiguous
/// 32-byte addresses ordered by `TRANSPOSE16_SLOT_TO_LANE`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn transpose_sha256_16x_to_addrs(words: [__m512i; 8], out: &mut [[u8; 32]; 16]) {
    let bswap = _mm512_load_si512(BSWAP32_MASK_64.0.as_ptr() as *const __m512i);
    let h0 = _mm512_shuffle_epi8(words[0], bswap);
    let h1 = _mm512_shuffle_epi8(words[1], bswap);
    let h2 = _mm512_shuffle_epi8(words[2], bswap);
    let h3 = _mm512_shuffle_epi8(words[3], bswap);
    let h4 = _mm512_shuffle_epi8(words[4], bswap);
    let h5 = _mm512_shuffle_epi8(words[5], bswap);
    let h6 = _mm512_shuffle_epi8(words[6], bswap);
    let h7 = _mm512_shuffle_epi8(words[7], bswap);

    let t0 = _mm512_unpacklo_epi32(h0, h1);
    let t1 = _mm512_unpackhi_epi32(h0, h1);
    let t2 = _mm512_unpacklo_epi32(h2, h3);
    let t3 = _mm512_unpackhi_epi32(h2, h3);
    let t4 = _mm512_unpacklo_epi32(h4, h5);
    let t5 = _mm512_unpackhi_epi32(h4, h5);
    let t6 = _mm512_unpacklo_epi32(h6, h7);
    let t7 = _mm512_unpackhi_epi32(h6, h7);

    let u0 = _mm512_unpacklo_epi64(t0, t2);
    let u1 = _mm512_unpackhi_epi64(t0, t2);
    let u2 = _mm512_unpacklo_epi64(t1, t3);
    let u3 = _mm512_unpackhi_epi64(t1, t3);
    let u4 = _mm512_unpacklo_epi64(t4, t6);
    let u5 = _mm512_unpackhi_epi64(t4, t6);
    let u6 = _mm512_unpacklo_epi64(t5, t7);
    let u7 = _mm512_unpackhi_epi64(t5, t7);

    let idx_lo_arr: [i64; 8] = [0, 1, 8, 9, 2, 3, 10, 11];
    let idx_hi_arr: [i64; 8] = [4, 5, 12, 13, 6, 7, 14, 15];
    let idx_lo = _mm512_loadu_si512(idx_lo_arr.as_ptr() as *const __m512i);
    let idx_hi = _mm512_loadu_si512(idx_hi_arr.as_ptr() as *const __m512i);

    let dst = out.as_mut_ptr() as *mut __m512i;
    _mm512_storeu_si512(dst.add(0), _mm512_permutex2var_epi64(u0, idx_lo, u4)); // L0, L4
    _mm512_storeu_si512(dst.add(1), _mm512_permutex2var_epi64(u1, idx_lo, u5)); // L1, L5
    _mm512_storeu_si512(dst.add(2), _mm512_permutex2var_epi64(u2, idx_lo, u6)); // L2, L6
    _mm512_storeu_si512(dst.add(3), _mm512_permutex2var_epi64(u3, idx_lo, u7)); // L3, L7
    _mm512_storeu_si512(dst.add(4), _mm512_permutex2var_epi64(u0, idx_hi, u4)); // L8, L12
    _mm512_storeu_si512(dst.add(5), _mm512_permutex2var_epi64(u1, idx_hi, u5)); // L9, L13
    _mm512_storeu_si512(dst.add(6), _mm512_permutex2var_epi64(u2, idx_hi, u6)); // L10, L14
    _mm512_storeu_si512(dst.add(7), _mm512_permutex2var_epi64(u3, idx_hi, u7)); // L11, L15
}

/// Vectorized 16-lane Doppler check directly on 8 big-endian SHA-256 digest words.
/// Returns a 16-bit mask where bit `lane` is 1 iff `doppler_count_segments >= segments`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn doppler_match_mask_16x(words: &[__m512i; 8], segments: u32) -> u16 {
    let ones = _mm512_set1_epi32(1);
    let mut cnt = _mm512_setzero_si512();
    for s in 0..4 {
        let fill = _mm512_srai_epi32(_mm512_slli_epi32(words[2 * s], 24), 31);
        let eq = _mm512_cmpeq_epi32_mask(words[2 * s + 1], fill);
        cnt = _mm512_mask_add_epi32(cnt, eq, cnt, ones);
    }
    _mm512_cmpge_epu32_mask(cnt, _mm512_set1_epi32(segments as i32))
}

/// Precomputed shifted bumps `[255<<16, 254<<16, ..., 240<<16]` for descending sweeps.
#[cfg(target_arch = "x86_64")]
static BUMPS_DESC_16: Aligned16 = Aligned16([
    255 << 16,
    254 << 16,
    253 << 16,
    252 << 16,
    251 << 16,
    250 << 16,
    249 << 16,
    248 << 16,
    247 << 16,
    246 << 16,
    245 << 16,
    244 << 16,
    243 << 16,
    242 << 16,
    241 << 16,
    240 << 16,
]);

/// Precomputed shifted bumps for 2 keys × top 8 bumps (`255..=248` repeated twice).
#[cfg(target_arch = "x86_64")]
static BUMPS_CANON_PAIR: Aligned16 = Aligned16([
    255 << 16,
    254 << 16,
    253 << 16,
    252 << 16,
    251 << 16,
    250 << 16,
    249 << 16,
    248 << 16,
    255 << 16,
    254 << 16,
    253 << 16,
    252 << 16,
    251 << 16,
    250 << 16,
    249 << 16,
    248 << 16,
]);

// ─── 7. Worker Entry Points ─────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
    let mut seeds = [[0u8; 32]; 8];
    let mut addrs = [[0u8; 32]; 16];
    let per_batch: u64 = if mode == BumpMode::Any { 8 * 256 } else { 8 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;

    let bumps_desc_init = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
    let bumps_step16 = _mm512_set1_epi32(16 << 16);
    let bumps_canon = _mm512_load_si512(BUMPS_CANON_PAIR.0.as_ptr() as *const __m512i);

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        for s in seeds.iter_mut() {
            rng.fill_bytes(s);
        }
        let pk_hashes = keygen_pk_hash_8x(&seeds);

        if mode == BumpMode::Any {
            for k in 0..8 {
                let hk = HoistedKey::new(&pk_hashes[k]);
                let batch = HoistedBatch16::from_single(&hk);
                let mut bumps = bumps_desc_init;
                for grp in 0..16 {
                    let base_bump = 255usize - grp * 16;
                    let words = sha256_16way_typed_signer(&batch, bumps);
                    transpose_sha256_16x_to_addrs(words, &mut addrs);
                    for slot in 0..16 {
                        let mask = targets.match_mask_active(&addrs[slot], active);
                        if mask != 0 {
                            let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                            let bump = (base_bump - lane) as u8;
                            if let Some(verified) = verify_bump(&pk_hashes[k], bump, mode) {
                                on_match(&seeds[k], bump, &verified, mask);
                            }
                        }
                    }
                    bumps = _mm512_sub_epi32(bumps, bumps_step16);
                }
            }
        } else {
            // BumpMode::Canonical: 2 keys × top 8 bumps (255..=248) per 16-way SHA-256 call.
            for pair in 0..4 {
                let k0 = pair * 2;
                let k1 = k0 + 1;
                let hk0 = HoistedKey::new(&pk_hashes[k0]);
                let hk1 = HoistedKey::new(&pk_hashes[k1]);
                let batch = HoistedBatch16::from_pair(&hk0, &hk1);
                let words = sha256_16way_typed_signer(&batch, bumps_canon);
                transpose_sha256_16x_to_addrs(words, &mut addrs);

                let mut k0_done = false;
                let mut k1_done = false;
                for slot in 0..16 {
                    let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                    let is_second = lane >= 8;
                    if (is_second && k1_done) || (!is_second && k0_done) {
                        continue;
                    }
                    let mask = targets.match_mask_active(&addrs[slot], active);
                    if mask != 0 {
                        let key_idx = if is_second { k1 } else { k0 };
                        let bump = (255 - (lane & 7)) as u8;
                        if let Some(verified) = verify_bump(&pk_hashes[key_idx], bump, mode) {
                            on_match(&seeds[key_idx], bump, &verified, mask);
                            if is_second {
                                k1_done = true;
                            } else {
                                k0_done = true;
                            }
                        }
                    }
                }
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
    let mut seeds = [[0u8; 32]; 8];
    let per_batch: u64 = if mode == BumpMode::Any { 8 * 256 } else { 8 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;

    let bumps_desc_init = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
    let bumps_step16 = _mm512_set1_epi32(16 << 16);
    let bumps_canon = _mm512_load_si512(BUMPS_CANON_PAIR.0.as_ptr() as *const __m512i);

    while !should_stop() {
        for s in seeds.iter_mut() {
            rng.fill_bytes(s);
        }
        let pk_hashes = keygen_pk_hash_8x(&seeds);

        if mode == BumpMode::Any {
            for k in 0..8 {
                let hk = HoistedKey::new(&pk_hashes[k]);
                let batch = HoistedBatch16::from_single(&hk);
                let mut bumps = bumps_desc_init;
                for grp in 0..16 {
                    let base_bump = 255usize - grp * 16;
                    let words = sha256_16way_typed_signer(&batch, bumps);
                    let mut hit_mask = doppler_match_mask_16x(&words, segments);
                    while hit_mask != 0 {
                        let lane = hit_mask.trailing_zeros() as usize;
                        hit_mask &= hit_mask - 1;
                        let bump = (base_bump - lane) as u8;
                        if let Some(verified) = verify_bump(&pk_hashes[k], bump, mode) {
                            on_match(&seeds[k], bump, &verified);
                        }
                    }
                    bumps = _mm512_sub_epi32(bumps, bumps_step16);
                }
            }
        } else {
            for pair in 0..4 {
                let k0 = pair * 2;
                let k1 = k0 + 1;
                let hk0 = HoistedKey::new(&pk_hashes[k0]);
                let hk1 = HoistedKey::new(&pk_hashes[k1]);
                let batch = HoistedBatch16::from_pair(&hk0, &hk1);
                let words = sha256_16way_typed_signer(&batch, bumps_canon);
                let mut hit_mask = doppler_match_mask_16x(&words, segments);

                let mut k0_done = false;
                let mut k1_done = false;
                while hit_mask != 0 {
                    let lane = hit_mask.trailing_zeros() as usize;
                    hit_mask &= hit_mask - 1;
                    let is_second = lane >= 8;
                    if (is_second && k1_done) || (!is_second && k0_done) {
                        continue;
                    }
                    let key_idx = if is_second { k1 } else { k0 };
                    let bump = (255 - (lane & 7)) as u8;
                    if let Some(verified) = verify_bump(&pk_hashes[key_idx], bump, mode) {
                        on_match(&seeds[key_idx], bump, &verified);
                        if is_second {
                            k1_done = true;
                        } else {
                            k0_done = true;
                        }
                    }
                }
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
    unreachable!("AVX-512 backend unavailable on non-x86_64")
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
    unreachable!("AVX-512 backend unavailable on non-x86_64")
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::mldsa44::params::{
        derive_address_raw, doppler_count_segments, sha256_pk_hash, F_INTT_PLAIN, NIST_ACVP_KATS,
    };
    use crate::mldsa44::scalar;

    // ── Portable mathematical verification tests (run on EVERY x86_64 CPU, incl. Zen 2!) ──

    fn scalar_mont_mul_qinv(a: i32, b: i32, b_qinv: i32) -> i32 {
        let prod = (a as i64) * (b as i64);
        let t = a.wrapping_mul(b_qinv);
        ((prod - (t as i64) * (Q as i64)) >> 32) as i32
    }

    fn sim_shuffle_i32x4(a: [i32; 16], b: [i32; 16], imm: u8) -> [i32; 16] {
        let mut out = [0i32; 16];
        let s0 = (imm & 3) as usize;
        let s1 = ((imm >> 2) & 3) as usize;
        let s2 = ((imm >> 4) & 3) as usize;
        let s3 = ((imm >> 6) & 3) as usize;
        out[0..4].copy_from_slice(&a[s0 * 4..s0 * 4 + 4]);
        out[4..8].copy_from_slice(&a[s1 * 4..s1 * 4 + 4]);
        out[8..12].copy_from_slice(&b[s2 * 4..s2 * 4 + 4]);
        out[12..16].copy_from_slice(&b[s3 * 4..s3 * 4 + 4]);
        out
    }

    fn sim_unpacklo_epi64(a: [i32; 16], b: [i32; 16]) -> [i32; 16] {
        let mut out = [0i32; 16];
        for lane in 0..4 {
            let o = lane * 4;
            out[o] = a[o];
            out[o + 1] = a[o + 1];
            out[o + 2] = b[o];
            out[o + 3] = b[o + 1];
        }
        out
    }

    fn sim_unpackhi_epi64(a: [i32; 16], b: [i32; 16]) -> [i32; 16] {
        let mut out = [0i32; 16];
        for lane in 0..4 {
            let o = lane * 4;
            out[o] = a[o + 2];
            out[o + 1] = a[o + 3];
            out[o + 2] = b[o + 2];
            out[o + 3] = b[o + 3];
        }
        out
    }

    fn sim_unpacklo_epi32(a: [i32; 16], b: [i32; 16]) -> [i32; 16] {
        let mut out = [0i32; 16];
        for lane in 0..4 {
            let o = lane * 4;
            out[o] = a[o];
            out[o + 1] = b[o];
            out[o + 2] = a[o + 1];
            out[o + 3] = b[o + 1];
        }
        out
    }

    fn sim_unpackhi_epi32(a: [i32; 16], b: [i32; 16]) -> [i32; 16] {
        let mut out = [0i32; 16];
        for lane in 0..4 {
            let o = lane * 4;
            out[o] = a[o + 2];
            out[o + 1] = b[o + 2];
            out[o + 2] = a[o + 3];
            out[o + 3] = b[o + 3];
        }
        out
    }

    fn sim_shuffle_ps(a: [i32; 16], b: [i32; 16], imm: u8) -> [i32; 16] {
        let mut out = [0i32; 16];
        let s0 = (imm & 3) as usize;
        let s1 = ((imm >> 2) & 3) as usize;
        let s2 = ((imm >> 4) & 3) as usize;
        let s3 = ((imm >> 6) & 3) as usize;
        for lane in 0..4 {
            let o = lane * 4;
            out[o] = a[o + s0];
            out[o + 1] = a[o + s1];
            out[o + 2] = b[o + s2];
            out[o + 3] = b[o + s3];
        }
        out
    }

    fn sim_permutex2var_epi32(a: [i32; 16], idx: &[i32; 16], b: [i32; 16]) -> [i32; 16] {
        let mut out = [0i32; 16];
        for i in 0..16 {
            let k = (idx[i] as usize) & 31;
            out[i] = if k < 16 { a[k] } else { b[k - 16] };
        }
        out
    }

    #[test]
    fn verify_ntt_and_intt_tables_and_shuffles_bitexact() {
        // Simulate our exact AVX-512 NTT & INTT shuffle/twiddle/QINV schedule in plain Rust
        // and verify bit-for-bit equality against reference FIPS 204 scalar NTT/INTT.
        let mut poly_ref = [0i32; N];
        let mut state = 0x1234_5678_9abc_def0u64;
        for c in poly_ref.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *c = ((state >> 33) as i32 % 5) - 2;
        }
        let mut poly_sim = poly_ref;

        // Reference scalar NTT
        {
            let mut k = 0usize;
            let mut len = 128usize;
            while len > 0 {
                let mut start = 0usize;
                while start < N {
                    k += 1;
                    let zeta = ZETAS[k];
                    for j in start..start + len {
                        let prod = (zeta as i64) * (poly_ref[j + len] as i64);
                        let t_red = (prod as i32).wrapping_mul(QINV);
                        let t = ((prod - (t_red as i64) * (Q as i64)) >> 32) as i32;
                        poly_ref[j + len] = poly_ref[j] - t;
                        poly_ref[j] += t;
                    }
                    start += 2 * len;
                }
                len >>= 1;
            }
        }

        // Exact AVX-512 NTT schedule simulation
        {
            let mut v = [[0i32; 16]; 16];
            for r in 0..16 {
                v[r].copy_from_slice(&poly_sim[r * 16..r * 16 + 16]);
            }
            for j in 0..8 {
                for l in 0..16 {
                    let t = scalar_mont_mul_qinv(v[j + 8][l], ZETAS[1], ZETAS_QINV[1]);
                    v[j + 8][l] = v[j][l] - t;
                    v[j][l] += t;
                }
            }
            for blk in 0..2 {
                let base = blk * 8;
                let z = ZETAS[2 + blk];
                let zq = ZETAS_QINV[2 + blk];
                for j in 0..4 {
                    for l in 0..16 {
                        let t = scalar_mont_mul_qinv(v[base + j + 4][l], z, zq);
                        v[base + j + 4][l] = v[base + j][l] - t;
                        v[base + j][l] += t;
                    }
                }
            }
            for blk in 0..4 {
                let base = blk * 4;
                let z = ZETAS[4 + blk];
                let zq = ZETAS_QINV[4 + blk];
                for j in 0..2 {
                    for l in 0..16 {
                        let t = scalar_mont_mul_qinv(v[base + j + 2][l], z, zq);
                        v[base + j + 2][l] = v[base + j][l] - t;
                        v[base + j][l] += t;
                    }
                }
            }
            for blk in 0..8 {
                let base = blk * 2;
                let z = ZETAS[8 + blk];
                let zq = ZETAS_QINV[8 + blk];
                for l in 0..16 {
                    let t = scalar_mont_mul_qinv(v[base + 1][l], z, zq);
                    v[base + 1][l] = v[base][l] - t;
                    v[base][l] += t;
                }
            }
            for i in 0..8 {
                let lo4 = sim_shuffle_i32x4(v[2 * i], v[2 * i + 1], 0x44);
                let hi4 = sim_shuffle_i32x4(v[2 * i], v[2 * i + 1], 0xEE);
                let mut nlo4 = [0i32; 16];
                let mut nhi4 = [0i32; 16];
                for l in 0..16 {
                    let t = scalar_mont_mul_qinv(
                        hi4[l],
                        NTT_ZETAS_L4[i].0[l],
                        NTT_ZETAS_QINV_L4[i].0[l],
                    );
                    nlo4[l] = lo4[l] + t;
                    nhi4[l] = lo4[l] - t;
                }

                let lo5 = sim_shuffle_i32x4(nlo4, nhi4, 0x88);
                let hi5 = sim_shuffle_i32x4(nlo4, nhi4, 0xDD);
                let mut nlo5 = [0i32; 16];
                let mut nhi5 = [0i32; 16];
                for l in 0..16 {
                    let t = scalar_mont_mul_qinv(
                        hi5[l],
                        NTT_ZETAS_L5[i].0[l],
                        NTT_ZETAS_QINV_L5[i].0[l],
                    );
                    nlo5[l] = lo5[l] + t;
                    nhi5[l] = lo5[l] - t;
                }

                let lo6 = sim_unpacklo_epi64(nlo5, nhi5);
                let hi6 = sim_unpackhi_epi64(nlo5, nhi5);
                let mut nlo6 = [0i32; 16];
                let mut nhi6 = [0i32; 16];
                for l in 0..16 {
                    let t = scalar_mont_mul_qinv(
                        hi6[l],
                        NTT_ZETAS_L6[i].0[l],
                        NTT_ZETAS_QINV_L6[i].0[l],
                    );
                    nlo6[l] = lo6[l] + t;
                    nhi6[l] = lo6[l] - t;
                }

                let lo7 = sim_shuffle_ps(nlo6, nhi6, 0x88);
                let hi7 = sim_shuffle_ps(nlo6, nhi6, 0xDD);
                let mut nlo7 = [0i32; 16];
                let mut nhi7 = [0i32; 16];
                for l in 0..16 {
                    let t = scalar_mont_mul_qinv(
                        hi7[l],
                        NTT_ZETAS_L7[i].0[l],
                        NTT_ZETAS_QINV_L7[i].0[l],
                    );
                    nlo7[l] = lo7[l] + t;
                    nhi7[l] = lo7[l] - t;
                }

                v[2 * i] = sim_permutex2var_epi32(nlo7, &NTT_UNPERM_A.0, nhi7);
                v[2 * i + 1] = sim_permutex2var_epi32(nlo7, &NTT_UNPERM_B.0, nhi7);
            }
            for r in 0..16 {
                poly_sim[r * 16..r * 16 + 16].copy_from_slice(&v[r]);
            }
        }
        assert_eq!(poly_sim, poly_ref, "AVX-512 NTT simulation mismatch!");

        // Reduce before INTT
        for c in poly_ref.iter_mut() {
            let t = (*c + (1 << 22)) >> 23;
            *c -= t * Q;
        }
        poly_sim = poly_ref;

        // Reference scalar INTT
        {
            let mut k = 256usize;
            let mut len = 1usize;
            while len < N {
                let mut start = 0usize;
                while start < N {
                    k -= 1;
                    let zeta = -ZETAS[k];
                    for j in start..start + len {
                        let t = poly_ref[j];
                        poly_ref[j] = t + poly_ref[j + len];
                        let prod = (zeta as i64) * ((t - poly_ref[j + len]) as i64);
                        let tr = (prod as i32).wrapping_mul(QINV);
                        poly_ref[j + len] = ((prod - (tr as i64) * (Q as i64)) >> 32) as i32;
                    }
                    start += 2 * len;
                }
                len <<= 1;
            }
            for c in poly_ref.iter_mut() {
                let prod = (F_INTT_FROM_PW as i64) * (*c as i64);
                let tr = (prod as i32).wrapping_mul(QINV);
                *c = ((prod - (tr as i64) * (Q as i64)) >> 32) as i32;
            }
        }

        // Exact AVX-512 INTT schedule simulation
        {
            let mut v = [[0i32; 16]; 16];
            for r in 0..16 {
                v[r].copy_from_slice(&poly_sim[r * 16..r * 16 + 16]);
            }
            for i in 0..8 {
                let lo1 = sim_permutex2var_epi32(v[2 * i], &INTT_PERM_EVEN.0, v[2 * i + 1]);
                let hi1 = sim_permutex2var_epi32(v[2 * i], &INTT_PERM_ODD.0, v[2 * i + 1]);
                let mut sum1 = [0i32; 16];
                let mut dif1 = [0i32; 16];
                for l in 0..16 {
                    sum1[l] = lo1[l] + hi1[l];
                    dif1[l] = scalar_mont_mul_qinv(
                        hi1[l] - lo1[l],
                        INTT_ZETAS_L0[i].0[l],
                        INTT_ZETAS_QINV_L0[i].0[l],
                    );
                }

                let lo2 = sim_unpacklo_epi32(sum1, dif1);
                let hi2 = sim_unpackhi_epi32(sum1, dif1);
                let mut sum2 = [0i32; 16];
                let mut dif2 = [0i32; 16];
                for l in 0..16 {
                    sum2[l] = lo2[l] + hi2[l];
                    dif2[l] = scalar_mont_mul_qinv(
                        hi2[l] - lo2[l],
                        INTT_ZETAS_L1[i].0[l],
                        INTT_ZETAS_QINV_L1[i].0[l],
                    );
                }

                let lo3 = sim_unpacklo_epi64(sum2, dif2);
                let hi3 = sim_unpackhi_epi64(sum2, dif2);
                let mut sum3 = [0i32; 16];
                let mut dif3 = [0i32; 16];
                for l in 0..16 {
                    sum3[l] = lo3[l] + hi3[l];
                    dif3[l] = scalar_mont_mul_qinv(
                        hi3[l] - lo3[l],
                        INTT_ZETAS_L2[i].0[l],
                        INTT_ZETAS_QINV_L2[i].0[l],
                    );
                }

                let lo4 = sim_shuffle_i32x4(sum3, dif3, 0x88);
                let hi4 = sim_shuffle_i32x4(sum3, dif3, 0xDD);
                let mut sum4 = [0i32; 16];
                let mut dif4 = [0i32; 16];
                for l in 0..16 {
                    sum4[l] = lo4[l] + hi4[l];
                    dif4[l] = scalar_mont_mul_qinv(
                        hi4[l] - lo4[l],
                        INTT_ZETAS_L3[i].0[l],
                        INTT_ZETAS_QINV_L3[i].0[l],
                    );
                }

                v[2 * i] = sim_shuffle_i32x4(sum4, dif4, 0x88);
                v[2 * i + 1] = sim_shuffle_i32x4(sum4, dif4, 0xDD);
            }
            for blk in 0..8 {
                let base = blk * 2;
                let z = ZETAS[15 - blk];
                let zq = ZETAS_QINV[15 - blk];
                for l in 0..16 {
                    let t = v[base][l];
                    v[base][l] = t + v[base + 1][l];
                    v[base + 1][l] = scalar_mont_mul_qinv(v[base + 1][l] - t, z, zq);
                }
            }
            for blk in 0..4 {
                let base = blk * 4;
                let z = ZETAS[7 - blk];
                let zq = ZETAS_QINV[7 - blk];
                for j in 0..2 {
                    for l in 0..16 {
                        let t = v[base + j][l];
                        v[base + j][l] = t + v[base + j + 2][l];
                        v[base + j + 2][l] = scalar_mont_mul_qinv(v[base + j + 2][l] - t, z, zq);
                    }
                }
            }
            for blk in 0..2 {
                let base = blk * 8;
                let z = ZETAS[3 - blk];
                let zq = ZETAS_QINV[3 - blk];
                for j in 0..4 {
                    for l in 0..16 {
                        let t = v[base + j][l];
                        v[base + j][l] = t + v[base + j + 4][l];
                        v[base + j + 4][l] = scalar_mont_mul_qinv(v[base + j + 4][l] - t, z, zq);
                    }
                }
            }
            let fq = F_INTT_FROM_PW.wrapping_mul(QINV);
            for j in 0..8 {
                for l in 0..16 {
                    let t = v[j][l];
                    let s = t + v[j + 8][l];
                    let d = scalar_mont_mul_qinv(v[j + 8][l] - t, ZETAS[1], ZETAS_QINV[1]);
                    poly_sim[j * 16 + l] = scalar_mont_mul_qinv(s, F_INTT_FROM_PW, fq);
                    poly_sim[(j + 8) * 16 + l] = scalar_mont_mul_qinv(d, F_INTT_FROM_PW, fq);
                }
            }
        }
        assert_eq!(poly_sim, poly_ref, "AVX-512 INTT simulation mismatch!");
    }

    #[test]
    fn verify_vpternlog_truth_tables() {
        for a in 0..=1u8 {
            for b in 0..=1u8 {
                for c in 0..=1u8 {
                    let idx = (a << 2) | (b << 1) | c;
                    assert_eq!((0x96u8 >> idx) & 1, a ^ b ^ c);
                    assert_eq!((0xD2u8 >> idx) & 1, a ^ ((!b & 1) & c));
                    assert_eq!((0xCAu8 >> idx) & 1, (a & b) ^ ((!a & 1) & c));
                    assert_eq!((0xE8u8 >> idx) & 1, (a & b) ^ (a & c) ^ (b & c));
                }
            }
        }
    }

    #[test]
    fn verify_keccak_rhopi_cycle_matches_fips202() {
        let mut st = [0u64; 25];
        for i in 0..25 {
            st[i] = 0x0123_4567_89ab_cdefu64.wrapping_mul((i + 1) as u64);
        }
        let mut expected = [0u64; 25];
        expected[0] = st[0];
        let mut x = 1usize;
        let mut y = 0usize;
        for t in 0..24 {
            let rot = (((t + 1) * (t + 2)) / 2) % 64;
            let nx = y;
            let ny = (2 * x + 3 * y) % 5;
            expected[nx + 5 * ny] = st[x + 5 * y].rotate_left(rot as u32);
            x = nx;
            y = ny;
        }

        let mut got = st;
        let t = got[1].rotate_left(1);
        got[1] = got[6].rotate_left(44);
        got[6] = got[9].rotate_left(20);
        got[9] = got[22].rotate_left(61);
        got[22] = got[14].rotate_left(39);
        got[14] = got[20].rotate_left(18);
        got[20] = got[2].rotate_left(62);
        got[2] = got[12].rotate_left(43);
        got[12] = got[13].rotate_left(25);
        got[13] = got[19].rotate_left(8);
        got[19] = got[23].rotate_left(56);
        got[23] = got[15].rotate_left(41);
        got[15] = got[4].rotate_left(27);
        got[4] = got[24].rotate_left(14);
        got[24] = got[21].rotate_left(2);
        got[21] = got[8].rotate_left(55);
        got[8] = got[16].rotate_left(45);
        got[16] = got[5].rotate_left(36);
        got[5] = got[3].rotate_left(28);
        got[3] = got[18].rotate_left(21);
        got[18] = got[17].rotate_left(15);
        got[17] = got[11].rotate_left(10);
        got[11] = got[7].rotate_left(6);
        got[7] = got[10].rotate_left(3);
        got[10] = t;

        assert_eq!(got, expected);
    }

    #[test]
    fn verify_rej_uniform_unpack_indices() {
        let mut block = [0u8; 64];
        for (i, b) in block.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(13);
        }
        let dwords = |idx: usize| -> [u8; 4] {
            [
                block[4 * idx],
                block[4 * idx + 1],
                block[4 * idx + 2],
                block[4 * idx + 3],
            ]
        };
        let mut grouped = [0u8; 64];
        for lane in 0..16 {
            let src = dwords(REJ_UNIFORM_DWORD_IDX.0[lane] as usize);
            grouped[4 * lane..4 * lane + 4].copy_from_slice(&src);
        }
        let mut unpacked = [0u32; 16];
        for l128 in 0..4 {
            let base = l128 * 16;
            let mut lane_out = [0u8; 16];
            for j in 0..16 {
                let s = REJ_UNIFORM_BYTE_SHUF.0[base + j];
                lane_out[j] = if s & 0x80 != 0 {
                    0
                } else {
                    grouped[base + (s & 15) as usize]
                };
            }
            for k in 0..4 {
                unpacked[l128 * 4 + k] = u32::from_le_bytes(
                    lane_out[4 * k..4 * k + 4].try_into().unwrap(),
                ) & 0x7F_FFFF;
            }
        }
        for i in 0..16 {
            let expected = (block[3 * i] as u32)
                | ((block[3 * i + 1] as u32) << 8)
                | (((block[3 * i + 2] & 0x7F) as u32) << 16);
            assert_eq!(unpacked[i], expected, "coeff {i}");
        }
    }

    #[test]
    fn verify_hoisted_rolling_schedule_matches_derive_address_raw() {
        // Verify our exact 16-word rolling window schedule used in `sha256_16way_typed_signer`.
        let pk_hash = NIST_ACVP_KATS[0].1;
        let hk = HoistedKey::new(&pk_hash);
        for bump in [0u8, 1, 127, 248, 255] {
            let w11 = hk.w11_hi | ((bump as u32) << 16);
            let w18 = hk.w18_base.wrapping_add(w11);
            let w20 = sha256_sig1_scalar(w18).wrapping_add(hk.w20_base);
            let w22 = sha256_sig1_scalar(w20).wrapping_add(hk.w22_base);
            let w24 = sha256_sig1_scalar(w22).wrapping_add(hk.w24_base);
            let w25 = hk.w25_base.wrapping_add(w18);
            let mut w = [
                hk.w16, hk.w17, w18, hk.w19, w20, hk.w21, w22, hk.w23, w24, w25, hk.w10, w11, 0, 0,
                0, 0,
            ];

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = hk.state_r10;
            for r in 11..64 {
                let wr = if r == 11 {
                    w11
                } else if r < 16 {
                    0
                } else if r < 26 {
                    w[r & 15]
                } else {
                    let nw = sha256_sig1_scalar(w[(r - 2) & 15])
                        .wrapping_add(w[(r - 7) & 15])
                        .wrapping_add(sha256_sig0_scalar(w[(r - 15) & 15]))
                        .wrapping_add(w[r & 15]);
                    w[r & 15] = nw;
                    nw
                };
                let ep1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(ep1)
                    .wrapping_add(ch)
                    .wrapping_add(SHA256_K[r])
                    .wrapping_add(wr);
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
            let st1 = [
                SHA256_IV[0].wrapping_add(a),
                SHA256_IV[1].wrapping_add(b),
                SHA256_IV[2].wrapping_add(c),
                SHA256_IV[3].wrapping_add(d),
                SHA256_IV[4].wrapping_add(e),
                SHA256_IV[5].wrapping_add(f),
                SHA256_IV[6].wrapping_add(g),
                SHA256_IV[7].wrapping_add(h),
            ];
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = st1;
            for r in 0..64 {
                let ep1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(ep1)
                    .wrapping_add(ch)
                    .wrapping_add(TYPED_SIGNER_W1_K[r]);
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
            let mut got = [0u8; 32];
            let finals = [
                st1[0].wrapping_add(a),
                st1[1].wrapping_add(b),
                st1[2].wrapping_add(c),
                st1[3].wrapping_add(d),
                st1[4].wrapping_add(e),
                st1[5].wrapping_add(f),
                st1[6].wrapping_add(g),
                st1[7].wrapping_add(h),
            ];
            for i in 0..8 {
                got[4 * i..4 * i + 4].copy_from_slice(&finals[i].to_be_bytes());
            }
            assert_eq!(got, derive_address_raw(&pk_hash, bump), "bump {bump}");
        }
    }

    // ── Live AVX-512 hardware tests (executed on any AVX-512F/BW/VL CPU) ──

    #[test]
    fn avx512_ntt_intt_roundtrip() {
        if !available() {
            return;
        }
        let mut orig = [0i32; N];
        for (i, c) in orig.iter_mut().enumerate() {
            *c = ((i as i32 * 7 + 3) % 5) - 2;
        }
        let mut poly = orig;
        unsafe {
            ntt_avx512(&mut poly);
            intt_avx512_scaled(&mut poly, F_INTT_PLAIN);
        }
        for i in 0..N {
            let got = ((poly[i] % Q) + Q) % Q;
            let exp = ((orig[i] % Q) + Q) % Q;
            assert_eq!(got, exp, "coeff {i}");
        }
    }

    #[test]
    fn avx512_nist_acvp_kats_and_scalar_diff() {
        if !available() {
            return;
        }
        let mut seeds = [[0u8; 32]; 8];
        for i in 0..4 {
            seeds[i] = NIST_ACVP_KATS[i].0;
        }
        for i in 4..8 {
            for b in 0..32 {
                seeds[i][b] = ((i * 53 + b * 17 + 7) & 0xFF) as u8;
            }
        }

        let (pks, pk_hashes) = unsafe { (keygen_pk_8x(&seeds), keygen_pk_hash_8x(&seeds)) };

        // Check all 4 official NIST ACVP ML-DSA-44 KATs
        for i in 0..4 {
            assert_eq!(
                sha256_pk_hash(&pks[i]),
                NIST_ACVP_KATS[i].1,
                "NIST ACVP KAT {i} pk mismatch"
            );
            assert_eq!(
                pk_hashes[i], NIST_ACVP_KATS[i].1,
                "NIST ACVP KAT {i} pk_hash_8x mismatch"
            );
        }

        // Diff-test all 8 lanes against scalar reference
        for i in 0..8 {
            assert_eq!(pks[i], scalar::keygen_pk(&seeds[i]), "lane {i} pk diff");
            assert_eq!(
                pk_hashes[i],
                scalar::keygen_pk_hash(&seeds[i]),
                "lane {i} pk_hash diff"
            );
        }
    }

    #[test]
    fn avx512_hoisted_sha256_16way_matches_derive_address_raw() {
        if !available() {
            return;
        }
        let pk_hash0 = NIST_ACVP_KATS[0].1;
        let pk_hash1 = NIST_ACVP_KATS[1].1;
        let hk0 = HoistedKey::new(&pk_hash0);
        let hk1 = HoistedKey::new(&pk_hash1);

        unsafe {
            // Test all 256 bumps in single-key mode (BumpMode::Any)
            let batch = HoistedBatch16::from_single(&hk0);
            let mut bumps = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
            let step = _mm512_set1_epi32(16 << 16);
            let mut addrs = [[0u8; 32]; 16];

            for grp in 0..16 {
                let base_bump = 255usize - grp * 16;
                let words = sha256_16way_typed_signer(&batch, bumps);
                transpose_sha256_16x_to_addrs(words, &mut addrs);
                let doppler_m = doppler_match_mask_16x(&words, 1);
                for slot in 0..16 {
                    let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                    let bump = (base_bump - lane) as u8;
                    let expected = derive_address_raw(&pk_hash0, bump);
                    assert_eq!(addrs[slot], expected, "single key bump {bump}");
                    assert_eq!(
                        (doppler_m >> lane) & 1 == 1,
                        doppler_count_segments(&expected) >= 1,
                        "doppler mask mismatch bump {bump}"
                    );
                }
                bumps = _mm512_sub_epi32(bumps, step);
            }

            // Test paired-key mode (BumpMode::Canonical: 2 keys × 8 bumps)
            let pair_batch = HoistedBatch16::from_pair(&hk0, &hk1);
            let bumps_canon = _mm512_load_si512(BUMPS_CANON_PAIR.0.as_ptr() as *const __m512i);
            let words = sha256_16way_typed_signer(&pair_batch, bumps_canon);
            transpose_sha256_16x_to_addrs(words, &mut addrs);
            for slot in 0..16 {
                let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                let pk_h = if lane < 8 { &pk_hash0 } else { &pk_hash1 };
                let bump = (255 - (lane & 7)) as u8;
                assert_eq!(
                    addrs[slot],
                    derive_address_raw(pk_h, bump),
                    "pair mode lane {lane} bump {bump}"
                );
            }
        }
    }
}
