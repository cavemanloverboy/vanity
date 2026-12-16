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
            && is_x86_feature_detected!("popcnt")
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

// ─── Compile-time aligned AVX-512 twiddle & permutation tables ────────────────

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Aligned16([i32; 16]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Aligned64Bytes([u8; 64]);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
const fn mont_mul_const(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let t = (prod as i32).wrapping_mul(QINV) as i64;
    ((prod - t * (Q as i64)) >> 32) as i32
}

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
        let fz1_s = mont_mul_const(ZETAS[1], scale);
        let f = _mm512_set1_epi32(scale);
        let fq = _mm512_set1_epi32(scale.wrapping_mul(QINV));
        let fz1 = _mm512_set1_epi32(fz1_s);
        let fz1q = _mm512_set1_epi32(fz1_s.wrapping_mul(QINV));

        macro_rules! final_pair {
            ($a:ident, $b:ident, $j:expr) => {{
                let t = $a;
                let s = _mm512_add_epi32(t, $b);
                let d = _mm512_sub_epi32($b, t);
                _mm512_storeu_si512(ptr.add($j), mont_mul_16_bcast_qinv(s, f, fq, q));
                _mm512_storeu_si512(ptr.add($j + 8), mont_mul_16_bcast_qinv(d, fz1, fz1q, q));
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
pub unsafe fn intt_avx512(poly: &mut [i32; N]) {
    intt_avx512_scaled(poly, F_INTT_FROM_PW);
}

/// Vectorized fused 4-term 64-bit pointwise MAC:
/// `out = reduce32(mont_red(sum_{s=0..4} a_row[s] * s1_hat[s]))`.
/// Accumulates all four 64-bit products before a single Montgomery reduction!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn pointwise_mac4_reduce(
    a_row: &[[i32; N + 16]; L],
    s1_hat: &[[i32; N + 16]; L],
    out: &mut [i32; N],
) {
    let q = _mm512_set1_epi32(Q);
    let qinv = _mm512_set1_epi32(QINV);
    let c22 = _mm512_set1_epi32(1 << 22);
    let out_ptr = out.as_mut_ptr() as *mut __m512i;

    for r in 0..16 {
        let off = r * 16;
        let a0 = _mm512_loadu_si512(a_row[0].as_ptr().add(off) as *const __m512i);
        let s0 = _mm512_loadu_si512(s1_hat[0].as_ptr().add(off) as *const __m512i);
        let mut acc_ev = _mm512_mul_epi32(a0, s0);
        let mut acc_od = _mm512_mul_epi32(_mm512_srli_epi64(a0, 32), _mm512_srli_epi64(s0, 32));

        let a1 = _mm512_loadu_si512(a_row[1].as_ptr().add(off) as *const __m512i);
        let s1 = _mm512_loadu_si512(s1_hat[1].as_ptr().add(off) as *const __m512i);
        acc_ev = _mm512_add_epi64(acc_ev, _mm512_mul_epi32(a1, s1));
        acc_od = _mm512_add_epi64(
            acc_od,
            _mm512_mul_epi32(_mm512_srli_epi64(a1, 32), _mm512_srli_epi64(s1, 32)),
        );

        let a2 = _mm512_loadu_si512(a_row[2].as_ptr().add(off) as *const __m512i);
        let s2 = _mm512_loadu_si512(s1_hat[2].as_ptr().add(off) as *const __m512i);
        acc_ev = _mm512_add_epi64(acc_ev, _mm512_mul_epi32(a2, s2));
        acc_od = _mm512_add_epi64(
            acc_od,
            _mm512_mul_epi32(_mm512_srli_epi64(a2, 32), _mm512_srli_epi64(s2, 32)),
        );

        let a3 = _mm512_loadu_si512(a_row[3].as_ptr().add(off) as *const __m512i);
        let s3 = _mm512_loadu_si512(s1_hat[3].as_ptr().add(off) as *const __m512i);
        acc_ev = _mm512_add_epi64(acc_ev, _mm512_mul_epi32(a3, s3));
        acc_od = _mm512_add_epi64(
            acc_od,
            _mm512_mul_epi32(_mm512_srli_epi64(a3, 32), _mm512_srli_epi64(s3, 32)),
        );

        let t_ev = _mm512_mul_epi32(acc_ev, qinv);
        let t_od = _mm512_mul_epi32(acc_od, qinv);
        let r_ev = _mm512_srli_epi64(_mm512_sub_epi64(acc_ev, _mm512_mul_epi32(t_ev, q)), 32);
        let r_od = _mm512_sub_epi64(acc_od, _mm512_mul_epi32(t_od, q));
        let res = _mm512_mask_blend_epi32(0xAAAA, r_ev, r_od);

        let k = _mm512_srai_epi32(_mm512_add_epi32(res, c22), 23);
        let red = _mm512_sub_epi32(res, _mm512_mullo_epi32(k, q));
        _mm512_storeu_si512(out_ptr.add(r), red);
    }
}

// ─── 3. Vectorized Rejection Sampling (`VPCOMPRESSD`) & Power2Round Pack ────

/// In-register AVX-512 8×8 `u64` transpose: writes 64 bytes (8 `u64` words) for
/// each of 8 Keccak lanes into `dst[lane][byte_off..byte_off+64]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn transpose_8x8_u64_store(
    w0: __m512i,
    w1: __m512i,
    w2: __m512i,
    w3: __m512i,
    w4: __m512i,
    w5: __m512i,
    w6: __m512i,
    w7: __m512i,
    ptrs: [*mut u8; 8],
    byte_off: usize,
) {
    let t0 = _mm512_unpacklo_epi64(w0, w1);
    let t1 = _mm512_unpackhi_epi64(w0, w1);
    let t2 = _mm512_unpacklo_epi64(w2, w3);
    let t3 = _mm512_unpackhi_epi64(w2, w3);
    let t4 = _mm512_unpacklo_epi64(w4, w5);
    let t5 = _mm512_unpackhi_epi64(w4, w5);
    let t6 = _mm512_unpacklo_epi64(w6, w7);
    let t7 = _mm512_unpackhi_epi64(w6, w7);

    let u0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
    let u1 = _mm512_shuffle_i64x2::<0xEE>(t0, t2);
    let u2 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
    let u3 = _mm512_shuffle_i64x2::<0xEE>(t1, t3);
    let u4 = _mm512_shuffle_i64x2::<0x44>(t4, t6);
    let u5 = _mm512_shuffle_i64x2::<0xEE>(t4, t6);
    let u6 = _mm512_shuffle_i64x2::<0x44>(t5, t7);
    let u7 = _mm512_shuffle_i64x2::<0xEE>(t5, t7);

    _mm512_storeu_si512(
        ptrs[0].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0x88>(u0, u4),
    );
    _mm512_storeu_si512(
        ptrs[2].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0xDD>(u0, u4),
    );
    _mm512_storeu_si512(
        ptrs[4].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0x88>(u1, u5),
    );
    _mm512_storeu_si512(
        ptrs[6].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0xDD>(u1, u5),
    );
    _mm512_storeu_si512(
        ptrs[1].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0x88>(u2, u6),
    );
    _mm512_storeu_si512(
        ptrs[3].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0xDD>(u2, u6),
    );
    _mm512_storeu_si512(
        ptrs[5].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0x88>(u3, u7),
    );
    _mm512_storeu_si512(
        ptrs[7].add(byte_off) as *mut __m512i,
        _mm512_shuffle_i64x2::<0xDD>(u3, u7),
    );
}

/// Vectorized `RejNTTPoly` (FIPS 204 Algorithm 30) over a full 168-byte SHAKE128 block
/// during squeezes 1..4 (`*cnt <= 200`, guaranteed `< N` throughout).
/// Uses register-destination `VPCOMPRESSD` + `VMOVDQU32` (avoids slow Zen 5 mem-dest `VPCOMPRESSD`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn rej_uniform_full_block_avx512(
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
        let raw = _mm512_loadu_si512(block_bytes.add(chunk * 48) as *const __m512i);
        let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
        let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
        let m = _mm512_cmplt_epu32_mask(vals, q_vec);
        let packed = _mm512_maskz_compress_epi32(m, vals);
        _mm512_storeu_si512(dst.add(c) as *mut __m512i, packed);
        c += m.count_ones() as usize;
    }

    // 4th chunk: remaining 24 bytes (8 × 24-bit candidates at offset 144)
    let raw = _mm512_loadu_si512(block_bytes.add(144) as *const __m512i);
    let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
    let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
    let m = _mm512_cmplt_epu32_mask(vals, q_vec) & 0x00FF;
    let packed = _mm512_maskz_compress_epi32(m, vals);
    _mm512_storeu_si512(dst.add(c) as *mut __m512i, packed);
    c += m.count_ones() as usize;

    *cnt = c;
}

/// Vectorized `RejNTTPoly` over the first 126 bytes (42 candidates) of squeeze 5.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn rej_uniform_first126_avx512(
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

    // Chunk 0 (bytes 0..48, 16 candidates)
    let raw = _mm512_loadu_si512(block_bytes as *const __m512i);
    let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
    let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
    let m = _mm512_cmplt_epu32_mask(vals, q_vec);
    let packed = _mm512_maskz_compress_epi32(m, vals);
    _mm512_storeu_si512(dst.add(c) as *mut __m512i, packed);
    c += m.count_ones() as usize;

    // Chunk 1 (bytes 48..96, 16 candidates)
    if c < N {
        let raw = _mm512_loadu_si512(block_bytes.add(48) as *const __m512i);
        let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
        let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
        let m = _mm512_cmplt_epu32_mask(vals, q_vec);
        let packed = _mm512_maskz_compress_epi32(m, vals);
        _mm512_storeu_si512(dst.add(c) as *mut __m512i, packed);
        c += m.count_ones() as usize;
    }

    // Chunk 2 (bytes 96..126, 10 candidates)
    if c < N {
        let raw = _mm512_loadu_si512(block_bytes.add(96) as *const __m512i);
        let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
        let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
        let m = _mm512_cmplt_epu32_mask(vals, q_vec) & 0x03FF;
        let packed = _mm512_maskz_compress_epi32(m, vals);
        _mm512_storeu_si512(dst.add(c) as *mut __m512i, packed);
        c += m.count_ones() as usize;
    }

    *cnt = c;
}

/// Rare tail `RejNTTPoly` for bytes `126..168` (14 candidates) of squeeze 5 or squeeze 6+.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn rej_uniform_tail14_avx512(
    block_bytes: *const u8,
    out: &mut [i32; N + 16],
    cnt: &mut usize,
) {
    let mut c = *cnt;
    if c >= N {
        return;
    }
    let idx_dwords = _mm512_load_si512(REJ_UNIFORM_DWORD_IDX.0.as_ptr() as *const __m512i);
    let shuf_bytes = _mm512_load_si512(REJ_UNIFORM_BYTE_SHUF.0.as_ptr() as *const __m512i);
    let mask23 = _mm512_set1_epi32(0x7F_FFFF);
    let q_vec = _mm512_set1_epi32(Q);

    let raw = _mm512_loadu_si512(block_bytes.add(126) as *const __m512i);
    let grouped = _mm512_permutexvar_epi32(idx_dwords, raw);
    let vals = _mm512_and_si512(_mm512_shuffle_epi8(grouped, shuf_bytes), mask23);
    let m = _mm512_cmplt_epu32_mask(vals, q_vec) & 0x3FFF;
    let packed = _mm512_maskz_compress_epi32(m, vals);
    _mm512_storeu_si512(out.as_mut_ptr().add(c) as *mut __m512i, packed);
    c += m.count_ones() as usize;
    *cnt = c;
}

/// Vectorized `RejBoundedPoly` (`eta = 2`) over `n_words` contiguous `u64` words.
/// Uses `VPERMD` LUT + register `VPCOMPRESSD` + `VMOVDQU32` (zero branch mispredictions,
/// zero mem-dest `VPCOMPRESSD` stalls).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn rej_eta2_words_avx512(
    src: *const u8,
    n_words: usize,
    out: &mut [i32; N + 16],
    cnt: &mut usize,
    check_early: bool,
) {
    let m0f = _mm_set1_epi8(0x0F);
    let v15 = _mm512_set1_epi32(15);
    let lut = _mm512_load_si512(ETA2_LUT_16.0.as_ptr() as *const __m512i);

    let mut c = *cnt;
    let dst = out.as_mut_ptr();

    for w in 0..n_words {
        if check_early && c >= N {
            break;
        }
        let v = _mm_loadl_epi64(src.add(w * 8) as *const __m128i);
        let lo = _mm_and_si128(v, m0f);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
        let nib16 = _mm_unpacklo_epi8(lo, hi);
        let nib = _mm512_cvtepu8_epi32(nib16);
        let m = _mm512_cmplt_epu32_mask(nib, v15);
        let vals = _mm512_permutexvar_epi32(nib, lut);
        let packed = _mm512_maskz_compress_epi32(m, vals);
        _mm512_storeu_si512(dst.add(c) as *mut __m512i, packed);
        c += m.count_ones() as usize;
    }

    *cnt = c;
}

/// Compute `t1 = Power2Round_hi(caddq(t + s2))` in AVX-512 and pack 256 × 10-bit
/// coefficients into 320 bytes (`SimpleBitPack(t1, 10)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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
/// for one key simultaneously using 8-lane Keccak-f[1600] + in-register 8×8 transpose.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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
    let mut bufs = [[0u8; 192]; 8];
    let ptrs = [
        bufs[0].as_mut_ptr(),
        bufs[1].as_mut_ptr(),
        bufs[2].as_mut_ptr(),
        bufs[3].as_mut_ptr(),
        bufs[4].as_mut_ptr(),
        bufs[5].as_mut_ptr(),
        bufs[6].as_mut_ptr(),
        bufs[7].as_mut_ptr(),
    ];

    // Squeeze 1: full 136 bytes (17 u64s). First 16 words (256 nibbles) never exceed N=256.
    keccak_f1600_x8(&mut st);
    transpose_8x8_u64_store(
        st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], ptrs, 0,
    );
    transpose_8x8_u64_store(
        st[8], st[9], st[10], st[11], st[12], st[13], st[14], st[15], ptrs, 64,
    );
    let mut w16 = [0u64; 8];
    _mm512_storeu_si512(w16.as_mut_ptr() as *mut __m512i, st[16]);
    for lane in 0..8 {
        *(ptrs[lane].add(128) as *mut u64) = w16[lane];
    }

    let mut all_done = true;
    for lane in 0..8 {
        rej_eta2_words_avx512(ptrs[lane], 16, &mut polys[lane], &mut counts[lane], false);
        if counts[lane] < N {
            rej_eta2_words_avx512(
                ptrs[lane].add(128),
                1,
                &mut polys[lane],
                &mut counts[lane],
                false,
            );
            if counts[lane] < N {
                all_done = false;
            }
        }
    }
    if all_done {
        return;
    }

    // Squeeze 2+: fast path transposes only first 64 bytes (128 nibbles, >99.999999% sufficient).
    loop {
        keccak_f1600_x8(&mut st);
        transpose_8x8_u64_store(
            st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], ptrs, 0,
        );
        let mut done = true;
        for lane in 0..8 {
            if counts[lane] < N {
                rej_eta2_words_avx512(ptrs[lane], 8, &mut polys[lane], &mut counts[lane], true);
                if counts[lane] < N {
                    done = false;
                }
            }
        }
        if done {
            return;
        }
        // Rare fallback: remaining 72 bytes of this squeeze
        transpose_8x8_u64_store(
            st[8], st[9], st[10], st[11], st[12], st[13], st[14], st[15], ptrs, 64,
        );
        _mm512_storeu_si512(w16.as_mut_ptr() as *mut __m512i, st[16]);
        for lane in 0..8 {
            *(ptrs[lane].add(128) as *mut u64) = w16[lane];
        }
        let mut done2 = true;
        for lane in 0..8 {
            if counts[lane] < N {
                rej_eta2_words_avx512(
                    ptrs[lane].add(64),
                    9,
                    &mut polys[lane],
                    &mut counts[lane],
                    true,
                );
                if counts[lane] < N {
                    done2 = false;
                }
            }
        }
        if done2 {
            return;
        }
    }
}

/// Expand 2 rows (8 entries) of `A_hat` starting at `row_base` (`0` or `2`)
/// simultaneously using 8-lane Keccak-f[1600] + in-register 8×8 transpose + register `VPCOMPRESSD`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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

    let zero = _mm512_setzero_si512();
    let mut counts = [0usize; 8];
    // 208 bytes per lane: 3 × 64-byte transposes = 192 bytes, plus 16 bytes readable tail.
    let mut bufs = [[0u8; 208]; 8];
    let ptrs = [
        bufs[0].as_mut_ptr(),
        bufs[1].as_mut_ptr(),
        bufs[2].as_mut_ptr(),
        bufs[3].as_mut_ptr(),
        bufs[4].as_mut_ptr(),
        bufs[5].as_mut_ptr(),
        bufs[6].as_mut_ptr(),
        bufs[7].as_mut_ptr(),
    ];

    // Squeezes 1..4: max 4 × 56 = 224 coeffs, so all 8 lanes always consume all 168 bytes.
    for _ in 0..4usize {
        keccak_f1600_x8(&mut st);
        transpose_8x8_u64_store(
            st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], ptrs, 0,
        );
        transpose_8x8_u64_store(
            st[8], st[9], st[10], st[11], st[12], st[13], st[14], st[15], ptrs, 64,
        );
        transpose_8x8_u64_store(
            st[16], st[17], st[18], st[19], st[20], zero, zero, zero, ptrs, 128,
        );
        for lane in 0..8 {
            rej_uniform_full_block_avx512(ptrs[lane], &mut a_polys[lane], &mut counts[lane]);
        }
    }

    // Squeeze 5: transpose only first 128 bytes (42 candidates >= 32 needed, >99.999% sufficient).
    keccak_f1600_x8(&mut st);
    transpose_8x8_u64_store(
        st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], ptrs, 0,
    );
    transpose_8x8_u64_store(
        st[8], st[9], st[10], st[11], st[12], st[13], st[14], st[15], ptrs, 64,
    );
    let mut all_done = true;
    for lane in 0..8 {
        rej_uniform_first126_avx512(ptrs[lane], &mut a_polys[lane], &mut counts[lane]);
        if counts[lane] < N {
            all_done = false;
        }
    }
    if all_done {
        return;
    }

    // Rare fallback: remaining 42 bytes of squeeze 5
    transpose_8x8_u64_store(
        st[16], st[17], st[18], st[19], st[20], zero, zero, zero, ptrs, 128,
    );
    let mut done5 = true;
    for lane in 0..8 {
        if counts[lane] < N {
            rej_uniform_tail14_avx512(ptrs[lane], &mut a_polys[lane], &mut counts[lane]);
            if counts[lane] < N {
                done5 = false;
            }
        }
    }
    if done5 {
        return;
    }

    // Ultra-rare squeeze 6+
    loop {
        keccak_f1600_x8(&mut st);
        transpose_8x8_u64_store(
            st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], ptrs, 0,
        );
        transpose_8x8_u64_store(
            st[8], st[9], st[10], st[11], st[12], st[13], st[14], st[15], ptrs, 64,
        );
        transpose_8x8_u64_store(
            st[16], st[17], st[18], st[19], st[20], zero, zero, zero, ptrs, 128,
        );
        let mut done = true;
        for lane in 0..8 {
            if counts[lane] < N {
                rej_uniform_first126_avx512(ptrs[lane], &mut a_polys[lane], &mut counts[lane]);
                rej_uniform_tail14_avx512(ptrs[lane], &mut a_polys[lane], &mut counts[lane]);
                if counts[lane] < N {
                    done = false;
                }
            }
        }
        if done {
            return;
        }
    }
}

/// Generate 8 complete 1,312-byte FIPS 204 ML-DSA-44 public keys in parallel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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

    let mut pks = [[0u8; PK_BYTES]; 8];
    let mut s_polys = [[0i32; N + 16]; 8];
    let mut a_2rows = [[0i32; N + 16]; 8];
    let mut t_row = [0i32; N];

    for key in 0..8 {
        // Write ρ into pk[0..32]
        for w in 0..4 {
            pks[key][8 * w..8 * w + 8].copy_from_slice(&rhos[key][w].to_le_bytes());
        }

        // ExpandS(ρ') -> all 8 secret polys (s1[0..4] + s2[0..4]) simultaneously
        expand_s_x8(&rho_primes[key], &mut s_polys);

        // Forward NTT of s1[0..4] directly in-place in s_polys[0..4]
        for j in 0..L {
            let s_arr: &mut [i32; N] = (&mut s_polys[j][..N]).try_into().unwrap();
            ntt_avx512(s_arr);
        }
        let s1_hat: &[[i32; N + 16]; L] = (&s_polys[0..L]).try_into().unwrap();

        // ExpandA in 2 batches of 2 rows (8 entries each)
        for batch in 0..2 {
            let row_base = batch * 2;
            expand_a_2rows_x8(&rhos[key], row_base as u64, &mut a_2rows);

            for local_r in 0..2 {
                let row = row_base + local_r;
                let a_slice: &[[i32; N + 16]; L] = (&a_2rows[local_r * L..(local_r + 1) * L])
                    .try_into()
                    .unwrap();
                pointwise_mac4_reduce(a_slice, s1_hat, &mut t_row);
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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
            let h_wk = _mm256_add_epi32(
                $h,
                _mm256_add_epi32(wr, _mm256_set1_epi32(SHA256_K[$r] as i32)),
            );
            let ep1 = xor3(ror::<6>($e), ror::<11>($e), ror::<25>($e));
            let t1 = _mm256_add_epi32(_mm256_add_epi32(h_wk, ch($e, $f, $g)), ep1);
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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

/// 2-way interleaved SHA-NI compression of two 1,312-byte public keys (21 blocks each).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,ssse3,sse4.1")]
#[inline]
unsafe fn sha256_pk_2x_shani(pk0: &[u8; PK_BYTES], pk1: &[u8; PK_BYTES]) -> ([u8; 32], [u8; 32]) {
    let bswap32 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    let bswap_rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let mut abef0 = _mm_set_epi32(
        SHA256_IV[0] as i32,
        SHA256_IV[1] as i32,
        SHA256_IV[4] as i32,
        SHA256_IV[5] as i32,
    );
    let mut cdgh0 = _mm_set_epi32(
        SHA256_IV[2] as i32,
        SHA256_IV[3] as i32,
        SHA256_IV[6] as i32,
        SHA256_IV[7] as i32,
    );
    let mut abef1 = abef0;
    let mut cdgh1 = cdgh0;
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

    macro_rules! compress_block_pair {
        ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $b0:ident, $b1:ident, $b2:ident, $b3:ident) => {{
            let abef0_save = abef0;
            let cdgh0_save = cdgh0;
            let abef1_save = abef1;
            let cdgh1_save = cdgh1;

            rnd4_pair!($a0, $b0, 0);
            rnd4_pair!($a1, $b1, 1);
            rnd4_pair!($a2, $b2, 2);
            rnd4_pair!($a3, $b3, 3);

            for g in 0..3usize {
                let base = 4 + 4 * g;
                sched_step!($a0, $a1, $a2, $a3, $b0, $b1, $b2, $b3);
                rnd4_pair!($a0, $b0, base);
                sched_step!($a1, $a2, $a3, $a0, $b1, $b2, $b3, $b0);
                rnd4_pair!($a1, $b1, base + 1);
                sched_step!($a2, $a3, $a0, $a1, $b2, $b3, $b0, $b1);
                rnd4_pair!($a2, $b2, base + 2);
                sched_step!($a3, $a0, $a1, $a2, $b3, $b0, $b1, $b2);
                rnd4_pair!($a3, $b3, base + 3);
            }

            abef0 = _mm_add_epi32(abef0, abef0_save);
            cdgh0 = _mm_add_epi32(cdgh0, cdgh0_save);
            abef1 = _mm_add_epi32(abef1, abef1_save);
            cdgh1 = _mm_add_epi32(cdgh1, cdgh1_save);
        }};
    }

    for blk in 0..20usize {
        let p0 = pk0.as_ptr().add(64 * blk);
        let p1 = pk1.as_ptr().add(64 * blk);
        let mut a0 = _mm_shuffle_epi8(_mm_loadu_si128(p0 as *const __m128i), bswap32);
        let mut a1 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(16) as *const __m128i), bswap32);
        let mut a2 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(32) as *const __m128i), bswap32);
        let mut a3 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(48) as *const __m128i), bswap32);
        let mut b0 = _mm_shuffle_epi8(_mm_loadu_si128(p1 as *const __m128i), bswap32);
        let mut b1 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(16) as *const __m128i), bswap32);
        let mut b2 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(32) as *const __m128i), bswap32);
        let mut b3 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(48) as *const __m128i), bswap32);
        compress_block_pair!(a0, a1, a2, a3, b0, b1, b2, b3);
    }

    // Final block (bytes 1280..1312 || 0x80 || 0*23 || 0x2900)
    let p0 = pk0.as_ptr().add(1280);
    let p1 = pk1.as_ptr().add(1280);
    let pad2 = _mm_setr_epi32(0x8000_0000u32 as i32, 0, 0, 0);
    let pad3 = _mm_setr_epi32(0, 0, 0, 0x0000_2900);
    let mut a0 = _mm_shuffle_epi8(_mm_loadu_si128(p0 as *const __m128i), bswap32);
    let mut a1 = _mm_shuffle_epi8(_mm_loadu_si128(p0.add(16) as *const __m128i), bswap32);
    let mut a2 = pad2;
    let mut a3 = pad3;
    let mut b0 = _mm_shuffle_epi8(_mm_loadu_si128(p1 as *const __m128i), bswap32);
    let mut b1 = _mm_shuffle_epi8(_mm_loadu_si128(p1.add(16) as *const __m128i), bswap32);
    let mut b2 = pad2;
    let mut b3 = pad3;
    compress_block_pair!(a0, a1, a2, a3, b0, b1, b2, b3);

    let mut out0 = [0u8; 32];
    let mut out1 = [0u8; 32];
    _mm_storeu_si128(
        out0.as_mut_ptr() as *mut __m128i,
        _mm_shuffle_epi8(_mm_unpackhi_epi64(cdgh0, abef0), bswap_rev),
    );
    _mm_storeu_si128(
        out0.as_mut_ptr().add(16) as *mut __m128i,
        _mm_shuffle_epi8(_mm_unpacklo_epi64(cdgh0, abef0), bswap_rev),
    );
    _mm_storeu_si128(
        out1.as_mut_ptr() as *mut __m128i,
        _mm_shuffle_epi8(_mm_unpackhi_epi64(cdgh1, abef1), bswap_rev),
    );
    _mm_storeu_si128(
        out1.as_mut_ptr().add(16) as *mut __m128i,
        _mm_shuffle_epi8(_mm_unpacklo_epi64(cdgh1, abef1), bswap_rev),
    );
    (out0, out1)
}

/// Compute `pk_hash = SHA-256(pk)` for 8 public keys via 4× 2-way interleaved SHA-NI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,ssse3,sse4.1")]
pub unsafe fn sha256_pk_hash_8x_shani(pks: &[[u8; PK_BYTES]; 8]) -> [[u8; 32]; 8] {
    let (h0, h1) = sha256_pk_2x_shani(&pks[0], &pks[1]);
    let (h2, h3) = sha256_pk_2x_shani(&pks[2], &pks[3]);
    let (h4, h5) = sha256_pk_2x_shani(&pks[4], &pks[5]);
    let (h6, h7) = sha256_pk_2x_shani(&pks[6], &pks[7]);
    [h0, h1, h2, h3, h4, h5, h6, h7]
}

/// Compute `pk_hash = SHA-256(pk)` for 16 × 1,312-byte public keys simultaneously
/// using full 512-bit 16-way AVX-512 SHA-256 (`VPTERNLOGD` + `VPRORD`, 21 blocks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline(never)]
pub unsafe fn sha256_pk_hash_16x(
    pks0: &[[u8; PK_BYTES]; 8],
    pks1: &[[u8; PK_BYTES]; 8],
) -> ([[u8; 32]; 8], [[u8; 32]; 8]) {
    #[inline(always)]
    unsafe fn ror<const R: i32>(x: __m512i) -> __m512i {
        _mm512_ror_epi32::<R>(x)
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

    let bswap = _mm512_load_si512(BSWAP32_MASK_64.0.as_ptr() as *const __m512i);
    let mut state = [
        _mm512_set1_epi32(SHA256_IV[0] as i32),
        _mm512_set1_epi32(SHA256_IV[1] as i32),
        _mm512_set1_epi32(SHA256_IV[2] as i32),
        _mm512_set1_epi32(SHA256_IV[3] as i32),
        _mm512_set1_epi32(SHA256_IV[4] as i32),
        _mm512_set1_epi32(SHA256_IV[5] as i32),
        _mm512_set1_epi32(SHA256_IV[6] as i32),
        _mm512_set1_epi32(SHA256_IV[7] as i32),
    ];

    macro_rules! load_transpose_16x8 {
        ($off:expr) => {{
            let mut r = [_mm512_setzero_si512(); 8];
            for i in 0..8 {
                let lo = _mm256_loadu_si256(pks0[i].as_ptr().add($off) as *const __m256i);
                let hi = _mm256_loadu_si256(pks1[i].as_ptr().add($off) as *const __m256i);
                let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                r[i] = _mm512_shuffle_epi8(v, bswap);
            }
            let t0 = _mm512_unpacklo_epi32(r[0], r[1]);
            let t1 = _mm512_unpackhi_epi32(r[0], r[1]);
            let t2 = _mm512_unpacklo_epi32(r[2], r[3]);
            let t3 = _mm512_unpackhi_epi32(r[2], r[3]);
            let t4 = _mm512_unpacklo_epi32(r[4], r[5]);
            let t5 = _mm512_unpackhi_epi32(r[4], r[5]);
            let t6 = _mm512_unpacklo_epi32(r[6], r[7]);
            let t7 = _mm512_unpackhi_epi32(r[6], r[7]);

            let u0 = _mm512_unpacklo_epi64(t0, t2);
            let u1 = _mm512_unpackhi_epi64(t0, t2);
            let u2 = _mm512_unpacklo_epi64(t1, t3);
            let u3 = _mm512_unpackhi_epi64(t1, t3);
            let u4 = _mm512_unpacklo_epi64(t4, t6);
            let u5 = _mm512_unpackhi_epi64(t4, t6);
            let u6 = _mm512_unpacklo_epi64(t5, t7);
            let u7 = _mm512_unpackhi_epi64(t5, t7);

            // Lane order: [K0..3, K8..11, K4..7, K12..15]
            [
                _mm512_shuffle_i32x4::<0x88>(u0, u4),
                _mm512_shuffle_i32x4::<0x88>(u1, u5),
                _mm512_shuffle_i32x4::<0x88>(u2, u6),
                _mm512_shuffle_i32x4::<0x88>(u3, u7),
                _mm512_shuffle_i32x4::<0xDD>(u0, u4),
                _mm512_shuffle_i32x4::<0xDD>(u1, u5),
                _mm512_shuffle_i32x4::<0xDD>(u2, u6),
                _mm512_shuffle_i32x4::<0xDD>(u3, u7),
            ]
        }};
    }

    macro_rules! compress_16way {
        ($w:ident) => {{
            macro_rules! rnd16 {
                ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $r:expr) => {{
                    let wr = if $r < 16 {
                        $w[$r]
                    } else {
                        let w15 = $w[($r - 15) & 15];
                        let w2 = $w[($r - 2) & 15];
                        let s0 = xor3(ror::<7>(w15), ror::<18>(w15), _mm512_srli_epi32(w15, 3));
                        let s1 = xor3(ror::<17>(w2), ror::<19>(w2), _mm512_srli_epi32(w2, 10));
                        let nw = _mm512_add_epi32(
                            _mm512_add_epi32($w[$r & 15], s0),
                            _mm512_add_epi32($w[($r - 7) & 15], s1),
                        );
                        $w[$r & 15] = nw;
                        nw
                    };
                    let h_wk = _mm512_add_epi32(
                        $h,
                        _mm512_add_epi32(wr, _mm512_set1_epi32(SHA256_K[$r] as i32)),
                    );
                    let ep1 = xor3(ror::<6>($e), ror::<11>($e), ror::<25>($e));
                    let t1 = _mm512_add_epi32(_mm512_add_epi32(h_wk, ch($e, $f, $g)), ep1);
                    let ep0 = xor3(ror::<2>($a), ror::<13>($a), ror::<22>($a));
                    let t2 = _mm512_add_epi32(ep0, maj($a, $b, $c));
                    $d = _mm512_add_epi32($d, t1);
                    $h = _mm512_add_epi32(t1, t2);
                }};
            }

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
            for base in (0..64).step_by(8) {
                rnd16!(a, b, c, d, e, f, g, h, base);
                rnd16!(h, a, b, c, d, e, f, g, base + 1);
                rnd16!(g, h, a, b, c, d, e, f, base + 2);
                rnd16!(f, g, h, a, b, c, d, e, base + 3);
                rnd16!(e, f, g, h, a, b, c, d, base + 4);
                rnd16!(d, e, f, g, h, a, b, c, base + 5);
                rnd16!(c, d, e, f, g, h, a, b, base + 6);
                rnd16!(b, c, d, e, f, g, h, a, base + 7);
            }
            state[0] = _mm512_add_epi32(state[0], a);
            state[1] = _mm512_add_epi32(state[1], b);
            state[2] = _mm512_add_epi32(state[2], c);
            state[3] = _mm512_add_epi32(state[3], d);
            state[4] = _mm512_add_epi32(state[4], e);
            state[5] = _mm512_add_epi32(state[5], f);
            state[6] = _mm512_add_epi32(state[6], g);
            state[7] = _mm512_add_epi32(state[7], h);
        }};
    }

    let mut w = [_mm512_setzero_si512(); 16];
    for blk in 0..20usize {
        let off = blk * 64;
        let lo = load_transpose_16x8!(off);
        let hi = load_transpose_16x8!(off + 32);
        w[0..8].copy_from_slice(&lo);
        w[8..16].copy_from_slice(&hi);
        compress_16way!(w);
    }

    // Final block (block 20)
    let lo = load_transpose_16x8!(1280);
    w[0..8].copy_from_slice(&lo);
    let zero = _mm512_setzero_si512();
    w[8] = _mm512_set1_epi32(0x8000_0000u32 as i32);
    w[9] = zero;
    w[10] = zero;
    w[11] = zero;
    w[12] = zero;
    w[13] = zero;
    w[14] = zero;
    w[15] = _mm512_set1_epi32(0x0000_2900);
    compress_16way!(w);

    // Transpose 16×8 state back to (out0[0..8], out1[0..8])
    let h0 = _mm512_shuffle_epi8(state[0], bswap);
    let h1 = _mm512_shuffle_epi8(state[1], bswap);
    let h2 = _mm512_shuffle_epi8(state[2], bswap);
    let h3 = _mm512_shuffle_epi8(state[3], bswap);
    let h4 = _mm512_shuffle_epi8(state[4], bswap);
    let h5 = _mm512_shuffle_epi8(state[5], bswap);
    let h6 = _mm512_shuffle_epi8(state[6], bswap);
    let h7 = _mm512_shuffle_epi8(state[7], bswap);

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

    let mut out0 = [[0u8; 32]; 8];
    let mut out1 = [[0u8; 32]; 8];

    macro_rules! store_pair {
        ($ua:ident, $ub:ident, $idx:ident, $k:expr) => {{
            let p = _mm512_permutex2var_epi64($ua, $idx, $ub);
            _mm256_storeu_si256(out0[$k].as_mut_ptr() as *mut __m256i, _mm512_castsi512_si256(p));
            _mm256_storeu_si256(
                out1[$k].as_mut_ptr() as *mut __m256i,
                _mm512_extracti64x4_epi64::<1>(p),
            );
        }};
    }

    store_pair!(u0, u4, idx_lo, 0);
    store_pair!(u1, u5, idx_lo, 1);
    store_pair!(u2, u6, idx_lo, 2);
    store_pair!(u3, u7, idx_lo, 3);
    store_pair!(u0, u4, idx_hi, 4);
    store_pair!(u1, u5, idx_hi, 5);
    store_pair!(u2, u6, idx_hi, 6);
    store_pair!(u3, u7, idx_hi, 7);

    (out0, out1)
}

/// 16-key batched AVX-512 ML-DSA-44 KeyGen -> 16 × `pk_hash = SHA-256(pk)`
/// using full 512-bit 16-way SHA-256 for `pk_hash`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
pub unsafe fn keygen_pk_hash_16x(
    seeds0: &[[u8; 32]; 8],
    seeds1: &[[u8; 32]; 8],
) -> ([[u8; 32]; 8], [[u8; 32]; 8]) {
    let pks0 = keygen_pk_8x(seeds0);
    let pks1 = keygen_pk_8x(seeds1);
    sha256_pk_hash_16x(&pks0, &pks1)
}

/// 8-lane AVX-512 ML-DSA-44 KeyGen -> 8 × `pk_hash = SHA-256(pk)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
pub unsafe fn keygen_pk_hash_8x(seeds: &[[u8; 32]; 8]) -> [[u8; 32]; 8] {
    let pks = keygen_pk_8x(seeds);
    if has_sha_ni() {
        sha256_pk_hash_8x_shani(&pks)
    } else {
        sha256_pk_hash_8x(&pks)
    }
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

/// 16-way AVX-512 hoisted SHA-256 Block 0 (rounds 11..63 + IV add).
/// Uses a 4-cycle critical-path addition tree (`((h + wk) + ch) + ep1`) and a
/// 16-word rolling ZMM schedule (zero stack spills).
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn sha256_16way_block0(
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
            let h_wk = _mm512_add_epi32($h, $wk);
            let ep1 = xor3(ror::<6>($e), ror::<11>($e), ror::<25>($e));
            let t1 = _mm512_add_epi32(_mm512_add_epi32(h_wk, ch($e, $f, $g)), ep1);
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

    rounds8_sched!(a, b, c, d, e, f, g, h, w, 16);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 24);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 32);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 40);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 48);
    rounds8_sched!(a, b, c, d, e, f, g, h, w, 56);

    [
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[0] as i32), a),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[1] as i32), b),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[2] as i32), c),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[3] as i32), d),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[4] as i32), e),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[5] as i32), f),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[6] as i32), g),
        _mm512_add_epi32(_mm512_set1_epi32(SHA256_IV[7] as i32), h),
    ]
}

/// 16-way AVX-512 hoisted SHA-256 for SIMD-0759 typed-signer addresses.
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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

    macro_rules! round16 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let h_wk = _mm512_add_epi32($h, $wk);
            let ep1 = xor3(ror::<6>($e), ror::<11>($e), ror::<25>($e));
            let t1 = _mm512_add_epi32(_mm512_add_epi32(h_wk, ch($e, $f, $g)), ep1);
            let ep0 = xor3(ror::<2>($a), ror::<13>($a), ror::<22>($a));
            let t2 = _mm512_add_epi32(ep0, maj($a, $b, $c));
            $d = _mm512_add_epi32($d, t1);
            $h = _mm512_add_epi32(t1, t2);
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

    let [h0, h1, h2, h3, h4, h5, h6, h7] = sha256_16way_block0(batch, bumps_shifted);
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

/// 32-way AVX-512 hoisted SHA-256: runs **2-way interleaved Block 0 AND 2-way
/// interleaved Block 1** across 32 bumps simultaneously, hiding SHA-256's serial
/// round latency and saturating Zen 5's dual 512-bit ALU pipes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline(never)]
unsafe fn sha256_32way_typed_signer(
    batch0: &HoistedBatch16,
    bumps0: __m512i,
    batch1: &HoistedBatch16,
    bumps1: __m512i,
) -> ([__m512i; 8], [__m512i; 8]) {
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

    macro_rules! round32_pair {
        (
            $a0:ident, $b0:ident, $c0:ident, $d0:ident, $e0:ident, $f0:ident, $g0:ident, $h0:ident,
            $a1:ident, $b1:ident, $c1:ident, $d1:ident, $e1:ident, $f1:ident, $g1:ident, $h1:ident,
            $wk0:expr, $wk1:expr
        ) => {{
            let hw0 = _mm512_add_epi32($h0, $wk0);
            let hw1 = _mm512_add_epi32($h1, $wk1);
            let ep1_0 = xor3(ror::<6>($e0), ror::<11>($e0), ror::<25>($e0));
            let ep1_1 = xor3(ror::<6>($e1), ror::<11>($e1), ror::<25>($e1));
            let t1_0 = _mm512_add_epi32(_mm512_add_epi32(hw0, ch($e0, $f0, $g0)), ep1_0);
            let t1_1 = _mm512_add_epi32(_mm512_add_epi32(hw1, ch($e1, $f1, $g1)), ep1_1);

            let ep0_0 = xor3(ror::<2>($a0), ror::<13>($a0), ror::<22>($a0));
            let ep0_1 = xor3(ror::<2>($a1), ror::<13>($a1), ror::<22>($a1));
            let t2_0 = _mm512_add_epi32(ep0_0, maj($a0, $b0, $c0));
            let t2_1 = _mm512_add_epi32(ep0_1, maj($a1, $b1, $c1));

            $d0 = _mm512_add_epi32($d0, t1_0);
            $d1 = _mm512_add_epi32($d1, t1_1);
            $h0 = _mm512_add_epi32(t1_0, t2_0);
            $h1 = _mm512_add_epi32(t1_1, t2_1);
        }};
    }

    // ── Block 0: 2-way interleaved (16 state ZMMs in registers, rolling w0/w1 in L1d) ──
    let zero = _mm512_setzero_si512();
    let w11_0 = _mm512_or_si512(batch0.w11_hi, bumps0);
    let w11_1 = _mm512_or_si512(batch1.w11_hi, bumps1);
    let w18_0 = _mm512_add_epi32(batch0.w18_base, w11_0);
    let w18_1 = _mm512_add_epi32(batch1.w18_base, w11_1);
    let w20_0 = _mm512_add_epi32(sig1(w18_0), batch0.w20_base);
    let w20_1 = _mm512_add_epi32(sig1(w18_1), batch1.w20_base);
    let w22_0 = _mm512_add_epi32(sig1(w20_0), batch0.w22_base);
    let w22_1 = _mm512_add_epi32(sig1(w20_1), batch1.w22_base);
    let w24_0 = _mm512_add_epi32(sig1(w22_0), batch0.w24_base);
    let w24_1 = _mm512_add_epi32(sig1(w22_1), batch1.w24_base);
    let w25_0 = _mm512_add_epi32(batch0.w25_base, w18_0);
    let w25_1 = _mm512_add_epi32(batch1.w25_base, w18_1);

    let mut w0 = [
        batch0.w16, batch0.w17, w18_0, batch0.w19, w20_0, batch0.w21, w22_0, batch0.w23,
        w24_0, w25_0, batch0.w10, w11_0, zero, zero, zero, zero,
    ];
    let mut w1 = [
        batch1.w16, batch1.w17, w18_1, batch1.w19, w20_1, batch1.w21, w22_1, batch1.w23,
        w24_1, w25_1, batch1.w10, w11_1, zero, zero, zero, zero,
    ];

    let [mut a0, mut b0, mut c0, mut d0, mut e0, mut f0, mut g0, mut h0] = batch0.state_r10;
    let [mut a1, mut b1, mut c1, mut d1, mut e1, mut f1, mut g1, mut h1] = batch1.state_r10;

    {
        let k11 = _mm512_set1_epi32(SHA256_K[11] as i32);
        round32_pair!(
            a0, b0, c0, d0, e0, f0, g0, h0,
            a1, b1, c1, d1, e1, f1, g1, h1,
            _mm512_add_epi32(w11_0, k11),
            _mm512_add_epi32(w11_1, k11)
        );
        let k12 = _mm512_set1_epi32(SHA256_K[12] as i32);
        round32_pair!(h0, a0, b0, c0, d0, e0, f0, g0, h1, a1, b1, c1, d1, e1, f1, g1, k12, k12);
        let k13 = _mm512_set1_epi32(SHA256_K[13] as i32);
        round32_pair!(g0, h0, a0, b0, c0, d0, e0, f0, g1, h1, a1, b1, c1, d1, e1, f1, k13, k13);
        let k14 = _mm512_set1_epi32(SHA256_K[14] as i32);
        round32_pair!(f0, g0, h0, a0, b0, c0, d0, e0, f1, g1, h1, a1, b1, c1, d1, e1, k14, k14);
        let k15 = _mm512_set1_epi32(SHA256_K[15] as i32);
        round32_pair!(e0, f0, g0, h0, a0, b0, c0, d0, e1, f1, g1, h1, a1, b1, c1, d1, k15, k15);
    }
    let (mut a0, mut b0, mut c0, mut d0, mut e0, mut f0, mut g0, mut h0) =
        (d0, e0, f0, g0, h0, a0, b0, c0);
    let (mut a1, mut b1, mut c1, mut d1, mut e1, mut f1, mut g1, mut h1) =
        (d1, e1, f1, g1, h1, a1, b1, c1);

    macro_rules! round32_sched {
        (
            $a0:ident, $b0:ident, $c0:ident, $d0:ident, $e0:ident, $f0:ident, $g0:ident, $h0:ident,
            $a1:ident, $b1:ident, $c1:ident, $d1:ident, $e1:ident, $f1:ident, $g1:ident, $h1:ident,
            $r:expr
        ) => {{
            let (wr0, wr1) = if $r < 26 {
                (w0[$r & 15], w1[$r & 15])
            } else {
                let nw0 = _mm512_add_epi32(
                    _mm512_add_epi32(sig1(w0[($r - 2) & 15]), w0[($r - 7) & 15]),
                    _mm512_add_epi32(sig0(w0[($r - 15) & 15]), w0[$r & 15]),
                );
                let nw1 = _mm512_add_epi32(
                    _mm512_add_epi32(sig1(w1[($r - 2) & 15]), w1[($r - 7) & 15]),
                    _mm512_add_epi32(sig0(w1[($r - 15) & 15]), w1[$r & 15]),
                );
                #[allow(unused_assignments)]
                if $r < 62 {
                    w0[$r & 15] = nw0;
                    w1[$r & 15] = nw1;
                }
                (nw0, nw1)
            };
            let kr = _mm512_set1_epi32(SHA256_K[$r] as i32);
            round32_pair!(
                $a0, $b0, $c0, $d0, $e0, $f0, $g0, $h0,
                $a1, $b1, $c1, $d1, $e1, $f1, $g1, $h1,
                _mm512_add_epi32(wr0, kr),
                _mm512_add_epi32(wr1, kr)
            );
        }};
    }

    macro_rules! rounds8_32_sched {
        ($base:expr) => {{
            round32_sched!(a0, b0, c0, d0, e0, f0, g0, h0, a1, b1, c1, d1, e1, f1, g1, h1, $base);
            round32_sched!(h0, a0, b0, c0, d0, e0, f0, g0, h1, a1, b1, c1, d1, e1, f1, g1, $base + 1);
            round32_sched!(g0, h0, a0, b0, c0, d0, e0, f0, g1, h1, a1, b1, c1, d1, e1, f1, $base + 2);
            round32_sched!(f0, g0, h0, a0, b0, c0, d0, e0, f1, g1, h1, a1, b1, c1, d1, e1, $base + 3);
            round32_sched!(e0, f0, g0, h0, a0, b0, c0, d0, e1, f1, g1, h1, a1, b1, c1, d1, $base + 4);
            round32_sched!(d0, e0, f0, g0, h0, a0, b0, c0, d1, e1, f1, g1, h1, a1, b1, c1, $base + 5);
            round32_sched!(c0, d0, e0, f0, g0, h0, a0, b0, c1, d1, e1, f1, g1, h1, a1, b1, $base + 6);
            round32_sched!(b0, c0, d0, e0, f0, g0, h0, a0, b1, c1, d1, e1, f1, g1, h1, a1, $base + 7);
        }};
    }

    rounds8_32_sched!(16);
    rounds8_32_sched!(24);
    rounds8_32_sched!(32);
    rounds8_32_sched!(40);
    rounds8_32_sched!(48);
    rounds8_32_sched!(56);

    let iv0 = _mm512_set1_epi32(SHA256_IV[0] as i32);
    let iv1 = _mm512_set1_epi32(SHA256_IV[1] as i32);
    let iv2 = _mm512_set1_epi32(SHA256_IV[2] as i32);
    let iv3 = _mm512_set1_epi32(SHA256_IV[3] as i32);
    let iv4 = _mm512_set1_epi32(SHA256_IV[4] as i32);
    let iv5 = _mm512_set1_epi32(SHA256_IV[5] as i32);
    let iv6 = _mm512_set1_epi32(SHA256_IV[6] as i32);
    let iv7 = _mm512_set1_epi32(SHA256_IV[7] as i32);

    let mid0 = [
        _mm512_add_epi32(iv0, a0),
        _mm512_add_epi32(iv1, b0),
        _mm512_add_epi32(iv2, c0),
        _mm512_add_epi32(iv3, d0),
        _mm512_add_epi32(iv4, e0),
        _mm512_add_epi32(iv5, f0),
        _mm512_add_epi32(iv6, g0),
        _mm512_add_epi32(iv7, h0),
    ];
    let mid1 = [
        _mm512_add_epi32(iv0, a1),
        _mm512_add_epi32(iv1, b1),
        _mm512_add_epi32(iv2, c1),
        _mm512_add_epi32(iv3, d1),
        _mm512_add_epi32(iv4, e1),
        _mm512_add_epi32(iv5, f1),
        _mm512_add_epi32(iv6, g1),
        _mm512_add_epi32(iv7, h1),
    ];

    // ── Block 1: 2-way interleaved (16 state ZMMs, 0 schedule registers) ──
    [a0, b0, c0, d0, e0, f0, g0, h0] = mid0;
    [a1, b1, c1, d1, e1, f1, g1, h1] = mid1;

    macro_rules! round32_wk {
        (
            $a0:ident, $b0:ident, $c0:ident, $d0:ident, $e0:ident, $f0:ident, $g0:ident, $h0:ident,
            $a1:ident, $b1:ident, $c1:ident, $d1:ident, $e1:ident, $f1:ident, $g1:ident, $h1:ident,
            $r:expr
        ) => {{
            let wk = _mm512_set1_epi32(TYPED_SIGNER_W1_K[$r] as i32);
            round32_pair!(
                $a0, $b0, $c0, $d0, $e0, $f0, $g0, $h0,
                $a1, $b1, $c1, $d1, $e1, $f1, $g1, $h1,
                wk, wk
            );
        }};
    }

    for base in (0..64).step_by(8) {
        round32_wk!(a0, b0, c0, d0, e0, f0, g0, h0, a1, b1, c1, d1, e1, f1, g1, h1, base);
        round32_wk!(h0, a0, b0, c0, d0, e0, f0, g0, h1, a1, b1, c1, d1, e1, f1, g1, base + 1);
        round32_wk!(g0, h0, a0, b0, c0, d0, e0, f0, g1, h1, a1, b1, c1, d1, e1, f1, base + 2);
        round32_wk!(f0, g0, h0, a0, b0, c0, d0, e0, f1, g1, h1, a1, b1, c1, d1, e1, base + 3);
        round32_wk!(e0, f0, g0, h0, a0, b0, c0, d0, e1, f1, g1, h1, a1, b1, c1, d1, base + 4);
        round32_wk!(d0, e0, f0, g0, h0, a0, b0, c0, d1, e1, f1, g1, h1, a1, b1, c1, base + 5);
        round32_wk!(c0, d0, e0, f0, g0, h0, a0, b0, c1, d1, e1, f1, g1, h1, a1, b1, base + 6);
        round32_wk!(b0, c0, d0, e0, f0, g0, h0, a0, b1, c1, d1, e1, f1, g1, h1, a1, base + 7);
    }

    (
        [
            _mm512_add_epi32(mid0[0], a0),
            _mm512_add_epi32(mid0[1], b0),
            _mm512_add_epi32(mid0[2], c0),
            _mm512_add_epi32(mid0[3], d0),
            _mm512_add_epi32(mid0[4], e0),
            _mm512_add_epi32(mid0[5], f0),
            _mm512_add_epi32(mid0[6], g0),
            _mm512_add_epi32(mid0[7], h0),
        ],
        [
            _mm512_add_epi32(mid1[0], a1),
            _mm512_add_epi32(mid1[1], b1),
            _mm512_add_epi32(mid1[2], c1),
            _mm512_add_epi32(mid1[3], d1),
            _mm512_add_epi32(mid1[4], e1),
            _mm512_add_epi32(mid1[5], f1),
            _mm512_add_epi32(mid1[6], g1),
            _mm512_add_epi32(mid1[7], h1),
        ],
    )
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

/// Fast SIMD pre-filter over 16 lanes of SHA-256 first word `w0` against `(lo, span)` ranges.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
#[inline]
unsafe fn prefix_u32_filter_mask_16x(w0: __m512i, ranges: &[(u32, u32)]) -> u16 {
    let mut hit: u16 = 0;
    for &(lo, span) in ranges {
        let diff = _mm512_sub_epi32(w0, _mm512_set1_epi32(lo as i32));
        hit |= _mm512_cmple_epu32_mask(diff, _mm512_set1_epi32(span as i32));
    }
    hit
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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
    let mut seeds0 = [[0u8; 32]; 8];
    let mut seeds1 = [[0u8; 32]; 8];
    let mut addrs = [[0u8; 32]; 16];
    let mut filter_buf = [(0u32, 0u32); 32];
    let per_batch: u64 = if mode == BumpMode::Any { 16 * 256 } else { 16 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;

    let bumps_desc_init = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
    let bumps_step16 = _mm512_set1_epi32(16 << 16);
    let bumps_step32 = _mm512_set1_epi32(32 << 16);
    let bumps_canon = _mm512_load_si512(BUMPS_CANON_PAIR.0.as_ptr() as *const __m512i);

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        let u32_filter_len = targets.fill_active_u32_filter(active, &mut filter_buf);

        for s in seeds0.iter_mut() {
            rng.fill_bytes(s);
        }
        for s in seeds1.iter_mut() {
            rng.fill_bytes(s);
        }
        let (pk_hashes0, pk_hashes1) = keygen_pk_hash_16x(&seeds0, &seeds1);

        for half in 0..2 {
            let (seeds, pk_hashes) = if half == 0 {
                (&seeds0, &pk_hashes0)
            } else {
                (&seeds1, &pk_hashes1)
            };

            if mode == BumpMode::Any {
                macro_rules! check_any_16 {
                    ($words:expr, $base_bump:expr, $k:expr) => {{
                        let check_mask: u16 = match u32_filter_len {
                            Some(nf) => prefix_u32_filter_mask_16x($words[0], &filter_buf[..nf]),
                            None => 0xFFFF,
                        };
                        if check_mask != 0 {
                            transpose_sha256_16x_to_addrs($words, &mut addrs);
                            for slot in 0..16 {
                                let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                                if (check_mask >> lane) & 1 == 0 {
                                    continue;
                                }
                                let mask = targets.match_mask_active(&addrs[slot], active);
                                if mask != 0 {
                                    let bump = ($base_bump - lane) as u8;
                                    if let Some(verified) =
                                        verify_bump(&pk_hashes[$k], bump, mode)
                                    {
                                        on_match(&seeds[$k], bump, &verified, mask);
                                    }
                                }
                            }
                        }
                    }};
                }

                for k in 0..8 {
                    let hk = HoistedKey::new(&pk_hashes[k]);
                    let batch = HoistedBatch16::from_single(&hk);
                    let mut bumps0 = bumps_desc_init;
                    let mut bumps1 = _mm512_sub_epi32(bumps_desc_init, bumps_step16);
                    for grp in 0..8 {
                        let base0 = 255usize - grp * 32;
                        let base1 = base0 - 16;
                        let (words0, words1) =
                            sha256_32way_typed_signer(&batch, bumps0, &batch, bumps1);
                        check_any_16!(words0, base0, k);
                        check_any_16!(words1, base1, k);
                        bumps0 = _mm512_sub_epi32(bumps0, bumps_step32);
                        bumps1 = _mm512_sub_epi32(bumps1, bumps_step32);
                    }
                }
            } else {
                // BumpMode::Canonical: 2 pairs (4 keys × 8 bumps = 32 bumps) per 32-way call.
                macro_rules! check_canon_16 {
                    ($words:expr, $k0:expr, $k1:expr) => {{
                        let check_mask: u16 = match u32_filter_len {
                            Some(nf) => prefix_u32_filter_mask_16x($words[0], &filter_buf[..nf]),
                            None => 0xFFFF,
                        };
                        if check_mask != 0 {
                            transpose_sha256_16x_to_addrs($words, &mut addrs);
                            let mut k0_done = false;
                            let mut k1_done = false;
                            for slot in 0..16 {
                                let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                                if (check_mask >> lane) & 1 == 0 {
                                    continue;
                                }
                                let is_second = lane >= 8;
                                if (is_second && k1_done) || (!is_second && k0_done) {
                                    continue;
                                }
                                let mask = targets.match_mask_active(&addrs[slot], active);
                                if mask != 0 {
                                    let key_idx = if is_second { $k1 } else { $k0 };
                                    let bump = (255 - (lane & 7)) as u8;
                                    if let Some(verified) =
                                        verify_bump(&pk_hashes[key_idx], bump, mode)
                                    {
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
                    }};
                }

                for quad in 0..2 {
                    let k0 = quad * 4;
                    let k1 = k0 + 1;
                    let k2 = k0 + 2;
                    let k3 = k0 + 3;
                    let hk0 = HoistedKey::new(&pk_hashes[k0]);
                    let hk1 = HoistedKey::new(&pk_hashes[k1]);
                    let hk2 = HoistedKey::new(&pk_hashes[k2]);
                    let hk3 = HoistedKey::new(&pk_hashes[k3]);
                    let batch0 = HoistedBatch16::from_pair(&hk0, &hk1);
                    let batch1 = HoistedBatch16::from_pair(&hk2, &hk3);
                    let (words0, words1) =
                        sha256_32way_typed_signer(&batch0, bumps_canon, &batch1, bumps_canon);
                    check_canon_16!(words0, k0, k1);
                    check_canon_16!(words1, k2, k3);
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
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
    let mut seeds0 = [[0u8; 32]; 8];
    let mut seeds1 = [[0u8; 32]; 8];
    let per_batch: u64 = if mode == BumpMode::Any { 16 * 256 } else { 16 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 32 };
    let mut local_attempts = 0u64;

    let bumps_desc_init = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
    let bumps_step16 = _mm512_set1_epi32(16 << 16);
    let bumps_step32 = _mm512_set1_epi32(32 << 16);
    let bumps_canon = _mm512_load_si512(BUMPS_CANON_PAIR.0.as_ptr() as *const __m512i);

    while !should_stop() {
        for s in seeds0.iter_mut() {
            rng.fill_bytes(s);
        }
        for s in seeds1.iter_mut() {
            rng.fill_bytes(s);
        }
        let (pk_hashes0, pk_hashes1) = keygen_pk_hash_16x(&seeds0, &seeds1);

        for half in 0..2 {
            let (seeds, pk_hashes) = if half == 0 {
                (&seeds0, &pk_hashes0)
            } else {
                (&seeds1, &pk_hashes1)
            };

            if mode == BumpMode::Any {
                macro_rules! check_doppler_any_16 {
                    ($words:expr, $base_bump:expr, $k:expr) => {{
                        let mut hit_mask = doppler_match_mask_16x(&$words, segments);
                        while hit_mask != 0 {
                            let lane = hit_mask.trailing_zeros() as usize;
                            hit_mask &= hit_mask - 1;
                            let bump = ($base_bump - lane) as u8;
                            if let Some(verified) = verify_bump(&pk_hashes[$k], bump, mode) {
                                on_match(&seeds[$k], bump, &verified);
                            }
                        }
                    }};
                }

                for k in 0..8 {
                    let hk = HoistedKey::new(&pk_hashes[k]);
                    let batch = HoistedBatch16::from_single(&hk);
                    let mut bumps0 = bumps_desc_init;
                    let mut bumps1 = _mm512_sub_epi32(bumps_desc_init, bumps_step16);
                    for grp in 0..8 {
                        let base0 = 255usize - grp * 32;
                        let base1 = base0 - 16;
                        let (words0, words1) =
                            sha256_32way_typed_signer(&batch, bumps0, &batch, bumps1);
                        check_doppler_any_16!(words0, base0, k);
                        check_doppler_any_16!(words1, base1, k);
                        bumps0 = _mm512_sub_epi32(bumps0, bumps_step32);
                        bumps1 = _mm512_sub_epi32(bumps1, bumps_step32);
                    }
                }
            } else {
                macro_rules! check_doppler_canon_16 {
                    ($words:expr, $k0:expr, $k1:expr) => {{
                        let mut hit_mask = doppler_match_mask_16x(&$words, segments);
                        let mut k0_done = false;
                        let mut k1_done = false;
                        while hit_mask != 0 {
                            let lane = hit_mask.trailing_zeros() as usize;
                            hit_mask &= hit_mask - 1;
                            let is_second = lane >= 8;
                            if (is_second && k1_done) || (!is_second && k0_done) {
                                continue;
                            }
                            let key_idx = if is_second { $k1 } else { $k0 };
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
                    }};
                }

                for quad in 0..2 {
                    let k0 = quad * 4;
                    let k1 = k0 + 1;
                    let k2 = k0 + 2;
                    let k3 = k0 + 3;
                    let hk0 = HoistedKey::new(&pk_hashes[k0]);
                    let hk1 = HoistedKey::new(&pk_hashes[k1]);
                    let hk2 = HoistedKey::new(&pk_hashes[k2]);
                    let hk3 = HoistedKey::new(&pk_hashes[k3]);
                    let batch0 = HoistedBatch16::from_pair(&hk0, &hk1);
                    let batch1 = HoistedBatch16::from_pair(&hk2, &hk3);
                    let (words0, words1) =
                        sha256_32way_typed_signer(&batch0, bumps_canon, &batch1, bumps_canon);
                    check_doppler_canon_16!(words0, k0, k1);
                    check_doppler_canon_16!(words1, k2, k3);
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

        // Diff-test all 8 lanes against scalar reference (and all 3 SHA-256 paths)
        let pk_hashes_avx = unsafe { sha256_pk_hash_8x(&pks) };
        let (pk_hashes_16_a, pk_hashes_16_b) = unsafe { sha256_pk_hash_16x(&pks, &pks) };
        let pk_hashes_shani = if has_sha_ni() {
            Some(unsafe { sha256_pk_hash_8x_shani(&pks) })
        } else {
            None
        };
        for i in 0..8 {
            assert_eq!(pks[i], scalar::keygen_pk(&seeds[i]), "lane {i} pk diff");
            let exp = scalar::keygen_pk_hash(&seeds[i]);
            assert_eq!(pk_hashes[i], exp, "lane {i} pk_hash diff");
            assert_eq!(pk_hashes_avx[i], exp, "lane {i} pk_hash_avx diff");
            assert_eq!(pk_hashes_16_a[i], exp, "lane {i} pk_hash_16x_a diff");
            assert_eq!(pk_hashes_16_b[i], exp, "lane {i} pk_hash_16x_b diff");
            if let Some(ref hs) = pk_hashes_shani {
                assert_eq!(hs[i], exp, "lane {i} pk_hash_shani diff");
            }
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

            // Test 32-way interleaved Block 1 mode across all 256 bumps
            let mut bumps0 = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
            let mut bumps1 = _mm512_sub_epi32(bumps0, step);
            let step32 = _mm512_set1_epi32(32 << 16);
            for grp in 0..8 {
                let base0 = 255usize - grp * 32;
                let base1 = base0 - 16;
                let (w0, w1) = sha256_32way_typed_signer(&batch, bumps0, &batch, bumps1);
                transpose_sha256_16x_to_addrs(w0, &mut addrs);
                for slot in 0..16 {
                    let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                    let bump = (base0 - lane) as u8;
                    assert_eq!(addrs[slot], derive_address_raw(&pk_hash0, bump), "32w w0 bump {bump}");
                }
                transpose_sha256_16x_to_addrs(w1, &mut addrs);
                for slot in 0..16 {
                    let lane = TRANSPOSE16_SLOT_TO_LANE[slot];
                    let bump = (base1 - lane) as u8;
                    assert_eq!(addrs[slot], derive_address_raw(&pk_hash0, bump), "32w w1 bump {bump}");
                }
                bumps0 = _mm512_sub_epi32(bumps0, step32);
                bumps1 = _mm512_sub_epi32(bumps1, step32);
            }
        }
    }

    #[test]
    fn avx512_worker_vanity_and_doppler_verified() {
        if !available() {
            return;
        }
        use crate::mldsa44::params::is_off_curve;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
            let pk_hash = scalar::keygen_pk_hash(&seed);
            assert_eq!(verify_bump(&pk_hash, bump, mode), Some(addr));
            assert_ne!(targets.match_mask_active(&addr, 1), 0);
        }
    }

    #[test]
    fn bench_avx512_throughput() {
        if !available() {
            return;
        }
        use rayon::prelude::*;
        use std::hint::black_box;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::time::Instant;

        let mut seeds = [[0u8; 32]; 8];
        for i in 0..4 {
            seeds[i] = NIST_ACVP_KATS[i].0;
            seeds[i + 4] = NIST_ACVP_KATS[i].0;
            seeds[i + 4][0] ^= 0x5A;
        }

        // ── Micro-benchmarks ──
        let n_micro = 50_000usize;
        let mut st = unsafe { [_mm512_setzero_si512(); 25] };
        let t = Instant::now();
        for _ in 0..n_micro {
            unsafe { keccak_f1600_x8(black_box(&mut st)) };
        }
        let ns_keccak_x8 = t.elapsed().as_nanos() as f64 / n_micro as f64;

        let rho_prime = [0x1122_3344_5566_7788u64; 8];
        let mut s_polys = [[0i32; N + 16]; 8];
        let n_exp = 20_000usize;
        let t = Instant::now();
        for _ in 0..n_exp {
            unsafe { expand_s_x8(black_box(&rho_prime), black_box(&mut s_polys)) };
        }
        let ns_expand_s = t.elapsed().as_nanos() as f64 / n_exp as f64;

        let rho = [0x99aa_bbcc_ddee_ff01u64; 4];
        let mut a_2rows = [[0i32; N + 16]; 8];
        let t = Instant::now();
        for _ in 0..n_exp {
            unsafe { expand_a_2rows_x8(black_box(&rho), 0, black_box(&mut a_2rows)) };
        }
        let ns_expand_a2 = t.elapsed().as_nanos() as f64 / n_exp as f64;

        let mut poly = [1i32; N];
        let t = Instant::now();
        for _ in 0..n_micro {
            unsafe { ntt_avx512(black_box(&mut poly)) };
        }
        let ns_ntt = t.elapsed().as_nanos() as f64 / n_micro as f64;

        let t = Instant::now();
        for _ in 0..n_micro {
            unsafe { intt_avx512(black_box(&mut poly)) };
        }
        let ns_intt = t.elapsed().as_nanos() as f64 / n_micro as f64;

        let s1_hat = [[1i32; N + 16]; L];
        let a_row: &[[i32; N + 16]; L] = (&a_2rows[0..L]).try_into().unwrap();
        let mut t_row = [0i32; N];
        let t = Instant::now();
        for _ in 0..n_micro {
            unsafe {
                pointwise_mac4_reduce(
                    black_box(a_row),
                    black_box(&s1_hat),
                    black_box(&mut t_row),
                );
            }
        }
        let ns_mac4 = t.elapsed().as_nanos() as f64 / n_micro as f64;

        let mut packed = [0u8; 320];
        let t = Instant::now();
        for _ in 0..n_micro {
            unsafe {
                add_s2_round_pack_t1_avx512(
                    black_box(&t_row),
                    black_box(&s_polys[0]),
                    black_box(&mut packed),
                );
            }
        }
        let ns_pack = t.elapsed().as_nanos() as f64 / n_micro as f64;

        // pk_hash: 8-way AVX-512VL vs 2-way SHA-NI
        let pks = unsafe { keygen_pk_8x(&seeds) };
        let n_pk = 10_000usize;
        let mut sink = 0u8;
        let t = Instant::now();
        for _ in 0..n_pk {
            let h = unsafe { sha256_pk_hash_8x(black_box(&pks)) };
            sink ^= h[0][0];
        }
        let ns_pkhash_8x_avx = t.elapsed().as_nanos() as f64 / n_pk as f64;

        let ns_pkhash_8x_shani = if has_sha_ni() {
            let t = Instant::now();
            for _ in 0..n_pk {
                let h = unsafe { sha256_pk_hash_8x_shani(black_box(&pks)) };
                sink ^= h[0][0];
            }
            t.elapsed().as_nanos() as f64 / n_pk as f64
        } else {
            0.0
        };

        let t = Instant::now();
        for _ in 0..(n_pk / 2) {
            let (h0, h1) = unsafe { sha256_pk_hash_16x(black_box(&pks), black_box(&pks)) };
            sink ^= h0[0][0] ^ h1[0][0];
        }
        let ns_pkhash_16x = t.elapsed().as_nanos() as f64 / (n_pk / 2) as f64;

        // 256-bump sweep: 16-way vs 32-way AVX-512 (hash only, filtered vanity, doppler)
        let pk_hash = NIST_ACVP_KATS[0].1;
        let targets = MatchTargets::new(&[("zzzzzzzz", "")], false);
        let mut filter_buf = [(0u32, 0u32); 32];
        let nf = targets.fill_active_u32_filter(1, &mut filter_buf).unwrap();
        let n_sw = 10_000usize;

        let t = Instant::now();
        for _ in 0..n_sw {
            unsafe {
                let hk = HoistedKey::new(black_box(&pk_hash));
                let batch = HoistedBatch16::from_single(&hk);
                let mut bumps = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
                let step = _mm512_set1_epi32(16 << 16);
                for _ in 0..16 {
                    let words = sha256_16way_typed_signer(&batch, bumps);
                    black_box(&words);
                    bumps = _mm512_sub_epi32(bumps, step);
                }
            }
        }
        let ns_sweep_16w = t.elapsed().as_nanos() as f64 / n_sw as f64;

        let t = Instant::now();
        for _ in 0..n_sw {
            unsafe {
                let hk = HoistedKey::new(black_box(&pk_hash));
                let batch = HoistedBatch16::from_single(&hk);
                let mut bumps0 = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
                let step16 = _mm512_set1_epi32(16 << 16);
                let step32 = _mm512_set1_epi32(32 << 16);
                let mut bumps1 = _mm512_sub_epi32(bumps0, step16);
                for _ in 0..8 {
                    let (w0, w1) = sha256_32way_typed_signer(&batch, bumps0, &batch, bumps1);
                    let m0 = prefix_u32_filter_mask_16x(w0[0], &filter_buf[..nf]);
                    let m1 = prefix_u32_filter_mask_16x(w1[0], &filter_buf[..nf]);
                    if (m0 | m1) != 0 {
                        sink ^= 1;
                    }
                    bumps0 = _mm512_sub_epi32(bumps0, step32);
                    bumps1 = _mm512_sub_epi32(bumps1, step32);
                }
            }
        }
        let ns_sweep_32w_vanity = t.elapsed().as_nanos() as f64 / n_sw as f64;

        let t = Instant::now();
        for _ in 0..n_sw {
            unsafe {
                let hk = HoistedKey::new(black_box(&pk_hash));
                let batch = HoistedBatch16::from_single(&hk);
                let mut bumps0 = _mm512_load_si512(BUMPS_DESC_16.0.as_ptr() as *const __m512i);
                let step16 = _mm512_set1_epi32(16 << 16);
                let step32 = _mm512_set1_epi32(32 << 16);
                let mut bumps1 = _mm512_sub_epi32(bumps0, step16);
                for _ in 0..8 {
                    let (w0, w1) = sha256_32way_typed_signer(&batch, bumps0, &batch, bumps1);
                    let m = doppler_match_mask_16x(&w0, 1) | doppler_match_mask_16x(&w1, 1);
                    if m != 0 {
                        sink ^= m as u8;
                    }
                    bumps0 = _mm512_sub_epi32(bumps0, step32);
                    bumps1 = _mm512_sub_epi32(bumps1, step32);
                }
            }
        }
        let ns_sweep_32w_doppler = t.elapsed().as_nanos() as f64 / n_sw as f64;

        // ── End-to-end 1-core & multi-core ──
        let batches_kg = 1_000usize; // 16,000 keys (16 keys/batch)
        let t = Instant::now();
        for _ in 0..batches_kg {
            let (h0, h1) = unsafe { keygen_pk_hash_16x(black_box(&seeds), black_box(&seeds)) };
            sink ^= h0[0][0] ^ h1[0][0];
        }
        let dt_kg = t.elapsed().as_secs_f64();
        let kg_1c = (batches_kg * 16) as f64 / dt_kg;

        let done_can = AtomicU64::new(0);
        let t = Instant::now();
        unsafe {
            grind_vanity_worker(
                &targets,
                BumpMode::Canonical,
                || 1u64,
                || done_can.load(Ordering::Relaxed) >= 16_000,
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
                || done_any.load(Ordering::Relaxed) >= 2_048_000,
                |n| {
                    done_any.fetch_add(n, Ordering::Relaxed);
                },
                |_, _, _, _| {},
            );
        }
        let any_1c = done_any.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        let done_dop = AtomicU64::new(0);
        let t = Instant::now();
        unsafe {
            grind_doppler_worker(
                2,
                BumpMode::Any,
                || done_dop.load(Ordering::Relaxed) >= 2_048_000,
                |n| {
                    done_dop.fetch_add(n, Ordering::Relaxed);
                },
                |_, _, _| {},
            );
        }
        let dop_1c = done_dop.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        // Multi-core (all threads)
        let nthreads = rayon::current_num_threads();
        let total_mc_can = AtomicU64::new(0);
        let stop_mc = AtomicBool::new(false);
        let t = Instant::now();
        (0..nthreads).into_par_iter().for_each(|_| {
            let local_done = AtomicU64::new(0);
            unsafe {
                grind_vanity_worker(
                    &targets,
                    BumpMode::Canonical,
                    || 1u64,
                    || {
                        local_done.load(Ordering::Relaxed) >= 8_000
                            || stop_mc.load(Ordering::Relaxed)
                    },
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
                    || local_done.load(Ordering::Relaxed) >= 1_024_000,
                    |n| {
                        local_done.fetch_add(n, Ordering::Relaxed);
                        total_mc_any.fetch_add(n, Ordering::Relaxed);
                    },
                    |_, _, _, _| {},
                );
            }
        });
        let any_mc = total_mc_any.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64();

        println!("\n=== ML-DSA-44 AVX-512 Benchmark (sink={}) ===", sink);
        println!(
            "  Micro: keccak_x8={:.1}ns (12.125x/key={:.0}ns)",
            ns_keccak_x8,
            ns_keccak_x8 * 12.125
        );
        println!(
            "  Micro: expand_s_x8={:.0}ns, expand_a_2rows_x8={:.0}ns (2x={:.0}ns)",
            ns_expand_s,
            ns_expand_a2,
            ns_expand_a2 * 2.0
        );
        println!(
            "  Micro: NTT={:.1}ns (4x={:.0}ns), INTT={:.1}ns (4x={:.0}ns), MAC4={:.1}ns (4x={:.0}ns), pack={:.1}ns (4x={:.0}ns)",
            ns_ntt,
            ns_ntt * 4.0,
            ns_intt,
            ns_intt * 4.0,
            ns_mac4,
            ns_mac4 * 4.0,
            ns_pack,
            ns_pack * 4.0
        );
        println!(
            "  Micro: pk_hash AVX512VL-8x={:.0}ns/k, SHA-NI={:.0}ns/k, AVX512-16x={:.0}ns/k ({:.0}ns/16)",
            ns_pkhash_8x_avx / 8.0,
            ns_pkhash_8x_shani / 8.0,
            ns_pkhash_16x / 16.0,
            ns_pkhash_16x
        );
        println!(
            "  Micro: 256-bump sweep 16w={:.0}ns ({:.1}ns/b), 32w+filter={:.0}ns ({:.1}ns/b), 32w+doppler={:.0}ns ({:.1}ns/b)",
            ns_sweep_16w,
            ns_sweep_16w / 256.0,
            ns_sweep_32w_vanity,
            ns_sweep_32w_vanity / 256.0,
            ns_sweep_32w_doppler,
            ns_sweep_32w_doppler / 256.0
        );
        println!(
            "  1-core KeyGen+pk_hash: {:>10.0} keygen/s ({:.2} us/key)",
            kg_1c,
            1e6 / kg_1c
        );
        println!(
            "  1-core Canonical:      {:>10.0} keygen/s ({:.2} us/key)",
            can_1c,
            1e6 / can_1c
        );
        println!(
            "  1-core Any (vanity):   {:>10.0} addr/s ({:.2} M/s)",
            any_1c,
            any_1c / 1e6
        );
        println!(
            "  1-core Any (doppler):  {:>10.0} addr/s ({:.2} M/s)",
            dop_1c,
            dop_1c / 1e6
        );
        println!(
            "  {}-thr Canonical:      {:>10.0} keygen/s ({:.2} M/s)",
            nthreads,
            can_mc,
            can_mc / 1e6
        );
        println!(
            "  {}-thr Any (vanity):   {:>10.0} addr/s ({:.2} M/s)",
            nthreads,
            any_mc,
            any_mc / 1e6
        );
    }
}
