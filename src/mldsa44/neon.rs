//! Apple Silicon / AArch64 NEON (+ ARMv8.2 SHA-3 & ARMv8 SHA-2) ML-DSA-44 backend.
//!
//! Architecture:
//! - 2-way parallel Keccak-f[1600] (`[uint64x2_t; 25]`):
//!   - ARMv8.2-A `sha3` fast path (`veor3q_u64`, `vrax1q_u64`, `vxarq_u64`, `vbcaxq_u64`),
//!     standard on Apple M1/M2/M3/M4/M5 and modern ARMv8.2+ servers.
//!   - Plain NEON fallback (`vsriq_n_u64` / `vbicq_u64`) when `sha3` is unavailable.
//! - 4x `i32` NEON NTT & INTT (with fused final `F_INTT_FROM_PW` scaling) using
//!   4-instruction `vmulq` + `vqdmulhq` + `vhsubq` Montgomery butterflies.
//! - 4-term fused-accumulator pointwise MAC (`vmull_s32` / `vmlal_s32` + `vmlal_high_s32`)
//!   with single Montgomery reduction per 4 products, and vectorized `Power2Round` + 10-bit pack.
//! - Dual-path hoisted SIMD-0759 SHA-256:
//!   - ARMv8 `sha2` hardware crypto (`vsha256hq_u32`, `vsha256h2q_u32`, `vsha256su0q_u32`,
//!     `vsha256su1q_u32`) for 2-way interleaved `pk_hash` and hoisted bump sweeps
//!     (Block-0 rounds 0..7 hoisted + 2-way interleaved Block 0 + 4-way interleaved
//!     Block 1 using precomputed `TYPED_SIGNER_W1_K`).
//!   - Plain NEON 4-way SIMD SHA-256 fallback when `sha2` is unavailable.

#![allow(clippy::missing_safety_doc)]

use super::params::BumpMode;
use crate::fast::MatchTargets;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use super::params::{
    verify_bump, F_INTT_FROM_PW, KECCAK_RC, Q, QINV, SHA256_IV, SHA256_K, TYPED_SIGNER_STATE_R2,
    TYPED_SIGNER_W1_K, ZETAS,
};

#[cfg(target_arch = "aarch64")]
use rand::{rngs::StdRng, RngCore, SeedableRng};

pub fn available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

pub fn has_sha3() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

pub fn has_sha2() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

// ─── Compile-time precomputed tables ────────────────────────────────────────

#[cfg(target_arch = "aarch64")]
const fn mont_mul_const(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let t = (prod as i32).wrapping_mul(QINV) as i64;
    ((prod - t * (Q as i64)) >> 32) as i32
}

#[cfg(target_arch = "aarch64")]
const ZETAS_QINV: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = ZETAS[i].wrapping_mul(QINV);
        i += 1;
    }
    out
};

#[cfg(target_arch = "aarch64")]
const NEG_ZETAS: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = -ZETAS[i];
        i += 1;
    }
    out
};

#[cfg(target_arch = "aarch64")]
const NEG_ZETAS_QINV: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = (-ZETAS[i]).wrapping_mul(QINV);
        i += 1;
    }
    out
};

#[cfg(target_arch = "aarch64")]
const F_INTT_QINV: i32 = F_INTT_FROM_PW.wrapping_mul(QINV);
#[cfg(target_arch = "aarch64")]
const F_INTT_ZETA1: i32 = mont_mul_const(-ZETAS[1], F_INTT_FROM_PW);
#[cfg(target_arch = "aarch64")]
const F_INTT_ZETA1_QINV: i32 = F_INTT_ZETA1.wrapping_mul(QINV);

/// Forward NTT `len = 2` twiddle vectors (`[z0, z0, z1, z1]`, 32 blocks of 8 coeffs).
#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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

/// Forward NTT `len = 1` twiddle vectors (`[z0, z1, z2, z3]` matching `vuzp1q`/`vuzp2q`).
#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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

/// Inverse NTT `len = 1` twiddle vectors (`-ZETAS[255 - g]` matching `vuzp1q`/`vuzp2q`).
#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
const ETA2_LUT: [i32; 16] = [2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 0];

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct ShaK4([[u32; 4]; 16]);

#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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

// ─── 2-Way Parallel Keccak-f[1600] (ARMv8.2 SHA-3 & Plain NEON) ─────────────

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "sha3")]
unsafe fn keccak_round_x2_sha3(a: &[uint64x2_t; 25], e: &mut [uint64x2_t; 25], rc: u64) {
    // Theta: 3-way XORs via EOR3, D via RAX1 (a ^ rol64(b, 1))
    let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
    let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
    let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
    let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
    let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);

    let d0 = vrax1q_u64(c4, c1);
    let d1 = vrax1q_u64(c0, c2);
    let d2 = vrax1q_u64(c1, c3);
    let d3 = vrax1q_u64(c2, c4);
    let d4 = vrax1q_u64(c3, c0);

    // Fused Theta XOR + Rho rotate via XAR (rol(x ^ d, R) == vxarq_u64::<{64 - R}>(x, d))
    // + Chi via BCAX (b0 ^ (~b1 & b2) == vbcaxq_u64(b0, b2, b1))

    // Row 0
    let b0 = veorq_u64(a[0], d0);
    let b1 = vxarq_u64::<20>(a[6], d1); // rol 44
    let b2 = vxarq_u64::<21>(a[12], d2); // rol 43
    let b3 = vxarq_u64::<43>(a[18], d3); // rol 21
    let b4 = vxarq_u64::<50>(a[24], d4); // rol 14
    e[0] = veorq_u64(vbcaxq_u64(b0, b2, b1), vdupq_n_u64(rc));
    e[1] = vbcaxq_u64(b1, b3, b2);
    e[2] = vbcaxq_u64(b2, b4, b3);
    e[3] = vbcaxq_u64(b3, b0, b4);
    e[4] = vbcaxq_u64(b4, b1, b0);

    // Row 1
    let b0 = vxarq_u64::<36>(a[3], d3); // rol 28
    let b1 = vxarq_u64::<44>(a[9], d4); // rol 20
    let b2 = vxarq_u64::<61>(a[10], d0); // rol 3
    let b3 = vxarq_u64::<19>(a[16], d1); // rol 45
    let b4 = vxarq_u64::<3>(a[22], d2); // rol 61
    e[5] = vbcaxq_u64(b0, b2, b1);
    e[6] = vbcaxq_u64(b1, b3, b2);
    e[7] = vbcaxq_u64(b2, b4, b3);
    e[8] = vbcaxq_u64(b3, b0, b4);
    e[9] = vbcaxq_u64(b4, b1, b0);

    // Row 2
    let b0 = vxarq_u64::<63>(a[1], d1); // rol 1
    let b1 = vxarq_u64::<58>(a[7], d2); // rol 6
    let b2 = vxarq_u64::<39>(a[13], d3); // rol 25
    let b3 = vxarq_u64::<56>(a[19], d4); // rol 8
    let b4 = vxarq_u64::<46>(a[20], d0); // rol 18
    e[10] = vbcaxq_u64(b0, b2, b1);
    e[11] = vbcaxq_u64(b1, b3, b2);
    e[12] = vbcaxq_u64(b2, b4, b3);
    e[13] = vbcaxq_u64(b3, b0, b4);
    e[14] = vbcaxq_u64(b4, b1, b0);

    // Row 3
    let b0 = vxarq_u64::<37>(a[4], d4); // rol 27
    let b1 = vxarq_u64::<28>(a[5], d0); // rol 36
    let b2 = vxarq_u64::<54>(a[11], d1); // rol 10
    let b3 = vxarq_u64::<49>(a[17], d2); // rol 15
    let b4 = vxarq_u64::<8>(a[23], d3); // rol 56
    e[15] = vbcaxq_u64(b0, b2, b1);
    e[16] = vbcaxq_u64(b1, b3, b2);
    e[17] = vbcaxq_u64(b2, b4, b3);
    e[18] = vbcaxq_u64(b3, b0, b4);
    e[19] = vbcaxq_u64(b4, b1, b0);

    // Row 4
    let b0 = vxarq_u64::<2>(a[2], d2); // rol 62
    let b1 = vxarq_u64::<9>(a[8], d3); // rol 55
    let b2 = vxarq_u64::<25>(a[14], d4); // rol 39
    let b3 = vxarq_u64::<23>(a[15], d0); // rol 41
    let b4 = vxarq_u64::<62>(a[21], d1); // rol 2
    e[20] = vbcaxq_u64(b0, b2, b1);
    e[21] = vbcaxq_u64(b1, b3, b2);
    e[22] = vbcaxq_u64(b2, b4, b3);
    e[23] = vbcaxq_u64(b3, b0, b4);
    e[24] = vbcaxq_u64(b4, b1, b0);
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "sha3")]
unsafe fn keccak_f1600_x2_sha3(st: &mut [uint64x2_t; 25]) {
    let mut tmp = [vdupq_n_u64(0); 25];
    for r in (0..24).step_by(2) {
        keccak_round_x2_sha3(st, &mut tmp, KECCAK_RC[r]);
        keccak_round_x2_sha3(&tmp, st, KECCAK_RC[r + 1]);
    }
}

#[cfg(target_arch = "aarch64")]
macro_rules! rol64_x2_neon {
    ($x:expr, $r:literal) => {{
        let v = $x;
        vsriq_n_u64::<{ 64 - $r }>(vshlq_n_u64::<$r>(v), v)
    }};
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn chi_neon(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    veorq_u64(a, vbicq_u64(c, b))
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn keccak_round_x2_neon(a: &[uint64x2_t; 25], e: &mut [uint64x2_t; 25], rc: u64) {
    let c0 = veorq_u64(veorq_u64(veorq_u64(a[0], a[5]), veorq_u64(a[10], a[15])), a[20]);
    let c1 = veorq_u64(veorq_u64(veorq_u64(a[1], a[6]), veorq_u64(a[11], a[16])), a[21]);
    let c2 = veorq_u64(veorq_u64(veorq_u64(a[2], a[7]), veorq_u64(a[12], a[17])), a[22]);
    let c3 = veorq_u64(veorq_u64(veorq_u64(a[3], a[8]), veorq_u64(a[13], a[18])), a[23]);
    let c4 = veorq_u64(veorq_u64(veorq_u64(a[4], a[9]), veorq_u64(a[14], a[19])), a[24]);

    let d0 = veorq_u64(c4, rol64_x2_neon!(c1, 1));
    let d1 = veorq_u64(c0, rol64_x2_neon!(c2, 1));
    let d2 = veorq_u64(c1, rol64_x2_neon!(c3, 1));
    let d3 = veorq_u64(c2, rol64_x2_neon!(c4, 1));
    let d4 = veorq_u64(c3, rol64_x2_neon!(c0, 1));

    let b0 = veorq_u64(a[0], d0);
    let b1 = rol64_x2_neon!(veorq_u64(a[6], d1), 44);
    let b2 = rol64_x2_neon!(veorq_u64(a[12], d2), 43);
    let b3 = rol64_x2_neon!(veorq_u64(a[18], d3), 21);
    let b4 = rol64_x2_neon!(veorq_u64(a[24], d4), 14);
    e[0] = veorq_u64(chi_neon(b0, b1, b2), vdupq_n_u64(rc));
    e[1] = chi_neon(b1, b2, b3);
    e[2] = chi_neon(b2, b3, b4);
    e[3] = chi_neon(b3, b4, b0);
    e[4] = chi_neon(b4, b0, b1);

    let b0 = rol64_x2_neon!(veorq_u64(a[3], d3), 28);
    let b1 = rol64_x2_neon!(veorq_u64(a[9], d4), 20);
    let b2 = rol64_x2_neon!(veorq_u64(a[10], d0), 3);
    let b3 = rol64_x2_neon!(veorq_u64(a[16], d1), 45);
    let b4 = rol64_x2_neon!(veorq_u64(a[22], d2), 61);
    e[5] = chi_neon(b0, b1, b2);
    e[6] = chi_neon(b1, b2, b3);
    e[7] = chi_neon(b2, b3, b4);
    e[8] = chi_neon(b3, b4, b0);
    e[9] = chi_neon(b4, b0, b1);

    let b0 = rol64_x2_neon!(veorq_u64(a[1], d1), 1);
    let b1 = rol64_x2_neon!(veorq_u64(a[7], d2), 6);
    let b2 = rol64_x2_neon!(veorq_u64(a[13], d3), 25);
    let b3 = rol64_x2_neon!(veorq_u64(a[19], d4), 8);
    let b4 = rol64_x2_neon!(veorq_u64(a[20], d0), 18);
    e[10] = chi_neon(b0, b1, b2);
    e[11] = chi_neon(b1, b2, b3);
    e[12] = chi_neon(b2, b3, b4);
    e[13] = chi_neon(b3, b4, b0);
    e[14] = chi_neon(b4, b0, b1);

    let b0 = rol64_x2_neon!(veorq_u64(a[4], d4), 27);
    let b1 = rol64_x2_neon!(veorq_u64(a[5], d0), 36);
    let b2 = rol64_x2_neon!(veorq_u64(a[11], d1), 10);
    let b3 = rol64_x2_neon!(veorq_u64(a[17], d2), 15);
    let b4 = rol64_x2_neon!(veorq_u64(a[23], d3), 56);
    e[15] = chi_neon(b0, b1, b2);
    e[16] = chi_neon(b1, b2, b3);
    e[17] = chi_neon(b2, b3, b4);
    e[18] = chi_neon(b3, b4, b0);
    e[19] = chi_neon(b4, b0, b1);

    let b0 = rol64_x2_neon!(veorq_u64(a[2], d2), 62);
    let b1 = rol64_x2_neon!(veorq_u64(a[8], d3), 55);
    let b2 = rol64_x2_neon!(veorq_u64(a[14], d4), 39);
    let b3 = rol64_x2_neon!(veorq_u64(a[15], d0), 41);
    let b4 = rol64_x2_neon!(veorq_u64(a[21], d1), 2);
    e[20] = chi_neon(b0, b1, b2);
    e[21] = chi_neon(b1, b2, b3);
    e[22] = chi_neon(b2, b3, b4);
    e[23] = chi_neon(b3, b4, b0);
    e[24] = chi_neon(b4, b0, b1);
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn keccak_f1600_x2_neon(st: &mut [uint64x2_t; 25]) {
    let mut tmp = [vdupq_n_u64(0); 25];
    for r in (0..24).step_by(2) {
        keccak_round_x2_neon(st, &mut tmp, KECCAK_RC[r]);
        keccak_round_x2_neon(&tmp, st, KECCAK_RC[r + 1]);
    }
}

// ─── 4x i32 NEON NTT, INTT, Pointwise MAC, Power2Round & Pack ───────────────

/// 4-instruction NEON Montgomery multiply by precomputed `(z, z_qinv)` using
/// `SQDMULH + VHSUB`: exact `(a * z - ((a * z_qinv) mod 2^32) * Q) >> 32`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mont_mul_4x_pre(
    a: int32x4_t,
    z: int32x4_t,
    z_qinv: int32x4_t,
    vq: int32x4_t,
) -> int32x4_t {
    let t = vmulq_s32(a, z_qinv);
    let h1 = vqdmulhq_s32(a, z);
    let h2 = vqdmulhq_s32(t, vq);
    vhsubq_s32(h1, h2)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mont_mul_4x_scalar(a: int32x4_t, z: i32, z_qinv: i32, vq: int32x4_t) -> int32x4_t {
    let t = vmulq_n_s32(a, z_qinv);
    let h1 = vqdmulhq_n_s32(a, z);
    let h2 = vqdmulhq_s32(t, vq);
    vhsubq_s32(h1, h2)
}

/// Forward NTT (FIPS 204 Algorithm 41) in 4x `i32` NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn ntt_neon(a: &mut [i32; 256]) {
    let vq = vdupq_n_s32(Q);
    let p = a.as_mut_ptr();
    let mut k = 0usize;

    // Layers len = 128, 64, 32, 16, 8, 4 (all multiples of 4)
    let mut len = 128usize;
    while len >= 4 {
        let mut start = 0usize;
        while start < 256 {
            k += 1;
            let z = ZETAS[k];
            let zq = ZETAS_QINV[k];
            let mut j = start;
            while j < start + len {
                let u = vld1q_s32(p.add(j));
                let v = vld1q_s32(p.add(j + len));
                let t = mont_mul_4x_scalar(v, z, zq, vq);
                vst1q_s32(p.add(j), vaddq_s32(u, t));
                vst1q_s32(p.add(j + len), vsubq_s32(u, t));
                j += 4;
            }
            start += 2 * len;
        }
        len >>= 1;
    }

    // Fused layers len = 2 and len = 1 in blocks of 8 coefficients (2 vectors).
    for b in 0..32 {
        let base = 8 * b;
        let v0 = vld1q_s32(p.add(base)); // [a0, a1, a2, a3]
        let v1 = vld1q_s32(p.add(base + 4)); // [a4, a5, a6, a7]

        // len = 2: pairs (0,2),(1,3) with z0 and (4,6),(5,7) with z1
        // Transpose 64-bit halves:
        // lo = [a0, a1, a4, a5], hi = [a2, a3, a6, a7]
        let lo = vcombine_s32(vget_low_s32(v0), vget_low_s32(v1));
        let hi = vcombine_s32(vget_high_s32(v0), vget_high_s32(v1));
        let z2 = vld1q_s32(NTT_L2_Z[b].as_ptr());
        let zq2 = vld1q_s32(NTT_L2_ZQ[b].as_ptr());
        let t2 = mont_mul_4x_pre(hi, z2, zq2, vq);
        let s0 = vaddq_s32(lo, t2); // [a0', a1', a4', a5']
        let s1 = vsubq_s32(lo, t2); // [a2', a3', a6', a7']
        // Restore order:
        // r0 = [a0', a1', a2', a3'], r1 = [a4', a5', a6', a7']
        let r0 = vcombine_s32(vget_low_s32(s0), vget_low_s32(s1));
        let r1 = vcombine_s32(vget_high_s32(s0), vget_high_s32(s1));

        // len = 1: pairs (0,1),(2,3),(4,5),(6,7)
        let ev = vuzp1q_s32(r0, r1); // [a0', a2', a4', a6']
        let od = vuzp2q_s32(r0, r1); // [a1', a3', a5', a7']
        let z1 = vld1q_s32(NTT_L1_Z[b].as_ptr());
        let zq1 = vld1q_s32(NTT_L1_ZQ[b].as_ptr());
        let t1 = mont_mul_4x_pre(od, z1, zq1, vq);
        let pe = vaddq_s32(ev, t1);
        let po = vsubq_s32(ev, t1);
        let out0 = vzip1q_s32(pe, po);
        let out1 = vzip2q_s32(pe, po);

        vst1q_s32(p.add(base), out0);
        vst1q_s32(p.add(base + 4), out1);
    }
}

/// Inverse NTT (FIPS 204 Algorithm 42) fused with `F_INTT_FROM_PW` scaling in NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn invntt_from_pw_neon(a: &mut [i32; 256]) {
    let vq = vdupq_n_s32(Q);
    let p = a.as_mut_ptr();

    // Fused layers len = 1 and len = 2 in blocks of 8 coefficients.
    for b in 0..32 {
        let base = 8 * b;
        let v0 = vld1q_s32(p.add(base));
        let v1 = vld1q_s32(p.add(base + 4));

        // len = 1
        let ev = vuzp1q_s32(v0, v1);
        let od = vuzp2q_s32(v0, v1);
        let z1 = vld1q_s32(INTT_L1_Z[b].as_ptr());
        let zq1 = vld1q_s32(INTT_L1_ZQ[b].as_ptr());
        let pe = vaddq_s32(ev, od);
        let po = mont_mul_4x_pre(vsubq_s32(ev, od), z1, zq1, vq);
        let r0 = vzip1q_s32(pe, po);
        let r1 = vzip2q_s32(pe, po);

        // len = 2
        let lo = vcombine_s32(vget_low_s32(r0), vget_low_s32(r1));
        let hi = vcombine_s32(vget_high_s32(r0), vget_high_s32(r1));
        let z2 = vld1q_s32(INTT_L2_Z[b].as_ptr());
        let zq2 = vld1q_s32(INTT_L2_ZQ[b].as_ptr());
        let s0 = vaddq_s32(lo, hi);
        let s1 = mont_mul_4x_pre(vsubq_s32(lo, hi), z2, zq2, vq);
        let out0 = vcombine_s32(vget_low_s32(s0), vget_low_s32(s1));
        let out1 = vcombine_s32(vget_high_s32(s0), vget_high_s32(s1));

        vst1q_s32(p.add(base), out0);
        vst1q_s32(p.add(base + 4), out1);
    }

    // Layers len = 4, 8, 16, 32, 64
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
                let u = vld1q_s32(p.add(j));
                let v = vld1q_s32(p.add(j + len));
                vst1q_s32(p.add(j), vaddq_s32(u, v));
                vst1q_s32(p.add(j + len), mont_mul_4x_scalar(vsubq_s32(u, v), z, zq, vq));
                j += 4;
            }
            start += 2 * len;
        }
        len <<= 1;
    }

    // Final layer len = 128 fused with F_INTT_FROM_PW scaling!
    // a'[j] = mont_mul(u + v, F_INTT_FROM_PW)
    // a'[j + 128] = mont_mul(u - v, mont_mul(-ZETAS[1], F_INTT_FROM_PW))
    let mut j = 0usize;
    while j < 128 {
        let u = vld1q_s32(p.add(j));
        let v = vld1q_s32(p.add(j + 128));
        let lo = mont_mul_4x_scalar(vaddq_s32(u, v), F_INTT_FROM_PW, F_INTT_QINV, vq);
        let hi = mont_mul_4x_scalar(vsubq_s32(u, v), F_INTT_ZETA1, F_INTT_ZETA1_QINV, vq);
        vst1q_s32(p.add(j), lo);
        vst1q_s32(p.add(j + 128), hi);
        j += 4;
    }
}

/// 4-term fused-accumulator pointwise MAC in NEON:
/// `out[k] = reduce32(mont_reduce(sum_{j=0..4} a[j][k] * s1[j][k]))`.
/// Only 1 Montgomery reduction + 1 `reduce32` per 4 products!
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn pointwise_mac4_reduce_neon(
    a_row: &[[i32; 256]; 4],
    s1_hat: &[[i32; 256]; 4],
    out: &mut [i32; 256],
) {
    let vq_s32 = vdup_n_s32(Q);
    let vq_q = vdupq_n_s32(Q);
    let vqinv = vdupq_n_s32(QINV);
    let vbias = vdupq_n_s32(1 << 22);

    let a0p = a_row[0].as_ptr();
    let a1p = a_row[1].as_ptr();
    let a2p = a_row[2].as_ptr();
    let a3p = a_row[3].as_ptr();
    let s0p = s1_hat[0].as_ptr();
    let s1p = s1_hat[1].as_ptr();
    let s2p = s1_hat[2].as_ptr();
    let s3p = s1_hat[3].as_ptr();
    let op = out.as_mut_ptr();

    let mut i = 0usize;
    while i < 256 {
        let a0 = vld1q_s32(a0p.add(i));
        let s0 = vld1q_s32(s0p.add(i));
        let mut lo = vmull_s32(vget_low_s32(a0), vget_low_s32(s0));
        let mut hi = vmull_high_s32(a0, s0);

        let a1 = vld1q_s32(a1p.add(i));
        let s1 = vld1q_s32(s1p.add(i));
        lo = vmlal_s32(lo, vget_low_s32(a1), vget_low_s32(s1));
        hi = vmlal_high_s32(hi, a1, s1);

        let a2 = vld1q_s32(a2p.add(i));
        let s2 = vld1q_s32(s2p.add(i));
        lo = vmlal_s32(lo, vget_low_s32(a2), vget_low_s32(s2));
        hi = vmlal_high_s32(hi, a2, s2);

        let a3 = vld1q_s32(a3p.add(i));
        let s3 = vld1q_s32(s3p.add(i));
        lo = vmlal_s32(lo, vget_low_s32(a3), vget_low_s32(s3));
        hi = vmlal_high_s32(hi, a3, s3);

        // Single Montgomery reduction on (lo, hi)
        let prod_lo = vcombine_s32(vmovn_s64(lo), vmovn_s64(hi));
        let t = vmulq_s32(prod_lo, vqinv);
        let lo_red = vmlsl_s32(lo, vget_low_s32(t), vq_s32);
        let hi_red = vmlsl_s32(hi, vget_high_s32(t), vq_s32);
        let res = vcombine_s32(vshrn_n_s64::<32>(lo_red), vshrn_n_s64::<32>(hi_red));

        // reduce32(res) = res - ((res + (1<<22)) >> 23) * Q
        let qk = vshrq_n_s32::<23>(vaddq_s32(res, vbias));
        let reduced = vmlsq_s32(res, qk, vq_q);
        vst1q_s32(op.add(i), reduced);
        i += 4;
    }
}

/// Add `s2`, `caddq`, `Power2Round_hi`, and 10-bit pack 256 coeffs -> 320 bytes.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn add_s2_round_pack_t1_neon(t: &[i32; 256], s2: &[i32; 256], out: &mut [u8; 320]) {
    let vq = vdupq_n_s32(Q);
    let v4095 = vdupq_n_s32(4095);
    let tp = t.as_ptr();
    let sp = s2.as_ptr();
    let op = out.as_mut_ptr();

    for i in 0..64 {
        let base = 4 * i;
        let sum = vaddq_s32(vld1q_s32(tp.add(base)), vld1q_s32(sp.add(base)));
        let mask = vshrq_n_s32::<31>(sum);
        let r = vaddq_s32(sum, vandq_s32(mask, vq));
        let t1 = vshrq_n_s32::<13>(vaddq_s32(r, v4095));

        let c0 = vgetq_lane_s32::<0>(t1) as u32;
        let c1 = vgetq_lane_s32::<1>(t1) as u32;
        let c2 = vgetq_lane_s32::<2>(t1) as u32;
        let c3 = vgetq_lane_s32::<3>(t1) as u32;

        let o = 5 * i;
        *op.add(o) = c0 as u8;
        *op.add(o + 1) = ((c0 >> 8) | (c1 << 2)) as u8;
        *op.add(o + 2) = ((c1 >> 6) | (c2 << 4)) as u8;
        *op.add(o + 3) = ((c2 >> 4) | (c3 << 6)) as u8;
        *op.add(o + 4) = (c3 >> 2) as u8;
    }
}

// ─── 2-Way ExpandSeed, ExpandS, ExpandA ─────────────────────────────────────

#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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

/// Expand 2 seeds simultaneously via 2-way Keccak-f[1600].
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn expand_seeds_2x<const SHA3: bool>(
    seeds: &[[u8; 32]; 2],
) -> ([[u64; 4]; 2], [[u64; 8]; 2]) {
    let mut st = [vdupq_n_u64(0); 25];
    for i in 0..4 {
        let v0 = u64::from_le_bytes(seeds[0][8 * i..8 * i + 8].try_into().unwrap());
        let v1 = u64::from_le_bytes(seeds[1][8 * i..8 * i + 8].try_into().unwrap());
        st[i] = vsetq_lane_u64::<1>(v1, vdupq_n_u64(v0));
    }
    st[4] = vdupq_n_u64(0x001F_0404u64);
    st[16] = vdupq_n_u64(0x8000_0000_0000_0000u64);

    if SHA3 {
        keccak_f1600_x2_sha3(&mut st);
    } else {
        keccak_f1600_x2_neon(&mut st);
    }

    let mut rho = [[0u64; 4]; 2];
    let mut rhop = [[0u64; 8]; 2];
    for i in 0..4 {
        rho[0][i] = vgetq_lane_u64::<0>(st[i]);
        rho[1][i] = vgetq_lane_u64::<1>(st[i]);
    }
    for i in 0..8 {
        rhop[0][i] = vgetq_lane_u64::<0>(st[4 + i]);
        rhop[1][i] = vgetq_lane_u64::<1>(st[4 + i]);
    }
    (rho, rhop)
}

/// Sample 2 secret polynomials `(nonce0, nonce1)` simultaneously from `rho_prime`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn expand_s_pair<const SHA3: bool>(
    rho_prime: &[u64; 8],
    nonce0: u16,
    nonce1: u16,
    out0: &mut [i32; 256],
    out1: &mut [i32; 256],
) {
    let mut st = [vdupq_n_u64(0); 25];
    for i in 0..8 {
        st[i] = vdupq_n_u64(rho_prime[i]);
    }
    let w8_0 = (nonce0 as u64) | (0x1Fu64 << 16);
    let w8_1 = (nonce1 as u64) | (0x1Fu64 << 16);
    st[8] = vsetq_lane_u64::<1>(w8_1, vdupq_n_u64(w8_0));
    st[16] = vdupq_n_u64(0x8000_0000_0000_0000u64);

    let mut c0 = 0usize;
    let mut c1 = 0usize;
    let mut lane0 = [0u64; 17];
    let mut lane1 = [0u64; 17];

    while c0 < 256 || c1 < 256 {
        if SHA3 {
            keccak_f1600_x2_sha3(&mut st);
        } else {
            keccak_f1600_x2_neon(&mut st);
        }
        for i in 0..17 {
            lane0[i] = vgetq_lane_u64::<0>(st[i]);
            lane1[i] = vgetq_lane_u64::<1>(st[i]);
        }
        rej_eta2_lane(&lane0, out0, &mut c0);
        rej_eta2_lane(&lane1, out1, &mut c1);
    }
}

/// Sample 2 matrix polynomials `A[i][j0]` and `A[i][j1]` simultaneously.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn expand_a_pair<const SHA3: bool>(
    rho: &[u64; 4],
    row: u8,
    j0: u8,
    j1: u8,
    out0: &mut [i32; 256],
    out1: &mut [i32; 256],
) {
    let mut st = [vdupq_n_u64(0); 25];
    for i in 0..4 {
        st[i] = vdupq_n_u64(rho[i]);
    }
    let w4_0 = (j0 as u64) | ((row as u64) << 8) | (0x1Fu64 << 16);
    let w4_1 = (j1 as u64) | ((row as u64) << 8) | (0x1Fu64 << 16);
    st[4] = vsetq_lane_u64::<1>(w4_1, vdupq_n_u64(w4_0));
    st[20] = vdupq_n_u64(0x8000_0000_0000_0000u64);

    let mut c0 = 0usize;
    let mut c1 = 0usize;
    let mut lane0 = [0u64; 21];
    let mut lane1 = [0u64; 21];

    while c0 < 256 || c1 < 256 {
        if SHA3 {
            keccak_f1600_x2_sha3(&mut st);
        } else {
            keccak_f1600_x2_neon(&mut st);
        }
        for i in 0..21 {
            lane0[i] = vgetq_lane_u64::<0>(st[i]);
            lane1[i] = vgetq_lane_u64::<1>(st[i]);
        }
        rej_uniform_lane(&lane0, out0, &mut c0);
        rej_uniform_lane(&lane1, out1, &mut c1);
    }
}

// ─── ARMv8 Hardware SHA-256 (`sha2` feature) ────────────────────────────────

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "sha2")]
unsafe fn sha2_load_be(ptr: *const u8) -> uint32x4_t {
    vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr)))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "sha2")]
unsafe fn sha2_compress_block(abcd: &mut uint32x4_t, efgh: &mut uint32x4_t, block: &[u8; 64]) {
    let bp = block.as_ptr();
    let kp = SHA256_K4.0.as_ptr() as *const u32;

    let mut w0 = sha2_load_be(bp);
    let mut w1 = sha2_load_be(bp.add(16));
    let mut w2 = sha2_load_be(bp.add(32));
    let mut w3 = sha2_load_be(bp.add(48));

    let abcd_save = *abcd;
    let efgh_save = *efgh;
    let mut s0 = abcd_save;
    let mut s1 = efgh_save;

    macro_rules! round4 {
        ($w:expr, $kidx:expr) => {{
            let wk = vaddq_u32($w, vld1q_u32(kp.add($kidx * 4)));
            let t = s0;
            s0 = vsha256hq_u32(s0, s1, wk);
            s1 = vsha256h2q_u32(s1, t, wk);
        }};
    }

    macro_rules! sched {
        ($a:ident, $b:ident, $c:ident, $d:ident) => {{
            $a = vsha256su1q_u32(vsha256su0q_u32($a, $b), $c, $d);
        }};
    }

    round4!(w0, 0);
    sched!(w0, w1, w2, w3);
    round4!(w1, 1);
    sched!(w1, w2, w3, w0);
    round4!(w2, 2);
    sched!(w2, w3, w0, w1);
    round4!(w3, 3);
    sched!(w3, w0, w1, w2);

    round4!(w0, 4);
    sched!(w0, w1, w2, w3);
    round4!(w1, 5);
    sched!(w1, w2, w3, w0);
    round4!(w2, 6);
    sched!(w2, w3, w0, w1);
    round4!(w3, 7);
    sched!(w3, w0, w1, w2);

    round4!(w0, 8);
    sched!(w0, w1, w2, w3);
    round4!(w1, 9);
    sched!(w1, w2, w3, w0);
    round4!(w2, 10);
    sched!(w2, w3, w0, w1);
    round4!(w3, 11);
    sched!(w3, w0, w1, w2);

    round4!(w0, 12);
    round4!(w1, 13);
    round4!(w2, 14);
    round4!(w3, 15);

    *abcd = vaddq_u32(s0, abcd_save);
    *efgh = vaddq_u32(s1, efgh_save);
}

/// Hoisted ARMv8 `sha2` SIMD-0759 typed-signer bump sweeper.
/// Hoists Block-0 rounds 0..7 and `su0(w0_3, w4_7)`, then evaluates 2 bumps
/// interleaved through Block 0 (rounds 8..63) and Block 1 (precomputed `W1_K`).
#[cfg(target_arch = "aarch64")]
struct HoistedSha2 {
    abcd_r7: uint32x4_t,
    efgh_r7: uint32x4_t,
    su0_0: uint32x4_t, // vsha256su0q_u32(w0_3, w4_7)
    w4_7: uint32x4_t,
    w8_11_base: uint32x4_t, // lane 3 = pk_hash[31] << 24
    iv_abcd: uint32x4_t,
    iv_efgh: uint32x4_t,
}

#[cfg(target_arch = "aarch64")]
impl HoistedSha2 {
    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn new(pk_hash: &[u8; 32]) -> Self {
        let kp = SHA256_K4.0.as_ptr() as *const u32;
        let iv_abcd = vld1q_u32(SHA256_IV.as_ptr());
        let iv_efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));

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

        let w0_3 = vld1q_u32([w0, w1, w2, w3].as_ptr());
        let w4_7 = vld1q_u32([w4, w5, w6, w7].as_ptr());
        let w8_11_base = vld1q_u32([w8, w9, w10, w11_hi].as_ptr());

        // Rounds 0..3
        let wk0 = vaddq_u32(w0_3, vld1q_u32(kp));
        let abcd_r3 = vsha256hq_u32(iv_abcd, iv_efgh, wk0);
        let efgh_r3 = vsha256h2q_u32(iv_efgh, iv_abcd, wk0);

        // Rounds 4..7
        let wk1 = vaddq_u32(w4_7, vld1q_u32(kp.add(4)));
        let abcd_r7 = vsha256hq_u32(abcd_r3, efgh_r3, wk1);
        let efgh_r7 = vsha256h2q_u32(efgh_r3, abcd_r3, wk1);

        let su0_0 = vsha256su0q_u32(w0_3, w4_7);

        Self {
            abcd_r7,
            efgh_r7,
            su0_0,
            w4_7,
            w8_11_base,
            iv_abcd,
            iv_efgh,
        }
    }

    /// Evaluate 2 bumps `(b0, b1)` interleaved through Block 0 + Block 1,
    /// returning the 2 raw 32-byte address candidates (in big-endian byte order).
    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn eval_2x(&self, b0: u8, b1: u8) -> ([u8; 32], [u8; 32]) {
        let kp = SHA256_K4.0.as_ptr() as *const u32;
        let w1kp = TYPED_SIGNER_W1_K4.0.as_ptr() as *const u32;
        let zero = vdupq_n_u32(0);

        let mut a0 = self.abcd_r7;
        let mut e0 = self.efgh_r7;
        let mut a1 = self.abcd_r7;
        let mut e1 = self.efgh_r7;

        let mut w2_0 = vsetq_lane_u32::<3>(
            vgetq_lane_u32::<3>(self.w8_11_base) | ((b0 as u32) << 16),
            self.w8_11_base,
        );
        let mut w2_1 = vsetq_lane_u32::<3>(
            vgetq_lane_u32::<3>(self.w8_11_base) | ((b1 as u32) << 16),
            self.w8_11_base,
        );
        let mut w3_0 = zero;
        let mut w3_1 = zero;

        // w0_16_19 = su1(su0(w0_3, w4_7), w8_11, 0)
        let mut w0_0 = vsha256su1q_u32(self.su0_0, w2_0, zero);
        let mut w0_1 = vsha256su1q_u32(self.su0_0, w2_1, zero);
        let mut w1_0 = vsha256su1q_u32(vsha256su0q_u32(self.w4_7, w2_0), zero, w0_0);
        let mut w1_1 = vsha256su1q_u32(vsha256su0q_u32(self.w4_7, w2_1), zero, w0_1);

        macro_rules! r4_2x {
            ($wa:expr, $wb:expr, $kidx:expr) => {{
                let k = vld1q_u32(kp.add($kidx * 4));
                let wk0 = vaddq_u32($wa, k);
                let wk1 = vaddq_u32($wb, k);
                let t0 = a0;
                let t1 = a1;
                a0 = vsha256hq_u32(a0, e0, wk0);
                e0 = vsha256h2q_u32(e0, t0, wk0);
                a1 = vsha256hq_u32(a1, e1, wk1);
                e1 = vsha256h2q_u32(e1, t1, wk1);
            }};
        }
        macro_rules! sc_2x {
            ($x0:ident, $x1:ident, $y0:ident, $y1:ident, $z0:ident, $z1:ident, $u0:ident, $u1:ident) => {{
                $x0 = vsha256su1q_u32(vsha256su0q_u32($x0, $y0), $z0, $u0);
                $x1 = vsha256su1q_u32(vsha256su0q_u32($x1, $y1), $z1, $u1);
            }};
        }

        // Rounds 8..15
        r4_2x!(w2_0, w2_1, 2);
        sc_2x!(w2_0, w2_1, w3_0, w3_1, w0_0, w0_1, w1_0, w1_1);
        r4_2x!(w3_0, w3_1, 3);
        sc_2x!(w3_0, w3_1, w0_0, w0_1, w1_0, w1_1, w2_0, w2_1);

        // Rounds 16..31
        r4_2x!(w0_0, w0_1, 4);
        sc_2x!(w0_0, w0_1, w1_0, w1_1, w2_0, w2_1, w3_0, w3_1);
        r4_2x!(w1_0, w1_1, 5);
        sc_2x!(w1_0, w1_1, w2_0, w2_1, w3_0, w3_1, w0_0, w0_1);
        r4_2x!(w2_0, w2_1, 6);
        sc_2x!(w2_0, w2_1, w3_0, w3_1, w0_0, w0_1, w1_0, w1_1);
        r4_2x!(w3_0, w3_1, 7);
        sc_2x!(w3_0, w3_1, w0_0, w0_1, w1_0, w1_1, w2_0, w2_1);

        // Rounds 32..47
        r4_2x!(w0_0, w0_1, 8);
        sc_2x!(w0_0, w0_1, w1_0, w1_1, w2_0, w2_1, w3_0, w3_1);
        r4_2x!(w1_0, w1_1, 9);
        sc_2x!(w1_0, w1_1, w2_0, w2_1, w3_0, w3_1, w0_0, w0_1);
        r4_2x!(w2_0, w2_1, 10);
        sc_2x!(w2_0, w2_1, w3_0, w3_1, w0_0, w0_1, w1_0, w1_1);
        r4_2x!(w3_0, w3_1, 11);
        sc_2x!(w3_0, w3_1, w0_0, w0_1, w1_0, w1_1, w2_0, w2_1);

        // Rounds 48..63
        r4_2x!(w0_0, w0_1, 12);
        r4_2x!(w1_0, w1_1, 13);
        r4_2x!(w2_0, w2_1, 14);
        r4_2x!(w3_0, w3_1, 15);

        let h0_a = vaddq_u32(a0, self.iv_abcd);
        let h0_e = vaddq_u32(e0, self.iv_efgh);
        let h1_a = vaddq_u32(a1, self.iv_abcd);
        let h1_e = vaddq_u32(e1, self.iv_efgh);

        // Block 1: 100% precomputed W1_K, zero message schedule!
        a0 = h0_a;
        e0 = h0_e;
        a1 = h1_a;
        e1 = h1_e;

        for idx in 0..16 {
            let wk = vld1q_u32(w1kp.add(idx * 4));
            let t0 = a0;
            let t1 = a1;
            a0 = vsha256hq_u32(a0, e0, wk);
            e0 = vsha256h2q_u32(e0, t0, wk);
            a1 = vsha256hq_u32(a1, e1, wk);
            e1 = vsha256h2q_u32(e1, t1, wk);
        }

        let d0_a = vaddq_u32(a0, h0_a);
        let d0_e = vaddq_u32(e0, h0_e);
        let d1_a = vaddq_u32(a1, h1_a);
        let d1_e = vaddq_u32(e1, h1_e);

        let mut addr0 = [0u8; 32];
        let mut addr1 = [0u8; 32];
        vst1q_u8(addr0.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(d0_a)));
        vst1q_u8(addr0.as_mut_ptr().add(16), vrev32q_u8(vreinterpretq_u8_u32(d0_e)));
        vst1q_u8(addr1.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(d1_a)));
        vst1q_u8(addr1.as_mut_ptr().add(16), vrev32q_u8(vreinterpretq_u8_u32(d1_e)));
        (addr0, addr1)
    }
}

/// Fast Doppler segment check directly on 32-byte address.
#[cfg(target_arch = "aarch64")]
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

// ─── Plain NEON 4-Way Hoisted SHA-256 Fallback (when `sha2` unavailable) ────

#[cfg(target_arch = "aarch64")]
macro_rules! rotr32_x4 {
    ($x:expr, $r:literal) => {{
        let v = $x;
        vsriq_n_u32::<$r>(vshlq_n_u32::<{ 32 - $r }>(v), v)
    }};
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sha256_sig0_x4(x: uint32x4_t) -> uint32x4_t {
    veorq_u32(veorq_u32(rotr32_x4!(x, 7), rotr32_x4!(x, 18)), vshrq_n_u32::<3>(x))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sha256_sig1_x4(x: uint32x4_t) -> uint32x4_t {
    veorq_u32(veorq_u32(rotr32_x4!(x, 17), rotr32_x4!(x, 19)), vshrq_n_u32::<10>(x))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sha256_ep0_x4(x: uint32x4_t) -> uint32x4_t {
    veorq_u32(veorq_u32(rotr32_x4!(x, 2), rotr32_x4!(x, 13)), rotr32_x4!(x, 22))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sha256_ep1_x4(x: uint32x4_t) -> uint32x4_t {
    veorq_u32(veorq_u32(rotr32_x4!(x, 6), rotr32_x4!(x, 11)), rotr32_x4!(x, 25))
}

#[cfg(target_arch = "aarch64")]
struct HoistedNeon4 {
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

#[cfg(target_arch = "aarch64")]
impl HoistedNeon4 {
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

    #[inline(always)]
    unsafe fn eval_4x(&self, bumps: [u8; 4]) -> [[u8; 32]; 4] {
        let mut w = [vdupq_n_u32(0); 64];
        w[10] = vdupq_n_u32(self.w10);
        let w11 = vld1q_u32(
            [
                self.w11_hi | ((bumps[0] as u32) << 16),
                self.w11_hi | ((bumps[1] as u32) << 16),
                self.w11_hi | ((bumps[2] as u32) << 16),
                self.w11_hi | ((bumps[3] as u32) << 16),
            ]
            .as_ptr(),
        );
        w[11] = w11;
        w[16] = vdupq_n_u32(self.w16);
        w[17] = vdupq_n_u32(self.w17);
        w[18] = vaddq_u32(vdupq_n_u32(self.w18_base), w11);
        w[19] = vdupq_n_u32(self.w19);
        w[20] = vaddq_u32(sha256_sig1_x4(w[18]), vdupq_n_u32(self.w20_base));
        w[21] = vdupq_n_u32(self.w21);
        w[22] = vaddq_u32(sha256_sig1_x4(w[20]), vdupq_n_u32(self.w22_base));
        w[23] = vdupq_n_u32(self.w23);
        w[24] = vaddq_u32(sha256_sig1_x4(w[22]), vdupq_n_u32(self.w24_base));
        w[25] = vaddq_u32(vdupq_n_u32(self.w25_base), w[18]);

        for t in 26..64 {
            w[t] = vaddq_u32(
                vaddq_u32(sha256_sig1_x4(w[t - 2]), w[t - 7]),
                vaddq_u32(sha256_sig0_x4(w[t - 15]), w[t - 16]),
            );
        }

        let mut a = vdupq_n_u32(self.state_r10[0]);
        let mut b = vdupq_n_u32(self.state_r10[1]);
        let mut c = vdupq_n_u32(self.state_r10[2]);
        let mut d = vdupq_n_u32(self.state_r10[3]);
        let mut e = vdupq_n_u32(self.state_r10[4]);
        let mut f = vdupq_n_u32(self.state_r10[5]);
        let mut g = vdupq_n_u32(self.state_r10[6]);
        let mut h = vdupq_n_u32(self.state_r10[7]);

        macro_rules! round_x4 {
            ($wk:expr) => {{
                let ch = vbslq_u32(e, f, g);
                let maj = vbslq_u32(veorq_u32(a, b), c, a);
                let t1 = vaddq_u32(vaddq_u32(h, sha256_ep1_x4(e)), vaddq_u32(ch, $wk));
                let t2 = vaddq_u32(sha256_ep0_x4(a), maj);
                h = g;
                g = f;
                f = e;
                e = vaddq_u32(d, t1);
                d = c;
                c = b;
                b = a;
                a = vaddq_u32(t1, t2);
            }};
        }

        round_x4!(vaddq_u32(w11, vdupq_n_u32(SHA256_K[11])));
        round_x4!(vdupq_n_u32(SHA256_K[12]));
        round_x4!(vdupq_n_u32(SHA256_K[13]));
        round_x4!(vdupq_n_u32(SHA256_K[14]));
        round_x4!(vdupq_n_u32(SHA256_K[15]));
        for r in 16..64 {
            round_x4!(vaddq_u32(w[r], vdupq_n_u32(SHA256_K[r])));
        }

        let h0 = vaddq_u32(vdupq_n_u32(SHA256_IV[0]), a);
        let h1 = vaddq_u32(vdupq_n_u32(SHA256_IV[1]), b);
        let h2 = vaddq_u32(vdupq_n_u32(SHA256_IV[2]), c);
        let h3 = vaddq_u32(vdupq_n_u32(SHA256_IV[3]), d);
        let h4 = vaddq_u32(vdupq_n_u32(SHA256_IV[4]), e);
        let h5 = vaddq_u32(vdupq_n_u32(SHA256_IV[5]), f);
        let h6 = vaddq_u32(vdupq_n_u32(SHA256_IV[6]), g);
        let h7 = vaddq_u32(vdupq_n_u32(SHA256_IV[7]), h);

        a = h0;
        b = h1;
        c = h2;
        d = h3;
        e = h4;
        f = h5;
        g = h6;
        h = h7;

        for r in 0..64 {
            round_x4!(vdupq_n_u32(TYPED_SIGNER_W1_K[r]));
        }

        let d_vecs = [
            vaddq_u32(h0, a),
            vaddq_u32(h1, b),
            vaddq_u32(h2, c),
            vaddq_u32(h3, d),
            vaddq_u32(h4, e),
            vaddq_u32(h5, f),
            vaddq_u32(h6, g),
            vaddq_u32(h7, h),
        ];

        let mut out = [[0u8; 32]; 4];
        for wi in 0..8 {
            let mut lanes = [0u32; 4];
            vst1q_u32(lanes.as_mut_ptr(), d_vecs[wi]);
            for l in 0..4 {
                out[l][4 * wi..4 * wi + 4].copy_from_slice(&lanes[l].to_be_bytes());
            }
        }
        out
    }
}

// ─── Batched 2-Key ML-DSA-44 KeyGen -> pk_hash ──────────────────────────────

/// Compute `SHA-256(pk)` for 2 independent ML-DSA-44 seeds in parallel using
/// NEON (+ ARMv8.2 SHA-3 and ARMv8 SHA-2 when available).
#[cfg(target_arch = "aarch64")]
pub unsafe fn keygen_pk_hash_2x(seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    match (has_sha3(), has_sha2()) {
        (true, true) => keygen_pk_hash_2x_impl::<true, true>(seeds),
        (true, false) => keygen_pk_hash_2x_impl::<true, false>(seeds),
        (false, true) => keygen_pk_hash_2x_impl::<false, true>(seeds),
        (false, false) => keygen_pk_hash_2x_impl::<false, false>(seeds),
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn keygen_pk_hash_2x(_seeds: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
    unreachable!("NEON backend called on non-aarch64 target")
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn keygen_pk_hash_2x_impl<const SHA3: bool, const SHA2: bool>(
    seeds: &[[u8; 32]; 2],
) -> [[u8; 32]; 2] {
    let (rho, rhop) = expand_seeds_2x::<SHA3>(seeds);
    let mut out = [[0u8; 32]; 2];

    for key in 0..2 {
        let mut s1_hat = [[0i32; 256]; 4];
        let mut s2 = [[0i32; 256]; 4];

        // Expand s1[0..4] and s2[0..4] in 4 x 2-way Keccak pairs
        {
            let (s1_01, s1_23) = s1_hat.split_at_mut(2);
            let (s1_0, s1_1) = s1_01.split_at_mut(1);
            let (s1_2, s1_3) = s1_23.split_at_mut(1);
            expand_s_pair::<SHA3>(&rhop[key], 0, 1, &mut s1_0[0], &mut s1_1[0]);
            expand_s_pair::<SHA3>(&rhop[key], 2, 3, &mut s1_2[0], &mut s1_3[0]);
        }
        for j in 0..4 {
            ntt_neon(&mut s1_hat[j]);
        }
        {
            let (s2_01, s2_23) = s2.split_at_mut(2);
            let (s2_0, s2_1) = s2_01.split_at_mut(1);
            let (s2_2, s2_3) = s2_23.split_at_mut(1);
            expand_s_pair::<SHA3>(&rhop[key], 4, 5, &mut s2_0[0], &mut s2_1[0]);
            expand_s_pair::<SHA3>(&rhop[key], 6, 7, &mut s2_2[0], &mut s2_3[0]);
        }

        // Incremental SHA-256 of pk = rho[32] || t1[0..4 * 320]
        let mut carry = [0u8; 32];
        for i in 0..4 {
            carry[8 * i..8 * i + 8].copy_from_slice(&rho[key][i].to_le_bytes());
        }

        let mut sha_abcd = vld1q_u32(SHA256_IV.as_ptr());
        let mut sha_efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));
        let mut fallback_hasher = if !SHA2 {
            let mut h = <sha2::Sha256 as sha2::Digest>::new();
            sha2::Digest::update(&mut h, &carry);
            Some(h)
        } else {
            None
        };

        let mut a_row = [[0i32; 256]; 4];
        let mut t_row = [0i32; 256];
        let mut t1_packed = [0u8; 320];
        let mut blk = [0u8; 64];

        for row in 0..4 {
            {
                let (a01, a23) = a_row.split_at_mut(2);
                let (a0, a1) = a01.split_at_mut(1);
                let (a2, a3) = a23.split_at_mut(1);
                expand_a_pair::<SHA3>(&rho[key], row as u8, 0, 1, &mut a0[0], &mut a1[0]);
                expand_a_pair::<SHA3>(&rho[key], row as u8, 2, 3, &mut a2[0], &mut a3[0]);
            }
            pointwise_mac4_reduce_neon(&a_row, &s1_hat, &mut t_row);
            invntt_from_pw_neon(&mut t_row);
            add_s2_round_pack_t1_neon(&t_row, &s2[row], &mut t1_packed);

            if SHA2 {
                blk[0..32].copy_from_slice(&carry);
                blk[32..64].copy_from_slice(&t1_packed[0..32]);
                sha2_compress_block(&mut sha_abcd, &mut sha_efgh, &blk);
                for b in 0..4 {
                    let slice: &[u8; 64] = t1_packed[32 + b * 64..32 + (b + 1) * 64]
                        .try_into()
                        .unwrap();
                    sha2_compress_block(&mut sha_abcd, &mut sha_efgh, slice);
                }
                carry.copy_from_slice(&t1_packed[288..320]);
            } else if let Some(ref mut h) = fallback_hasher {
                sha2::Digest::update(h, &t1_packed);
            }
        }

        if SHA2 {
            blk = [0u8; 64];
            blk[0..32].copy_from_slice(&carry);
            blk[32] = 0x80;
            blk[62] = 0x29; // 1312 * 8 = 10496 = 0x2900
            blk[63] = 0x00;
            sha2_compress_block(&mut sha_abcd, &mut sha_efgh, &blk);
            vst1q_u8(out[key].as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(sha_abcd)));
            vst1q_u8(
                out[key].as_mut_ptr().add(16),
                vrev32q_u8(vreinterpretq_u8_u32(sha_efgh)),
            );
        } else {
            out[key] = sha2::Digest::finalize(fallback_hasher.unwrap()).into();
        }
    }

    out
}

// ─── Bump Sweeps & Worker Entry Points ──────────────────────────────────────

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sweep_bumps_vanity_sha2<FMatch>(
    pk_hash: &[u8; 32],
    targets: &MatchTargets,
    active: u64,
    mode: BumpMode,
    mut on_hit: FMatch,
) where
    FMatch: FnMut(u8, &[u8; 32], u64),
{
    if active == 0 {
        return;
    }
    let hoisted = HoistedSha2::new(pk_hash);
    let count = mode.hot_bump_count();
    let mut i = 0usize;
    while i < count {
        let b0 = (255 - i) as u8;
        let b1 = (255 - (i + 1)) as u8;
        let (addr0, addr1) = hoisted.eval_2x(b0, b1);

        let m0 = targets.match_mask_active(&addr0, active);
        if m0 != 0 {
            if let Some(verified) = verify_bump(pk_hash, b0, mode) {
                on_hit(b0, &verified, m0);
                if mode == BumpMode::Canonical {
                    return;
                }
            }
        }
        let m1 = targets.match_mask_active(&addr1, active);
        if m1 != 0 {
            if let Some(verified) = verify_bump(pk_hash, b1, mode) {
                on_hit(b1, &verified, m1);
                if mode == BumpMode::Canonical {
                    return;
                }
            }
        }
        i += 2;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sweep_bumps_vanity_neon4<FMatch>(
    pk_hash: &[u8; 32],
    targets: &MatchTargets,
    active: u64,
    mode: BumpMode,
    mut on_hit: FMatch,
) where
    FMatch: FnMut(u8, &[u8; 32], u64),
{
    if active == 0 {
        return;
    }
    let hoisted = HoistedNeon4::new(pk_hash);
    let count = mode.hot_bump_count();
    let mut i = 0usize;
    while i < count {
        let bumps = [
            (255 - i) as u8,
            (255 - (i + 1)) as u8,
            (255 - (i + 2)) as u8,
            (255 - (i + 3)) as u8,
        ];
        let addrs = hoisted.eval_4x(bumps);
        for k in 0..4 {
            let m = targets.match_mask_active(&addrs[k], active);
            if m != 0 {
                if let Some(verified) = verify_bump(pk_hash, bumps[k], mode) {
                    on_hit(bumps[k], &verified, m);
                    if mode == BumpMode::Canonical {
                        return;
                    }
                }
            }
        }
        i += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sweep_bumps_doppler_sha2<FMatch>(
    pk_hash: &[u8; 32],
    segments: u32,
    mode: BumpMode,
    mut on_hit: FMatch,
) where
    FMatch: FnMut(u8, &[u8; 32]),
{
    let hoisted = HoistedSha2::new(pk_hash);
    let count = mode.hot_bump_count();
    let mut i = 0usize;
    while i < count {
        let b0 = (255 - i) as u8;
        let b1 = (255 - (i + 1)) as u8;
        let (addr0, addr1) = hoisted.eval_2x(b0, b1);

        if doppler_count_addr(&addr0) >= segments {
            if let Some(verified) = verify_bump(pk_hash, b0, mode) {
                on_hit(b0, &verified);
                if mode == BumpMode::Canonical {
                    return;
                }
            }
        }
        if doppler_count_addr(&addr1) >= segments {
            if let Some(verified) = verify_bump(pk_hash, b1, mode) {
                on_hit(b1, &verified);
                if mode == BumpMode::Canonical {
                    return;
                }
            }
        }
        i += 2;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sweep_bumps_doppler_neon4<FMatch>(
    pk_hash: &[u8; 32],
    segments: u32,
    mode: BumpMode,
    mut on_hit: FMatch,
) where
    FMatch: FnMut(u8, &[u8; 32]),
{
    let hoisted = HoistedNeon4::new(pk_hash);
    let count = mode.hot_bump_count();
    let mut i = 0usize;
    while i < count {
        let bumps = [
            (255 - i) as u8,
            (255 - (i + 1)) as u8,
            (255 - (i + 2)) as u8,
            (255 - (i + 3)) as u8,
        ];
        let addrs = hoisted.eval_4x(bumps);
        for k in 0..4 {
            if doppler_count_addr(&addrs[k]) >= segments {
                if let Some(verified) = verify_bump(pk_hash, bumps[k], mode) {
                    on_hit(bumps[k], &verified);
                    if mode == BumpMode::Canonical {
                        return;
                    }
                }
            }
        }
        i += 4;
    }
}

#[cfg(target_arch = "aarch64")]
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
    let use_sha3 = has_sha3();
    let use_sha2 = has_sha2();
    let mut rng = StdRng::from_entropy();
    let mut seeds = [[0u8; 32]; 2];
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 8192 } else { 32 };
    let mut local_attempts = 0u64;

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);

        let pk_hashes = match (use_sha3, use_sha2) {
            (true, true) => keygen_pk_hash_2x_impl::<true, true>(&seeds),
            (true, false) => keygen_pk_hash_2x_impl::<true, false>(&seeds),
            (false, true) => keygen_pk_hash_2x_impl::<false, true>(&seeds),
            (false, false) => keygen_pk_hash_2x_impl::<false, false>(&seeds),
        };

        for k in 0..2 {
            if use_sha2 {
                sweep_bumps_vanity_sha2(&pk_hashes[k], targets, active, mode, |bump, addr, mask| {
                    on_match(&seeds[k], bump, addr, mask);
                });
            } else {
                sweep_bumps_vanity_neon4(
                    &pk_hashes[k],
                    targets,
                    active,
                    mode,
                    |bump, addr, mask| {
                        on_match(&seeds[k], bump, addr, mask);
                    },
                );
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

#[cfg(not(target_arch = "aarch64"))]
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
    unreachable!("NEON backend called on non-aarch64 target")
}

#[cfg(target_arch = "aarch64")]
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
    let use_sha3 = has_sha3();
    let use_sha2 = has_sha2();
    let mut rng = StdRng::from_entropy();
    let mut seeds = [[0u8; 32]; 2];
    let per_batch: u64 = if mode == BumpMode::Any { 512 } else { 2 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 8192 } else { 32 };
    let mut local_attempts = 0u64;

    while !should_stop() {
        rng.fill_bytes(&mut seeds[0]);
        rng.fill_bytes(&mut seeds[1]);

        let pk_hashes = match (use_sha3, use_sha2) {
            (true, true) => keygen_pk_hash_2x_impl::<true, true>(&seeds),
            (true, false) => keygen_pk_hash_2x_impl::<true, false>(&seeds),
            (false, true) => keygen_pk_hash_2x_impl::<false, true>(&seeds),
            (false, false) => keygen_pk_hash_2x_impl::<false, false>(&seeds),
        };

        for k in 0..2 {
            if use_sha2 {
                sweep_bumps_doppler_sha2(&pk_hashes[k], segments, mode, |bump, addr| {
                    on_match(&seeds[k], bump, addr);
                });
            } else {
                sweep_bumps_doppler_neon4(&pk_hashes[k], segments, mode, |bump, addr| {
                    on_match(&seeds[k], bump, addr);
                });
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

#[cfg(not(target_arch = "aarch64"))]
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
    unreachable!("NEON backend called on non-aarch64 target")
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::mldsa44::params::{derive_address_raw, is_off_curve, sha256_pk_hash, NIST_ACVP_KATS};
    use crate::mldsa44::scalar;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    #[test]
    fn kat_neon_matches_nist_acvp_all_paths() {
        let seeds01 = [NIST_ACVP_KATS[0].0, NIST_ACVP_KATS[1].0];
        let seeds23 = [NIST_ACVP_KATS[2].0, NIST_ACVP_KATS[3].0];

        // Plain NEON Keccak + fallback SHA-256
        let h01 = unsafe { keygen_pk_hash_2x_impl::<false, false>(&seeds01) };
        let h23 = unsafe { keygen_pk_hash_2x_impl::<false, false>(&seeds23) };
        assert_eq!(h01[0], NIST_ACVP_KATS[0].1, "plain neon tcId 1");
        assert_eq!(h01[1], NIST_ACVP_KATS[1].1, "plain neon tcId 2");
        assert_eq!(h23[0], NIST_ACVP_KATS[2].1, "plain neon tcId 3");
        assert_eq!(h23[1], NIST_ACVP_KATS[3].1, "plain neon tcId 4");

        if has_sha3() {
            let h01 = unsafe { keygen_pk_hash_2x_impl::<true, false>(&seeds01) };
            let h23 = unsafe { keygen_pk_hash_2x_impl::<true, false>(&seeds23) };
            assert_eq!(h01[0], NIST_ACVP_KATS[0].1, "sha3 tcId 1");
            assert_eq!(h01[1], NIST_ACVP_KATS[1].1, "sha3 tcId 2");
            assert_eq!(h23[0], NIST_ACVP_KATS[2].1, "sha3 tcId 3");
            assert_eq!(h23[1], NIST_ACVP_KATS[3].1, "sha3 tcId 4");
        }
        if has_sha2() {
            let h01 = unsafe { keygen_pk_hash_2x_impl::<false, true>(&seeds01) };
            let h23 = unsafe { keygen_pk_hash_2x_impl::<false, true>(&seeds23) };
            assert_eq!(h01[0], NIST_ACVP_KATS[0].1, "sha2 tcId 1");
            assert_eq!(h01[1], NIST_ACVP_KATS[1].1, "sha2 tcId 2");
            assert_eq!(h23[0], NIST_ACVP_KATS[2].1, "sha2 tcId 3");
            assert_eq!(h23[1], NIST_ACVP_KATS[3].1, "sha2 tcId 4");
        }
        if has_sha3() && has_sha2() {
            let h01 = unsafe { keygen_pk_hash_2x_impl::<true, true>(&seeds01) };
            let h23 = unsafe { keygen_pk_hash_2x_impl::<true, true>(&seeds23) };
            assert_eq!(h01[0], NIST_ACVP_KATS[0].1, "sha3+sha2 tcId 1");
            assert_eq!(h01[1], NIST_ACVP_KATS[1].1, "sha3+sha2 tcId 2");
            assert_eq!(h23[0], NIST_ACVP_KATS[2].1, "sha3+sha2 tcId 3");
            assert_eq!(h23[1], NIST_ACVP_KATS[3].1, "sha3+sha2 tcId 4");
        }
    }

    #[test]
    fn hoisted_sha2_and_neon4_match_derive_address_raw_all_256_bumps() {
        let mut rng = StdRng::seed_from_u64(0xCAFE_BABE_1234_5678);
        for _ in 0..4 {
            let mut pk_hash = [0u8; 32];
            rng.fill_bytes(&mut pk_hash);

            let h_n4 = HoistedNeon4::new(&pk_hash);
            for base in (0..256).step_by(4) {
                let bumps = [base as u8, (base + 1) as u8, (base + 2) as u8, (base + 3) as u8];
                let got = unsafe { h_n4.eval_4x(bumps) };
                for k in 0..4 {
                    assert_eq!(
                        got[k],
                        derive_address_raw(&pk_hash, bumps[k]),
                        "HoistedNeon4 mismatch bump {}",
                        bumps[k]
                    );
                }
            }

            if has_sha2() {
                let h_s2 = unsafe { HoistedSha2::new(&pk_hash) };
                for base in (0..256).step_by(2) {
                    let b0 = base as u8;
                    let b1 = (base + 1) as u8;
                    let (a0, a1) = unsafe { h_s2.eval_2x(b0, b1) };
                    assert_eq!(a0, derive_address_raw(&pk_hash, b0), "HoistedSha2 bump {b0}");
                    assert_eq!(a1, derive_address_raw(&pk_hash, b1), "HoistedSha2 bump {b1}");
                }
            }
        }
    }

    #[test]
    fn neon_grind_vanity_worker_finds_verified_match() {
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

    #[test]
    fn bench_neon_throughput() {
        let mut rng = StdRng::seed_from_u64(0x1234_5678);
        let mut seeds = [[0u8; 32]; 2];
        let targets = MatchTargets::new(&[("zzzzzz", "")], false);

        for _ in 0..32 {
            rng.fill_bytes(&mut seeds[0]);
            rng.fill_bytes(&mut seeds[1]);
            std::hint::black_box(unsafe { keygen_pk_hash_2x(&seeds) });
        }

        let n_batches = 2_000u64; // 4,000 keys
        let t0 = Instant::now();
        let mut sink = 0u8;
        for _ in 0..n_batches {
            rng.fill_bytes(&mut seeds[0]);
            rng.fill_bytes(&mut seeds[1]);
            let hs = unsafe { keygen_pk_hash_2x(&seeds) };
            sink ^= hs[0][0] ^ hs[1][0];
        }
        let dt_keygen = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);

        let t1 = Instant::now();
        let mut hits = 0u64;
        for _ in 0..n_batches {
            rng.fill_bytes(&mut seeds[0]);
            rng.fill_bytes(&mut seeds[1]);
            let hs = unsafe { keygen_pk_hash_2x(&seeds) };
            for h in &hs {
                if has_sha2() {
                    unsafe {
                        sweep_bumps_vanity_sha2(h, &targets, 1, BumpMode::Any, |_, _, _| {
                            hits += 1;
                        });
                    }
                } else {
                    unsafe {
                        sweep_bumps_vanity_neon4(h, &targets, 1, BumpMode::Any, |_, _, _| {
                            hits += 1;
                        });
                    }
                }
            }
        }
        let dt_any = t1.elapsed().as_secs_f64();
        std::hint::black_box(hits);

        let n_keys = n_batches * 2;
        eprintln!(
            "[neon bench] sha3={} sha2={} | keygen_pk_hash: {:.1} keys/s ({:.2} us/key) | keygen+256-bump vanity: {:.1} keys/s, {:.2} M addr/s",
            has_sha3(),
            has_sha2(),
            n_keys as f64 / dt_keygen,
            dt_keygen * 1e6 / n_keys as f64,
            n_keys as f64 / dt_any,
            (n_keys * 256) as f64 / dt_any / 1e6,
        );
    }
}
