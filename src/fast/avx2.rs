//! 4-wide ed25519 keygen using x86_64 AVX2.
//!
//! Four independent keys share each `__m256i` limb (4 × u64 lanes) of an
//! unsigned 10-limb 25.5-bit representation (alternating 26- and 25-bit limbs).
//! Field multiplication uses `_mm256_mul_epu32` (`vpmuludq`), which performs
//! four 32×32→64-bit unsigned multiplies in a single instruction.

#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use super::field::Fe;
#[cfg(target_arch = "x86_64")]
use super::group::edwards_d2;
#[cfg(target_arch = "x86_64")]
use super::BASE;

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

#[cfg(target_arch = "x86_64")]
const M26: u64 = (1u64 << 26) - 1;
#[cfg(target_arch = "x86_64")]
const M25: u64 = (1u64 << 25) - 1;

// p = 2^255 - 19 in radix (26, 25, 26, 25, 26, 25, 26, 25, 26, 25).
#[cfg(target_arch = "x86_64")]
const P: [u64; 10] = [
    (1u64 << 26) - 19,
    (1u64 << 25) - 1,
    (1u64 << 26) - 1,
    (1u64 << 25) - 1,
    (1u64 << 26) - 1,
    (1u64 << 25) - 1,
    (1u64 << 26) - 1,
    (1u64 << 25) - 1,
    (1u64 << 26) - 1,
    (1u64 << 25) - 1,
];

// 2*p for branchless unsigned subtraction when subtrahend limbs < 2*p_i.
#[cfg(target_arch = "x86_64")]
const P2: [u64; 10] = [
    2 * P[0],
    2 * P[1],
    2 * P[2],
    2 * P[3],
    2 * P[4],
    2 * P[5],
    2 * P[6],
    2 * P[7],
    2 * P[8],
    2 * P[9],
];

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Fe4 {
    pub l: [__m256i; 10],
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mul19_u64(v: __m256i) -> __m256i {
    // 19*v = (v << 4) + (v << 1) + v; exact for all u64 carries (< 2^38).
    let v16 = _mm256_slli_epi64::<4>(v);
    let v2 = _mm256_slli_epi64::<1>(v);
    _mm256_add_epi64(_mm256_add_epi64(v16, v2), v)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn carry_reduce(mut h: [__m256i; 10]) -> Fe4 {
    let m26 = _mm256_set1_epi64x(M26 as i64);
    let m25 = _mm256_set1_epi64x(M25 as i64);

    // Parallel carry propagation: 0->1->2->3->4->5 alongside 4->5->6->7->8->9->0->1.
    let c0 = _mm256_srli_epi64::<26>(h[0]);
    h[0] = _mm256_and_si256(h[0], m26);
    h[1] = _mm256_add_epi64(h[1], c0);
    let c4 = _mm256_srli_epi64::<26>(h[4]);
    h[4] = _mm256_and_si256(h[4], m26);
    h[5] = _mm256_add_epi64(h[5], c4);

    let c1 = _mm256_srli_epi64::<25>(h[1]);
    h[1] = _mm256_and_si256(h[1], m25);
    h[2] = _mm256_add_epi64(h[2], c1);
    let c5 = _mm256_srli_epi64::<25>(h[5]);
    h[5] = _mm256_and_si256(h[5], m25);
    h[6] = _mm256_add_epi64(h[6], c5);

    let c2 = _mm256_srli_epi64::<26>(h[2]);
    h[2] = _mm256_and_si256(h[2], m26);
    h[3] = _mm256_add_epi64(h[3], c2);
    let c6 = _mm256_srli_epi64::<26>(h[6]);
    h[6] = _mm256_and_si256(h[6], m26);
    h[7] = _mm256_add_epi64(h[7], c6);

    let c3 = _mm256_srli_epi64::<25>(h[3]);
    h[3] = _mm256_and_si256(h[3], m25);
    h[4] = _mm256_add_epi64(h[4], c3);
    let c7 = _mm256_srli_epi64::<25>(h[7]);
    h[7] = _mm256_and_si256(h[7], m25);
    h[8] = _mm256_add_epi64(h[8], c7);

    let c4 = _mm256_srli_epi64::<26>(h[4]);
    h[4] = _mm256_and_si256(h[4], m26);
    h[5] = _mm256_add_epi64(h[5], c4);
    let c8 = _mm256_srli_epi64::<26>(h[8]);
    h[8] = _mm256_and_si256(h[8], m26);
    h[9] = _mm256_add_epi64(h[9], c8);

    let c9 = _mm256_srli_epi64::<25>(h[9]);
    h[9] = _mm256_and_si256(h[9], m25);
    h[0] = _mm256_add_epi64(h[0], mul19_u64(c9));

    let c0 = _mm256_srli_epi64::<26>(h[0]);
    h[0] = _mm256_and_si256(h[0], m26);
    h[1] = _mm256_add_epi64(h[1], c0);

    Fe4 { l: h }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn weak_reduce(mut h: [__m256i; 10]) -> Fe4 {
    let m26 = _mm256_set1_epi64x(M26 as i64);
    let m25 = _mm256_set1_epi64x(M25 as i64);
    let c0 = _mm256_srli_epi64::<26>(h[0]);
    let c1 = _mm256_srli_epi64::<25>(h[1]);
    let c2 = _mm256_srli_epi64::<26>(h[2]);
    let c3 = _mm256_srli_epi64::<25>(h[3]);
    let c4 = _mm256_srli_epi64::<26>(h[4]);
    let c5 = _mm256_srli_epi64::<25>(h[5]);
    let c6 = _mm256_srli_epi64::<26>(h[6]);
    let c7 = _mm256_srli_epi64::<25>(h[7]);
    let c8 = _mm256_srli_epi64::<26>(h[8]);
    let c9 = _mm256_srli_epi64::<25>(h[9]);
    h[0] = _mm256_add_epi64(_mm256_and_si256(h[0], m26), mul19_u64(c9));
    h[1] = _mm256_add_epi64(_mm256_and_si256(h[1], m25), c0);
    h[2] = _mm256_add_epi64(_mm256_and_si256(h[2], m26), c1);
    h[3] = _mm256_add_epi64(_mm256_and_si256(h[3], m25), c2);
    h[4] = _mm256_add_epi64(_mm256_and_si256(h[4], m26), c3);
    h[5] = _mm256_add_epi64(_mm256_and_si256(h[5], m25), c4);
    h[6] = _mm256_add_epi64(_mm256_and_si256(h[6], m26), c5);
    h[7] = _mm256_add_epi64(_mm256_and_si256(h[7], m25), c6);
    h[8] = _mm256_add_epi64(_mm256_and_si256(h[8], m26), c7);
    h[9] = _mm256_add_epi64(_mm256_and_si256(h[9], m25), c8);
    Fe4 { l: h }
}

#[cfg(target_arch = "x86_64")]
static MUL_CONSTS: [u64; 3] = [19, M26, M25];

/// Hand-scheduled Even/Odd Karatsuba `Fe4::mul` in AVX2 assembly:
/// - Exactly 83 `vpmuludq` (29 + 29 + 25; `gs19 = ge19 + go19` via `vpaddq`)
/// - Zero register spills in all three 5×5 blocks and in `carry_reduce`
/// - Writes directly into `out` (zero 320-byte return copies)
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn fe4_mul_into(f: &Fe4, g: &Fe4, out: &mut Fe4) {
    #[repr(C, align(32))]
    struct MulScratch([__m256i; 14]);
    let mut scratch = core::mem::MaybeUninit::<MulScratch>::uninit();

    core::arch::asm!(
        // ── Block 1: p0 = fe * ge ──────────────────────────────────────────
        "vpbroadcastq ymm15, [{consts}]",
        "vmovdqu ymm0, [{f} + 0]",
        "vmovdqu ymm1, [{f} + 64]",
        "vmovdqu ymm2, [{f} + 128]",
        "vmovdqu ymm3, [{f} + 192]",
        "vmovdqu ymm4, [{f} + 256]",

        // j = 0: g[0]
        "vmovdqu ymm11, [{g} + 0]",
        "vpmuludq ymm5, ymm0, ymm11",
        "vpmuludq ymm6, ymm1, ymm11",
        "vpmuludq ymm7, ymm2, ymm11",
        "vpmuludq ymm8, ymm3, ymm11",
        "vpmuludq ymm9, ymm4, ymm11",

        // j = 1: g[2] and ge19[0]
        "vmovdqu ymm11, [{g} + 64]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm6, ymm6, ymm12",
        "vpaddq ymm7, ymm7, ymm13",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm13, ymm3, ymm11",
        "vpaddq ymm8, ymm8, ymm12",
        "vpaddq ymm9, ymm9, ymm13",
        "vpmuludq ymm11, ymm11, ymm15",
        "vmovdqa [{sc} + 0], ymm11",
        "vpmuludq ymm12, ymm4, ymm11",
        "vpaddq ymm5, ymm5, ymm12",

        // j = 2: g[4] and ge19[1]
        "vmovdqu ymm11, [{g} + 128]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm7, ymm7, ymm12",
        "vpaddq ymm8, ymm8, ymm13",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm11, ymm11, ymm15",
        "vpaddq ymm9, ymm9, ymm12",
        "vmovdqa [{sc} + 32], ymm11",
        "vpmuludq ymm12, ymm3, ymm11",
        "vpmuludq ymm13, ymm4, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",

        // j = 3: g[6] and ge19[2]
        "vmovdqu ymm11, [{g} + 192]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm8, ymm8, ymm12",
        "vpaddq ymm9, ymm9, ymm13",
        "vpmuludq ymm11, ymm11, ymm15",
        "vmovdqa [{sc} + 64], ymm11",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm13, ymm3, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",
        "vpmuludq ymm12, ymm4, ymm11",
        "vpaddq ymm7, ymm7, ymm12",

        // j = 4: g[8] and ge19[3]
        "vmovdqu ymm11, [{g} + 256]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm11, ymm11, ymm15",
        "vpaddq ymm9, ymm9, ymm12",
        "vmovdqa [{sc} + 96], ymm11",
        "vpmuludq ymm12, ymm1, ymm11",
        "vpmuludq ymm13, ymm2, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",
        "vpmuludq ymm12, ymm3, ymm11",
        "vpmuludq ymm13, ymm4, ymm11",
        "vpaddq ymm7, ymm7, ymm12",
        "vpaddq ymm8, ymm8, ymm13",

        // Save p0[0..5] to sc[128..288]
        "vmovdqa [{sc} + 128], ymm5",
        "vmovdqa [{sc} + 160], ymm6",
        "vmovdqa [{sc} + 192], ymm7",
        "vmovdqa [{sc} + 224], ymm8",
        "vmovdqa [{sc} + 256], ymm9",

        // ── Block 2: p1 = fo * go ──────────────────────────────────────────
        "vmovdqu ymm0, [{f} + 32]",
        "vmovdqu ymm1, [{f} + 96]",
        "vmovdqu ymm2, [{f} + 160]",
        "vmovdqu ymm3, [{f} + 224]",
        "vmovdqu ymm4, [{f} + 288]",

        // j = 0: g[1]
        "vmovdqu ymm11, [{g} + 32]",
        "vpmuludq ymm5, ymm0, ymm11",
        "vpmuludq ymm6, ymm1, ymm11",
        "vpmuludq ymm7, ymm2, ymm11",
        "vpmuludq ymm8, ymm3, ymm11",
        "vpmuludq ymm9, ymm4, ymm11",

        // j = 1: g[3] and go19[0] -> gs19[0]
        "vmovdqu ymm11, [{g} + 96]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm6, ymm6, ymm12",
        "vpaddq ymm7, ymm7, ymm13",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm13, ymm3, ymm11",
        "vpaddq ymm8, ymm8, ymm12",
        "vpaddq ymm9, ymm9, ymm13",
        "vpmuludq ymm11, ymm11, ymm15",
        "vpaddq ymm14, ymm11, [{sc} + 0]",
        "vmovdqa [{sc} + 0], ymm14",
        "vpmuludq ymm12, ymm4, ymm11",
        "vpaddq ymm5, ymm5, ymm12",

        // j = 2: g[5] and go19[1] -> gs19[1]
        "vmovdqu ymm11, [{g} + 160]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm7, ymm7, ymm12",
        "vpaddq ymm8, ymm8, ymm13",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm11, ymm11, ymm15",
        "vpaddq ymm9, ymm9, ymm12",
        "vpaddq ymm14, ymm11, [{sc} + 32]",
        "vmovdqa [{sc} + 32], ymm14",
        "vpmuludq ymm12, ymm3, ymm11",
        "vpmuludq ymm13, ymm4, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",

        // j = 3: g[7] and go19[2] -> gs19[2]
        "vmovdqu ymm11, [{g} + 224]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm8, ymm8, ymm12",
        "vpaddq ymm9, ymm9, ymm13",
        "vpmuludq ymm11, ymm11, ymm15",
        "vpaddq ymm14, ymm11, [{sc} + 64]",
        "vmovdqa [{sc} + 64], ymm14",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm13, ymm3, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",
        "vpmuludq ymm12, ymm4, ymm11",
        "vpaddq ymm7, ymm7, ymm12",

        // j = 4: g[9] and go19[3] -> gs19[3]
        "vmovdqu ymm11, [{g} + 288]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm11, ymm11, ymm15",
        "vpaddq ymm9, ymm9, ymm12",
        "vpaddq ymm14, ymm11, [{sc} + 96]",
        "vmovdqa [{sc} + 96], ymm14",
        "vpmuludq ymm12, ymm1, ymm11",
        "vpmuludq ymm13, ymm2, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",
        "vpmuludq ymm12, ymm3, ymm11",
        "vpmuludq ymm13, ymm4, ymm11",
        "vpaddq ymm7, ymm7, ymm12",
        "vpaddq ymm8, ymm8, ymm13",

        // Combine p0 + p1 into h_even (sc[288..448]) and p01 (sc[128..288]):
        // h0 = p0[0] + 38 * p1[4] (38*x = ((x<<4) + (x<<1) + x) << 1)
        "vpsllq ymm10, ymm9, 4",
        "vpsllq ymm11, ymm9, 1",
        "vpaddq ymm10, ymm10, ymm11",
        "vpaddq ymm10, ymm10, ymm9",
        "vpsllq ymm10, ymm10, 1",
        "vmovdqa ymm12, [{sc} + 128]",
        "vpaddq ymm10, ymm10, ymm12",
        "vmovdqa [{sc} + 288], ymm10",
        "vpaddq ymm12, ymm12, ymm5",
        "vmovdqa [{sc} + 128], ymm12",

        // h2 = p0[1] + 2*p1[0], p01[1] = p0[1] + p1[1]
        "vmovdqa ymm12, [{sc} + 160]",
        "vpaddq ymm10, ymm5, ymm5",
        "vpaddq ymm10, ymm10, ymm12",
        "vmovdqa [{sc} + 320], ymm10",
        "vpaddq ymm12, ymm12, ymm6",
        "vmovdqa [{sc} + 160], ymm12",

        // h4 = p0[2] + 2*p1[1], p01[2] = p0[2] + p1[2]
        "vmovdqa ymm12, [{sc} + 192]",
        "vpaddq ymm10, ymm6, ymm6",
        "vpaddq ymm10, ymm10, ymm12",
        "vmovdqa [{sc} + 352], ymm10",
        "vpaddq ymm12, ymm12, ymm7",
        "vmovdqa [{sc} + 192], ymm12",

        // h6 = p0[3] + 2*p1[2], p01[3] = p0[3] + p1[3]
        "vmovdqa ymm12, [{sc} + 224]",
        "vpaddq ymm10, ymm7, ymm7",
        "vpaddq ymm10, ymm10, ymm12",
        "vmovdqa [{sc} + 384], ymm10",
        "vpaddq ymm12, ymm12, ymm8",
        "vmovdqa [{sc} + 224], ymm12",

        // h8 = p0[4] + 2*p1[3], p01[4] = p0[4] + p1[4]
        "vmovdqa ymm12, [{sc} + 256]",
        "vpaddq ymm10, ymm8, ymm8",
        "vpaddq ymm10, ymm10, ymm12",
        "vmovdqa [{sc} + 416], ymm10",
        "vpaddq ymm12, ymm12, ymm9",
        "vmovdqa [{sc} + 256], ymm12",

        // ── Block 3: p2 = (fe+fo) * (ge+go), using precomputed gs19 ────────
        // ymm0..ymm4 already hold fo[0..5]; add fe[0..5] directly from [f].
        "vpaddq ymm0, ymm0, [{f} + 0]",
        "vpaddq ymm1, ymm1, [{f} + 64]",
        "vpaddq ymm2, ymm2, [{f} + 128]",
        "vpaddq ymm3, ymm3, [{f} + 192]",
        "vpaddq ymm4, ymm4, [{f} + 256]",

        // j = 0: gs[0] = g[0] + g[1]
        "vmovdqu ymm11, [{g} + 0]",
        "vpaddq ymm11, ymm11, [{g} + 32]",
        "vpmuludq ymm5, ymm0, ymm11",
        "vpmuludq ymm6, ymm1, ymm11",
        "vpmuludq ymm7, ymm2, ymm11",
        "vpmuludq ymm8, ymm3, ymm11",
        "vpmuludq ymm9, ymm4, ymm11",

        // j = 1: gs[1] and gs19[0]
        "vmovdqu ymm11, [{g} + 64]",
        "vpaddq ymm11, ymm11, [{g} + 96]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm6, ymm6, ymm12",
        "vpaddq ymm7, ymm7, ymm13",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm13, ymm3, ymm11",
        "vpaddq ymm8, ymm8, ymm12",
        "vpaddq ymm9, ymm9, ymm13",
        "vmovdqa ymm11, [{sc} + 0]",
        "vpmuludq ymm12, ymm4, ymm11",
        "vpaddq ymm5, ymm5, ymm12",

        // j = 2: gs[2] and gs19[1]
        "vmovdqu ymm11, [{g} + 128]",
        "vpaddq ymm11, ymm11, [{g} + 160]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm7, ymm7, ymm12",
        "vpaddq ymm8, ymm8, ymm13",
        "vpmuludq ymm12, ymm2, ymm11",
        "vmovdqa ymm11, [{sc} + 32]",
        "vpaddq ymm9, ymm9, ymm12",
        "vpmuludq ymm12, ymm3, ymm11",
        "vpmuludq ymm13, ymm4, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",

        // j = 3: gs[3] and gs19[2]
        "vmovdqu ymm11, [{g} + 192]",
        "vpaddq ymm11, ymm11, [{g} + 224]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vpmuludq ymm13, ymm1, ymm11",
        "vpaddq ymm8, ymm8, ymm12",
        "vpaddq ymm9, ymm9, ymm13",
        "vmovdqa ymm11, [{sc} + 64]",
        "vpmuludq ymm12, ymm2, ymm11",
        "vpmuludq ymm13, ymm3, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",
        "vpmuludq ymm12, ymm4, ymm11",
        "vpaddq ymm7, ymm7, ymm12",

        // j = 4: gs[4] and gs19[3]
        "vmovdqu ymm11, [{g} + 256]",
        "vpaddq ymm11, ymm11, [{g} + 288]",
        "vpmuludq ymm12, ymm0, ymm11",
        "vmovdqa ymm11, [{sc} + 96]",
        "vpaddq ymm9, ymm9, ymm12",
        "vpmuludq ymm12, ymm1, ymm11",
        "vpmuludq ymm13, ymm2, ymm11",
        "vpaddq ymm5, ymm5, ymm12",
        "vpaddq ymm6, ymm6, ymm13",
        "vpmuludq ymm12, ymm3, ymm11",
        "vpmuludq ymm13, ymm4, ymm11",
        "vpaddq ymm7, ymm7, ymm12",
        "vpaddq ymm8, ymm8, ymm13",

        // h_odd = p2 - p01 -> place h0..h9 into ymm0..ymm9 with zero conflicts:
        "vpsubq ymm1, ymm5, [{sc} + 128]", // h1 (ymm5 free)
        "vpsubq ymm3, ymm6, [{sc} + 160]", // h3 (ymm6 free)
        "vpsubq ymm5, ymm7, [{sc} + 192]", // h5 (ymm7 free)
        "vpsubq ymm7, ymm8, [{sc} + 224]", // h7 (ymm8 free)
        "vpsubq ymm9, ymm9, [{sc} + 256]", // h9
        "vmovdqa ymm0, [{sc} + 288]",      // h0
        "vmovdqa ymm2, [{sc} + 320]",      // h2
        "vmovdqa ymm4, [{sc} + 352]",      // h4
        "vmovdqa ymm6, [{sc} + 384]",      // h6
        "vmovdqa ymm8, [{sc} + 416]",      // h8

        // ── Parallel carry_reduce in ymm0..ymm9 (zero spills) ──────────────
        "vpbroadcastq ymm14, [{consts} + 8]",  // M26
        "vpbroadcastq ymm15, [{consts} + 16]", // M25

        // Step 1: 0->1 and 4->5
        "vpsrlq ymm10, ymm0, 26",
        "vpsrlq ymm11, ymm4, 26",
        "vpand ymm0, ymm0, ymm14",
        "vpand ymm4, ymm4, ymm14",
        "vpaddq ymm1, ymm1, ymm10",
        "vpaddq ymm5, ymm5, ymm11",

        // Step 2: 1->2 and 5->6
        "vpsrlq ymm10, ymm1, 25",
        "vpsrlq ymm11, ymm5, 25",
        "vpand ymm1, ymm1, ymm15",
        "vpand ymm5, ymm5, ymm15",
        "vpaddq ymm2, ymm2, ymm10",
        "vpaddq ymm6, ymm6, ymm11",

        // Step 3: 2->3 and 6->7
        "vpsrlq ymm10, ymm2, 26",
        "vpsrlq ymm11, ymm6, 26",
        "vpand ymm2, ymm2, ymm14",
        "vpand ymm6, ymm6, ymm14",
        "vpaddq ymm3, ymm3, ymm10",
        "vpaddq ymm7, ymm7, ymm11",

        // Step 4: 3->4 and 7->8
        "vpsrlq ymm10, ymm3, 25",
        "vpsrlq ymm11, ymm7, 25",
        "vpand ymm3, ymm3, ymm15",
        "vpand ymm7, ymm7, ymm15",
        "vpaddq ymm4, ymm4, ymm10",
        "vpaddq ymm8, ymm8, ymm11",

        // Step 5: 4->5 and 8->9
        "vpsrlq ymm10, ymm4, 26",
        "vpsrlq ymm11, ymm8, 26",
        "vpand ymm4, ymm4, ymm14",
        "vpand ymm8, ymm8, ymm14",
        "vpaddq ymm5, ymm5, ymm10",
        "vpaddq ymm9, ymm9, ymm11",

        // Step 6: 9->0 with *19 = (c9<<4) + (c9<<1) + c9
        "vpsrlq ymm10, ymm9, 25",
        "vpand ymm9, ymm9, ymm15",
        "vpsllq ymm11, ymm10, 4",
        "vpsllq ymm12, ymm10, 1",
        "vpaddq ymm11, ymm11, ymm12",
        "vpaddq ymm11, ymm11, ymm10",
        "vpaddq ymm0, ymm0, ymm11",

        // Step 7: 0->1
        "vpsrlq ymm10, ymm0, 26",
        "vpand ymm0, ymm0, ymm14",
        "vpaddq ymm1, ymm1, ymm10",

        // Store result
        "vmovdqu [{out} + 0], ymm0",
        "vmovdqu [{out} + 32], ymm1",
        "vmovdqu [{out} + 64], ymm2",
        "vmovdqu [{out} + 96], ymm3",
        "vmovdqu [{out} + 128], ymm4",
        "vmovdqu [{out} + 160], ymm5",
        "vmovdqu [{out} + 192], ymm6",
        "vmovdqu [{out} + 224], ymm7",
        "vmovdqu [{out} + 256], ymm8",
        "vmovdqu [{out} + 288], ymm9",

        f = in(reg) f.l.as_ptr(),
        g = in(reg) g.l.as_ptr(),
        sc = in(reg) scratch.as_mut_ptr(),
        consts = in(reg) MUL_CONSTS.as_ptr(),
        out = in(reg) out.l.as_mut_ptr(),
        out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
        out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
        out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
        out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        options(nostack),
    );
}

#[cfg(target_arch = "x86_64")]
impl Fe4 {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn zero() -> Fe4 {
        Fe4 {
            l: [_mm256_setzero_si256(); 10],
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn add(&self, o: &Fe4) -> Fe4 {
        let mut r = Fe4::zero();
        for i in 0..10 {
            r.l[i] = _mm256_add_epi64(self.l[i], o.l[i]);
        }
        r
    }

    /// `self - o` assuming `o.l[i] <= 2 * P[i]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn sub(&self, o: &Fe4) -> Fe4 {
        let p2_0 = _mm256_set1_epi64x(P2[0] as i64);
        let p2_e = _mm256_set1_epi64x(P2[2] as i64);
        let p2_o = _mm256_set1_epi64x(P2[1] as i64);
        Fe4 {
            l: [
                _mm256_sub_epi64(_mm256_add_epi64(self.l[0], p2_0), o.l[0]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[1], p2_o), o.l[1]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[2], p2_e), o.l[2]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[3], p2_o), o.l[3]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[4], p2_e), o.l[4]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[5], p2_o), o.l[5]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[6], p2_e), o.l[6]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[7], p2_o), o.l[7]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[8], p2_e), o.l[8]),
                _mm256_sub_epi64(_mm256_add_epi64(self.l[9], p2_o), o.l[9]),
            ],
        }
    }

    /// Even/Odd Karatsuba field multiplication (exact 83 `vpmuludq`, zero spills).
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn mul(&self, o: &Fe4) -> Fe4 {
        let mut out = core::mem::MaybeUninit::<Fe4>::uninit();
        fe4_mul_into(self, o, &mut *out.as_mut_ptr());
        out.assume_init()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn sq(&self) -> Fe4 {
        #[inline(always)]
        unsafe fn m(a: __m256i, b: __m256i) -> __m256i {
            _mm256_mul_epu32(a, b)
        }
        #[inline(always)]
        unsafe fn a(x: __m256i, y: __m256i) -> __m256i {
            _mm256_add_epi64(x, y)
        }
        #[inline(always)]
        unsafe fn shl1(x: __m256i) -> __m256i {
            _mm256_slli_epi64::<1>(x)
        }

        let f = self.l;
        let v19 = _mm256_set1_epi64x(19);
        let v38 = _mm256_set1_epi64x(38);
        let f0_2 = shl1(f[0]);
        let f1_2 = shl1(f[1]);
        let f2_2 = shl1(f[2]);
        let f3_2 = shl1(f[3]);
        let f4_2 = shl1(f[4]);
        let f5_2 = shl1(f[5]);
        let f6_2 = shl1(f[6]);
        let f7_2 = shl1(f[7]);

        let f5_38 = m(f[5], v38);
        let f6_19 = m(f[6], v19);
        let f7_38 = m(f[7], v38);
        let f8_19 = m(f[8], v19);
        let f9_38 = m(f[9], v38);

        let h0 = a(
            a(a(m(f[0], f[0]), m(f1_2, f9_38)), m(f2_2, f8_19)),
            a(a(m(f3_2, f7_38), m(f4_2, f6_19)), m(f[5], f5_38)),
        );
        let h1 = a(
            a(m(f0_2, f[1]), m(f[2], f9_38)),
            a(a(m(f3_2, f8_19), m(f[4], f7_38)), m(f5_2, f6_19)),
        );
        let h2 = a(
            a(a(m(f0_2, f[2]), m(f1_2, f[1])), m(f3_2, f9_38)),
            a(a(m(f4_2, f8_19), m(f5_2, f7_38)), m(f[6], f6_19)),
        );
        let h3 = a(
            a(m(f0_2, f[3]), m(f1_2, f[2])),
            a(a(m(f[4], f9_38), m(f5_2, f8_19)), m(f[6], f7_38)),
        );
        let h4 = a(
            a(a(m(f0_2, f[4]), m(f1_2, f3_2)), m(f[2], f[2])),
            a(a(m(f5_2, f9_38), m(f6_2, f8_19)), m(f[7], f7_38)),
        );
        let h5 = a(
            a(m(f0_2, f[5]), m(f1_2, f[4])),
            a(a(m(f2_2, f[3]), m(f[6], f9_38)), m(f7_2, f8_19)),
        );
        let h6 = a(
            a(a(m(f0_2, f[6]), m(f1_2, f5_2)), m(f2_2, f[4])),
            a(a(m(f3_2, f[3]), m(f7_2, f9_38)), m(f[8], f8_19)),
        );
        let h7 = a(
            a(m(f0_2, f[7]), m(f1_2, f[6])),
            a(a(m(f2_2, f[5]), m(f3_2, f[4])), m(f[8], f9_38)),
        );
        let h8 = a(
            a(
                a(m(f0_2, f[8]), m(f1_2, f7_2)),
                a(m(f2_2, f[6]), m(f3_2, f5_2)),
            ),
            a(m(f[4], f[4]), m(f[9], f9_38)),
        );
        let h9 = a(
            a(m(f0_2, f[9]), m(f1_2, f[8])),
            a(a(m(f2_2, f[7]), m(f3_2, f[6])), m(f4_2, f[5])),
        );

        carry_reduce([h0, h1, h2, h3, h4, h5, h6, h7, h8, h9])
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn invert(&self) -> Fe4 {
        let z = *self;
        let mut t0 = z.sq();
        let mut t1 = t0.sq();
        t1 = t1.sq();
        t1 = z.mul(&t1);
        t0 = t0.mul(&t1);
        let mut t2 = t0.sq();
        t1 = t1.mul(&t2);
        t2 = t1.sq();
        for _ in 1..5 {
            t2 = t2.sq();
        }
        t1 = t2.mul(&t1);
        t2 = t1.sq();
        for _ in 1..10 {
            t2 = t2.sq();
        }
        t2 = t2.mul(&t1);
        let mut t3 = t2.sq();
        for _ in 1..20 {
            t3 = t3.sq();
        }
        t2 = t3.mul(&t2);
        t2 = t2.sq();
        for _ in 1..10 {
            t2 = t2.sq();
        }
        t1 = t2.mul(&t1);
        t2 = t1.sq();
        for _ in 1..50 {
            t2 = t2.sq();
        }
        t2 = t2.mul(&t1);
        t3 = t2.sq();
        for _ in 1..100 {
            t3 = t3.sq();
        }
        t2 = t3.mul(&t2);
        t2 = t2.sq();
        for _ in 1..50 {
            t2 = t2.sq();
        }
        t1 = t2.mul(&t1);
        t1 = t1.sq();
        for _ in 1..5 {
            t1 = t1.sq();
        }
        t1.mul(&t0)
    }

    /// Canonicalize all 4 lanes mod p in AVX2 and return the 10 limbs per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn canonical(&self) -> [[u32; 10]; 4] {
        // First ensure limbs are reduced into [0, 2^26) / [0, 2^25).
        let r = carry_reduce(self.l).l;
        let m26 = _mm256_set1_epi64x(M26 as i64);
        let m25 = _mm256_set1_epi64x(M25 as i64);

        // Compute q = floor((r + 19) / 2^255) in {0, 1}.
        let mut q = _mm256_srli_epi64::<26>(_mm256_add_epi64(
            r[0],
            _mm256_set1_epi64x(19),
        ));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[1], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[2], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[3], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[4], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[5], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[6], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[7], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[8], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[9], q));

        // Add 19*q to r[0] and ripple carry, dropping bit 255.
        let mut h0 = _mm256_add_epi64(
            r[0],
            _mm256_mul_epu32(q, _mm256_set1_epi64x(19)),
        );
        let mut h1 = _mm256_add_epi64(r[1], _mm256_srli_epi64::<26>(h0));
        h0 = _mm256_and_si256(h0, m26);
        let mut h2 = _mm256_add_epi64(r[2], _mm256_srli_epi64::<25>(h1));
        h1 = _mm256_and_si256(h1, m25);
        let mut h3 = _mm256_add_epi64(r[3], _mm256_srli_epi64::<26>(h2));
        h2 = _mm256_and_si256(h2, m26);
        let mut h4 = _mm256_add_epi64(r[4], _mm256_srli_epi64::<25>(h3));
        h3 = _mm256_and_si256(h3, m25);
        let mut h5 = _mm256_add_epi64(r[5], _mm256_srli_epi64::<26>(h4));
        h4 = _mm256_and_si256(h4, m26);
        let mut h6 = _mm256_add_epi64(r[6], _mm256_srli_epi64::<25>(h5));
        h5 = _mm256_and_si256(h5, m25);
        let mut h7 = _mm256_add_epi64(r[7], _mm256_srli_epi64::<26>(h6));
        h6 = _mm256_and_si256(h6, m26);
        let mut h8 = _mm256_add_epi64(r[8], _mm256_srli_epi64::<25>(h7));
        h7 = _mm256_and_si256(h7, m25);
        let mut h9 = _mm256_add_epi64(r[9], _mm256_srli_epi64::<26>(h8));
        h8 = _mm256_and_si256(h8, m26);
        h9 = _mm256_and_si256(h9, m25);

        let hs = [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9];
        let mut out = [[0u32; 10]; 4];
        for i in 0..10 {
            let mut lanes = [0u64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, hs[i]);
            out[0][i] = lanes[0] as u32;
            out[1][i] = lanes[1] as u32;
            out[2][i] = lanes[2] as u32;
            out[3][i] = lanes[3] as u32;
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn is_odd4(&self) -> [u8; 4] {
        let r = carry_reduce(self.l).l;
        let mut q = _mm256_srli_epi64::<26>(_mm256_add_epi64(
            r[0],
            _mm256_set1_epi64x(19),
        ));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[1], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[2], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[3], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[4], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[5], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[6], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[7], q));
        q = _mm256_srli_epi64::<26>(_mm256_add_epi64(r[8], q));
        q = _mm256_srli_epi64::<25>(_mm256_add_epi64(r[9], q));
        // LSB of (r[0] + 19*q) is (r[0] ^ q) & 1.
        let lsb = _mm256_and_si256(
            _mm256_xor_si256(r[0], q),
            _mm256_set1_epi64x(1),
        );
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, lsb);
        [
            lanes[0] as u8,
            lanes[1] as u8,
            lanes[2] as u8,
            lanes[3] as u8,
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn to_bytes4(&self) -> [[u8; 32]; 4] {
        let lanes = self.canonical();
        let mut out = [[0u8; 32]; 4];
        for lane in 0..4 {
            out[lane] = pack_limbs(&lanes[lane]);
        }
        out
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn from_bytes4(inputs: &[[u8; 32]; 4]) -> Fe4 {
        let mut lanes = [[0u32; 10]; 4];
        for l in 0..4 {
            lanes[l] = bytes_to_limbs25_5(&inputs[l]);
        }
        let mut f = Fe4::zero();
        for i in 0..10 {
            f.l[i] = _mm256_set_epi64x(
                lanes[3][i] as i64,
                lanes[2][i] as i64,
                lanes[1][i] as i64,
                lanes[0][i] as i64,
            );
        }
        f
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pack_limbs(h: &[u32; 10]) -> [u8; 32] {
    let mut s = [0u8; 32];
    s[0] = h[0] as u8;
    s[1] = (h[0] >> 8) as u8;
    s[2] = (h[0] >> 16) as u8;
    s[3] = ((h[0] >> 24) | (h[1] << 2)) as u8;
    s[4] = (h[1] >> 6) as u8;
    s[5] = (h[1] >> 14) as u8;
    s[6] = ((h[1] >> 22) | (h[2] << 3)) as u8;
    s[7] = (h[2] >> 5) as u8;
    s[8] = (h[2] >> 13) as u8;
    s[9] = ((h[2] >> 21) | (h[3] << 5)) as u8;
    s[10] = (h[3] >> 3) as u8;
    s[11] = (h[3] >> 11) as u8;
    s[12] = ((h[3] >> 19) | (h[4] << 6)) as u8;
    s[13] = (h[4] >> 2) as u8;
    s[14] = (h[4] >> 10) as u8;
    s[15] = (h[4] >> 18) as u8;
    s[16] = h[5] as u8;
    s[17] = (h[5] >> 8) as u8;
    s[18] = (h[5] >> 16) as u8;
    s[19] = ((h[5] >> 24) | (h[6] << 1)) as u8;
    s[20] = (h[6] >> 7) as u8;
    s[21] = (h[6] >> 15) as u8;
    s[22] = ((h[6] >> 23) | (h[7] << 3)) as u8;
    s[23] = (h[7] >> 5) as u8;
    s[24] = (h[7] >> 13) as u8;
    s[25] = ((h[7] >> 21) | (h[8] << 4)) as u8;
    s[26] = (h[8] >> 4) as u8;
    s[27] = (h[8] >> 12) as u8;
    s[28] = ((h[8] >> 20) | (h[9] << 6)) as u8;
    s[29] = (h[9] >> 2) as u8;
    s[30] = (h[9] >> 10) as u8;
    s[31] = (h[9] >> 18) as u8;
    s
}

#[cfg(target_arch = "x86_64")]
fn bytes_to_limbs25_5(s: &[u8; 32]) -> [u32; 10] {
    let load4 = |i: usize| -> u64 {
        u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]) as u64
    };
    let mut h = [0u64; 10];
    // Extract exact 26, 25, 26, 25, 26, 25, 26, 25, 26, 25 bit slices (255 bits).
    // Bit offsets: 0, 26, 51, 77, 102, 128, 154, 179, 205, 230.
    h[0] = load4(0) & M26;
    h[1] = (load4(3) >> 2) & M25;
    h[2] = (load4(6) >> 3) & M26;
    h[3] = (load4(9) >> 5) & M25;
    h[4] = (load4(12) >> 6) & M26;
    h[5] = load4(16) & M25;
    h[6] = (load4(19) >> 1) & M26;
    h[7] = (load4(22) >> 3) & M25;
    h[8] = (load4(25) >> 4) & M26;
    h[9] = (load4(28) >> 6) & M25;
    let mut o = [0u32; 10];
    for i in 0..10 {
        o[i] = h[i] as u32;
    }
    o
}

// ─── Affine Niels comb table ─────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
const COMB_W: usize = 13;
#[cfg(target_arch = "x86_64")]
const COMB_WINDOWS: usize = 256_usize.div_ceil(COMB_W);
#[cfg(target_arch = "x86_64")]
const COMB_POS: usize = 1 << (COMB_W - 1);
#[cfg(target_arch = "x86_64")]
const COMB_STRIDE: usize = COMB_POS + 1;

/// 128-byte aligned affine Niels entry (2 cache lines): `(y+x, y-x, t2d)` with z = 1.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AffineEntry {
    ypx: [u32; 10],
    ymx: [u32; 10],
    t2d: [u32; 10],
    _pad: [u32; 2],
}

#[cfg(target_arch = "x86_64")]
fn comb_table() -> &'static [AffineEntry] {
    static T: OnceLock<Vec<AffineEntry>> = OnceLock::new();
    T.get_or_init(|| {
        use super::field::batch_invert;
        use super::group::Niels;

        let d2 = edwards_d2();
        let ident = AffineEntry {
            ypx: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ymx: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            t2d: [0; 10],
            _pad: [0; 2],
        };
        let total = COMB_WINDOWS * COMB_POS;
        let mut niels_all: Vec<Niels> = Vec::with_capacity(total);
        let mut zs: Vec<Fe> = Vec::with_capacity(total);
        let mut cur = BASE;
        for _ in 0..COMB_WINDOWS {
            let cur_n = cur.as_niels(&d2);
            let mut mult = cur;
            niels_all.push(cur_n);
            zs.push(cur_n.z);
            for _k in 1..COMB_POS {
                mult = mult.add_niels(&cur_n);
                let n = mult.as_niels(&d2);
                zs.push(n.z);
                niels_all.push(n);
            }
            for _ in 0..COMB_W {
                cur = cur.double();
            }
        }
        batch_invert(&mut zs);

        let mut rows = Vec::with_capacity(COMB_WINDOWS * COMB_STRIDE);
        let mut idx = 0;
        for _ in 0..COMB_WINDOWS {
            rows.push(ident);
            for _ in 0..COMB_POS {
                let n = &niels_all[idx];
                let zinv = &zs[idx];
                rows.push(AffineEntry {
                    ypx: bytes_to_limbs25_5(&n.y_plus_x.mul(zinv).to_bytes()),
                    ymx: bytes_to_limbs25_5(&n.y_minus_x.mul(zinv).to_bytes()),
                    t2d: bytes_to_limbs25_5(&n.t2d.mul(zinv).to_bytes()),
                    _pad: [0; 2],
                });
                idx += 1;
            }
        }
        rows
    })
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn to_comb_digits(bytes: &[u8; 32]) -> [i16; COMB_WINDOWS] {
    let mut e = [0i16; COMB_WINDOWS];
    if COMB_W == 8 {
        for i in 0..32 {
            e[i] = bytes[i] as i16;
        }
    } else {
        let mask = (1u32 << COMB_W) - 1;
        for i in 0..COMB_WINDOWS {
            let bit = COMB_W * i;
            let byte = bit / 8;
            let off = bit % 8;
            let mut word = 0u32;
            for j in 0..3 {
                if byte + j < 32 {
                    word |= (bytes[byte + j] as u32) << (8 * j);
                }
            }
            e[i] = ((word >> off) & mask) as i16;
        }
    }
    let mut carry = 0i32;
    for i in 0..COMB_WINDOWS - 1 {
        let digit = e[i] as i32 + carry;
        carry = (digit + COMB_POS as i32) >> COMB_W;
        e[i] = (digit - (carry << COMB_W)) as i16;
    }
    e[COMB_WINDOWS - 1] = (e[COMB_WINDOWS - 1] as i32 + carry) as i16;
    e
}

/// Load 4 `[u32; 10]` limb arrays into an `Fe4` (4 × u64 lanes per limb) using
/// in-register SSE/AVX2 4×4 transposes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4_limbs(
    p0: *const u32,
    p1: *const u32,
    p2: *const u32,
    p3: *const u32,
) -> Fe4 {
    #[inline(always)]
    unsafe fn transpose4(
        r0: __m128i,
        r1: __m128i,
        r2: __m128i,
        r3: __m128i,
    ) -> (__m256i, __m256i, __m256i, __m256i) {
        let t0 = _mm_unpacklo_epi32(r0, r1); // [a0, b0, a1, b1]
        let t1 = _mm_unpackhi_epi32(r0, r1); // [a2, b2, a3, b3]
        let t2 = _mm_unpacklo_epi32(r2, r3); // [c0, d0, c1, d1]
        let t3 = _mm_unpackhi_epi32(r2, r3); // [c2, d2, c3, d3]
        let c0 = _mm_unpacklo_epi64(t0, t2); // [a0, b0, c0, d0]
        let c1 = _mm_unpackhi_epi64(t0, t2); // [a1, b1, c1, d1]
        let c2 = _mm_unpacklo_epi64(t1, t3); // [a2, b2, c2, d2]
        let c3 = _mm_unpackhi_epi64(t1, t3); // [a3, b3, c3, d3]
        (
            _mm256_cvtepu32_epi64(c0),
            _mm256_cvtepu32_epi64(c1),
            _mm256_cvtepu32_epi64(c2),
            _mm256_cvtepu32_epi64(c3),
        )
    }

    let (l0, l1, l2, l3) = transpose4(
        _mm_loadu_si128(p0 as *const __m128i),
        _mm_loadu_si128(p1 as *const __m128i),
        _mm_loadu_si128(p2 as *const __m128i),
        _mm_loadu_si128(p3 as *const __m128i),
    );
    let (l4, l5, l6, l7) = transpose4(
        _mm_loadu_si128(p0.add(4) as *const __m128i),
        _mm_loadu_si128(p1.add(4) as *const __m128i),
        _mm_loadu_si128(p2.add(4) as *const __m128i),
        _mm_loadu_si128(p3.add(4) as *const __m128i),
    );
    // Remaining 2 limbs (8, 9): load 64 bits each.
    let q0 = _mm_loadl_epi64(p0.add(8) as *const __m128i);
    let q1 = _mm_loadl_epi64(p1.add(8) as *const __m128i);
    let q2 = _mm_loadl_epi64(p2.add(8) as *const __m128i);
    let q3 = _mm_loadl_epi64(p3.add(8) as *const __m128i);
    let u0 = _mm_unpacklo_epi32(q0, q1);
    let u2 = _mm_unpacklo_epi32(q2, q3);
    let l8 = _mm256_cvtepu32_epi64(_mm_unpacklo_epi64(u0, u2));
    let l9 = _mm256_cvtepu32_epi64(_mm_unpackhi_epi64(u0, u2));

    Fe4 {
        l: [l0, l1, l2, l3, l4, l5, l6, l7, l8, l9],
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn gather_ypx_ymx4_into(
    table: &[AffineEntry],
    window: usize,
    digits: [i16; 4],
    ypx: &mut Fe4,
    ymx: &mut Fe4,
) {
    let wbase = window * COMB_STRIDE;
    let mut ypx_ptrs = [core::ptr::null::<u32>(); 4];
    let mut ymx_ptrs = [core::ptr::null::<u32>(); 4];
    for lane in 0..4 {
        let d = digits[lane];
        let is_neg = d < 0;
        let ad = if is_neg { -d } else { d } as usize;
        let e = &*table.as_ptr().add(wbase + ad);
        if is_neg {
            ypx_ptrs[lane] = e.ymx.as_ptr();
            ymx_ptrs[lane] = e.ypx.as_ptr();
        } else {
            ypx_ptrs[lane] = e.ypx.as_ptr();
            ymx_ptrs[lane] = e.ymx.as_ptr();
        }
    }
    *ypx = load4_limbs(ypx_ptrs[0], ypx_ptrs[1], ypx_ptrs[2], ypx_ptrs[3]);
    *ymx = load4_limbs(ymx_ptrs[0], ymx_ptrs[1], ymx_ptrs[2], ymx_ptrs[3]);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn gather_affine4_into(
    table: &[AffineEntry],
    window: usize,
    digits: [i16; 4],
    ypx: &mut Fe4,
    ymx: &mut Fe4,
    t2d: &mut Fe4,
) {
    let wbase = window * COMB_STRIDE;
    let mut e = [table.as_ptr(); 4];
    let mut neg = [0i64; 4];
    for lane in 0..4 {
        let d = digits[lane];
        let is_neg = d < 0;
        let ad = if is_neg { -d } else { d } as usize;
        e[lane] = table.as_ptr().add(wbase + ad);
        neg[lane] = if is_neg { -1 } else { 0 };
    }

    let ypx_ptrs = [
        if neg[0] != 0 { (*e[0]).ymx.as_ptr() } else { (*e[0]).ypx.as_ptr() },
        if neg[1] != 0 { (*e[1]).ymx.as_ptr() } else { (*e[1]).ypx.as_ptr() },
        if neg[2] != 0 { (*e[2]).ymx.as_ptr() } else { (*e[2]).ypx.as_ptr() },
        if neg[3] != 0 { (*e[3]).ymx.as_ptr() } else { (*e[3]).ypx.as_ptr() },
    ];
    let ymx_ptrs = [
        if neg[0] != 0 { (*e[0]).ypx.as_ptr() } else { (*e[0]).ymx.as_ptr() },
        if neg[1] != 0 { (*e[1]).ypx.as_ptr() } else { (*e[1]).ymx.as_ptr() },
        if neg[2] != 0 { (*e[2]).ypx.as_ptr() } else { (*e[2]).ymx.as_ptr() },
        if neg[3] != 0 { (*e[3]).ypx.as_ptr() } else { (*e[3]).ymx.as_ptr() },
    ];

    *ypx = load4_limbs(ypx_ptrs[0], ypx_ptrs[1], ypx_ptrs[2], ypx_ptrs[3]);
    *ymx = load4_limbs(ymx_ptrs[0], ymx_ptrs[1], ymx_ptrs[2], ymx_ptrs[3]);
    *t2d = load4_limbs(
        (*e[0]).t2d.as_ptr(),
        (*e[1]).t2d.as_ptr(),
        (*e[2]).t2d.as_ptr(),
        (*e[3]).t2d.as_ptr(),
    );

    // Negate t2d in lanes with negative digits: p - t2d (t2d is canonical <= p).
    let neg_mask = _mm256_set_epi64x(neg[3], neg[2], neg[1], neg[0]);
    let p_0 = _mm256_set1_epi64x(P[0] as i64);
    let p_e = _mm256_set1_epi64x(P[2] as i64);
    let p_o = _mm256_set1_epi64x(P[1] as i64);
    t2d.l[0] = _mm256_blendv_epi8(t2d.l[0], _mm256_sub_epi64(p_0, t2d.l[0]), neg_mask);
    t2d.l[1] = _mm256_blendv_epi8(t2d.l[1], _mm256_sub_epi64(p_o, t2d.l[1]), neg_mask);
    t2d.l[2] = _mm256_blendv_epi8(t2d.l[2], _mm256_sub_epi64(p_e, t2d.l[2]), neg_mask);
    t2d.l[3] = _mm256_blendv_epi8(t2d.l[3], _mm256_sub_epi64(p_o, t2d.l[3]), neg_mask);
    t2d.l[4] = _mm256_blendv_epi8(t2d.l[4], _mm256_sub_epi64(p_e, t2d.l[4]), neg_mask);
    t2d.l[5] = _mm256_blendv_epi8(t2d.l[5], _mm256_sub_epi64(p_o, t2d.l[5]), neg_mask);
    t2d.l[6] = _mm256_blendv_epi8(t2d.l[6], _mm256_sub_epi64(p_e, t2d.l[6]), neg_mask);
    t2d.l[7] = _mm256_blendv_epi8(t2d.l[7], _mm256_sub_epi64(p_o, t2d.l[7]), neg_mask);
    t2d.l[8] = _mm256_blendv_epi8(t2d.l[8], _mm256_sub_epi64(p_e, t2d.l[8]), neg_mask);
    t2d.l[9] = _mm256_blendv_epi8(t2d.l[9], _mm256_sub_epi64(p_o, t2d.l[9]), neg_mask);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn prefetch_window(
    table: &[AffineEntry],
    window: usize,
    digits: [i16; 4],
) {
    let wbase = window * COMB_STRIDE;
    for lane in 0..4 {
        let d = digits[lane];
        let ad = if d < 0 { -d } else { d } as usize;
        let ptr = table.as_ptr().add(wbase + ad) as *const i8;
        _mm_prefetch(ptr, _MM_HINT_T0);
        _mm_prefetch(ptr.add(64), _MM_HINT_T0);
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Point4 {
    pub x: Fe4,
    pub y: Fe4,
    pub z: Fe4,
    pub t: Fe4,
}

/// Fused `a = y + x`, `b = y + 2p - x` reading `x` and `y` once.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_sub_into(y: &Fe4, x: &Fe4, sum: &mut Fe4, diff: &mut Fe4) {
    let p2_0 = _mm256_set1_epi64x(P2[0] as i64);
    let p2_e = _mm256_set1_epi64x(P2[2] as i64);
    let p2_o = _mm256_set1_epi64x(P2[1] as i64);
    let p2s = [p2_0, p2_o, p2_e, p2_o, p2_e, p2_o, p2_e, p2_o, p2_e, p2_o];
    for i in 0..10 {
        let yi = y.l[i];
        let xi = x.l[i];
        sum.l[i] = _mm256_add_epi64(yi, xi);
        diff.l[i] = _mm256_sub_epi64(_mm256_add_epi64(yi, p2s[i]), xi);
    }
}

/// Fused `ry = pp + mm`, `rx = weak_reduce(pp + 2p - mm)`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_sub_weak_into(
    pp: &Fe4,
    mm: &Fe4,
    ry: &mut Fe4,
    rx: &mut Fe4,
) {
    let p2_0 = _mm256_set1_epi64x(P2[0] as i64);
    let p2_e = _mm256_set1_epi64x(P2[2] as i64);
    let p2_o = _mm256_set1_epi64x(P2[1] as i64);
    let p2s = [p2_0, p2_o, p2_e, p2_o, p2_e, p2_o, p2_e, p2_o, p2_e, p2_o];
    let mut d = [_mm256_setzero_si256(); 10];
    for i in 0..10 {
        let a = pp.l[i];
        let b = mm.l[i];
        ry.l[i] = _mm256_add_epi64(a, b);
        d[i] = _mm256_sub_epi64(_mm256_add_epi64(a, p2s[i]), b);
    }
    *rx = weak_reduce(d);
}

/// Fused `rz = weak_reduce(2*z + tt)`, `rt = 2*z + 2p - tt`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn z2_add_weak_sub_into(
    z: &Fe4,
    tt: &Fe4,
    rz: &mut Fe4,
    rt: &mut Fe4,
) {
    let p2_0 = _mm256_set1_epi64x(P2[0] as i64);
    let p2_e = _mm256_set1_epi64x(P2[2] as i64);
    let p2_o = _mm256_set1_epi64x(P2[1] as i64);
    let p2s = [p2_0, p2_o, p2_e, p2_o, p2_e, p2_o, p2_e, p2_o, p2_e, p2_o];
    let mut s = [_mm256_setzero_si256(); 10];
    for i in 0..10 {
        let zi = z.l[i];
        let zz2 = _mm256_add_epi64(zi, zi);
        let ti = tt.l[i];
        s[i] = _mm256_add_epi64(zz2, ti);
        rt.l[i] = _mm256_sub_epi64(_mm256_add_epi64(zz2, p2s[i]), ti);
    }
    *rz = weak_reduce(s);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_affine(p: &mut Point4, ypx: &Fe4, ymx: &Fe4, t2d: &Fe4) {
    let mut a = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut b = core::mem::MaybeUninit::<Fe4>::uninit();
    add_sub_into(&p.y, &p.x, &mut *a.as_mut_ptr(), &mut *b.as_mut_ptr());
    let mut pp = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut mm = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut tt = core::mem::MaybeUninit::<Fe4>::uninit();
    fe4_mul_into(a.assume_init_ref(), ypx, &mut *pp.as_mut_ptr());
    fe4_mul_into(b.assume_init_ref(), ymx, &mut *mm.as_mut_ptr());
    fe4_mul_into(&p.t, t2d, &mut *tt.as_mut_ptr());
    let mut ry = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut rx = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut rz = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut rt = core::mem::MaybeUninit::<Fe4>::uninit();
    add_sub_weak_into(
        pp.assume_init_ref(),
        mm.assume_init_ref(),
        &mut *ry.as_mut_ptr(),
        &mut *rx.as_mut_ptr(),
    );
    z2_add_weak_sub_into(
        &p.z,
        tt.assume_init_ref(),
        &mut *rz.as_mut_ptr(),
        &mut *rt.as_mut_ptr(),
    );
    let rx = rx.assume_init_ref();
    let ry = ry.assume_init_ref();
    let rz = rz.assume_init_ref();
    let rt = rt.assume_init_ref();
    fe4_mul_into(rt, rx, &mut p.x);
    fe4_mul_into(rz, ry, &mut p.y);
    fe4_mul_into(rt, rz, &mut p.z);
    fe4_mul_into(rx, ry, &mut p.t);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_affine_last(p: &mut Point4, ypx: &Fe4, ymx: &Fe4, t2d: &Fe4) {
    let mut a = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut b = core::mem::MaybeUninit::<Fe4>::uninit();
    add_sub_into(&p.y, &p.x, &mut *a.as_mut_ptr(), &mut *b.as_mut_ptr());
    let mut pp = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut mm = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut tt = core::mem::MaybeUninit::<Fe4>::uninit();
    fe4_mul_into(a.assume_init_ref(), ypx, &mut *pp.as_mut_ptr());
    fe4_mul_into(b.assume_init_ref(), ymx, &mut *mm.as_mut_ptr());
    fe4_mul_into(&p.t, t2d, &mut *tt.as_mut_ptr());
    let mut ry = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut rx = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut rz = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut rt = core::mem::MaybeUninit::<Fe4>::uninit();
    add_sub_weak_into(
        pp.assume_init_ref(),
        mm.assume_init_ref(),
        &mut *ry.as_mut_ptr(),
        &mut *rx.as_mut_ptr(),
    );
    z2_add_weak_sub_into(
        &p.z,
        tt.assume_init_ref(),
        &mut *rz.as_mut_ptr(),
        &mut *rt.as_mut_ptr(),
    );
    let rx = rx.assume_init_ref();
    let ry = ry.assume_init_ref();
    let rz = rz.assume_init_ref();
    let rt = rt.assume_init_ref();
    fe4_mul_into(rt, rx, &mut p.x);
    fe4_mul_into(rz, ry, &mut p.y);
    fe4_mul_into(rt, rz, &mut p.z);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn scalarmult4(scalars: &[[u8; 32]; 4]) -> Point4 {
    let table = comb_table();
    let mut digits = [[0i16; COMB_WINDOWS]; 4];
    for lane in 0..4 {
        digits[lane] = to_comb_digits(&scalars[lane]);
    }

    let mut ypx = Fe4::zero();
    let mut ymx = Fe4::zero();
    let mut t2d = Fe4::zero();

    // Window 0: initialize directly from affine Niels in 1 mul instead of 7.
    let d0 = [digits[0][0], digits[1][0], digits[2][0], digits[3][0]];
    let d1 = [digits[0][1], digits[1][1], digits[2][1], digits[3][1]];
    prefetch_window(table, 1, d1);
    gather_ypx_ymx4_into(table, 0, d0, &mut ypx, &mut ymx);
    let rx0 = ypx.sub(&ymx); // 2x (mod p)
    let ry0 = ypx.add(&ymx); // 2y (mod p)
    let mut z4 = Fe4::zero();
    z4.l[0] = _mm256_set1_epi64x(4);
    let mut t0 = core::mem::MaybeUninit::<Fe4>::uninit();
    fe4_mul_into(&rx0, &ry0, &mut *t0.as_mut_ptr());
    let mut p = Point4 {
        x: carry_reduce(rx0.add(&rx0).l),
        y: carry_reduce(ry0.add(&ry0).l),
        z: z4,
        t: t0.assume_init(),
    };

    for w in 1..COMB_WINDOWS - 1 {
        let ds = [digits[0][w], digits[1][w], digits[2][w], digits[3][w]];
        let next = [
            digits[0][w + 1],
            digits[1][w + 1],
            digits[2][w + 1],
            digits[3][w + 1],
        ];
        prefetch_window(table, w + 1, next);
        gather_affine4_into(table, w, ds, &mut ypx, &mut ymx, &mut t2d);
        add_affine(&mut p, &ypx, &ymx, &t2d);
    }

    let last = COMB_WINDOWS - 1;
    let ds = [
        digits[0][last],
        digits[1][last],
        digits[2][last],
        digits[3][last],
    ];
    gather_affine4_into(table, last, ds, &mut ypx, &mut ymx, &mut t2d);
    add_affine_last(&mut p, &ypx, &ymx, &t2d);
    p
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn write_compressed(p: &Point4, zinv: &Fe4) -> [[u8; 32]; 4] {
    let mut x = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut y = core::mem::MaybeUninit::<Fe4>::uninit();
    fe4_mul_into(&p.x, zinv, &mut *x.as_mut_ptr());
    fe4_mul_into(&p.y, zinv, &mut *y.as_mut_ptr());
    let mut out = y.assume_init_ref().to_bytes4();
    let xodd = x.assume_init_ref().is_odd4();
    for lane in 0..4 {
        out[lane][31] |= xodd[lane] << 7;
    }
    out
}

#[cfg(target_arch = "x86_64")]
pub struct Avx2Scratch {
    pub(crate) points: Vec<Point4>,
    tmp: Vec<Fe4>,
}

#[cfg(target_arch = "x86_64")]
impl Avx2Scratch {
    #[target_feature(enable = "avx2")]
    pub unsafe fn new(groups: usize) -> Self {
        // Ensure comb table is built once before mining starts.
        let _ = comb_table();
        let z = Fe4::zero();
        Self {
            points: vec![Point4 { x: z, y: z, z, t: z }; groups],
            tmp: vec![z; groups],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn batch_compress(
    points: &[Point4],
    tmp: &mut [Fe4],
    out: &mut [[u8; 32]],
) {
    let n = points.len();
    assert!(tmp.len() >= n && out.len() >= n * 4);
    if n == 0 {
        return;
    }
    tmp[0] = points[0].z;
    for i in 1..n {
        let prev = tmp[i - 1];
        fe4_mul_into(&prev, &points[i].z, &mut tmp[i]);
    }
    let mut inv = tmp[n - 1].invert();
    let mut zinv = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut next_inv = core::mem::MaybeUninit::<Fe4>::uninit();
    let mut i = n - 1;
    while i > 0 {
        fe4_mul_into(&inv, &tmp[i - 1], &mut *zinv.as_mut_ptr());
        let outs = write_compressed(&points[i], zinv.assume_init_ref());
        out[i * 4..i * 4 + 4].copy_from_slice(&outs);
        fe4_mul_into(&inv, &points[i].z, &mut *next_inv.as_mut_ptr());
        inv = next_inv.assume_init();
        i -= 1;
    }
    let outs = write_compressed(&points[0], &inv);
    out[0..4].copy_from_slice(&outs);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn batch_compress_scratch(
    scratch: &mut Avx2Scratch,
    out: &mut [[u8; 32]],
) {
    batch_compress(&scratch.points, &mut scratch.tmp, out);
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::fast::field::Fe;
    use ed25519_dalek::SigningKey;
    use sha2::{Digest, Sha512};

    fn rng_bytes(state: &mut u64) -> [u8; 32] {
        let mut out = [0u8; 32];
        for chunk in out.chunks_mut(8) {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            chunk.copy_from_slice(&state.to_le_bytes());
        }
        out
    }

    fn fill4(state: &mut u64) -> [[u8; 32]; 4] {
        [
            rng_bytes(state),
            rng_bytes(state),
            rng_bytes(state),
            rng_bytes(state),
        ]
    }

    #[test]
    fn roundtrip_bytes() {
        if !available() {
            return;
        }
        let mut st = 0x1234_5678_9abc_def1u64;
        for _ in 0..500 {
            let ins = fill4(&mut st);
            let expect: Vec<[u8; 32]> = ins
                .iter()
                .map(|b| Fe::from_bytes(b).to_bytes())
                .collect();
            let got = unsafe { Fe4::from_bytes4(&ins).to_bytes4() };
            for lane in 0..4 {
                assert_eq!(got[lane], expect[lane], "roundtrip lane {lane}");
            }
        }
    }

    #[test]
    fn mul_and_sq_match_scalar() {
        if !available() {
            return;
        }
        let mut st = 0xdead_beef_0000_0001u64;
        for _ in 0..1000 {
            let a = fill4(&mut st);
            let b = fill4(&mut st);
            let got_mul = unsafe {
                Fe4::from_bytes4(&a)
                    .mul(&Fe4::from_bytes4(&b))
                    .to_bytes4()
            };
            let got_sq = unsafe { Fe4::from_bytes4(&a).sq().to_bytes4() };
            for lane in 0..4 {
                let fa = Fe::from_bytes(&a[lane]);
                let fb = Fe::from_bytes(&b[lane]);
                assert_eq!(got_mul[lane], fa.mul(&fb).to_bytes());
                assert_eq!(got_sq[lane], fa.square().to_bytes());
            }
        }
    }

    #[test]
    fn invert_matches_scalar() {
        if !available() {
            return;
        }
        let mut st = 0x9999_8888_7777_6666u64;
        for _ in 0..200 {
            let a = fill4(&mut st);
            let got = unsafe { Fe4::from_bytes4(&a).invert().to_bytes4() };
            for lane in 0..4 {
                let expect = Fe::from_bytes(&a[lane]).invert().to_bytes();
                assert_eq!(got[lane], expect);
            }
        }
    }

    #[test]
    fn keygen_batch_avx2_matches_dalek() {
        if !available() {
            return;
        }
        let mut seeds = [[0u8; 32]; crate::fast::BATCH];
        for (i, s) in seeds.iter_mut().enumerate() {
            let h: [u8; 64] = Sha512::digest((i as u64).to_le_bytes()).into();
            *s = h[..32].try_into().unwrap();
        }
        let original = seeds;
        let mut used = [[0u8; 32]; crate::fast::BATCH];
        let mut pubs = [[0u8; 32]; crate::fast::BATCH];
        unsafe {
            let mut scratch = Avx2Scratch::new(crate::fast::BATCH / 4);
            crate::fast::keygen_batch_avx2(
                &mut seeds,
                &mut used,
                &mut pubs,
                &mut scratch,
            );
        }
        for i in 0..crate::fast::BATCH {
            assert_eq!(used[i], original[i], "used {i}");
            let h: [u8; 64] = Sha512::digest(original[i]).into();
            assert_eq!(&seeds[i], &h[32..64], "chain {i}");
            let expect = SigningKey::from_bytes(&original[i])
                .verifying_key()
                .to_bytes();
            assert_eq!(pubs[i], expect, "pubkey {i}");
        }
    }
}
