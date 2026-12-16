//! Shared FIPS 204 ML-DSA-44 and Solana SIMD-0759 typed-signer constants & helpers.
//!
//! All four backends (scalar, AVX2, AVX-512, CUDA) implement the exact math
//! defined here and are diff-tested against `scalar` and the `fips204` oracle.

use ed25519_dalek::VerifyingKey;
use sha2::{Digest, Sha256};

// ─── FIPS 204 ML-DSA-44 parameters ──────────────────────────────────────────

pub const Q: i32 = 8_380_417; // 2^23 - 2^13 + 1 = 0x7FE001
pub const N: usize = 256;
pub const K: usize = 4;
pub const L: usize = 4;
pub const ETA: i32 = 2;
pub const D: u32 = 13;

pub const SEED_BYTES: usize = 32;
pub const PK_BYTES: usize = 32 + K * 320; // 1,312 bytes
pub const SK_BYTES: usize = 2_560;

/// `Q^{-1} mod 2^32` (signed i32: `Q * QINV ≡ 1 (mod 2^32)`).
pub const QINV: i32 = 58_728_449;

/// `2^32 mod± Q` (Montgomery R mod Q).
pub const MONT_R: i32 = -4_186_625;

/// `2^64 mod Q` (Montgomery R^2 mod Q).
pub const MONT_R2: i32 = 2_365_951;

/// Inverse NTT scaling factor in Montgomery form: `2^32 * 2^32 * 256^{-1} mod Q`
/// = `2^64 / 256 mod Q` = `41_978` (exact Dilithium/FIPS 204 `F` constant).
/// Wait: in standard Dilithium INTT, multiplying by `F = 41978` converts from
/// `256 * x * R` -> `x * R`? Let's compute both `F_INTT_TO_STD` and `F_INTT_TO_MONT`
/// cleanly at compile time via `const fn`!
///
/// Specifically:
/// - `montgomery_reduce(a * b)` computes `a * b * R^{-1} mod Q`.
/// - Forward NTT uses `ZETAS[k] = 1753^{brv8(k)} * R mod Q`, so `NTT(f)` has
///   no extra R factor (each butterfly does `mont_mul(zeta*R, a) = zeta * a`).
/// - Pointwise multiply `mont_mul(A_hat, s1_hat)` introduces `R^{-1}`, giving
///   `A_hat * s1_hat * R^{-1}`.
/// - Inverse NTT of 8 layers without scaling gives `256 * (A*s1) * R^{-1}`.
/// - Multiplying each coeff by `mont_mul(c, F_INTT_FROM_PW)` where
///   `F_INTT_FROM_PW = 256^{-1} * R^2 mod Q = 41978` cancels BOTH `256` AND `R^{-1}`
///   in ONE Montgomery multiply:
///   `(256 * x * R^{-1}) * (256^{-1} * R^2) * R^{-1} = x (mod Q)`!
pub const F_INTT_FROM_PW: i32 = compute_f_intt_from_pw();

/// `256^{-1} * R mod Q = 8_347_681` (or signed `-32_736`), for plain INTT without
/// an extra `R^{-1}` factor from pointwise multiply.
pub const F_INTT_PLAIN: i32 = compute_f_intt_plain();

const fn mod_q_u64(x: u64) -> i32 {
    (x % (Q as u64)) as i32
}

const fn pow_mod_q(mut base: u64, mut exp: u32) -> u64 {
    let mut acc: u64 = 1;
    let m = Q as u64;
    base %= m;
    while exp > 0 {
        if exp & 1 != 0 {
            acc = (acc * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    acc
}

const fn center_q(x: i32) -> i32 {
    let r = x % Q;
    let r = if r < 0 { r + Q } else { r };
    if r > Q / 2 {
        r - Q
    } else {
        r
    }
}

const fn compute_f_intt_from_pw() -> i32 {
    // 256^{-1} * R^2 mod Q, centered in (-Q/2, Q/2]
    let inv256 = pow_mod_q(256, (Q - 2) as u32);
    let r = (1u64 << 32) % (Q as u64);
    let r2 = (r * r) % (Q as u64);
    center_q(mod_q_u64((inv256 * r2) % (Q as u64)))
}

const fn compute_f_intt_plain() -> i32 {
    let inv256 = pow_mod_q(256, (Q - 2) as u32);
    let r = (1u64 << 32) % (Q as u64);
    center_q(mod_q_u64((inv256 * r) % (Q as u64)))
}

const fn bitrev8(x: u32) -> u32 {
    let mut r = 0u32;
    let mut i = 0;
    while i < 8 {
        r = (r << 1) | ((x >> i) & 1);
        i += 1;
    }
    r
}

const fn compute_zetas() -> [i32; 256] {
    let mut out = [0i32; 256];
    let r = (1u64 << 32) % (Q as u64);
    let mut k = 1u32;
    while k < 256 {
        let exp = bitrev8(k);
        let z = (pow_mod_q(1753, exp) * r) % (Q as u64);
        out[k as usize] = center_q(z as i32);
        k += 1;
    }
    out
}

/// Exact FIPS 204 Montgomery-form NTT twiddle factors (`ZETAS[0] = 0`,
/// `ZETAS[k] = 1753^{BitRev8(k)} * 2^32 mod± Q` for `k = 1..255`).
pub const ZETAS: [i32; 256] = compute_zetas();

/// Exact Keccak-f[1600] 24 round constants.
pub const KECCAK_RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a,
    0x8000000080008000, 0x000000000000808b, 0x0000000080000001,
    0x8000000080008081, 0x8000000000008009, 0x000000000000008a,
    0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
    0x000000000000800a, 0x800000008000000a, 0x8000000080008081,
    0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];

// ─── SIMD-0759 typed-signer address constants & SHA-256 precomputation ──────

pub const TYPED_SIGNER_PREFIX: &[u8; 12] = b"typed-signer";
pub const SCHEME_MLDSA44: u8 = 0x01;
pub const PDA_MARKER: &[u8; 21] = b"ProgramDerivedAddress";
pub const SYSTEM_PROGRAM_ID: [u8; 32] = [0u8; 32];

pub const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

pub const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const fn sha256_sig0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

const fn sha256_sig1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

const fn sha256_ep0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

const fn sha256_ep1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

const fn compute_typed_signer_w1_k() -> [u32; 64] {
    // 99-byte message:
    //   Block 0 [0..64]:  "typed-signer"(12) || 0x01(1) || pk_hash(32) || bump(1) || 0x00*18
    //   Block 1 [64..128]: 0x00*14 || "ProgramDerivedAddress"(21) || 0x80(1) || 0x00*24 || 792u32_be(4)
    let mut b1 = [0u8; 64];
    let mut i = 0;
    while i < 21 {
        b1[14 + i] = PDA_MARKER[i];
        i += 1;
    }
    b1[35] = 0x80;
    // 99 * 8 = 792 = 0x00000318
    b1[62] = 0x03;
    b1[63] = 0x18;

    let mut w = [0u32; 64];
    let mut j = 0;
    while j < 16 {
        w[j] = ((b1[4 * j] as u32) << 24)
            | ((b1[4 * j + 1] as u32) << 16)
            | ((b1[4 * j + 2] as u32) << 8)
            | (b1[4 * j + 3] as u32);
        j += 1;
    }
    let mut t = 16;
    while t < 64 {
        w[t] = sha256_sig1(w[t - 2])
            .wrapping_add(w[t - 7])
            .wrapping_add(sha256_sig0(w[t - 15]))
            .wrapping_add(w[t - 16]);
        t += 1;
    }
    let mut wk = [0u32; 64];
    let mut r = 0;
    while r < 64 {
        wk[r] = w[r].wrapping_add(SHA256_K[r]);
        r += 1;
    }
    wk
}

/// Compile-time precomputed `W1[r] + K[r]` for Block 1 of the 99-byte
/// SIMD-0759 typed-signer address SHA-256 hash. Identical for EVERY key and bump.
pub const TYPED_SIGNER_W1_K: [u32; 64] = compute_typed_signer_w1_k();

const fn compute_typed_signer_state_r2() -> [u32; 8] {
    let w0: u32 = u32::from_be_bytes([b't', b'y', b'p', b'e']);
    let w1: u32 = u32::from_be_bytes([b'd', b'-', b's', b'i']);
    let w2: u32 = u32::from_be_bytes([b'g', b'n', b'e', b'r']);
    let ws = [w0, w1, w2];

    let mut a = SHA256_IV[0];
    let mut b = SHA256_IV[1];
    let mut c = SHA256_IV[2];
    let mut d = SHA256_IV[3];
    let mut e = SHA256_IV[4];
    let mut f = SHA256_IV[5];
    let mut g = SHA256_IV[6];
    let mut h = SHA256_IV[7];

    let mut i = 0;
    while i < 3 {
        let ch = (e & f) ^ ((!e) & g);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t1 = h
            .wrapping_add(sha256_ep1(e))
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(ws[i]);
        let t2 = sha256_ep0(a).wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
        i += 1;
    }
    [a, b, c, d, e, f, g, h]
}

/// Compile-time SHA-256 Block-0 state `(a..h)` after rounds 0..2 (`"typed-signer"`).
pub const TYPED_SIGNER_STATE_R2: [u32; 8] = compute_typed_signer_state_r2();

// ─── Bump mode & SIMD-0759 address helpers ──────────────────────────────────

/// Which bump seeds in `[0, 255]` are accepted for an ML-DSA-44 address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BumpMode {
    /// Any bump in `0..=255` yielding an off-curve address (~128 valid
    /// addresses per ML-DSA-44 keygen). Default for maximum grind speed.
    Any,
    /// Only the largest off-curve bump (canonical PDA bump, wallet-preferred).
    Canonical,
}

impl BumpMode {
    /// Number of high bumps swept in the hot loop (lazy curve check):
    /// - `Any`: all 256 bumps `255..=0`
    /// - `Canonical`: top 8 bumps `255..=248` (99.61% recall, 0 curve checks in hot loop)
    #[inline]
    pub const fn hot_bump_count(self) -> usize {
        match self {
            BumpMode::Any => 256,
            BumpMode::Canonical => 8,
        }
    }
}

/// Compute `pk_hash = SHA-256(public_key)`.
#[inline]
pub fn sha256_pk_hash(pk: &[u8; PK_BYTES]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(pk);
    h.finalize().into()
}

/// Compute raw 32-byte SIMD-0759 typed-signer address candidate for `(pk_hash, bump)`
/// (does NOT check off-curve).
#[inline]
pub fn derive_address_raw(pk_hash: &[u8; 32], bump: u8) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(TYPED_SIGNER_PREFIX);
    h.update([SCHEME_MLDSA44]);
    h.update(pk_hash);
    h.update([bump]);
    h.update(SYSTEM_PROGRAM_ID);
    h.update(PDA_MARKER);
    h.finalize().into()
}

/// True iff `addr` is NOT a valid Ed25519 curve point (required for SIMD-0759 PDAs).
/// Identical to `solana_pubkey::bytes_are_curve_point`: `CompressedEdwardsY::decompress().is_none()`.
#[inline]
pub fn is_off_curve(addr: &[u8; 32]) -> bool {
    VerifyingKey::from_bytes(addr).is_err()
}

/// Verify `(pk_hash, bump)` under `mode` and return the valid off-curve address.
/// - For `BumpMode::Any`: checks `!is_on_curve(addr(bump))`.
/// - For `BumpMode::Canonical`: checks `!is_on_curve(addr(bump))` AND that every
///   `b > bump` in `(bump+1)..=255` IS on-curve.
pub fn verify_bump(
    pk_hash: &[u8; 32],
    bump: u8,
    mode: BumpMode,
) -> Option<[u8; 32]> {
    let addr = derive_address_raw(pk_hash, bump);
    if !is_off_curve(&addr) {
        return None;
    }
    if mode == BumpMode::Canonical {
        for higher in (bump as u16 + 1)..=255 {
            let higher_addr = derive_address_raw(pk_hash, higher as u8);
            if is_off_curve(&higher_addr) {
                return None;
            }
        }
    }
    Some(addr)
}

/// Count how many of the four 8-byte little-endian segments are sign-extendable
/// 32-bit integers (exact Doppler check on a 32-byte address).
#[inline]
pub fn doppler_count_segments(addr: &[u8; 32]) -> u32 {
    let mut matched = 0u32;
    for s in 0..4 {
        let o = s * 8;
        let fill = if addr[o + 3] & 0x80 != 0 { 0xFF } else { 0x00 };
        if addr[o + 4] == fill
            && addr[o + 5] == fill
            && addr[o + 6] == fill
            && addr[o + 7] == fill
        {
            matched += 1;
        }
    }
    matched
}

/// Official NIST ACVP `ML-DSA-keyGen-FIPS204` (`parameterSet: ML-DSA-44`, `tcId 1..4`)
/// test vectors: `(seed_xi, sha256(pk), sha256(sk))`.
#[cfg(test)]
pub const NIST_ACVP_KATS: [([u8; 32], [u8; 32], [u8; 32]); 4] = [
    (
        [
            0x0b, 0x12, 0xfa, 0x1c, 0x4d, 0x28, 0xbc, 0x2e, 0xe2, 0x7d, 0x79, 0x73,
            0xae, 0x40, 0x09, 0x91, 0xb2, 0x6c, 0x7d, 0x97, 0x49, 0x7b, 0x4f, 0x4e,
            0xef, 0x66, 0xd2, 0xd9, 0x45, 0xbd, 0xd2, 0x2b,
        ],
        [
            0xa7, 0xc7, 0xd2, 0x05, 0x5a, 0xf1, 0x4c, 0xf8, 0x3f, 0x37, 0x1b, 0x77,
            0x5b, 0xdc, 0x82, 0x6a, 0x1f, 0x4c, 0x06, 0xff, 0x75, 0x3a, 0x14, 0x1a,
            0x9e, 0x99, 0xd1, 0x5d, 0xdf, 0x27, 0x08, 0x6b,
        ],
        [
            0x50, 0x22, 0x86, 0xec, 0x7f, 0x96, 0xba, 0xb9, 0x91, 0x60, 0xa0, 0x53,
            0x71, 0x90, 0x3f, 0x64, 0xc4, 0xd0, 0x1e, 0xff, 0x35, 0xa2, 0xf4, 0x5f,
            0xb3, 0x5c, 0x26, 0x1c, 0x75, 0x60, 0xa0, 0x29,
        ],
    ),
    (
        [
            0x21, 0xaf, 0x72, 0x98, 0xd2, 0x87, 0x59, 0x66, 0x64, 0xe7, 0x9a, 0x24,
            0x1a, 0x17, 0x3e, 0xc0, 0x7d, 0x57, 0x98, 0x5a, 0x32, 0x37, 0x8d, 0xf2,
            0x3e, 0x3a, 0x34, 0x5c, 0x79, 0xff, 0xe3, 0xfe,
        ],
        [
            0xe3, 0x18, 0x87, 0x78, 0x93, 0x8f, 0x47, 0x5a, 0xbf, 0xef, 0x7b, 0xa8,
            0xe2, 0xe8, 0xb7, 0xe5, 0xd1, 0x40, 0xae, 0x9d, 0x7b, 0xf6, 0xe9, 0x5d,
            0x21, 0x82, 0x89, 0x4c, 0x1c, 0x5d, 0x02, 0xe3,
        ],
        [
            0xe7, 0xf1, 0xf0, 0xe5, 0x94, 0x50, 0x79, 0xa3, 0xd5, 0x04, 0x55, 0xe0,
            0xbb, 0xfc, 0x7c, 0x6d, 0x11, 0x77, 0x26, 0x1d, 0x25, 0x1d, 0xae, 0x95,
            0x4f, 0xc4, 0xce, 0xd8, 0xa8, 0x5c, 0xe1, 0x8e,
        ],
    ),
    (
        [
            0xff, 0x38, 0xd4, 0x02, 0x9f, 0x9a, 0xa0, 0x35, 0xd8, 0x5a, 0x61, 0xd7,
            0xf5, 0xa8, 0x51, 0x04, 0xa3, 0x63, 0x8f, 0xfd, 0x3a, 0xa8, 0x78, 0x4b,
            0x71, 0x54, 0xe4, 0xe5, 0x76, 0x67, 0xb6, 0x77,
        ],
        [
            0x67, 0xb7, 0x97, 0xe5, 0xe2, 0xa6, 0x1f, 0xa0, 0xf1, 0x9f, 0x5b, 0x4a,
            0xfc, 0x1c, 0xb4, 0x08, 0x59, 0x28, 0x1d, 0x2a, 0x43, 0xf0, 0x05, 0xa4,
            0x9a, 0x82, 0xc5, 0x72, 0xc1, 0x8f, 0x15, 0xed,
        ],
        [
            0x60, 0x98, 0x3c, 0x98, 0x38, 0x2f, 0x8c, 0x70, 0xc6, 0xf3, 0xae, 0x90,
            0xdb, 0x19, 0x04, 0xf4, 0x44, 0xba, 0xb7, 0x12, 0xfb, 0xb6, 0x37, 0xa5,
            0xd9, 0x1e, 0x54, 0x81, 0x19, 0x64, 0x12, 0x93,
        ],
    ),
    (
        [
            0x70, 0xe8, 0x77, 0x11, 0x16, 0x2f, 0x50, 0x5b, 0xde, 0x3e, 0x94, 0x39,
            0xba, 0x4b, 0xf8, 0x25, 0xba, 0x87, 0xaf, 0x04, 0xe5, 0x7c, 0xa5, 0x6e,
            0x4b, 0x76, 0xb1, 0x2b, 0x69, 0x04, 0xff, 0xd3,
        ],
        [
            0x55, 0xe9, 0x6e, 0x09, 0x8b, 0xa6, 0xc3, 0xdd, 0xad, 0x1f, 0x87, 0x61,
            0x46, 0x5c, 0xe6, 0x4f, 0xbe, 0xe5, 0x86, 0x05, 0x66, 0x27, 0xe9, 0x2a,
            0xe6, 0x7d, 0xb3, 0x2f, 0xc3, 0x4c, 0x21, 0xad,
        ],
        [
            0xa1, 0xbf, 0xdb, 0x2c, 0x24, 0xe2, 0x3f, 0xc8, 0x65, 0x3d, 0x9b, 0x5a,
            0x03, 0x11, 0xb8, 0x59, 0x1b, 0x2c, 0xae, 0xcc, 0x7a, 0xe9, 0x5a, 0x65,
            0xef, 0xe8, 0xc2, 0x27, 0x4f, 0x52, 0x96, 0xb1,
        ],
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_math_identities() {
        assert_eq!((Q as i64).wrapping_mul(QINV as i64) as i32, 1);
        assert_eq!(F_INTT_FROM_PW, 41_978);
        assert_eq!(ZETAS[0], 0);
        assert_eq!(ZETAS[1], 25_847);
        assert_eq!(ZETAS[2], -2_608_894);
        assert_eq!(ZETAS[255], 1_976_782);
    }

    #[test]
    fn address_matches_pda_derivation_and_off_curve() {
        let pk_hash = [0x42u8; 32];
        // Find largest off-curve bump manually (identical to Pubkey::find_program_address)
        let mut expected_bump = None;
        let mut expected_addr = [0u8; 32];
        for b in (0..=255u8).rev() {
            let a = derive_address_raw(&pk_hash, b);
            if is_off_curve(&a) {
                expected_bump = Some(b);
                expected_addr = a;
                break;
            }
        }
        let expected_bump = expected_bump.expect("must find off-curve bump");
        assert_eq!(
            verify_bump(&pk_hash, expected_bump, BumpMode::Canonical),
            Some(expected_addr)
        );
        assert_eq!(
            verify_bump(&pk_hash, expected_bump, BumpMode::Any),
            Some(expected_addr)
        );
        if expected_bump < 255 {
            assert!(verify_bump(&pk_hash, 255, BumpMode::Canonical).is_none());
            assert!(verify_bump(&pk_hash, 255, BumpMode::Any).is_none());
        }
        // Any lower off-curve bump passes Any but fails Canonical
        for b in (0..expected_bump).rev() {
            let addr = derive_address_raw(&pk_hash, b);
            if is_off_curve(&addr) {
                assert_eq!(verify_bump(&pk_hash, b, BumpMode::Any), Some(addr));
                assert!(verify_bump(&pk_hash, b, BumpMode::Canonical).is_none());
                break;
            }
        }
    }
}
