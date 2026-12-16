//! FIPS 204 ML-DSA-44 keypair grinding for Solana SIMD-0759 typed-signer addresses.
//!
//! Runtime dispatch selects the fastest CPU backend available on the host:
//!   AVX-512 (8-lane) -> AVX2 (4-lane + SHA-NI) -> SSE4.1/SSSE3 (2-lane)
//!   -> NEON (2-lane + ARMv8 SHA-3/SHA-2) -> Scalar.

pub mod avx2;
pub mod avx512;
pub mod neon;
pub mod params;
pub mod scalar;
pub mod sse;

pub use params::{
    derive_address_raw, doppler_count_segments, is_off_curve, sha256_pk_hash,
    verify_bump, BumpMode, PK_BYTES, SEED_BYTES, SK_BYTES,
};

use crate::fast::MatchTargets;

/// Human-readable name of the runtime-selected CPU backend.
pub fn active_backend_name() -> &'static str {
    if avx512::available() {
        "avx512 (8-lane)"
    } else if avx2::available() {
        if avx2::has_sha_ni() {
            "avx2 (4-lane + sha-ni)"
        } else {
            "avx2 (4-lane)"
        }
    } else if sse::available() {
        if sse::has_sha_ni() {
            "sse4.1 (2-lane + sha-ni)"
        } else {
            "sse4.1 (2-lane)"
        }
    } else if neon::available() {
        match (neon::has_sha3(), neon::has_sha2()) {
            (true, true) => "neon (2-lane + sha3 + sha2)",
            (true, false) => "neon (2-lane + sha3)",
            (false, true) => "neon (2-lane + sha2)",
            (false, false) => "neon (2-lane)",
        }
    } else {
        "scalar"
    }
}

/// Grind vanity ML-DSA-44 addresses on a single CPU worker thread using the
/// fastest available SIMD backend.
///
/// Calls `on_match(seed, bump, addr, matched_kind_mask)` whenever a valid
/// off-curve address matches `targets` under `mode`. Stops when `should_stop()`
/// returns `true`. Reports checked valid-address equivalents via `add_attempts`.
#[allow(clippy::too_many_arguments)]
pub fn grind_vanity_worker<FActive, FStop, FAttempts, FMatch>(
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
    if avx512::available() {
        // SAFETY: guarded by `avx512::available()`.
        unsafe {
            avx512::grind_vanity_worker(
                targets,
                mode,
                active_mask,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else if avx2::available() {
        // SAFETY: guarded by `avx2::available()`.
        unsafe {
            avx2::grind_vanity_worker(
                targets,
                mode,
                active_mask,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else if sse::available() {
        // SAFETY: guarded by `sse::available()`.
        unsafe {
            sse::grind_vanity_worker(
                targets,
                mode,
                active_mask,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else if neon::available() {
        // SAFETY: guarded by `neon::available()`.
        unsafe {
            neon::grind_vanity_worker(
                targets,
                mode,
                active_mask,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else {
        scalar::grind_vanity_worker(
            targets,
            mode,
            active_mask,
            should_stop,
            add_attempts,
            on_match,
        );
    }
}

/// Grind Doppler ML-DSA-44 addresses on a single CPU worker thread using the
/// fastest available SIMD backend.
pub fn grind_doppler_worker<FStop, FAttempts, FMatch>(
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
    if avx512::available() {
        // SAFETY: guarded by `avx512::available()`.
        unsafe {
            avx512::grind_doppler_worker(
                segments,
                mode,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else if avx2::available() {
        // SAFETY: guarded by `avx2::available()`.
        unsafe {
            avx2::grind_doppler_worker(
                segments,
                mode,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else if sse::available() {
        // SAFETY: guarded by `sse::available()`.
        unsafe {
            sse::grind_doppler_worker(
                segments,
                mode,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else if neon::available() {
        // SAFETY: guarded by `neon::available()`.
        unsafe {
            neon::grind_doppler_worker(
                segments,
                mode,
                should_stop,
                add_attempts,
                on_match,
            );
        }
    } else {
        scalar::grind_doppler_worker(
            segments,
            mode,
            should_stop,
            add_attempts,
            on_match,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cross_backend_avx2_matches_scalar_64_random_seeds() {
        if !avx2::available() {
            return;
        }
        use rand::{rngs::StdRng, RngCore, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF_CAFE_BABEu64);
        for _ in 0..16 {
            let mut seeds = [[0u8; 32]; 4];
            for s in &mut seeds {
                rng.fill_bytes(s);
            }
            let avx_hashes = unsafe { avx2::keygen_pk_hash_4x(&seeds) };
            for i in 0..4 {
                let sc_hash = scalar::keygen_pk_hash(&seeds[i]);
                assert_eq!(
                    avx_hashes[i], sc_hash,
                    "AVX2 pk_hash diverged from scalar"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cross_backend_avx512_matches_scalar_64_random_seeds() {
        if !avx512::available() {
            return;
        }
        use rand::{rngs::StdRng, RngCore, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0x1234_5678_9ABC_DEF0u64);
        for _ in 0..8 {
            let mut seeds = [[0u8; 32]; 8];
            for s in &mut seeds {
                rng.fill_bytes(s);
            }
            let avx_hashes = unsafe { avx512::keygen_pk_hash_8x(&seeds) };
            for i in 0..8 {
                let sc_hash = scalar::keygen_pk_hash(&seeds[i]);
                assert_eq!(
                    avx_hashes[i], sc_hash,
                    "AVX-512 pk_hash diverged from scalar"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cross_backend_sse_matches_scalar_64_random_seeds() {
        if !sse::available() {
            return;
        }
        use rand::{rngs::StdRng, RngCore, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xABCD_EF01_2345_6789u64);
        for _ in 0..32 {
            let mut seeds = [[0u8; 32]; 2];
            for s in &mut seeds {
                rng.fill_bytes(s);
            }
            let sse_hashes = unsafe { sse::keygen_pk_hash_2x(&seeds) };
            for i in 0..2 {
                let sc_hash = scalar::keygen_pk_hash(&seeds[i]);
                assert_eq!(
                    sse_hashes[i], sc_hash,
                    "SSE pk_hash diverged from scalar"
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cross_backend_neon_matches_scalar_64_random_seeds() {
        use rand::{rngs::StdRng, RngCore, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xFEED_FACE_CAFE_BABEu64);
        for _ in 0..32 {
            let mut seeds = [[0u8; 32]; 2];
            for s in &mut seeds {
                rng.fill_bytes(s);
            }
            let neon_hashes = unsafe { neon::keygen_pk_hash_2x(&seeds) };
            for i in 0..2 {
                let sc_hash = scalar::keygen_pk_hash(&seeds[i]);
                assert_eq!(
                    neon_hashes[i], sc_hash,
                    "NEON pk_hash diverged from scalar"
                );
            }
        }
    }
}
