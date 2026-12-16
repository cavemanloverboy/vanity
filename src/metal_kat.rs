use ed25519_dalek::SigningKey;
use sha2::{Digest, Sha256, Sha512};
use std::ffi::c_void;
use std::time::Duration;

use crate::fast::MatchTargets;
use crate::mldsa44;
use crate::mldsa44::params::{
    derive_address_raw, is_off_curve, verify_bump, BumpMode, NIST_ACVP_KATS,
};

extern "C" {
    fn vanity_metal_pubkey(seed: *const u8, out: *mut u8) -> i32;
    fn vanity_metal_mldsa44_kat_pk_hashes(
        seeds: *const u8,
        n: u32,
        out_pk_hashes: *mut u8,
    ) -> i32;
    fn vanity_metal_mldsa44_kat_k4_all_bumps(
        pk_hash_bytes: *const u8,
        out_fast_256x32: *mut u8,
        out_slow_256x32: *mut u8,
        out_off_curve_256: *mut u8,
    ) -> i32;
    fn gpu_mldsa44_init(
        id: i32,
        patterns: *const u8,
        patterns_len: u64,
        case_insensitive: bool,
        canonical_bump: i32,
    ) -> *mut c_void;
    fn gpu_mldsa44_launch(ctx: *mut c_void, seed: *const u8);
    fn gpu_mldsa44_query(ctx: *mut c_void) -> i32;
    fn gpu_mldsa44_read(ctx: *mut c_void, out: *mut u8);
    fn gpu_mldsa44_destroy(ctx: *mut c_void);
    fn gpu_mldsa44_set_active_mask(ctx: *mut c_void, mask: u64);
    fn gpu_mldsa44_doppler_init(
        id: i32,
        required_segments: u32,
        canonical_bump: i32,
    ) -> *mut c_void;
    fn gpu_mldsa44_doppler_launch(ctx: *mut c_void, seed: *const u8);
    fn gpu_mldsa44_doppler_query(ctx: *mut c_void) -> i32;
    fn gpu_mldsa44_doppler_read(ctx: *mut c_void, out: *mut u8);
    fn gpu_mldsa44_doppler_destroy(ctx: *mut c_void);
    fn gpu_grind_init(
        id: i32,
        base: *const u8,
        owner: *const u8,
        patterns: *const u8,
        patterns_len: u64,
        case_insensitive: bool,
    ) -> *mut c_void;
    fn gpu_grind_launch(ctx: *mut c_void, seed: *const u8);
    fn gpu_grind_query(ctx: *mut c_void) -> i32;
    fn gpu_grind_read(ctx: *mut c_void, out: *mut u8);
    fn gpu_grind_destroy(ctx: *mut c_void);
}

#[test]
fn metal_pubkeys_match_dalek() {
    let mut seeds = Vec::new();
    // RFC 8032 secret (the ed25519 seed).
    seeds.push([
        0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92, 0xec, 0x2c, 0xc4,
        0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae, 0x7f, 0x60,
    ]);
    for i in 0u32..8 {
        let h: [u8; 64] = Sha512::digest(i.to_le_bytes()).into();
        seeds.push(h[..32].try_into().unwrap());
    }
    for (i, seed) in seeds.iter().enumerate() {
        let mut out = [0u8; 32];
        let rc = unsafe { vanity_metal_pubkey(seed.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(rc, 0, "metal pubkey failed for seed {i}");
        let theirs = SigningKey::from_bytes(seed).verifying_key().to_bytes();
        assert_eq!(out, theirs, "metal pubkey mismatch for seed {i}");
    }
}

#[test]
fn metal_grind_seed_rehashes_to_the_pattern() {
    let base = [0u8; 32];
    let owner = [1u8; 32];
    let targets = MatchTargets::new(&[("a", "")], false);
    let blob = targets.gpu_blob();
    let ctx = unsafe {
        gpu_grind_init(
            0,
            base.as_ptr(),
            owner.as_ptr(),
            blob.as_ptr(),
            blob.len() as u64,
            false,
        )
    };
    assert!(!ctx.is_null());
    let host_seed = [9u8; 32];
    unsafe { gpu_grind_launch(ctx, host_seed.as_ptr()) };
    let start = std::time::Instant::now();
    while unsafe { gpu_grind_query(ctx) } == 0 {
        if start.elapsed() > Duration::from_secs(20) {
            unsafe { gpu_grind_destroy(ctx) };
            panic!("grind kernel did not finish");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut out = [0u8; 24];
    unsafe {
        gpu_grind_read(ctx, out.as_mut_ptr());
        gpu_grind_destroy(ctx);
    }
    assert_ne!(&out[..16], &[0u8; 16], "gpu grind returned no seed");
    let hash: [u8; 32] = Sha256::new()
        .chain_update(base)
        .chain_update(&out[..16])
        .chain_update(owner)
        .finalize()
        .into();
    let addr = fd_bs58::encode_32(hash);
    assert!(
        addr.starts_with('a'),
        "seed did not hash to an 'a' address: {addr}"
    );
}

#[test]
fn metal_mldsa44_nist_acvp_kats_and_random_seeds() {
    use rand::{rngs::StdRng, RngCore, SeedableRng};
    let mut seeds = [[0u8; 32]; 32];
    for i in 0..4 {
        seeds[i] = NIST_ACVP_KATS[i].0;
    }
    let mut rng = StdRng::seed_from_u64(0x5EED_BEEF_1337_CAFE);
    for s in &mut seeds[4..] {
        rng.fill_bytes(s);
    }

    let mut out = [[0u8; 32]; 32];
    let rc = unsafe {
        vanity_metal_mldsa44_kat_pk_hashes(
            seeds.as_ptr() as *const u8,
            32,
            out.as_mut_ptr() as *mut u8,
        )
    };
    assert_eq!(rc, 0, "metal mldsa44 kat_pk_hashes failed");

    for i in 0..4 {
        assert_eq!(
            out[i],
            NIST_ACVP_KATS[i].1,
            "Metal ML-DSA-44 NIST ACVP tcId {} mismatch",
            i + 1
        );
    }
    for i in 4..32 {
        let expected = mldsa44::scalar::keygen_pk_hash(&seeds[i]);
        assert_eq!(out[i], expected, "Metal ML-DSA-44 random seed {i} mismatch");
    }
}

#[test]
fn metal_mldsa44_k4_all_bumps_and_off_curve_parity() {
    use rand::{rngs::StdRng, RngCore, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0xCAFE_DEAD_0042_9999);
    for case in 0..4 {
        let mut pkh = [0u8; 32];
        if case == 0 {
            pkh = NIST_ACVP_KATS[0].1;
        } else {
            rng.fill_bytes(&mut pkh);
        }

        let mut fast = [[0u8; 32]; 256];
        let mut slow = [[0u8; 32]; 256];
        let mut off = [0u8; 256];
        let rc = unsafe {
            vanity_metal_mldsa44_kat_k4_all_bumps(
                pkh.as_ptr(),
                fast.as_mut_ptr() as *mut u8,
                slow.as_mut_ptr() as *mut u8,
                off.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "metal mldsa44 kat_k4_all_bumps failed");

        for bump in 0..=255u8 {
            let expected = derive_address_raw(&pkh, bump);
            assert_eq!(
                fast[bump as usize], expected,
                "Metal K4 fast mismatch case {case} bump {bump}"
            );
            assert_eq!(
                slow[bump as usize], expected,
                "Metal K4 slow mismatch case {case} bump {bump}"
            );
            let expected_off = is_off_curve(&expected);
            assert_eq!(
                off[bump as usize] != 0,
                expected_off,
                "Metal is_off_curve mismatch case {case} bump {bump}"
            );
        }
    }
}

#[test]
fn metal_mldsa44_end_to_end_vanity_modes() {
    let cases: &[(&[(&str, &str)], bool, BumpMode, &str)] = &[
        (&[("a", "")], false, BumpMode::Any, "single-prefix-any"),
        (&[("a", "")], false, BumpMode::Canonical, "single-prefix-canonical"),
        (&[("ab", "")], true, BumpMode::Any, "ci-prefix-any"),
        (&[("", "a")], false, BumpMode::Any, "single-suffix-any"),
        (&[("aa", ""), ("bb", "")], false, BumpMode::Any, "multi-prefix-any"),
    ];

    for (idx, &(pairs, ci, mode, label)) in cases.iter().enumerate() {
        let targets = MatchTargets::new(pairs, ci);
        let blob = targets.gpu_blob();
        let can_flag = if mode == BumpMode::Canonical { 1 } else { 0 };
        let ctx = unsafe {
            gpu_mldsa44_init(0, blob.as_ptr(), blob.len() as u64, ci, can_flag)
        };
        assert!(!ctx.is_null(), "{label}: init returned null");
        unsafe { gpu_mldsa44_set_active_mask(ctx, (1u64 << pairs.len()) - 1) };

        let host_seed = [(idx as u8).wrapping_mul(37).wrapping_add(11); 32];
        unsafe { gpu_mldsa44_launch(ctx, host_seed.as_ptr()) };
        let start = std::time::Instant::now();
        while unsafe { gpu_mldsa44_query(ctx) } == 0 {
            if start.elapsed() > Duration::from_secs(20) {
                unsafe { gpu_mldsa44_destroy(ctx) };
                panic!("{label}: metal mldsa44 kernel timed out");
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let mut out = [0u8; 48];
        unsafe {
            gpu_mldsa44_read(ctx, out.as_mut_ptr());
            gpu_mldsa44_destroy(ctx);
        }

        let found_seed: [u8; 32] = out[0..32].try_into().unwrap();
        let bump = out[32];
        let count = u64::from_le_bytes(out[40..48].try_into().unwrap());
        assert!(count > 0, "{label}: zero attempts reported");
        assert_ne!(found_seed, [0u8; 32], "{label}: no match found");

        let pk_hash = mldsa44::scalar::keygen_pk_hash(&found_seed);
        let addr = verify_bump(&pk_hash, bump, mode)
            .unwrap_or_else(|| panic!("{label}: verify_bump failed for bump {bump}"));
        let mask = targets.match_mask_active(&addr, (1u64 << pairs.len()) - 1);
        assert_ne!(mask, 0, "{label}: address did not match target patterns");
    }
}

#[test]
fn metal_mldsa44_end_to_end_doppler() {
    for mode in [BumpMode::Any, BumpMode::Canonical] {
        let can_flag = if mode == BumpMode::Canonical { 1 } else { 0 };
        let ctx = unsafe { gpu_mldsa44_doppler_init(0, 0, can_flag) };
        assert!(!ctx.is_null());
        let host_seed = [0x5Au8; 32];
        unsafe { gpu_mldsa44_doppler_launch(ctx, host_seed.as_ptr()) };
        let start = std::time::Instant::now();
        while unsafe { gpu_mldsa44_doppler_query(ctx) } == 0 {
            if start.elapsed() > Duration::from_secs(20) {
                unsafe { gpu_mldsa44_doppler_destroy(ctx) };
                panic!("metal mldsa44 doppler timed out");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut out = [0u8; 48];
        unsafe {
            gpu_mldsa44_doppler_read(ctx, out.as_mut_ptr());
            gpu_mldsa44_doppler_destroy(ctx);
        }
        let found_seed: [u8; 32] = out[0..32].try_into().unwrap();
        let bump = out[32];
        assert_ne!(found_seed, [0u8; 32]);
        let pk_hash = mldsa44::scalar::keygen_pk_hash(&found_seed);
        assert!(verify_bump(&pk_hash, bump, mode).is_some());
    }
}
