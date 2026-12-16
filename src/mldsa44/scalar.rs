//! Scalar FIPS 204 ML-DSA-44 reference backend.
//!
//! Zero-allocation, 100% FIPS 204-compliant scalar implementation of ML-DSA-44
//! public-key generation, streaming `SHA-256(pk)`, and hoisted SIMD-0759
//! typed-signer bump sweeping.

use rand::{rngs::StdRng, RngCore, SeedableRng};

use super::params::{
    verify_bump, BumpMode, F_INTT_FROM_PW, K, KECCAK_RC, L, N, PK_BYTES, Q, QINV, SHA256_IV,
    SHA256_K, TYPED_SIGNER_STATE_R2, TYPED_SIGNER_W1_K, ZETAS,
};
use crate::fast::MatchTargets;

// ─── Keccak-f[1600] (scalar, 2 rounds per iteration, register-resident) ─────

#[inline(always)]
fn keccak_f1600(st: &mut [u64; 25]) {
    let mut aba = st[0];
    let mut abe = st[1];
    let mut abi = st[2];
    let mut abo = st[3];
    let mut abu = st[4];
    let mut aga = st[5];
    let mut age = st[6];
    let mut agi = st[7];
    let mut ago = st[8];
    let mut agu = st[9];
    let mut aka = st[10];
    let mut ake = st[11];
    let mut aki = st[12];
    let mut ako = st[13];
    let mut aku = st[14];
    let mut ama = st[15];
    let mut ame = st[16];
    let mut ami = st[17];
    let mut amo = st[18];
    let mut amu = st[19];
    let mut asa = st[20];
    let mut ase = st[21];
    let mut asi = st[22];
    let mut aso = st[23];
    let mut asu = st[24];

    for round in (0..24).step_by(2) {
        // ── Round `round` (A -> E) ──
        let mut bca = aba ^ aga ^ aka ^ ama ^ asa;
        let mut bce = abe ^ age ^ ake ^ ame ^ ase;
        let mut bci = abi ^ agi ^ aki ^ ami ^ asi;
        let mut bco = abo ^ ago ^ ako ^ amo ^ aso;
        let mut bcu = abu ^ agu ^ aku ^ amu ^ asu;

        let da = bcu ^ bce.rotate_left(1);
        let de = bca ^ bci.rotate_left(1);
        let di = bce ^ bco.rotate_left(1);
        let do_ = bci ^ bcu.rotate_left(1);
        let du = bco ^ bca.rotate_left(1);

        aba ^= da;
        bca = aba;
        age ^= de;
        bce = age.rotate_left(44);
        aki ^= di;
        bci = aki.rotate_left(43);
        amo ^= do_;
        bco = amo.rotate_left(21);
        asu ^= du;
        bcu = asu.rotate_left(14);
        let mut eba = bca ^ ((!bce) & bci) ^ KECCAK_RC[round];
        let mut ebe = bce ^ ((!bci) & bco);
        let mut ebi = bci ^ ((!bco) & bcu);
        let mut ebo = bco ^ ((!bcu) & bca);
        let mut ebu = bcu ^ ((!bca) & bce);

        abo ^= do_;
        bca = abo.rotate_left(28);
        agu ^= du;
        bce = agu.rotate_left(20);
        aka ^= da;
        bci = aka.rotate_left(3);
        ame ^= de;
        bco = ame.rotate_left(45);
        asi ^= di;
        bcu = asi.rotate_left(61);
        let mut ega = bca ^ ((!bce) & bci);
        let mut ege = bce ^ ((!bci) & bco);
        let mut egi = bci ^ ((!bco) & bcu);
        let mut ego = bco ^ ((!bcu) & bca);
        let mut egu = bcu ^ ((!bca) & bce);

        abe ^= de;
        bca = abe.rotate_left(1);
        agi ^= di;
        bce = agi.rotate_left(6);
        ako ^= do_;
        bci = ako.rotate_left(25);
        amu ^= du;
        bco = amu.rotate_left(8);
        asa ^= da;
        bcu = asa.rotate_left(18);
        let mut eka = bca ^ ((!bce) & bci);
        let mut eke = bce ^ ((!bci) & bco);
        let mut eki = bci ^ ((!bco) & bcu);
        let mut eko = bco ^ ((!bcu) & bca);
        let mut eku = bcu ^ ((!bca) & bce);

        abu ^= du;
        bca = abu.rotate_left(27);
        aga ^= da;
        bce = aga.rotate_left(36);
        ake ^= de;
        bci = ake.rotate_left(10);
        ami ^= di;
        bco = ami.rotate_left(15);
        aso ^= do_;
        bcu = aso.rotate_left(56);
        let mut ema = bca ^ ((!bce) & bci);
        let mut eme = bce ^ ((!bci) & bco);
        let mut emi = bci ^ ((!bco) & bcu);
        let mut emo = bco ^ ((!bcu) & bca);
        let mut emu = bcu ^ ((!bca) & bce);

        abi ^= di;
        bca = abi.rotate_left(62);
        ago ^= do_;
        bce = ago.rotate_left(55);
        aku ^= du;
        bci = aku.rotate_left(39);
        ama ^= da;
        bco = ama.rotate_left(41);
        ase ^= de;
        bcu = ase.rotate_left(2);
        let mut esa = bca ^ ((!bce) & bci);
        let mut ese = bce ^ ((!bci) & bco);
        let mut esi = bci ^ ((!bco) & bcu);
        let mut eso = bco ^ ((!bcu) & bca);
        let mut esu = bcu ^ ((!bca) & bce);

        // ── Round `round + 1` (E -> A) ──
        bca = eba ^ ega ^ eka ^ ema ^ esa;
        bce = ebe ^ ege ^ eke ^ eme ^ ese;
        bci = ebi ^ egi ^ eki ^ emi ^ esi;
        bco = ebo ^ ego ^ eko ^ emo ^ eso;
        bcu = ebu ^ egu ^ eku ^ emu ^ esu;

        let da = bcu ^ bce.rotate_left(1);
        let de = bca ^ bci.rotate_left(1);
        let di = bce ^ bco.rotate_left(1);
        let do_ = bci ^ bcu.rotate_left(1);
        let du = bco ^ bca.rotate_left(1);

        eba ^= da;
        bca = eba;
        ege ^= de;
        bce = ege.rotate_left(44);
        eki ^= di;
        bci = eki.rotate_left(43);
        emo ^= do_;
        bco = emo.rotate_left(21);
        esu ^= du;
        bcu = esu.rotate_left(14);
        aba = bca ^ ((!bce) & bci) ^ KECCAK_RC[round + 1];
        abe = bce ^ ((!bci) & bco);
        abi = bci ^ ((!bco) & bcu);
        abo = bco ^ ((!bcu) & bca);
        abu = bcu ^ ((!bca) & bce);

        ebo ^= do_;
        bca = ebo.rotate_left(28);
        egu ^= du;
        bce = egu.rotate_left(20);
        eka ^= da;
        bci = eka.rotate_left(3);
        eme ^= de;
        bco = eme.rotate_left(45);
        esi ^= di;
        bcu = esi.rotate_left(61);
        aga = bca ^ ((!bce) & bci);
        age = bce ^ ((!bci) & bco);
        agi = bci ^ ((!bco) & bcu);
        ago = bco ^ ((!bcu) & bca);
        agu = bcu ^ ((!bca) & bce);

        ebe ^= de;
        bca = ebe.rotate_left(1);
        egi ^= di;
        bce = egi.rotate_left(6);
        eko ^= do_;
        bci = eko.rotate_left(25);
        emu ^= du;
        bco = emu.rotate_left(8);
        esa ^= da;
        bcu = esa.rotate_left(18);
        aka = bca ^ ((!bce) & bci);
        ake = bce ^ ((!bci) & bco);
        aki = bci ^ ((!bco) & bcu);
        ako = bco ^ ((!bcu) & bca);
        aku = bcu ^ ((!bca) & bce);

        ebu ^= du;
        bca = ebu.rotate_left(27);
        ega ^= da;
        bce = ega.rotate_left(36);
        eke ^= de;
        bci = eke.rotate_left(10);
        emi ^= di;
        bco = emi.rotate_left(15);
        eso ^= do_;
        bcu = eso.rotate_left(56);
        ama = bca ^ ((!bce) & bci);
        ame = bce ^ ((!bci) & bco);
        ami = bci ^ ((!bco) & bcu);
        amo = bco ^ ((!bcu) & bca);
        amu = bcu ^ ((!bca) & bce);

        ebi ^= di;
        bca = ebi.rotate_left(62);
        ego ^= do_;
        bce = ego.rotate_left(55);
        eku ^= du;
        bci = eku.rotate_left(39);
        ema ^= da;
        bco = ema.rotate_left(41);
        ese ^= de;
        bcu = ese.rotate_left(2);
        asa = bca ^ ((!bce) & bci);
        ase = bce ^ ((!bci) & bco);
        asi = bci ^ ((!bco) & bcu);
        aso = bco ^ ((!bcu) & bca);
        asu = bcu ^ ((!bca) & bce);
    }

    st[0] = aba;
    st[1] = abe;
    st[2] = abi;
    st[3] = abo;
    st[4] = abu;
    st[5] = aga;
    st[6] = age;
    st[7] = agi;
    st[8] = ago;
    st[9] = agu;
    st[10] = aka;
    st[11] = ake;
    st[12] = aki;
    st[13] = ako;
    st[14] = aku;
    st[15] = ama;
    st[16] = ame;
    st[17] = ami;
    st[18] = amo;
    st[19] = amu;
    st[20] = asa;
    st[21] = ase;
    st[22] = asi;
    st[23] = aso;
    st[24] = asu;
}

// ─── Modular arithmetic & NTT / INTT ────────────────────────────────────────

#[inline(always)]
fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV);
    ((a - (t as i64) * (Q as i64)) >> 32) as i32
}

#[inline(always)]
fn mont_mul(a: i32, b: i32) -> i32 {
    montgomery_reduce((a as i64) * (b as i64))
}

#[inline(always)]
fn reduce32(a: i32) -> i32 {
    let t = (a + (1 << 22)) >> 23;
    a - t * Q
}

#[inline(always)]
fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & Q)
}

/// FIPS 204 Algorithm 41: forward NTT (Cooley-Tukey, decimation-in-time).
#[inline]
fn ntt(a: &mut [i32; N]) {
    let mut k = 0usize;
    let mut len = 128usize;
    while len > 0 {
        let mut start = 0usize;
        while start < N {
            k += 1;
            let zeta = ZETAS[k];
            for j in start..start + len {
                let t = mont_mul(zeta, a[j + len]);
                a[j + len] = a[j] - t;
                a[j] += t;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
}

/// FIPS 204 Algorithm 42: inverse NTT (Gentleman-Sande) fused with Montgomery
/// conversion from pointwise-product domain (`F_INTT_FROM_PW = 256^{-1} * R^2 mod Q`).
///
/// Requires `|a[i]| <= 0.51 * Q` on input (call `reduce32` after accumulation).
/// Outputs coefficients with `|a[i]| < 0.51 * Q`.
#[inline]
fn invntt_from_pw(a: &mut [i32; N]) {
    let mut k = 256usize;
    let mut len = 1usize;
    while len < N {
        let mut start = 0usize;
        while start < N {
            k -= 1;
            let zeta = -ZETAS[k];
            for j in start..start + len {
                let t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = mont_mul(zeta, t - a[j + len]);
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for x in a.iter_mut() {
        *x = mont_mul(F_INTT_FROM_PW, *x);
    }
}

// ─── FIPS 204 sampling & packing ────────────────────────────────────────────

/// Lookup table for `CoeffFromHalfByte` (FIPS 204 Algorithm 15, `eta = 2`):
/// for `b < 15`, maps `b -> 2 - (b mod 5)`.
const ETA2_LUT: [i32; 15] = [2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 2, 1, 0, -1, -2];

/// Sample one secret polynomial `s` via `SHAKE256(rho_prime || nonce_le16)`
/// with `eta = 2` rejection sampling (FIPS 204 Algorithm 31 `RejBoundedPoly`).
#[inline]
fn expand_s_poly(rho_prime_lanes: &[u64; 8], nonce: u16, out: &mut [i32; N]) {
    let mut st = [0u64; 25];
    st[0..8].copy_from_slice(rho_prime_lanes);
    // Input is 66 bytes: rho'[64] || nonce_le16[2]; SHAKE256 pad 0x1F at byte 66, 0x80 at byte 135.
    st[8] = (nonce as u64) | (0x1Fu64 << 16);
    st[16] = 0x8000_0000_0000_0000;

    let mut count = 0usize;
    loop {
        keccak_f1600(&mut st);
        // Rate = 136 bytes = 17 u64 lanes, 16 nibbles per lane in exact LE byte/nibble order.
        for lane_idx in 0..17 {
            let mut lane = st[lane_idx];
            for _ in 0..16 {
                let nib = (lane & 0x0F) as usize;
                lane >>= 4;
                if nib < 15 {
                    out[count] = ETA2_LUT[nib];
                    count += 1;
                    if count == N {
                        return;
                    }
                }
            }
        }
    }
}

/// Stream `A_hat[i][j] = RejNTTPoly(SHAKE128(rho || j || i))` and fuse-accumulate
/// `acc[k] += mont_mul(A_hat[i][j][k], s1_hat_j[k])` (or overwrite when `FIRST`).
#[inline]
fn expand_a_mac<const FIRST: bool>(
    rho_lanes: &[u64; 4],
    i: u8,
    j: u8,
    s1_hat_j: &[i32; N],
    acc: &mut [i32; N],
) {
    let mut st = [0u64; 25];
    st[0..4].copy_from_slice(rho_lanes);
    // Input is 34 bytes: rho[32] || j[1] || i[1]; SHAKE128 pad 0x1F at byte 34, 0x80 at byte 167.
    st[4] = (j as u64) | ((i as u64) << 8) | (0x1Fu64 << 16);
    st[20] = 0x8000_0000_0000_0000;

    let mut count = 0usize;
    macro_rules! try_emit {
        ($c:expr) => {
            let c = ($c) as u32 & 0x7F_FFFF;
            if c < Q as u32 {
                let prod = mont_mul(c as i32, s1_hat_j[count]);
                if FIRST {
                    acc[count] = prod;
                } else {
                    acc[count] += prod;
                }
                count += 1;
                if count == N {
                    return;
                }
            }
        };
    }

    loop {
        keccak_f1600(&mut st);
        // SHAKE128 rate = 168 bytes = 21 u64 lanes = 7 groups of 3 lanes (24 bytes = 8 x 3-byte samples).
        for g in 0..7 {
            let w0 = st[3 * g];
            let w1 = st[3 * g + 1];
            let w2 = st[3 * g + 2];
            try_emit!(w0);
            try_emit!(w0 >> 24);
            try_emit!((w0 >> 48) | (w1 << 16));
            try_emit!(w1 >> 8);
            try_emit!(w1 >> 32);
            try_emit!((w1 >> 56) | (w2 << 8));
            try_emit!(w2 >> 16);
            try_emit!(w2 >> 40);
        }
    }
}

/// Compute `t1 = Power2Round_hi(caddq(t[k] + s2[k]))` and pack 256 x 10-bit
/// coefficients into 320 bytes (FIPS 204 `SimpleBitPack(t1, 10)`).
#[inline]
fn add_s2_round_pack_t1(t: &[i32; N], s2: &[i32; N], out: &mut [u8; 320]) {
    for i in 0..64 {
        let base = 4 * i;
        let r0 = caddq(t[base] + s2[base]);
        let r1 = caddq(t[base + 1] + s2[base + 1]);
        let r2 = caddq(t[base + 2] + s2[base + 2]);
        let r3 = caddq(t[base + 3] + s2[base + 3]);

        debug_assert!((0..Q).contains(&r0));
        debug_assert!((0..Q).contains(&r1));
        debug_assert!((0..Q).contains(&r2));
        debug_assert!((0..Q).contains(&r3));

        let t0 = ((r0 + 4095) >> 13) as u32;
        let t1 = ((r1 + 4095) >> 13) as u32;
        let t2 = ((r2 + 4095) >> 13) as u32;
        let t3 = ((r3 + 4095) >> 13) as u32;

        let o = 5 * i;
        out[o] = t0 as u8;
        out[o + 1] = ((t0 >> 8) | (t1 << 2)) as u8;
        out[o + 2] = ((t1 >> 6) | (t2 << 4)) as u8;
        out[o + 3] = ((t2 >> 4) | (t3 << 6)) as u8;
        out[o + 4] = (t3 >> 2) as u8;
    }
}

/// Step 1 of ML-DSA.KeyGen_internal: `H(seed || 4 || 4, 128)` -> `(rho_lanes, rho_prime_lanes)`.
#[inline]
fn expand_seed(seed: &[u8; 32]) -> ([u64; 4], [u64; 8]) {
    let mut st = [0u64; 25];
    for i in 0..4 {
        st[i] = u64::from_le_bytes(seed[8 * i..8 * i + 8].try_into().unwrap());
    }
    // seed[32] || k=4 || l=4 || SHAKE256 pad 0x1F at byte 34, 0x80 at byte 135.
    st[4] = 0x001F_0404u64;
    st[16] = 0x8000_0000_0000_0000;
    keccak_f1600(&mut st);

    let mut rho_lanes = [0u64; 4];
    rho_lanes.copy_from_slice(&st[0..4]);
    let mut rho_prime_lanes = [0u64; 8];
    rho_prime_lanes.copy_from_slice(&st[4..12]);
    (rho_lanes, rho_prime_lanes)
}

/// FIPS 204 Algorithm 6 `ML-DSA.KeyGen_internal(ξ)` returning the exact
/// 1,312-byte public key `pk = ρ || t1_packed`.
pub fn keygen_pk(seed: &[u8; 32]) -> [u8; PK_BYTES] {
    let (rho_lanes, rho_prime_lanes) = expand_seed(seed);

    let mut pk = [0u8; PK_BYTES];
    for i in 0..4 {
        pk[8 * i..8 * i + 8].copy_from_slice(&rho_lanes[i].to_le_bytes());
    }

    // Expand s1[0..4] and transform to NTT domain.
    let mut s1_hat = [[0i32; N]; L];
    for j in 0..L {
        expand_s_poly(&rho_prime_lanes, j as u16, &mut s1_hat[j]);
        ntt(&mut s1_hat[j]);
    }

    // Stream ExpandA row-by-row with fused MAC, INTT, + s2[i], Power2Round_hi, pack t1.
    let mut t_row = [0i32; N];
    let mut s2_row = [0i32; N];
    for i in 0..K {
        expand_a_mac::<true>(&rho_lanes, i as u8, 0, &s1_hat[0], &mut t_row);
        for j in 1..L {
            expand_a_mac::<false>(&rho_lanes, i as u8, j as u8, &s1_hat[j], &mut t_row);
        }
        for c in t_row.iter_mut() {
            *c = reduce32(*c);
        }
        invntt_from_pw(&mut t_row);
        expand_s_poly(&rho_prime_lanes, (L + i) as u16, &mut s2_row);

        let dst: &mut [u8; 320] = (&mut pk[32 + i * 320..32 + (i + 1) * 320])
            .try_into()
            .unwrap();
        add_s2_round_pack_t1(&t_row, &s2_row, dst);
    }

    pk
}

// ─── Scalar SHA-256 (unrolled compression + streaming pk_hash + hoisted sweep) ─

#[inline(always)]
fn sha256_sig0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[inline(always)]
fn sha256_sig1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

macro_rules! sha256_round {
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

macro_rules! sha256_8rounds_wk {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr, $base:expr) => {{
        sha256_round!($a, $b, $c, $d, $e, $f, $g, $h, $wk[$base]);
        sha256_round!($h, $a, $b, $c, $d, $e, $f, $g, $wk[$base + 1]);
        sha256_round!($g, $h, $a, $b, $c, $d, $e, $f, $wk[$base + 2]);
        sha256_round!($f, $g, $h, $a, $b, $c, $d, $e, $wk[$base + 3]);
        sha256_round!($e, $f, $g, $h, $a, $b, $c, $d, $wk[$base + 4]);
        sha256_round!($d, $e, $f, $g, $h, $a, $b, $c, $wk[$base + 5]);
        sha256_round!($c, $d, $e, $f, $g, $h, $a, $b, $wk[$base + 6]);
        sha256_round!($b, $c, $d, $e, $f, $g, $h, $a, $wk[$base + 7]);
    }};
}

macro_rules! sha256_8rounds_w {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $base:expr) => {{
        sha256_round!($a, $b, $c, $d, $e, $f, $g, $h, $w[$base].wrapping_add(SHA256_K[$base]));
        sha256_round!($h, $a, $b, $c, $d, $e, $f, $g, $w[$base + 1].wrapping_add(SHA256_K[$base + 1]));
        sha256_round!($g, $h, $a, $b, $c, $d, $e, $f, $w[$base + 2].wrapping_add(SHA256_K[$base + 2]));
        sha256_round!($f, $g, $h, $a, $b, $c, $d, $e, $w[$base + 3].wrapping_add(SHA256_K[$base + 3]));
        sha256_round!($e, $f, $g, $h, $a, $b, $c, $d, $w[$base + 4].wrapping_add(SHA256_K[$base + 4]));
        sha256_round!($d, $e, $f, $g, $h, $a, $b, $c, $w[$base + 5].wrapping_add(SHA256_K[$base + 5]));
        sha256_round!($c, $d, $e, $f, $g, $h, $a, $b, $w[$base + 6].wrapping_add(SHA256_K[$base + 6]));
        sha256_round!($b, $c, $d, $e, $f, $g, $h, $a, $w[$base + 7].wrapping_add(SHA256_K[$base + 7]));
    }};
}

/// Compress one 64-byte block into `state`.
#[inline]
fn sha256_compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        w[i] = sha256_sig1(w[i - 2])
            .wrapping_add(w[i - 7])
            .wrapping_add(sha256_sig0(w[i - 15]))
            .wrapping_add(w[i - 16]);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 0);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 8);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 16);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 24);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 32);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 40);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 48);
    sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 56);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Fast streaming `SHA-256(pk)` without materializing `A_hat` or the full 1,312-byte `pk`.
///
/// Streams `ExpandA` row-by-row with fused MAC `t_hat[i] += A_hat[i][j] * s1_hat[j]`,
/// INTT, `+ s2[i]`, `Power2Round_hi`, packs 320 B `t1`, and feeds directly into
/// incremental SHA-256.
pub fn keygen_pk_hash(seed: &[u8; 32]) -> [u8; 32] {
    let (rho_lanes, rho_prime_lanes) = expand_seed(seed);

    let mut sha_state = SHA256_IV;
    let mut carry = [0u8; 32];
    for i in 0..4 {
        carry[8 * i..8 * i + 8].copy_from_slice(&rho_lanes[i].to_le_bytes());
    }

    // Expand s1[0..4] and transform to NTT domain.
    let mut s1_hat = [[0i32; N]; L];
    for j in 0..L {
        expand_s_poly(&rho_prime_lanes, j as u16, &mut s1_hat[j]);
        ntt(&mut s1_hat[j]);
    }

    let mut t_row = [0i32; N];
    let mut s2_row = [0i32; N];
    let mut t1_packed = [0u8; 320];
    let mut blk = [0u8; 64];

    for i in 0..K {
        expand_a_mac::<true>(&rho_lanes, i as u8, 0, &s1_hat[0], &mut t_row);
        for j in 1..L {
            expand_a_mac::<false>(&rho_lanes, i as u8, j as u8, &s1_hat[j], &mut t_row);
        }
        for c in t_row.iter_mut() {
            *c = reduce32(*c);
        }
        invntt_from_pw(&mut t_row);
        expand_s_poly(&rho_prime_lanes, (L + i) as u16, &mut s2_row);
        add_s2_round_pack_t1(&t_row, &s2_row, &mut t1_packed);

        // Feed carry[32] || t1_packed[0..288] = 5 full 64-byte SHA-256 blocks,
        // leaving t1_packed[288..320] as the next 32-byte carry.
        blk[0..32].copy_from_slice(&carry);
        blk[32..64].copy_from_slice(&t1_packed[0..32]);
        sha256_compress_block(&mut sha_state, &blk);

        for b in 0..4 {
            let slice: &[u8; 64] = t1_packed[32 + b * 64..32 + (b + 1) * 64]
                .try_into()
                .unwrap();
            sha256_compress_block(&mut sha_state, slice);
        }

        carry.copy_from_slice(&t1_packed[288..320]);
    }

    // Final block: carry[32] || 0x80 || 0x00*23 || (1312 * 8 = 0x2900)u64_be.
    blk = [0u8; 64];
    blk[0..32].copy_from_slice(&carry);
    blk[32] = 0x80;
    blk[62] = 0x29;
    blk[63] = 0x00;
    sha256_compress_block(&mut sha_state, &blk);

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&sha_state[i].to_be_bytes());
    }
    out
}

// ─── Hoisted SHA-256 SIMD-0759 typed-signer bump sweep ──────────────────────

/// Precomputed per-`pk_hash` SHA-256 state for sweeping `bump` in `0..=255`.
///
/// Hoists Block-0 rounds `0..=10` (starting from compile-time `TYPED_SIGNER_STATE_R2`)
/// and all `bump`-independent message schedule words so each candidate bump starts
/// directly at round 11 and uses compile-time `TYPED_SIGNER_W1_K[64]` for Block 1.
struct HoistedTypedSigner {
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

impl HoistedTypedSigner {
    #[inline]
    fn new(pk_hash: &[u8; 32]) -> Self {
        // "typed-signer"
        let w0 = u32::from_be_bytes(*b"type");
        let w1 = u32::from_be_bytes(*b"d-si");
        let w2 = u32::from_be_bytes(*b"gner");
        // 0x01 || pk_hash[0..31]
        let w3 = u32::from_be_bytes([0x01, pk_hash[0], pk_hash[1], pk_hash[2]]);
        let w4 = u32::from_be_bytes([pk_hash[3], pk_hash[4], pk_hash[5], pk_hash[6]]);
        let w5 = u32::from_be_bytes([pk_hash[7], pk_hash[8], pk_hash[9], pk_hash[10]]);
        let w6 = u32::from_be_bytes([pk_hash[11], pk_hash[12], pk_hash[13], pk_hash[14]]);
        let w7 = u32::from_be_bytes([pk_hash[15], pk_hash[16], pk_hash[17], pk_hash[18]]);
        let w8 = u32::from_be_bytes([pk_hash[19], pk_hash[20], pk_hash[21], pk_hash[22]]);
        let w9 = u32::from_be_bytes([pk_hash[23], pk_hash[24], pk_hash[25], pk_hash[26]]);
        let w10 = u32::from_be_bytes([pk_hash[27], pk_hash[28], pk_hash[29], pk_hash[30]]);
        // w[11] = (pk_hash[31] << 24) | (bump << 16); w[12..16] = 0.
        let w11_hi = (pk_hash[31] as u32) << 24;

        // Precompute bump-independent message schedule words and partial sums.
        let w16 = w9.wrapping_add(sha256_sig0(w1)).wrapping_add(w0);
        let w17 = w10.wrapping_add(sha256_sig0(w2)).wrapping_add(w1);
        let w18_base = sha256_sig1(w16)
            .wrapping_add(sha256_sig0(w3))
            .wrapping_add(w2);
        let w19 = sha256_sig1(w17)
            .wrapping_add(sha256_sig0(w4))
            .wrapping_add(w3);
        let w20_base = sha256_sig0(w5).wrapping_add(w4);
        let w21 = sha256_sig1(w19)
            .wrapping_add(sha256_sig0(w6))
            .wrapping_add(w5);
        let w22_base = sha256_sig0(w7).wrapping_add(w6);
        let w23 = sha256_sig1(w21)
            .wrapping_add(w16)
            .wrapping_add(sha256_sig0(w8))
            .wrapping_add(w7);
        let w24_base = w17.wrapping_add(sha256_sig0(w9)).wrapping_add(w8);
        let w25_base = sha256_sig1(w23)
            .wrapping_add(sha256_sig0(w10))
            .wrapping_add(w9);

        // Advance Block-0 state from round 2 to round 10 (8 rounds: 3..=10).
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = TYPED_SIGNER_STATE_R2;
        sha256_round!(a, b, c, d, e, f, g, h, w3.wrapping_add(SHA256_K[3]));
        sha256_round!(h, a, b, c, d, e, f, g, w4.wrapping_add(SHA256_K[4]));
        sha256_round!(g, h, a, b, c, d, e, f, w5.wrapping_add(SHA256_K[5]));
        sha256_round!(f, g, h, a, b, c, d, e, w6.wrapping_add(SHA256_K[6]));
        sha256_round!(e, f, g, h, a, b, c, d, w7.wrapping_add(SHA256_K[7]));
        sha256_round!(d, e, f, g, h, a, b, c, w8.wrapping_add(SHA256_K[8]));
        sha256_round!(c, d, e, f, g, h, a, b, w9.wrapping_add(SHA256_K[9]));
        sha256_round!(b, c, d, e, f, g, h, a, w10.wrapping_add(SHA256_K[10]));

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

    /// Evaluate the 8 big-endian SHA-256 digest words for one candidate `bump`.
    #[inline(always)]
    fn eval_words(&self, bump: u8) -> [u32; 8] {
        let mut w = [0u32; 64];
        w[10] = self.w10;
        let w11 = self.w11_hi | ((bump as u32) << 16);
        w[11] = w11;
        // w[12..16] are 0
        w[16] = self.w16;
        w[17] = self.w17;
        w[18] = self.w18_base.wrapping_add(w11);
        w[19] = self.w19;
        w[20] = sha256_sig1(w[18]).wrapping_add(self.w20_base);
        w[21] = self.w21;
        w[22] = sha256_sig1(w[20]).wrapping_add(self.w22_base);
        w[23] = self.w23;
        w[24] = sha256_sig1(w[22]).wrapping_add(self.w24_base);
        w[25] = self.w25_base.wrapping_add(w[18]);

        for t in 26..64 {
            w[t] = sha256_sig1(w[t - 2])
                .wrapping_add(w[t - 7])
                .wrapping_add(sha256_sig0(w[t - 15]))
                .wrapping_add(w[t - 16]);
        }

        // Block 0: resume from round 11.
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state_r10;
        sha256_round!(a, b, c, d, e, f, g, h, w11.wrapping_add(SHA256_K[11]));
        sha256_round!(h, a, b, c, d, e, f, g, SHA256_K[12]);
        sha256_round!(g, h, a, b, c, d, e, f, SHA256_K[13]);
        sha256_round!(f, g, h, a, b, c, d, e, SHA256_K[14]);
        sha256_round!(e, f, g, h, a, b, c, d, SHA256_K[15]);
        // Rotate names back to canonical order (a..h) before 8-round unrolled loops.
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (d, e, f, g, h, a, b, c);

        sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 16);
        sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 24);
        sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 32);
        sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 40);
        sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 48);
        sha256_8rounds_w!(a, b, c, d, e, f, g, h, w, 56);

        let h0 = SHA256_IV[0].wrapping_add(a);
        let h1 = SHA256_IV[1].wrapping_add(b);
        let h2 = SHA256_IV[2].wrapping_add(c);
        let h3 = SHA256_IV[3].wrapping_add(d);
        let h4 = SHA256_IV[4].wrapping_add(e);
        let h5 = SHA256_IV[5].wrapping_add(f);
        let h6 = SHA256_IV[6].wrapping_add(g);
        let h7 = SHA256_IV[7].wrapping_add(h);

        // Block 1: fully precomputed schedule + K in TYPED_SIGNER_W1_K.
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) =
            (h0, h1, h2, h3, h4, h5, h6, h7);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 0);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 8);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 16);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 24);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 32);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 40);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 48);
        sha256_8rounds_wk!(a, b, c, d, e, f, g, h, TYPED_SIGNER_W1_K, 56);

        [
            h0.wrapping_add(a),
            h1.wrapping_add(b),
            h2.wrapping_add(c),
            h3.wrapping_add(d),
            h4.wrapping_add(e),
            h5.wrapping_add(f),
            h6.wrapping_add(g),
            h7.wrapping_add(h),
        ]
    }

    #[inline(always)]
    fn eval_addr(&self, bump: u8) -> [u8; 32] {
        let d = self.eval_words(bump);
        let mut addr = [0u8; 32];
        for i in 0..8 {
            addr[4 * i..4 * i + 4].copy_from_slice(&d[i].to_be_bytes());
        }
        addr
    }
}

/// Fast Doppler segment count directly on the 8 big-endian SHA-256 digest words.
#[inline(always)]
fn doppler_count_words(d: &[u32; 8]) -> u32 {
    let mut matched = 0u32;
    for s in 0..4 {
        // Segment bytes o..o+4 are d[2*s].to_be_bytes(), so byte o+3 is the low byte of d[2*s].
        // Sign bit of byte o+3 is bit 7 of d[2*s]; smear it across all 32 bits.
        let fill = (((d[2 * s] as i32) << 24) >> 31) as u32;
        if d[2 * s + 1] == fill {
            matched += 1;
        }
    }
    matched
}

/// Sweep bumps for `pk_hash` against vanity `targets` (masked by `active`) using
/// hoisted SHA-256 and lazy off-curve verification (`verify_bump` runs only on match).
///
/// Calls `on_hit(bump, &verified_addr, matched_mask)` for each verified match and
/// returns the number of verified matches emitted.
pub fn sweep_bumps_vanity<FMatch>(
    pk_hash: &[u8; 32],
    targets: &MatchTargets,
    active: u64,
    mode: BumpMode,
    mut on_hit: FMatch,
) -> u64
where
    FMatch: FnMut(u8, &[u8; 32], u64),
{
    if active == 0 {
        return 0;
    }
    let hoisted = HoistedTypedSigner::new(pk_hash);
    let count = mode.hot_bump_count();
    let mut hits = 0u64;

    for i in 0..count {
        let bump = (255 - i) as u8;
        let addr = hoisted.eval_addr(bump);
        let mask = targets.match_mask_active(&addr, active);
        if mask != 0 {
            if let Some(verified) = verify_bump(pk_hash, bump, mode) {
                on_hit(bump, &verified, mask);
                hits += 1;
                if mode == BumpMode::Canonical {
                    break;
                }
            }
        }
    }
    hits
}

/// Sweep bumps for `pk_hash` checking Doppler `segments` using hoisted SHA-256
/// and lazy off-curve verification (`verify_bump` runs only on match).
///
/// Calls `on_hit(bump, &verified_addr)` for each verified match and returns the
/// number of verified matches emitted.
pub fn sweep_bumps_doppler<FMatch>(
    pk_hash: &[u8; 32],
    segments: u32,
    mode: BumpMode,
    mut on_hit: FMatch,
) -> u64
where
    FMatch: FnMut(u8, &[u8; 32]),
{
    let hoisted = HoistedTypedSigner::new(pk_hash);
    let count = mode.hot_bump_count();
    let mut hits = 0u64;

    for i in 0..count {
        let bump = (255 - i) as u8;
        let words = hoisted.eval_words(bump);
        if doppler_count_words(&words) >= segments {
            if let Some(verified) = verify_bump(pk_hash, bump, mode) {
                on_hit(bump, &verified);
                hits += 1;
                if mode == BumpMode::Canonical {
                    break;
                }
            }
        }
    }
    hits
}

// ─── Worker entry points ────────────────────────────────────────────────────

pub fn grind_vanity_worker<FActive, FStop, FAttempts, FMatch>(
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
    let mut seed = [0u8; 32];
    let per_key: u64 = if mode == BumpMode::Any { 256 } else { 1 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 16 };
    let mut local_attempts = 0u64;

    while !should_stop() {
        let active = active_mask();
        if active == 0 {
            break;
        }
        rng.fill_bytes(&mut seed);
        let pk_hash = keygen_pk_hash(&seed);
        sweep_bumps_vanity(&pk_hash, targets, active, mode, |bump, addr, mask| {
            on_match(&seed, bump, addr, mask);
        });

        local_attempts += per_key;
        if local_attempts >= flush_threshold {
            add_attempts(local_attempts);
            local_attempts = 0;
        }
    }

    if local_attempts > 0 {
        add_attempts(local_attempts);
    }
}

pub fn grind_doppler_worker<FStop, FAttempts, FMatch>(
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
    let mut seed = [0u8; 32];
    let per_key: u64 = if mode == BumpMode::Any { 256 } else { 1 };
    let flush_threshold: u64 = if mode == BumpMode::Any { 4096 } else { 16 };
    let mut local_attempts = 0u64;

    while !should_stop() {
        rng.fill_bytes(&mut seed);
        let pk_hash = keygen_pk_hash(&seed);
        sweep_bumps_doppler(&pk_hash, segments, mode, |bump, addr| {
            on_match(&seed, bump, addr);
        });

        local_attempts += per_key;
        if local_attempts >= flush_threshold {
            add_attempts(local_attempts);
            local_attempts = 0;
        }
    }

    if local_attempts > 0 {
        add_attempts(local_attempts);
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mldsa44::params::{
        derive_address_raw, doppler_count_segments, is_off_curve, sha256_pk_hash, NIST_ACVP_KATS,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    #[test]
    fn kat_keygen_pk_and_hash_match_nist_acvp() {
        for (idx, (seed, expected_pk_hash, _expected_sk_hash)) in NIST_ACVP_KATS.iter().enumerate() {
            let pk = keygen_pk(seed);
            let pk_hash_from_pk = sha256_pk_hash(&pk);
            assert_eq!(
                &pk_hash_from_pk, expected_pk_hash,
                "NIST ACVP tcId {} keygen_pk mismatch",
                idx + 1
            );

            let pk_hash_stream = keygen_pk_hash(seed);
            assert_eq!(
                &pk_hash_stream, expected_pk_hash,
                "NIST ACVP tcId {} keygen_pk_hash mismatch",
                idx + 1
            );
        }
    }

    #[test]
    fn streaming_pk_hash_matches_keygen_pk_on_100_random_seeds() {
        let mut rng = StdRng::seed_from_u64(0x5EED_CAFE_1234_5678);
        let mut seed = [0u8; 32];
        for i in 0..100 {
            rng.fill_bytes(&mut seed);
            let pk = keygen_pk(&seed);
            let expected = sha256_pk_hash(&pk);
            let actual = keygen_pk_hash(&seed);
            assert_eq!(actual, expected, "mismatch on random seed {i}");
        }
    }

    #[test]
    fn hoisted_sha256_matches_derive_address_raw_all_256_bumps() {
        let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF_0042);
        for _ in 0..4 {
            let mut pk_hash = [0u8; 32];
            rng.fill_bytes(&mut pk_hash);
            let hoisted = HoistedTypedSigner::new(&pk_hash);
            for bump in 0..=255u8 {
                let expected = derive_address_raw(&pk_hash, bump);
                let actual = hoisted.eval_addr(bump);
                assert_eq!(actual, expected, "mismatch for bump {bump}");
                assert_eq!(
                    doppler_count_words(&hoisted.eval_words(bump)),
                    doppler_count_segments(&expected),
                    "doppler_count_words mismatch for bump {bump}"
                );
            }
        }
    }

    #[test]
    fn grind_vanity_worker_finds_verified_prefix_a() {
        let targets = MatchTargets::new(&[("a", "")], false);
        for mode in [BumpMode::Any, BumpMode::Canonical] {
            let stop = AtomicBool::new(false);
            let attempts = AtomicU64::new(0);
            let mut found: Option<([u8; 32], u8, [u8; 32], u64)> = None;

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

            let (seed, bump, addr, mask) = found.expect("must find prefix 'a' match");
            assert_eq!(mask, 1);
            assert!(is_off_curve(&addr), "matched address must be off-curve");
            let pk = keygen_pk(&seed);
            let pk_hash = sha256_pk_hash(&pk);
            assert_eq!(verify_bump(&pk_hash, bump, mode), Some(addr));
            assert_ne!(targets.match_mask_active(&addr, 1), 0);
            assert!(attempts.load(Ordering::Relaxed) >= 1);
        }
    }

    #[test]
    fn doppler_count_words_matches_segments_all_edge_cases() {
        let cases: [([u8; 32], u32); 6] = [
            // 0 segments matching
            ([0x12u8; 32], 0),
            // 1 positive sign-extended segment (segment 0: byte 3 = 0x7F, bytes 4..8 = 0x00)
            (
                [
                    0x01, 0x02, 0x03, 0x7F, 0x00, 0x00, 0x00, 0x00,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                ],
                1,
            ),
            // 1 negative sign-extended segment (segment 2: byte 19 = 0x80, bytes 20..24 = 0xFF)
            (
                [
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0xAA, 0xBB, 0xCC, 0x80, 0xFF, 0xFF, 0xFF, 0xFF,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                ],
                1,
            ),
            // Mismatched sign bit: byte 3 = 0x80 with 0x00 fill, byte 11 = 0x7F with 0xFF fill -> 0
            (
                [
                    0x01, 0x02, 0x03, 0x80, 0x00, 0x00, 0x00, 0x00,
                    0x01, 0x02, 0x03, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                ],
                0,
            ),
            // 2 segments (pos + neg)
            (
                [
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                    0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xFF, 0xFF, 0xFF,
                ],
                2,
            ),
            // All 4 segments
            (
                [
                    0x01, 0x02, 0x03, 0x04, 0x00, 0x00, 0x00, 0x00,
                    0x01, 0x02, 0x03, 0x84, 0xFF, 0xFF, 0xFF, 0xFF,
                    0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF, 0xFF, 0xFF,
                ],
                4,
            ),
        ];

        for (addr, expected) in cases {
            let mut words = [0u32; 8];
            for i in 0..8 {
                words[i] = u32::from_be_bytes([
                    addr[4 * i],
                    addr[4 * i + 1],
                    addr[4 * i + 2],
                    addr[4 * i + 3],
                ]);
            }
            assert_eq!(doppler_count_segments(&addr), expected);
            assert_eq!(doppler_count_words(&words), expected);
        }
    }

    #[test]
    fn grind_doppler_worker_finds_verified_match() {
        // Use segments=0 in unit test because segments>=1 has probability 4*2^-32 (~1 in 1B);
        // exact 1..4 segment matching is verified in `doppler_count_words_matches_segments_all_edge_cases`.
        for mode in [BumpMode::Any, BumpMode::Canonical] {
            let stop = AtomicBool::new(false);
            let attempts = AtomicU64::new(0);
            let mut found: Option<([u8; 32], u8, [u8; 32])> = None;

            grind_doppler_worker(
                0,
                mode,
                || stop.load(Ordering::Relaxed),
                |n| {
                    attempts.fetch_add(n, Ordering::Relaxed);
                },
                |seed, bump, addr| {
                    if found.is_none() {
                        found = Some((*seed, bump, *addr));
                        stop.store(true, Ordering::Relaxed);
                    }
                },
            );

            let (seed, bump, addr) = found.expect("must find doppler match");
            assert!(is_off_curve(&addr), "matched address must be off-curve");
            let pk = keygen_pk(&seed);
            let pk_hash = sha256_pk_hash(&pk);
            assert_eq!(verify_bump(&pk_hash, bump, mode), Some(addr));
            assert!(attempts.load(Ordering::Relaxed) >= 1);
        }
    }

    #[test]
    fn bench_scalar_throughput() {
        let mut rng = StdRng::seed_from_u64(0x1234_5678);
        let mut seed = [0u8; 32];
        let targets = MatchTargets::new(&[("zzzzzz", "")], false);

        // Warmup
        for _ in 0..32 {
            rng.fill_bytes(&mut seed);
            std::hint::black_box(keygen_pk_hash(&seed));
        }

        let n_keys = 1_000u64;
        let t0 = Instant::now();
        let mut sink = 0u8;
        for _ in 0..n_keys {
            rng.fill_bytes(&mut seed);
            let h = keygen_pk_hash(&seed);
            sink ^= h[0];
        }
        let dt_keygen = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);

        let t1 = Instant::now();
        let mut hits = 0u64;
        for _ in 0..n_keys {
            rng.fill_bytes(&mut seed);
            let h = keygen_pk_hash(&seed);
            hits += sweep_bumps_vanity(&h, &targets, 1, BumpMode::Any, |_, _, _| {});
        }
        let dt_any = t1.elapsed().as_secs_f64();
        std::hint::black_box(hits);

        let keygen_per_s = n_keys as f64 / dt_keygen;
        let any_keys_per_s = n_keys as f64 / dt_any;
        let any_addrs_per_s = (n_keys * 256) as f64 / dt_any;
        eprintln!(
            "[scalar bench] keygen_pk_hash: {:.1} keys/s ({:.2} us/key) | keygen+256-bump vanity: {:.1} keys/s, {:.2} M addr/s",
            keygen_per_s,
            dt_keygen * 1e6 / n_keys as f64,
            any_keys_per_s,
            any_addrs_per_s / 1e6,
        );
    }
}
