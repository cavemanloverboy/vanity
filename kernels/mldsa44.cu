/* mldsa44.cu — RTX 4090 (sm_89) 5-stage L2-resident FIPS 204 ML-DSA-44 +
   Solana SIMD-0759 typed-signer vanity & Doppler grinder.

   Pipeline (B = 12288 keys/batch, L2-resident on RTX 4090's 72 MB L2):
     K0 (k_mldsa44_k0_seed_expand):
       SHA-256(host_seed || key_idx) -> xi -> H(xi || 0x04 || 0x04) -> (rho, rho')
     K1 (k_mldsa44_k1_expand_s_ntt):
       Branchless uint64 LUT ExpandS(rho') -> contiguous-8 3-mul warp NTT(s1[0..3])
       + 4-bit pack s2[0..3]
     K2 (k_mldsa44_k2_expand_a_mac):
       Zero-__syncthreads() 16 threads/key pure-register sm_89 Keccak-f[1600],
       bank-conflict-free XOR-swizzled streaming mont_mul MAC -> fused contiguous-8
       3-mul warp INTT + single-load s2 + Power2Round_hi + 1-shuffle 10-bit pack t1
     K3 (k_mldsa44_k3_intt_pkhash):
       32-thread/block uint4-vectorized streaming 21-block ADD_FMA SHA-256 -> pk_hash[8]
     K4 (k_mldsa44_k4_any / k_mldsa44_k4_canonical):
       43-reg block-uniform ADD_FMA dual-pipe SHA-256 with hoisted Block-0 rounds 0..10
       and precomputed Block-1 W1_K[64], fast-filter / Doppler check, cold-path exact
       base58 + Ed25519 is_off_curve verification.

   All internal device symbols, __constant__ tables, and __global__ kernels are
   `static` to prevent any nvlink symbol collisions with base58.cu, vanity.cu,
   vanity_keypair.cu, sha256.cu, and utils.cu. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>
#include <cuda_runtime.h>

#include "mldsa44.h"
#include "base58.h"
#include "sha256.h"

/* ─── Tuning parameters ───────────────────────────────────────────────────── */

#ifndef MLDSA44_BATCH_KEYS
#define MLDSA44_BATCH_KEYS 12288
#endif

#ifndef MLDSA44_CHUNK_BATCHES
#define MLDSA44_CHUNK_BATCHES 12
#endif

#define MLDSA44_SLICE_NS 2000000000ULL

#define MLDSA_Q              8380417
#define MLDSA_QINV           58728449
#define MLDSA_F_INTT_FROM_PW 41978
#define MLDSA_F_INTT_QINV    (-8395782)

/* ─── Device constant tables (all static -> zero nvlink collisions) ───────── */

/* Stored in global read-only memory (__ldg L1 texture cache) rather than
   __constant__ to avoid 16-way constant-cache serialization on non-uniform
   lane-indexed butterfly lookups in NTT/INTT. */
static __device__ const int32_t d_mldsa_zetas[256] = {
            0,     25847,  -2608894,   -518909,    237124,   -777960,   -876248,    466468,
      1826347,   2353451,   -359251,  -2091905,   3119733,  -2884855,   3111497,   2680103,
      2725464,   1024112,  -1079900,   3585928,   -549488,  -1119584,   2619752,  -2108549,
     -2118186,  -3859737,  -1399561,  -3277672,   1757237,    -19422,   4010497,    280005,
      2706023,     95776,   3077325,   3530437,  -1661693,  -3592148,  -2537516,   3915439,
     -3861115,  -3043716,   3574422,  -2867647,   3539968,   -300467,   2348700,   -539299,
     -1699267,  -1643818,   3505694,  -3821735,   3507263,  -2140649,  -1600420,   3699596,
       811944,    531354,    954230,   3881043,   3900724,  -2556880,   2071892,  -2797779,
     -3930395,  -1528703,  -3677745,  -3041255,  -1452451,   3475950,   2176455,  -1585221,
     -1257611,   1939314,  -4083598,  -1000202,  -3190144,  -3157330,  -3632928,    126922,
      3412210,   -983419,   2147896,   2715295,  -2967645,  -3693493,   -411027,  -2477047,
      -671102,  -1228525,    -22981,  -1308169,   -381987,   1349076,   1852771,  -1430430,
     -3343383,    264944,    508951,   3097992,     44288,  -1100098,    904516,   3958618,
     -3724342,     -8578,   1653064,  -3249728,   2389356,   -210977,    759969,  -1316856,
       189548,  -3553272,   3159746,  -1851402,  -2409325,   -177440,   1315589,   1341330,
      1285669,  -1584928,   -812732,  -1439742,  -3019102,  -3881060,  -3628969,   3839961,
      2091667,   3407706,   2316500,   3817976,  -3342478,   2244091,  -2446433,  -3562462,
       266997,   2434439,  -1235728,   3513181,  -3520352,  -3759364,  -1197226,  -3193378,
       900702,   1859098,    909542,    819034,    495491,  -1613174,    -43260,   -522500,
      -655327,  -3122442,   2031748,   3207046,  -3556995,   -525098,   -768622,  -3595838,
       342297,    286988,  -2437823,   4108315,   3437287,  -3342277,   1735879,    203044,
      2842341,   2691481,  -2590150,   1265009,   4055324,   1247620,   2486353,   1595974,
     -3767016,   1250494,   2635921,  -3548272,  -2994039,   1869119,   1903435,  -1050970,
     -1333058,   1237275,  -3318210,  -1430225,   -451100,   1312455,   3306115,  -1962642,
     -1279661,   1917081,  -2546312,  -1374803,   1500165,    777191,   2235880,   3406031,
      -542412,  -2831860,  -1671176,  -1846953,  -2584293,  -3724270,    594136,  -3776993,
     -2013608,   2432395,   2454455,   -164721,   1957272,   3369112,    185531,  -1207385,
     -3183426,    162844,   1616392,   3014001,    810149,   1652634,  -3694233,  -1799107,
     -3038916,   3523897,   3866901,    269760,   2213111,   -975884,   1717735,    472078,
      -426683,   1723600,  -1803090,   1910376,  -1667432,  -1104333,   -260646,  -3833893,
     -2939036,  -2235985,   -420899,  -2286327,    183443,   -976891,   1612842,  -3545687,
      -554416,   3919660,    -48306,  -1362209,   3937738,   1400424,   -846154,   1976782
};

/* Precomputed (int32_t)((int64_t)d_mldsa_zetas[k] * MLDSA_QINV) for 3-mul Montgomery. */
static __device__ const int32_t d_mldsa_zetas_qinv[256] = {
              0,  1830765815, -1929875198, -1927777021,  1640767044,  1477910808,  1612161320,  1640734244,
      308362795, -1815525077, -1374673747, -1091570561, -1929495947,   515185417,  -285697463,   625853735,
     1727305304,  2082316400, -1364982364,   858240904,  1806278032,   222489248,  -346752664,   684667771,
     1654287830,  -878576921, -1257667337,  -748618600,   329347125,  1837364258, -1443016191, -1170414139,
    -1846138265, -1631226336, -1404529459,  1838055109,  1594295555, -1076973524, -1898723372,  -594436433,
     -202001019,  -475984260,  -561427818,  1797021249, -1061813248,  2059733581, -1661512036, -1104976547,
    -1750224323,  -901666090,   418987550,  1831915353, -1925356481,   992097815,   879957084,  2024403852,
     1484874664, -1636082790,  -285388938, -1983539117, -1495136972,  -950076368, -1714807468,  -952438995,
    -1574918427,  -654783359,  1350681039, -1974159335, -2143979939,  1651689966,  1599739335,   140455867,
    -1285853323, -1039411342,  -993005454,  1955560694, -1440787840,  1529189038,   568627424, -2131021878,
     -783134478,  -247357819,  -588790216,  1518161567,   289871779,   -86965173, -1262003603,  1708872713,
     2135294594,  1787797779, -1018755525,  1638590967,  -889861155,  -120646188,  1665705315, -1669960606,
     1321868265,  -916321552,  1225434135,  1155548552, -1784632064,  2143745726,   666258756,  1210558298,
      675310538, -1261461890, -1555941048,  -318346816, -1999506068,   628664287, -1499481951, -1729304568,
     -695180180,  1422575624, -1375177022,  1424130038,  1777179795, -1185330464,   334803717,   235321234,
     -178766299,   168022240,  -518252220,  1206536194,  1957047970,   985155484,  1146323031,  -894060583,
        -898413,   991903578,  1363007700,   746144248, -1363460238,   912367099,    30313375, -1420958686,
     -605900043,   -44694137,  -326425360,  2032221021,  2027833504,  1176904444,  1683520342,  1904936414,
       14253662,  -421552614,  -517299994,  1257750362,  1014493059,  -818371958,  2027935492,  1926727420,
      863641633,  1747917558, -1372618620,  1931587462,  1819892093,  -325927722,   128353682,  1258381762,
     2124962073,   908452108, -1123881663,   885133339, -1223601433,  1851023419,   137583815,  1629985060,
    -1920467227, -1176751719,  -635454918,  1967222129, -1637785316, -1354528380,  -642772911,     6363718,
    -1536588520,   -72690498,    45766801, -1287922800,   694382729,  -314284737,   671509323,  1136965286,
      235104446,   985022747, -2070602178,  1779436847, -1045062172,   963438279,   419615363,  1116720494,
      831969619, -1078959975,  1216882040,  1042326957,  -300448763,   604552167,  -270590488,  1405999311,
      756955444, -1021949428, -1276805128,   713994583,  -260312805,   608791570,   371462360,   940195359,
     1554794072,   173440395, -1357098057, -1542497137,  1339088280, -2126092136,  -384158533,  2061661095,
    -2040058690, -1316619236,   827959816,  -883155599,  -853476187, -1039370342,  -596344473,  1726753853,
    -2047270596,     6087993,   702390549, -1547952704, -1723816713,  -110126092,  -279505433,   394851342,
    -1591599803,   565464272,  -260424530,   283780712,  -440824168, -1758099917,   -71875110,   776003547,
     1119856484, -1600929361, -1208667171,  1123958025,  1544891539,   879867909, -1499603926,   201262505,
      155290192, -1809756372,  2036925262,  1934038751,  -973777462,   400711272,  -540420426,   374860238
};

static __constant__ uint64_t d_mldsa_keccak_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static __constant__ uint32_t d_mldsa_sha256_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

/* Pre-added W1[r] + K[r] for Block 1 of the 99-byte SIMD-0759 typed-signer hash.
   Block 1 = 0x00*14 || "ProgramDerivedAddress" || 0x80 || 0x00*24 || 792_u32_be. */
static __constant__ uint32_t d_mldsa_w1_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b62c17U, 0xa8be34bcU, 0xc7357763U, 0xfbb5e808U, 0xec80c347U,
    0x3d7b1e18U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf48cU,
    0xe49b69c1U, 0xf1ad4786U, 0xffde2874U, 0x97b7e8b9U, 0x61bddf34U, 0xe01621c8U, 0x8b10b133U, 0x85ec6f1aU,
    0x02ebafcfU, 0xc83a0b39U, 0x289a2209U, 0x1e25c8a0U, 0xfef85ff8U, 0xb167d04bU, 0x670f8710U, 0x972a9193U,
    0x3daddb2eU, 0xa31c417aU, 0x53837a2eU, 0x53dc5035U, 0x25171130U, 0xc08b406aU, 0x48ddee89U, 0x13ec535fU,
    0x0617d519U, 0x5983b1fdU, 0xf284f746U, 0x8b3b0151U, 0x0978f37cU, 0x35aeaad9U, 0xae0a93c0U, 0x425f28deU,
    0x48546d4fU, 0x40736a11U, 0x69db8d60U, 0x74ff0162U, 0x5cd21378U, 0xa404fd1aU, 0x44fa610cU, 0xc331f8afU,
    0x9579e40aU, 0x1293fedbU, 0x600bcfe0U, 0x55951d6aU, 0xe76c4c63U, 0x33755459U, 0xdbecaa1eU, 0xa550a33fU
};

/* SHA-256 Block-0 state (a..h) after rounds 0..2 ("typed-signer"). */
#define MLDSA_TS_R2_A 0x3f7f1850U
#define MLDSA_TS_R2_B 0x3cbd5d9cU
#define MLDSA_TS_R2_C 0x7081f8b2U
#define MLDSA_TS_R2_D 0x6a09e667U
#define MLDSA_TS_R2_E 0x6ba407a0U
#define MLDSA_TS_R2_F 0xa0d92e86U
#define MLDSA_TS_R2_G 0x0d415307U
#define MLDSA_TS_R2_H 0x510e527fU

#define MLDSA_C_S0W1_W0 0xf7111de5U
#define MLDSA_C_S0W2_W1 0xd5acfd28U

/* ─── sm_89 Keccak-f[1600] (register-resident LOP3 + funnelshift) ─────────── */

static __device__ __forceinline__ uint64_t mldsa_k_xor3(uint64_t a, uint64_t b, uint64_t c)
{
    uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32);
    uint32_t bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    uint32_t cl = (uint32_t)c, ch = (uint32_t)(c >> 32);
    uint32_t rl, rh;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch));
    return ((uint64_t)rh << 32) | (uint64_t)rl;
}

static __device__ __forceinline__ uint64_t mldsa_k_chi(uint64_t a, uint64_t b, uint64_t c)
{
    uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32);
    uint32_t bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    uint32_t cl = (uint32_t)c, ch = (uint32_t)(c >> 32);
    uint32_t rl, rh;
    asm("lop3.b32 %0, %1, %2, %3, 0xd2;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl));
    asm("lop3.b32 %0, %1, %2, %3, 0xd2;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch));
    return ((uint64_t)rh << 32) | (uint64_t)rl;
}

template <int R>
static __device__ __forceinline__ uint64_t mldsa_rotl64(uint64_t x)
{
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t rlo, rhi;
    if (R == 0) {
        return x;
    } else if (R == 32) {
        rlo = hi;
        rhi = lo;
    } else if (R < 32) {
        rhi = __funnelshift_l(lo, hi, (unsigned int)R);
        rlo = __funnelshift_l(hi, lo, (unsigned int)R);
    } else {
        const unsigned int s = (unsigned int)((R > 32) ? (R - 32) : 0);
        rhi = __funnelshift_l(hi, lo, s);
        rlo = __funnelshift_l(lo, hi, s);
    }
    return ((uint64_t)rhi << 32) | (uint64_t)rlo;
}

/* Pure-register Keccak-f[1600]: fused Theta (k_xor3 saves 10 ops/round + 2 regs),
   2-temp in-place Chi (saves 6 regs), unroll-by-2 for compile-time RC & scheduling. */
static __device__ __forceinline__ void mldsa_keccak_f1600(uint64_t st[25])
{
    uint64_t a00 = st[ 0], a01 = st[ 1], a02 = st[ 2], a03 = st[ 3], a04 = st[ 4];
    uint64_t a05 = st[ 5], a06 = st[ 6], a07 = st[ 7], a08 = st[ 8], a09 = st[ 9];
    uint64_t a10 = st[10], a11 = st[11], a12 = st[12], a13 = st[13], a14 = st[14];
    uint64_t a15 = st[15], a16 = st[16], a17 = st[17], a18 = st[18], a19 = st[19];
    uint64_t a20 = st[20], a21 = st[21], a22 = st[22], a23 = st[23], a24 = st[24];

    #pragma unroll 2
    for (int r = 0; r < 24; ++r) {
        /* Theta (fused 3-way XOR eliminates d temp and saves 10 ops/round) */
        uint64_t c0 = mldsa_k_xor3(mldsa_k_xor3(a00, a05, a10), a15, a20);
        uint64_t c1 = mldsa_k_xor3(mldsa_k_xor3(a01, a06, a11), a16, a21);
        uint64_t c2 = mldsa_k_xor3(mldsa_k_xor3(a02, a07, a12), a17, a22);
        uint64_t c3 = mldsa_k_xor3(mldsa_k_xor3(a03, a08, a13), a18, a23);
        uint64_t c4 = mldsa_k_xor3(mldsa_k_xor3(a04, a09, a14), a19, a24);

        uint64_t rc;
        rc = mldsa_rotl64<1>(c1);
        a00 = mldsa_k_xor3(a00, c4, rc); a05 = mldsa_k_xor3(a05, c4, rc);
        a10 = mldsa_k_xor3(a10, c4, rc); a15 = mldsa_k_xor3(a15, c4, rc);
        a20 = mldsa_k_xor3(a20, c4, rc);

        rc = mldsa_rotl64<1>(c2);
        a01 = mldsa_k_xor3(a01, c0, rc); a06 = mldsa_k_xor3(a06, c0, rc);
        a11 = mldsa_k_xor3(a11, c0, rc); a16 = mldsa_k_xor3(a16, c0, rc);
        a21 = mldsa_k_xor3(a21, c0, rc);

        rc = mldsa_rotl64<1>(c3);
        a02 = mldsa_k_xor3(a02, c1, rc); a07 = mldsa_k_xor3(a07, c1, rc);
        a12 = mldsa_k_xor3(a12, c1, rc); a17 = mldsa_k_xor3(a17, c1, rc);
        a22 = mldsa_k_xor3(a22, c1, rc);

        rc = mldsa_rotl64<1>(c4);
        a03 = mldsa_k_xor3(a03, c2, rc); a08 = mldsa_k_xor3(a08, c2, rc);
        a13 = mldsa_k_xor3(a13, c2, rc); a18 = mldsa_k_xor3(a18, c2, rc);
        a23 = mldsa_k_xor3(a23, c2, rc);

        rc = mldsa_rotl64<1>(c0);
        a04 = mldsa_k_xor3(a04, c3, rc); a09 = mldsa_k_xor3(a09, c3, rc);
        a14 = mldsa_k_xor3(a14, c3, rc); a19 = mldsa_k_xor3(a19, c3, rc);
        a24 = mldsa_k_xor3(a24, c3, rc);

        /* Rho + Pi (in-place 24-cycle) */
        uint64_t t = mldsa_rotl64< 1>(a01);
        uint64_t u;
        u = a10; a10 = t; t = mldsa_rotl64< 3>(u);
        u = a07; a07 = t; t = mldsa_rotl64< 6>(u);
        u = a11; a11 = t; t = mldsa_rotl64<10>(u);
        u = a17; a17 = t; t = mldsa_rotl64<15>(u);
        u = a18; a18 = t; t = mldsa_rotl64<21>(u);
        u = a03; a03 = t; t = mldsa_rotl64<28>(u);
        u = a05; a05 = t; t = mldsa_rotl64<36>(u);
        u = a16; a16 = t; t = mldsa_rotl64<45>(u);
        u = a08; a08 = t; t = mldsa_rotl64<55>(u);
        u = a21; a21 = t; t = mldsa_rotl64< 2>(u);
        u = a24; a24 = t; t = mldsa_rotl64<14>(u);
        u = a04; a04 = t; t = mldsa_rotl64<27>(u);
        u = a15; a15 = t; t = mldsa_rotl64<41>(u);
        u = a23; a23 = t; t = mldsa_rotl64<56>(u);
        u = a19; a19 = t; t = mldsa_rotl64< 8>(u);
        u = a13; a13 = t; t = mldsa_rotl64<25>(u);
        u = a12; a12 = t; t = mldsa_rotl64<43>(u);
        u = a02; a02 = t; t = mldsa_rotl64<62>(u);
        u = a20; a20 = t; t = mldsa_rotl64<18>(u);
        u = a14; a14 = t; t = mldsa_rotl64<39>(u);
        u = a22; a22 = t; t = mldsa_rotl64<61>(u);
        u = a09; a09 = t; t = mldsa_rotl64<20>(u);
        u = a06; a06 = t; t = mldsa_rotl64<44>(u);
        a01 = t;

        /* Chi + Iota (in-place 2-temp per row -> saves 6 registers vs 5-temp) */
        {
            uint64_t b0 = a00, b1 = a01;
            a00 = mldsa_k_chi(b0,  b1,  a02) ^ d_mldsa_keccak_rc[r];
            a01 = mldsa_k_chi(b1,  a02, a03);
            a02 = mldsa_k_chi(a02, a03, a04);
            a03 = mldsa_k_chi(a03, a04, b0);
            a04 = mldsa_k_chi(a04, b0,  b1);
        }
        {
            uint64_t b0 = a05, b1 = a06;
            a05 = mldsa_k_chi(b0,  b1,  a07);
            a06 = mldsa_k_chi(b1,  a07, a08);
            a07 = mldsa_k_chi(a07, a08, a09);
            a08 = mldsa_k_chi(a08, a09, b0);
            a09 = mldsa_k_chi(a09, b0,  b1);
        }
        {
            uint64_t b0 = a10, b1 = a11;
            a10 = mldsa_k_chi(b0,  b1,  a12);
            a11 = mldsa_k_chi(b1,  a12, a13);
            a12 = mldsa_k_chi(a12, a13, a14);
            a13 = mldsa_k_chi(a13, a14, b0);
            a14 = mldsa_k_chi(a14, b0,  b1);
        }
        {
            uint64_t b0 = a15, b1 = a16;
            a15 = mldsa_k_chi(b0,  b1,  a17);
            a16 = mldsa_k_chi(b1,  a17, a18);
            a17 = mldsa_k_chi(a17, a18, a19);
            a18 = mldsa_k_chi(a18, a19, b0);
            a19 = mldsa_k_chi(a19, b0,  b1);
        }
        {
            uint64_t b0 = a20, b1 = a21;
            a20 = mldsa_k_chi(b0,  b1,  a22);
            a21 = mldsa_k_chi(b1,  a22, a23);
            a22 = mldsa_k_chi(a22, a23, a24);
            a23 = mldsa_k_chi(a23, a24, b0);
            a24 = mldsa_k_chi(a24, b0,  b1);
        }
    }

    st[ 0] = a00; st[ 1] = a01; st[ 2] = a02; st[ 3] = a03; st[ 4] = a04;
    st[ 5] = a05; st[ 6] = a06; st[ 7] = a07; st[ 8] = a08; st[ 9] = a09;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

/* ─── FIPS 204 Montgomery arithmetic & warp-shuffle NTT / INTT ────────────── */

static __device__ __forceinline__ int32_t mldsa_mont_mul(int32_t a, int32_t b)
{
    int32_t lo = a * b;
    int32_t hi = __mulhi(a, b);
    int32_t t  = lo * MLDSA_QINV;
    int32_t th = __mulhi(t, MLDSA_Q);
    return hi - th;
}

/* 3-mul Montgomery multiply for precomputed constant (z, z_qinv = z * QINV). */
static __device__ __forceinline__ int32_t mldsa_mont_mul_p(int32_t a, int32_t z, int32_t z_qinv)
{
    int32_t hi = __mulhi(a, z);
    int32_t t  = a * z_qinv;
    int32_t th = __mulhi(t, MLDSA_Q);
    return hi - th;
}

static __device__ __forceinline__ int32_t mldsa_reduce32(int32_t a)
{
    int32_t t = (a + (1 << 22)) >> 23;
    return a - t * MLDSA_Q;
}

/* Contiguous-8 warp-shuffle forward NTT: lane holds idx = lane*8 + r (r=0..7).
   - Layers len = 128..8 use __shfl_xor_sync(16,8,4,2,1) with low-divergence zetas.
   - Layers len = 4, 2, 1 execute 100% locally in registers (4 muls/layer instead of 8!).
   - All butterflies use 3-mul mldsa_mont_mul_p and __ldg L1 texture cache reads. */
static __device__ __forceinline__ void mldsa_warp_ntt(int32_t a[8], uint32_t lane)
{
    /* len = 128: xor 16, k = 1 */
    {
        uint32_t is_hi = (lane & 16U);
        int32_t z  = __ldg(&d_mldsa_zetas[1]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[1]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 16);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            int32_t t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    /* len = 64: xor 8, k = 2 + (lane >> 4) */
    {
        uint32_t is_hi = (lane & 8U);
        uint32_t k     = 2U + (lane >> 4);
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 8);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            int32_t t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    /* len = 32: xor 4, k = 4 + (lane >> 3) */
    {
        uint32_t is_hi = (lane & 4U);
        uint32_t k     = 4U + (lane >> 3);
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 4);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            int32_t t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    /* len = 16: xor 2, k = 8 + (lane >> 2) */
    {
        uint32_t is_hi = (lane & 2U);
        uint32_t k     = 8U + (lane >> 2);
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 2);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            int32_t t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    /* len = 8: xor 1, k = 16 + (lane >> 1) */
    {
        uint32_t is_hi = (lane & 1U);
        uint32_t k     = 16U + (lane >> 1);
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 1);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            int32_t t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    /* len = 4 (local): k = 32 + lane */
    {
        uint32_t k = 32U + lane;
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int32_t t = mldsa_mont_mul_p(a[r + 4], z, zq);
            a[r + 4] = a[r] - t;
            a[r]     = a[r] + t;
        }
    }
    /* len = 2 (local): k = 64 + 2*lane + g */
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t k = 64U + (lane << 1) + (uint32_t)g;
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        int32_t t0 = mldsa_mont_mul_p(a[4 * g + 2], z, zq);
        a[4 * g + 2] = a[4 * g + 0] - t0;
        a[4 * g + 0] = a[4 * g + 0] + t0;
        int32_t t1 = mldsa_mont_mul_p(a[4 * g + 3], z, zq);
        a[4 * g + 3] = a[4 * g + 1] - t1;
        a[4 * g + 1] = a[4 * g + 1] + t1;
    }
    /* len = 1 (local): k = 128 + 4*lane + g */
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t k = 128U + (lane << 2) + (uint32_t)g;
        int32_t z  = __ldg(&d_mldsa_zetas[k]);
        int32_t zq = __ldg(&d_mldsa_zetas_qinv[k]);
        int32_t t = mldsa_mont_mul_p(a[2 * g + 1], z, zq);
        a[2 * g + 1] = a[2 * g] - t;
        a[2 * g]     = a[2 * g] + t;
    }
}

/* Contiguous-8 warp-shuffle inverse NTT (Gentleman-Sande) + F_INTT_FROM_PW scaling.
   Input coeffs must satisfy |a[r]| < Q. Outputs 8 consecutive coeffs lane*8 + 0..7. */
static __device__ __forceinline__ void mldsa_warp_intt_from_pw(int32_t a[8], uint32_t lane)
{
    /* len = 1 (local): k = 255 - (4*lane + g) */
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t k = 255U - ((lane << 2) + (uint32_t)g);
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        int32_t t = a[2 * g];
        a[2 * g]     = t + a[2 * g + 1];
        a[2 * g + 1] = mldsa_mont_mul_p(t - a[2 * g + 1], z, zq);
    }
    /* len = 2 (local): k = 127 - (2*lane + g) */
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t k = 127U - ((lane << 1) + (uint32_t)g);
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        int32_t t0 = a[4 * g + 0];
        a[4 * g + 0] = t0 + a[4 * g + 2];
        a[4 * g + 2] = mldsa_mont_mul_p(t0 - a[4 * g + 2], z, zq);
        int32_t t1 = a[4 * g + 1];
        a[4 * g + 1] = t1 + a[4 * g + 3];
        a[4 * g + 3] = mldsa_mont_mul_p(t1 - a[4 * g + 3], z, zq);
    }
    /* len = 4 (local): k = 63 - lane */
    {
        uint32_t k = 63U - lane;
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int32_t t = a[r];
            a[r]     = t + a[r + 4];
            a[r + 4] = mldsa_mont_mul_p(t - a[r + 4], z, zq);
        }
    }
    /* len = 8: xor 1, k = 31 - (lane >> 1) */
    {
        uint32_t is_hi = (lane & 1U);
        uint32_t k     = 31U - (lane >> 1);
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 1);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    /* len = 16: xor 2, k = 15 - (lane >> 2) */
    {
        uint32_t is_hi = (lane & 2U);
        uint32_t k     = 15U - (lane >> 2);
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 2);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    /* len = 32: xor 4, k = 7 - (lane >> 3) */
    {
        uint32_t is_hi = (lane & 4U);
        uint32_t k     = 7U - (lane >> 3);
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 4);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    /* len = 64: xor 8, k = 3 - (lane >> 4) */
    {
        uint32_t is_hi = (lane & 8U);
        uint32_t k     = 3U - (lane >> 4);
        int32_t z  = -__ldg(&d_mldsa_zetas[k]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[k]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 8);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    /* len = 128: xor 16, k = 1 */
    {
        uint32_t is_hi = (lane & 16U);
        int32_t z  = -__ldg(&d_mldsa_zetas[1]);
        int32_t zq = -__ldg(&d_mldsa_zetas_qinv[1]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int32_t val = a[r];
            int32_t p   = __shfl_xor_sync(0xFFFFFFFFU, val, 16);
            int32_t lo  = is_hi ? p : val;
            int32_t hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    /* Final scaling by F_INTT_FROM_PW = 41978 (3-mul Montgomery!) */
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        a[r] = mldsa_mont_mul_p(a[r], MLDSA_F_INTT_FROM_PW, MLDSA_F_INTT_QINV);
    }
}

/* ─── SHA-256 helpers (40-byte seed bootstrap + FMA compression) ──────────── */

static __device__ __noinline__ void mldsa_sha256_40_le(
    const uint8_t host_seed[32], uint64_t idx, uint64_t out_le[4])
{
    uint32_t W[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        W[i] = ((uint32_t)host_seed[4 * i    ] << 24)
             | ((uint32_t)host_seed[4 * i + 1] << 16)
             | ((uint32_t)host_seed[4 * i + 2] <<  8)
             | ((uint32_t)host_seed[4 * i + 3]      );
    }
    W[8]  = __byte_perm((uint32_t)idx, 0, 0x0123);
    W[9]  = __byte_perm((uint32_t)(idx >> 32), 0, 0x0123);
    W[10] = 0x80000000U;
    W[11] = 0U; W[12] = 0U; W[13] = 0U; W[14] = 0U;
    W[15] = 320U; /* 40 bytes = 320 bits */

    uint32_t a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint32_t e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;

    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = W[i];
        } else {
            wi = SIG1(W[(i - 2) & 15]) + W[(i - 7) & 15] + SIG0(W[(i - 15) & 15]) + W[i & 15];
            W[i & 15] = wi;
        }
        uint32_t t1 = h + EP1(e) + CH(e, f, g) + d_mldsa_sha256_k[i] + wi;
        uint32_t t2 = EP0(a) + MAJ(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    /* Convert big-endian digest words to little-endian uint64 lanes (matching raw byte order). */
    uint32_t s0 = __byte_perm(a + 0x6a09e667U, 0, 0x0123);
    uint32_t s1 = __byte_perm(b + 0xbb67ae85U, 0, 0x0123);
    uint32_t s2 = __byte_perm(c + 0x3c6ef372U, 0, 0x0123);
    uint32_t s3 = __byte_perm(d + 0xa54ff53aU, 0, 0x0123);
    uint32_t s4 = __byte_perm(e + 0x510e527fU, 0, 0x0123);
    uint32_t s5 = __byte_perm(f + 0x9b05688cU, 0, 0x0123);
    uint32_t s6 = __byte_perm(g + 0x1f83d9abU, 0, 0x0123);
    uint32_t s7 = __byte_perm(h + 0x5be0cd19U, 0, 0x0123);

    out_le[0] = ((uint64_t)s1 << 32) | (uint64_t)s0;
    out_le[1] = ((uint64_t)s3 << 32) | (uint64_t)s2;
    out_le[2] = ((uint64_t)s5 << 32) | (uint64_t)s4;
    out_le[3] = ((uint64_t)s7 << 32) | (uint64_t)s6;
}

/* Cold-path full SIMD-0759 typed-signer address derivation from pk_hash[8] + bump. */
static __device__ __noinline__ void mldsa_derive_addr_slow(
    const uint32_t h[8], uint32_t bump, uint32_t out_dig[8])
{
    uint32_t W[16];
    W[ 0] = 0x74797065U;
    W[ 1] = 0x642d7369U;
    W[ 2] = 0x676e6572U;
    W[ 3] = 0x01000000U | (h[0] >> 8);
    W[ 4] = (h[0] << 24) | (h[1] >> 8);
    W[ 5] = (h[1] << 24) | (h[2] >> 8);
    W[ 6] = (h[2] << 24) | (h[3] >> 8);
    W[ 7] = (h[3] << 24) | (h[4] >> 8);
    W[ 8] = (h[4] << 24) | (h[5] >> 8);
    W[ 9] = (h[5] << 24) | (h[6] >> 8);
    W[10] = (h[6] << 24) | (h[7] >> 8);
    W[11] = (h[7] << 24) | ((bump & 0xFFU) << 16);
    W[12] = 0U; W[13] = 0U; W[14] = 0U; W[15] = 0U;

    uint32_t a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint32_t e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, hh = 0x5be0cd19U;

    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = W[i];
        } else {
            wi = SIG1(W[(i - 2) & 15]) + W[(i - 7) & 15] + SIG0(W[(i - 15) & 15]) + W[i & 15];
            W[i & 15] = wi;
        }
        uint32_t t1 = hh + EP1(e) + CH(e, f, g) + d_mldsa_sha256_k[i] + wi;
        uint32_t t2 = EP0(a) + MAJ(a, b, c);
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    uint32_t s0 = a + 0x6a09e667U, s1 = b + 0xbb67ae85U;
    uint32_t s2 = c + 0x3c6ef372U, s3 = d + 0xa54ff53aU;
    uint32_t s4 = e + 0x510e527fU, s5 = f + 0x9b05688cU;
    uint32_t s6 = g + 0x1f83d9abU, s7 = hh + 0x5be0cd19U;

    a = s0; b = s1; c = s2; d = s3;
    e = s4; f = s5; g = s6; hh = s7;
    for (int r = 0; r < 64; ++r) {
        uint32_t t1 = hh + EP1(e) + CH(e, f, g) + d_mldsa_w1_k[r];
        uint32_t t2 = EP0(a) + MAJ(a, b, c);
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    out_dig[0] = s0 + a; out_dig[1] = s1 + b; out_dig[2] = s2 + c; out_dig[3] = s3 + d;
    out_dig[4] = s4 + e; out_dig[5] = s5 + f; out_dig[6] = s6 + g; out_dig[7] = s7 + hh;
}

/* ─── Cold-path Ed25519 is_off_curve(addr_be[8]) ────────────────────────────
   Exact Euler-criterion check matching ed25519_dalek::VerifyingKey::from_bytes:
   compressed Edwards Y point is on-curve iff u/v = (y^2 - 1)/(d*y^2 + 1) is a
   quadratic residue mod p = 2^255 - 19 (and if u == 0, sign_bit == 0).
   Since v = d*y^2 + 1 != 0 mod p, Legendre(u/v) == (u*v)^((p-1)/2) mod p.
   Zero external symbols -> zero nvlink collisions with fe8.cuh. */

static __device__ void mldsa_fe_canon(uint32_t r[8])
{
    for (int pass = 0; pass < 2; ++pass) {
        uint64_t c = (uint64_t)(r[7] >> 31) * 19ULL;
        r[7] &= 0x7FFFFFFFU;
        for (int i = 0; i < 8; ++i) {
            uint64_t cur = (uint64_t)r[i] + c;
            r[i] = (uint32_t)cur;
            c = cur >> 32;
        }
    }
    uint32_t q[8];
    uint64_t c = 19ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t cur = (uint64_t)r[i] + c;
        q[i] = (uint32_t)cur;
        c = cur >> 32;
    }
    if (q[7] >> 31) {
        q[7] &= 0x7FFFFFFFU;
        for (int i = 0; i < 8; ++i) r[i] = q[i];
    }
}

static __device__ void mldsa_fe_mul(uint32_t r[8], const uint32_t a[8], const uint32_t b[8])
{
    uint64_t t[16];
    for (int i = 0; i < 16; ++i) t[i] = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t carry = 0ULL;
        uint64_t ai = (uint64_t)a[i];
        for (int j = 0; j < 8; ++j) {
            uint64_t cur = t[i + j] + ai * (uint64_t)b[j] + carry;
            t[i + j] = (uint32_t)cur;
            carry = cur >> 32;
        }
        t[i + 8] += carry;
    }
    uint64_t c = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t cur = t[i] + t[i + 8] * 38ULL + c;
        t[i] = (uint32_t)cur;
        c = cur >> 32;
    }
    uint64_t c2 = c * 38ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t cur = t[i] + c2;
        r[i] = (uint32_t)cur;
        c2 = cur >> 32;
    }
    if (c2) {
        uint64_t c3 = c2 * 38ULL;
        for (int i = 0; i < 8; ++i) {
            uint64_t cur = (uint64_t)r[i] + c3;
            r[i] = (uint32_t)cur;
            c3 = cur >> 32;
        }
    }
}

static __device__ __noinline__ bool mldsa44_is_off_curve(const uint32_t addr_be[8])
{
    uint32_t y[8];
    for (int i = 0; i < 8; ++i) {
        y[i] = __byte_perm(addr_be[i], 0, 0x0123);
    }
    uint32_t sign_bit = (y[7] >> 31) & 1U;
    y[7] &= 0x7FFFFFFFU;
    mldsa_fe_canon(y);

    uint32_t y2[8];
    mldsa_fe_mul(y2, y, y);
    mldsa_fe_canon(y2);

    /* u = y^2 - 1 mod p */
    uint32_t u[8];
    {
        uint32_t p_m1[8] = {
            0xFFFFFFECU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU,
            0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0x7FFFFFFFU
        }; /* p - 1 */
        uint64_t c = 0ULL;
        for (int i = 0; i < 8; ++i) {
            uint64_t cur = (uint64_t)y2[i] + (uint64_t)p_m1[i] + c;
            u[i] = (uint32_t)cur;
            c = cur >> 32;
        }
        mldsa_fe_canon(u);
    }

    /* v = d * y^2 + 1 mod p */
    uint32_t ed_d[8] = {
        0x135978a3U, 0x75eb4dcaU, 0x4141d8abU, 0x00700a4dU,
        0x7779e898U, 0x8cc74079U, 0x2b6ffe73U, 0x52036ceeU
    };
    uint32_t v[8];
    mldsa_fe_mul(v, ed_d, y2);
    {
        uint64_t c = 1ULL;
        for (int i = 0; i < 8; ++i) {
            uint64_t cur = (uint64_t)v[i] + c;
            v[i] = (uint32_t)cur;
            c = cur >> 32;
        }
        if (c) {
            uint64_t c2 = c * 38ULL;
            for (int i = 0; i < 8; ++i) {
                uint64_t cur = (uint64_t)v[i] + c2;
                v[i] = (uint32_t)cur;
                c2 = cur >> 32;
            }
        }
        mldsa_fe_canon(v);
    }

    /* w = u * v mod p */
    uint32_t w[8];
    mldsa_fe_mul(w, u, v);
    mldsa_fe_canon(w);

    uint32_t w_or = w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7];
    if (w_or == 0U) {
        /* x == 0: valid on-curve point iff sign_bit == 0 */
        return sign_bit != 0U;
    }

    /* r = w^((p - 1) / 2) mod p, where (p - 1)/2 = 2^254 - 10:
       bits 253..4 are 1; bit 3 is 0; bit 2 is 1; bit 1 is 1; bit 0 is 0. */
    uint32_t r[8] = { 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U };
    uint32_t tmp[8];
    for (int bit = 253; bit >= 0; --bit) {
        mldsa_fe_mul(tmp, r, r);
        if (bit >= 4 || bit == 2 || bit == 1) {
            mldsa_fe_mul(r, tmp, w);
        } else {
            for (int i = 0; i < 8; ++i) r[i] = tmp[i];
        }
    }
    mldsa_fe_canon(r);

    bool is_one = (r[0] == 1U) && ((r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0U);
    return !is_one;
}

/* ─── Stage K0: 100%-occupancy Seed -> (rho, rho') Expansion ──────────────── */

/* 1 thread per key, 128 threads/block, ZERO SMEM, ZERO idle warps!
   Eliminates the 7/8 idle-warp bottleneck of running Phase A inside K1. */
static __global__ void __launch_bounds__(128, 4)
k_mldsa44_k0_seed_expand(
    const uint8_t  * __restrict__ d_host_seed,
    const uint64_t * __restrict__ d_key_base,
    uint64_t batch_offset,
    const int      * __restrict__ d_done,
    uint64_t       * __restrict__ d_rho,    /* [B * 4] */
    uint64_t       * __restrict__ d_rhop)   /* [B * 8] */
{
    if (__ldg(d_done) != 0) return;

    const uint32_t key = blockIdx.x * 128U + threadIdx.x;
    const uint64_t global_key = *d_key_base + batch_offset + (uint64_t)key;

    uint64_t xi_le[4];
    mldsa_sha256_40_le(d_host_seed, global_key, xi_le);

    uint64_t st[25];
    st[0] = xi_le[0]; st[1] = xi_le[1]; st[2] = xi_le[2]; st[3] = xi_le[3];
    st[4] = 0x00000000001F0404ULL;
    #pragma unroll
    for (int i = 5; i < 16; ++i) st[i] = 0ULL;
    st[16] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 17; i < 25; ++i) st[i] = 0ULL;

    mldsa_keccak_f1600(st);

    uint64_t *rho_dst  = d_rho  + (size_t)key * 4;
    uint64_t *rhop_dst = d_rhop + (size_t)key * 8;
    rho_dst[0] = st[0]; rho_dst[1] = st[1]; rho_dst[2] = st[2]; rho_dst[3] = st[3];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rhop_dst[i] = st[4 + i];
}

/* ─── Stage K1: Branchless LUT ExpandS(rho') + Contiguous-8 Warp NTT(s1) ─── */

/* Branchless 64-bit word nibble filter into a 64-bit bit-buffer:
   lut maps t in 0..14 -> (2 - t%5) + 2 = 4 - (t%5) in 4-bit slots, and t=15 -> 0
   so shifting and ORing with bits += (t < 15 ? 4 : 0) is 100% branchless.
   Flushes a 32-bit word once every 8 accepted nibbles (zero inner-loop branches). */
static __device__ __forceinline__ void mldsa_expand_s_u64_fast(
    uint64_t lw, uint64_t &buf, uint32_t &bits, uint32_t *dst, uint32_t &wout)
{
    const uint64_t lut = 0x0012340123401234ULL;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint32_t t = (uint32_t)(lw & 0xFULL);
            lw >>= 4;
            uint32_t enc = (uint32_t)((lut >> (t << 2)) & 0xFU);
            buf |= ((uint64_t)enc << bits);
            bits += (t < 15U) ? 4U : 0U;
        }
        if (bits >= 32U) {
            dst[wout++] = (uint32_t)buf;
            buf >>= 32;
            bits -= 32U;
        }
    }
}

static __device__ __forceinline__ void mldsa_expand_s_u64_safe(
    uint64_t lw, uint64_t &buf, uint32_t &bits, uint32_t *dst, uint32_t &wout)
{
    const uint64_t lut = 0x0012340123401234ULL;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wout >= 32U) return;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint32_t t = (uint32_t)(lw & 0xFULL);
            lw >>= 4;
            uint32_t enc = (uint32_t)((lut >> (t << 2)) & 0xFU);
            buf |= ((uint64_t)enc << bits);
            bits += (t < 15U) ? 4U : 0U;
        }
        if (bits >= 32U && wout < 32U) {
            dst[wout++] = (uint32_t)buf;
            buf >>= 32;
            bits -= 32U;
        }
    }
}

/* 256 threads/block = 32 keys/block (8 warps):
   - Phase A: All 256 threads run branchless register-resident ExpandS (nonce = warp_id)
     with compile-time st[0..16] indexing so st[25] never spills to local memory.
     s1 packs into bank-conflict-free sh_s1[4][32][33]; s2 writes coalesced to L2.
   - Phase B: All 8 warps run contiguous-8 3-mul warp-shuffle NTT -> writes 128-bit
     coalesced int4 layout d_s1_hat[key][4_j][256_idx]. */
static __global__ void __launch_bounds__(256, 3)
k_mldsa44_k1_expand_s_ntt(
    const int      * __restrict__ d_done,
    const uint64_t * __restrict__ d_rhop,       /* [B * 8] */
    int32_t        * __restrict__ d_s1_hat,     /* [B * 4 * 256] */
    uint32_t       * __restrict__ d_s2_packed)  /* [B * 4 * 32] */
{
    if (__ldg(d_done) != 0) return;

    /* 4-bit packed s1: 32 uint32 words/poly padded to 33 (zero bank conflicts, 16.9 KB). */
    __shared__ uint32_t sh_s1[4][32][33];

    const uint32_t tid = threadIdx.x;
    const uint32_t block_key_base = blockIdx.x * 32U;

    /* Phase A: All 256 threads run ExpandS (nonce = warp_id, 0..7) */
    {
        const uint32_t nonce = tid >> 5;
        const uint32_t lkey  = tid & 31U;
        const uint64_t *rp   = d_rhop + (size_t)(block_key_base + lkey) * 8;

        uint64_t st[25];
        #pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = __ldg(rp + i);
        st[8] = (uint64_t)nonce | (0x1FULL << 16);
        #pragma unroll
        for (int i = 9; i < 16; ++i) st[i] = 0ULL;
        st[16] = 0x8000000000000000ULL;
        #pragma unroll
        for (int i = 17; i < 25; ++i) st[i] = 0ULL;

        uint32_t *dst = (nonce < 4U)
            ? sh_s1[nonce][lkey]
            : (d_s2_packed + ((size_t)(block_key_base + lkey) * 4 + (nonce - 4U)) * 32);

        uint64_t buf  = 0ULL;
        uint32_t bits = 0U;
        uint32_t wout = 0U;

        /* Squeeze 1: <= 272 nibbles -> words 0..14 (<= 240 nibbles = 30 words) are guaranteed safe */
        mldsa_keccak_f1600(st);
        mldsa_expand_s_u64_fast(st[ 0], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 1], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 2], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 3], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 4], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 5], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 6], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 7], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 8], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[ 9], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[10], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[11], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[12], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[13], buf, bits, dst, wout);
        mldsa_expand_s_u64_fast(st[14], buf, bits, dst, wout);
        mldsa_expand_s_u64_safe(st[15], buf, bits, dst, wout);
        mldsa_expand_s_u64_safe(st[16], buf, bits, dst, wout);

        /* Squeeze 2+ (usually completes within st[0..2] of squeeze 2) */
        #pragma unroll 1
        while (wout < 32U) {
            mldsa_keccak_f1600(st);
            mldsa_expand_s_u64_safe(st[ 0], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 1], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 2], buf, bits, dst, wout);
            if (wout >= 32U) break;
            mldsa_expand_s_u64_safe(st[ 3], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 4], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 5], buf, bits, dst, wout);
            if (wout >= 32U) break;
            mldsa_expand_s_u64_safe(st[ 6], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 7], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 8], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[ 9], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[10], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[11], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[12], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[13], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[14], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[15], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe(st[16], buf, bits, dst, wout);
        }
    }
    __syncthreads();

    /* Phase B: All 8 warps run contiguous-8 3-mul warp-shuffle NTT over 128 s1 polys */
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31U;
    #pragma unroll 1
    for (uint32_t p = warp_id; p < 128U; p += 8U) {
        const uint32_t lkey  = p >> 2;
        const uint32_t j_idx = p & 3U;
        /* Single LDS loads all 8 consecutive 4-bit s1 coeffs [lane*8 .. lane*8+7] */
        uint32_t w = sh_s1[j_idx][lkey][lane];
        int32_t a[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            a[r] = (int32_t)((w >> (r << 2)) & 0xFU) - 2;
        }
        mldsa_warp_ntt(a, lane);

        /* 100% coalesced 128-bit int4 stores to standard d_s1_hat[key][j][idx] */
        const uint32_t gkey = block_key_base + lkey;
        int4 *dst4 = reinterpret_cast<int4 *>(d_s1_hat + ((size_t)gkey * 4 + j_idx) * 256);
        dst4[lane * 2U + 0U] = make_int4(a[0], a[1], a[2], a[3]);
        dst4[lane * 2U + 1U] = make_int4(a[4], a[5], a[6], a[7]);
    }
}

/* ─── Stage K2: Zero-__syncthreads() Bank-Swizzled ExpandA + Fused INTT/Pack ─ */

#define MLDSA_K2_SAMPLE_FAST(VAL) do {                                           \
    uint32_t _v = (VAL) & 0x7FFFFFU;                                             \
    if (_v < (uint32_t)MLDSA_Q) {                                                \
        int32_t _prod = mldsa_mont_mul((int32_t)_v, __ldg(s1_ptr + cnt));        \
        atomicAdd(&sh_row[cnt ^ bxor], _prod);                                   \
        cnt++;                                                                   \
    }                                                                            \
} while (0)

#define MLDSA_K2_SAMPLE_SAFE(VAL) do {                                           \
    uint32_t _v = (VAL) & 0x7FFFFFU;                                             \
    if (_v < (uint32_t)MLDSA_Q && cnt < 256U) {                                  \
        int32_t _prod = mldsa_mont_mul((int32_t)_v, __ldg(s1_ptr + cnt));        \
        atomicAdd(&sh_row[cnt ^ bxor], _prod);                                   \
        cnt++;                                                                   \
    }                                                                            \
} while (0)

/* 128 threads/block = 4 warps = 8 keys/block (3 blocks/SM = 384 threads/SM).
   - Each warp independently owns 2 keys (zero __syncthreads() in entire kernel!).
   - ExpandA: 16 threads/key (i = (tid>>2)&3, j = tid&3), XOR bank-swizzle
     `bxor = ((lkey & 1) << 4) | (i << 2)` eliminates cross-row and cross-key
     SMEM bank conflicts on ATOMS.ADD while keeping int4 alignment for INTT!
   - Fused INTT + Pack: contiguous-8 3-mul __ldg INTT + single-load s2 +
     Power2Round_hi + 1-shuffle register 10-bit packing staged via sh_row for
     100% coalesced L2 d_pk_t1_be stores. */
static __global__ void __launch_bounds__(128, 3)
k_mldsa44_k2_expand_a_mac(
    const int      * __restrict__ d_done,
    const uint64_t * __restrict__ d_rho,        /* [B * 4] */
    const int32_t  * __restrict__ d_s1_hat,     /* [B * 4 * 256] */
    const uint32_t * __restrict__ d_s2_packed,  /* [B * 4 * 32] */
    uint32_t       * __restrict__ d_pk_t1_be)   /* [B * 320] big-endian SHA-256 words */
{
    if (__ldg(d_done) != 0) return;

    __shared__ int32_t sh_t_hat[8][4][256]; /* 32,768 B exact */

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31U;
    const uint32_t lkey    = tid >> 4;          /* 0..7 (warp_id*2 + (lane>>4)) */
    const uint32_t i       = (tid >> 2) & 3U;   /* 0..3 */
    const uint32_t j       = tid & 3U;          /* 0..3 */
    const uint32_t key     = blockIdx.x * 8U + lkey;

    /* Warp-local zeroing of this warp's 2 keys (512 int4 = 8 KB) -> __syncwarp() only! */
    int4 *warp_sh4 = reinterpret_cast<int4 *>(&sh_t_hat[warp_id * 2U][0][0]);
    #pragma unroll
    for (uint32_t q = 0U; q < 16U; ++q) {
        warp_sh4[q * 32U + lane] = make_int4(0, 0, 0, 0);
    }
    __syncwarp();

    const uint64_t *rho_ptr = d_rho + (size_t)key * 4;
    const int32_t  *s1_ptr  = d_s1_hat + ((size_t)key * 4 + j) * 256;
    int32_t        *sh_row  = sh_t_hat[lkey][i];
    const uint32_t  bxor    = ((lkey & 1U) << 4) | (i << 2);

    uint64_t st[25];
    st[0] = __ldg(rho_ptr + 0);
    st[1] = __ldg(rho_ptr + 1);
    st[2] = __ldg(rho_ptr + 2);
    st[3] = __ldg(rho_ptr + 3);
    st[4] = (uint64_t)j | ((uint64_t)i << 8) | (0x1FULL << 16);
    #pragma unroll
    for (int k = 5; k < 20; ++k) st[k] = 0ULL;
    st[20] = 0x8000000000000000ULL;
    st[21] = 0ULL; st[22] = 0ULL; st[23] = 0ULL; st[24] = 0ULL;

    uint32_t cnt = 0U;

    /* Compact squeezes 0..3 (<= 224 samples, no cnt < 256 check needed) */
    #pragma unroll 1
    for (int sq = 0; sq < 4; ++sq) {
        mldsa_keccak_f1600(st);
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            uint64_t w0 = st[3 * g + 0];
            uint64_t w1 = st[3 * g + 1];
            uint64_t w2 = st[3 * g + 2];
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w0));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w0 >> 24));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w0 >> 48) | ((uint32_t)w1 << 16));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w1 >>  8));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w1 >> 32));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w1 >> 56) | ((uint32_t)w2 <<  8));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w2 >> 16));
            MLDSA_K2_SAMPLE_FAST((uint32_t)(w2 >> 40));
        }
    }

    /* Squeeze 5+ until 256 coefficients accepted */
    #pragma unroll 1
    while (cnt < 256U) {
        mldsa_keccak_f1600(st);
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            uint64_t w0 = st[3 * g + 0];
            uint64_t w1 = st[3 * g + 1];
            uint64_t w2 = st[3 * g + 2];
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w0));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w0 >> 24));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w0 >> 48) | ((uint32_t)w1 << 16));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w1 >>  8));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w1 >> 32));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w1 >> 56) | ((uint32_t)w2 <<  8));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w2 >> 16));
            MLDSA_K2_SAMPLE_SAFE((uint32_t)(w2 >> 40));
        }
    }

    __syncwarp();

    /* Fused contiguous-8 INTT + single-load s2 + Power2Round_hi + 1-shuffle
       register 10-bit packing staged via sh_row for coalesced L2 stores! */
    const uint32_t pair_g = lane >> 1;
    const uint32_t is_odd = lane & 1U;

    #pragma unroll 1
    for (uint32_t dk = 0U; dk < 2U; ++dk) {
        const uint32_t lk = warp_id * 2U + dk;
        const uint32_t gk = blockIdx.x * 8U + lk;
        #pragma unroll 1
        for (uint32_t row = 0U; row < 4U; ++row) {
            int32_t *sr = sh_t_hat[lk][row];
            const uint32_t bx4 = (((lk & 1U) << 4) | (row << 2)) >> 2;
            const int4 *sr4 = reinterpret_cast<const int4 *>(sr);
            const uint32_t base4 = (lane * 2U) ^ bx4;
            int4 v0 = sr4[base4];
            int4 v1 = sr4[base4 ^ 1U];
            int32_t a[8];
            a[0] = mldsa_reduce32(v0.x); a[1] = mldsa_reduce32(v0.y);
            a[2] = mldsa_reduce32(v0.z); a[3] = mldsa_reduce32(v0.w);
            a[4] = mldsa_reduce32(v1.x); a[5] = mldsa_reduce32(v1.y);
            a[6] = mldsa_reduce32(v1.z); a[7] = mldsa_reduce32(v1.w);

            mldsa_warp_intt_from_pw(a, lane);

            /* 1 single coalesced LDG loads all 8 consecutive s2 values [lane*8..lane*8+7] */
            uint32_t s2_word = __ldg(d_s2_packed + ((size_t)gk * 4 + row) * 32 + lane);
            uint32_t c[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int32_t s2_val = (int32_t)((s2_word >> (r << 2)) & 0xFU) - 2;
                int32_t v = mldsa_reduce32(a[r] + s2_val);
                v += (v >> 31) & MLDSA_Q;
                c[r] = (uint32_t)((v + 4095) >> 13);
            }

            /* Pack 8 consecutive 10-bit values -> 10 bytes in (w0, w1, w2_lo16) */
            uint32_t w0 = c[0] | (c[1] << 10) | (c[2] << 20) | (c[3] << 30);
            uint32_t w1 = (c[3] >> 2) | (c[4] << 8) | (c[5] << 18) | (c[6] << 28);
            uint32_t w2 = (c[6] >> 4) | (c[7] << 6); /* 16 valid bits */

            /* 1 shuffle finishes word 2; stage through sh_row for coalesced L2 stores */
            uint32_t p0 = __shfl_down_sync(0xFFFFFFFFU, w0, 1);
            uint32_t *sh_u = reinterpret_cast<uint32_t *>(sr);
            if (!is_odd) {
                sh_u[pair_g * 5U + 0U] = __byte_perm(w0, 0, 0x0123);
                sh_u[pair_g * 5U + 1U] = __byte_perm(w1, 0, 0x0123);
                sh_u[pair_g * 5U + 2U] = __byte_perm(w2 | (p0 << 16), 0, 0x0123);
            } else {
                sh_u[pair_g * 5U + 3U] = __byte_perm((w0 >> 16) | (w1 << 16), 0, 0x0123);
                sh_u[pair_g * 5U + 4U] = __byte_perm((w1 >> 16) | (w2 << 16), 0, 0x0123);
            }
            __syncwarp();
            uint32_t *dst_u32 = d_pk_t1_be + (size_t)gk * 320 + row * 80U;
            dst_u32[lane]      = sh_u[lane];
            dst_u32[lane + 32] = sh_u[lane + 32];
            if (lane < 16U) dst_u32[lane + 64] = sh_u[lane + 64];
        }
    }
}

#undef MLDSA_K2_SAMPLE_FAST
#undef MLDSA_K2_SAMPLE_SAFE

/* ─── Stage K3: Warp-shuffle INTT + s2 + Power2Round_hi + 21-block SHA-256 ── */

/* Unrolled-by-16 FMA SHA-256 block compression: compile-time constant W[0..15]
   indices -> zero register muxes, pure register-to-register execution. */
static __device__ __forceinline__ void mldsa_sha256_compress_w16_fma(
    uint32_t s[8], uint32_t W[16], uint32_t one)
{
    uint32_t a = s[0], b = s[1], c = s[2], d = s[3];
    uint32_t e = s[4], f = s[5], g = s[6], h = s[7];

    #define _K3_R(K, M) do {                                        \
        uint32_t _t1 = vanity_add_fma(h, (K), one);                 \
        _t1 = vanity_add_fma(_t1, (M), one);                        \
        _t1 = vanity_add_fma(_t1, CH(e, f, g), one);                \
        _t1 = vanity_add_fma(_t1, EP1(e), one);                     \
        uint32_t _t2 = vanity_add_fma(EP0(a), MAJ(a, b, c), one);   \
        h = g; g = f; f = e;                                        \
        e = vanity_add_fma(d, _t1, one);                            \
        d = c; c = b; b = a;                                        \
        a = vanity_add_fma(_t1, _t2, one);                          \
    } while (0)

    #define _K3_ROLL(I) do {                                        \
        uint32_t _p0 = vanity_add_fma(W[(I) & 15], SIG0(W[((I) - 15) & 15]), one); \
        uint32_t _p1 = vanity_add_fma(W[((I) - 7) & 15], SIG1(W[((I) - 2) & 15]), one); \
        uint32_t _wi = vanity_add_fma(_p0, _p1, one);               \
        W[(I) & 15] = _wi;                                          \
        _K3_R(d_mldsa_sha256_k[(I)], _wi);                          \
    } while (0)

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        _K3_R(d_mldsa_sha256_k[i], W[i]);
    }
    #pragma unroll
    for (int base = 16; base < 64; base += 16) {
        _K3_ROLL(base +  0); _K3_ROLL(base +  1); _K3_ROLL(base +  2); _K3_ROLL(base +  3);
        _K3_ROLL(base +  4); _K3_ROLL(base +  5); _K3_ROLL(base +  6); _K3_ROLL(base +  7);
        _K3_ROLL(base +  8); _K3_ROLL(base +  9); _K3_ROLL(base + 10); _K3_ROLL(base + 11);
        _K3_ROLL(base + 12); _K3_ROLL(base + 13); _K3_ROLL(base + 14); _K3_ROLL(base + 15);
    }

    #undef _K3_R
    #undef _K3_ROLL

    s[0] += a; s[1] += b; s[2] += c; s[3] += d;
    s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

/* Pure 21-block ADD_FMA SHA-256 of pk = rho[32] || t1[1280] -> pk_hash[8].
   32 threads/block (384 blocks = exact 3 blocks/SM, ZERO wave tail!), uint4 loads. */
static __global__ void __launch_bounds__(32, 6)
k_mldsa44_k3_intt_pkhash(
    const int      * __restrict__ d_done,
    const uint64_t * __restrict__ d_rho,        /* [B * 4] */
    const uint32_t * __restrict__ d_pk_t1_be,   /* [B * 320] pre-byte-swapped */
    uint32_t       * __restrict__ d_pk_hash,    /* [B * 8] */
    uint32_t fma_one)
{
    if (__ldg(d_done) != 0) return;

    const uint32_t key = blockIdx.x * 32U + threadIdx.x;
    const uint64_t *rp = d_rho + (size_t)key * 4;
    const uint32_t *tp = d_pk_t1_be + (size_t)key * 320;

    uint32_t sha[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    uint32_t W[16];

    /* Block 0: rho[0..7] || t1[0..7] */
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint64_t v = __ldg(rp + w);
        W[2 * w + 0] = __byte_perm((uint32_t)v, 0, 0x0123);
        W[2 * w + 1] = __byte_perm((uint32_t)(v >> 32), 0, 0x0123);
    }
    const uint4 *tp4 = reinterpret_cast<const uint4 *>(tp);
    {
        uint4 v0 = __ldg(tp4 + 0);
        uint4 v1 = __ldg(tp4 + 1);
        W[ 8]=v0.x; W[ 9]=v0.y; W[10]=v0.z; W[11]=v0.w;
        W[12]=v1.x; W[13]=v1.y; W[14]=v1.z; W[15]=v1.w;
    }
    mldsa_sha256_compress_w16_fma(sha, W, fma_one);

    /* Blocks 1..19: t1[8..311] (19 full 16-word blocks via aligned 128-bit LDG) */
    #pragma unroll 1
    for (int blk = 0; blk < 19; ++blk) {
        const uint4 *bp4 = tp4 + 2 + blk * 4;
        uint4 v0 = __ldg(bp4 + 0);
        uint4 v1 = __ldg(bp4 + 1);
        uint4 v2 = __ldg(bp4 + 2);
        uint4 v3 = __ldg(bp4 + 3);
        W[ 0]=v0.x; W[ 1]=v0.y; W[ 2]=v0.z; W[ 3]=v0.w;
        W[ 4]=v1.x; W[ 5]=v1.y; W[ 6]=v1.z; W[ 7]=v1.w;
        W[ 8]=v2.x; W[ 9]=v2.y; W[10]=v2.z; W[11]=v2.w;
        W[12]=v3.x; W[13]=v3.y; W[14]=v3.z; W[15]=v3.w;
        mldsa_sha256_compress_w16_fma(sha, W, fma_one);
    }

    /* Final Block 20: t1[312..319] || 0x80000000 || 0..0 || 10496 */
    {
        uint4 v0 = __ldg(tp4 + 78);
        uint4 v1 = __ldg(tp4 + 79);
        W[0]=v0.x; W[1]=v0.y; W[2]=v0.z; W[3]=v0.w;
        W[4]=v1.x; W[5]=v1.y; W[6]=v1.z; W[7]=v1.w;
    }
    W[ 8] = 0x80000000U;
    W[ 9] = 0U; W[10] = 0U; W[11] = 0U; W[12] = 0U; W[13] = 0U; W[14] = 0U;
    W[15] = 10496U;
    mldsa_sha256_compress_w16_fma(sha, W, fma_one);

    uint4 *out4 = reinterpret_cast<uint4 *>(d_pk_hash + (size_t)key * 8);
    out4[0] = make_uint4(sha[0], sha[1], sha[2], sha[3]);
    out4[1] = make_uint4(sha[4], sha[5], sha[6], sha[7]);
}

/* ─── Stage K4: ADD_FMA Hoisted Bump Sweep + Cold Exact & Off-Curve Verify ── */

#define MLDSA_ADD_FMA(A, B, ONE) vanity_add_fma((A), (B), (ONE))

#define MLDSA_SHA_R_WK_FMA(WK, ONE)                         \
    do {                                                    \
        uint32_t _t1 = MLDSA_ADD_FMA(h, (WK), (ONE));       \
        _t1 = MLDSA_ADD_FMA(_t1, CH(e, f, g), (ONE));       \
        _t1 = MLDSA_ADD_FMA(_t1, EP1(e), (ONE));            \
        uint32_t _t2 = MLDSA_ADD_FMA(EP0(a), MAJ(a, b, c), (ONE)); \
        h = g; g = f; f = e;                                \
        e = MLDSA_ADD_FMA(d, _t1, (ONE));                   \
        d = c; c = b; b = a;                                \
        a = MLDSA_ADD_FMA(_t1, _t2, (ONE));                 \
    } while (0)

#define MLDSA_SHA_R_FMA(K, M, ONE)                          \
    do {                                                    \
        uint32_t _t1 = MLDSA_ADD_FMA(h, (K), (ONE));        \
        _t1 = MLDSA_ADD_FMA(_t1, (M), (ONE));               \
        _t1 = MLDSA_ADD_FMA(_t1, CH(e, f, g), (ONE));       \
        _t1 = MLDSA_ADD_FMA(_t1, EP1(e), (ONE));            \
        uint32_t _t2 = MLDSA_ADD_FMA(EP0(a), MAJ(a, b, c), (ONE)); \
        h = g; g = f; f = e;                                \
        e = MLDSA_ADD_FMA(d, _t1, (ONE));                   \
        d = c; c = b; b = a;                                \
        a = MLDSA_ADD_FMA(_t1, _t2, (ONE));                 \
    } while (0)

#define MLDSA_ROLL_W_FMA(I, ONE)                                                  \
    (W[(I) & 15] = MLDSA_ADD_FMA(                                                 \
        MLDSA_ADD_FMA(W[(I) & 15], SIG0(W[((I) - 15) & 15]), (ONE)),              \
        MLDSA_ADD_FMA(W[((I) - 7) & 15], SIG1(W[((I) - 2) & 15]), (ONE)), (ONE)))

#define MLDSA_SHA_R_ROLL_FMA(K, I, ONE) \
    do { uint32_t _wi = MLDSA_ROLL_W_FMA((I), (ONE)); MLDSA_SHA_R_FMA((K), _wi, (ONE)); } while (0)

/* Per-key precomputed Block-0 state after rounds 0..10 and bump-invariant
   message schedule terms for SIMD-0759 typed-signer address hashing. */
struct MldsaK4Precomp {
    uint32_t sr10[6];    /* a, b, c, d, e, f after round 10 */
    uint32_t r11_t1_base, r11_t2;
    uint32_t r12_h_k12, r13_h_k13, r14_h_k14;
    uint32_t w11_base;   /* pk_hash[7] << 24 */
    uint32_t w16, w17, c18, w19, c20, w21, c22, w23;
    uint32_t c24, c25, c26, c31, c32;
    uint32_t w16_k16, w17_k17, w19_k19, w21_k21, w23_k23;
};

static __device__ __forceinline__ void mldsa_k4_build_precomp(
    const uint32_t h[8], MldsaK4Precomp *out)
{
    uint32_t w3  = 0x01000000U | (h[0] >> 8);
    uint32_t w4  = (h[0] << 24) | (h[1] >> 8);
    uint32_t w5  = (h[1] << 24) | (h[2] >> 8);
    uint32_t w6  = (h[2] << 24) | (h[3] >> 8);
    uint32_t w7  = (h[3] << 24) | (h[4] >> 8);
    uint32_t w8  = (h[4] << 24) | (h[5] >> 8);
    uint32_t w9  = (h[5] << 24) | (h[6] >> 8);
    uint32_t w10 = (h[6] << 24) | (h[7] >> 8);

    uint32_t a = MLDSA_TS_R2_A, b = MLDSA_TS_R2_B, c = MLDSA_TS_R2_C, d = MLDSA_TS_R2_D;
    uint32_t e = MLDSA_TS_R2_E, f = MLDSA_TS_R2_F, g = MLDSA_TS_R2_G, hh = MLDSA_TS_R2_H;

    #define _R0(K, M) do { \
        uint32_t _t1 = hh + EP1(e) + CH(e, f, g) + (K) + (M); \
        uint32_t _t2 = EP0(a) + MAJ(a, b, c); \
        hh = g; g = f; f = e; e = d + _t1; \
        d = c; c = b; b = a; a = _t1 + _t2; \
    } while (0)

    _R0(0xe9b5dba5U, w3);  /* r3  */
    _R0(0x3956c25bU, w4);  /* r4  */
    _R0(0x59f111f1U, w5);  /* r5  */
    _R0(0x923f82a4U, w6);  /* r6  */
    _R0(0xab1c5ed5U, w7);  /* r7  */
    _R0(0xd807aa98U, w8);  /* r8  */
    _R0(0x12835b01U, w9);  /* r9  */
    _R0(0x243185beU, w10); /* r10 */
    #undef _R0

    out->sr10[0] = a; out->sr10[1] = b; out->sr10[2] = c;
    out->sr10[3] = d; out->sr10[4] = e; out->sr10[5] = f;
    out->r11_t1_base = hh + EP1(e) + CH(e, f, g) + 0x550c7dc3U; /* K[11] */
    out->r11_t2      = EP0(a) + MAJ(a, b, c);
    out->r12_h_k12   = g + 0x72be5d74U; /* K[12], W[12]=0 */
    out->r13_h_k13   = f + 0x80deb1feU; /* K[13], W[13]=0 */
    out->r14_h_k14   = e + 0x9bdc06a7U; /* K[14], W[14]=0 */
    out->w11_base    = h[7] << 24;

    uint32_t w16 = w9  + MLDSA_C_S0W1_W0;
    uint32_t w17 = w10 + MLDSA_C_S0W2_W1;
    uint32_t c18 = SIG1(w16) + SIG0(w3) + 0x676e6572U;
    uint32_t w19 = SIG1(w17) + SIG0(w4) + w3;
    uint32_t c20 = SIG0(w5) + w4;
    uint32_t w21 = SIG1(w19) + SIG0(w6) + w5;
    uint32_t c22 = SIG0(w7) + w6;
    uint32_t w23 = SIG1(w21) + w16 + SIG0(w8) + w7;
    uint32_t c24 = w17 + SIG0(w9) + w8;
    uint32_t c25 = SIG1(w23) + SIG0(w10) + w9;
    uint32_t c26 = w19 + w10;
    uint32_t c31 = SIG0(w16);
    uint32_t c32 = SIG0(w17) + w16;

    out->w16 = w16; out->w17 = w17; out->c18 = c18; out->w19 = w19;
    out->c20 = c20; out->w21 = w21; out->c22 = c22; out->w23 = w23;
    out->c24 = c24; out->c25 = c25; out->c26 = c26; out->c31 = c31; out->c32 = c32;
    out->w16_k16 = w16 + 0xe49b69c1U;
    out->w17_k17 = w17 + 0xefbe4786U;
    out->w19_k19 = w19 + 0x240ca1ccU;
    out->w21_k21 = w21 + 0x4a7484aaU;
    out->w23_k23 = w23 + 0x76f988daU;
}

static __device__ __forceinline__ uint32_t mldsa_doppler_count_be(const uint32_t dig[8])
{
    uint32_t m = 0U;
    if (dig[1] == (uint32_t)((int32_t)(dig[0] << 24) >> 31)) m++;
    if (dig[3] == (uint32_t)((int32_t)(dig[2] << 24) >> 31)) m++;
    if (dig[5] == (uint32_t)((int32_t)(dig[4] << 24) >> 31)) m++;
    if (dig[7] == (uint32_t)((int32_t)(dig[6] << 24) >> 31)) m++;
    return m;
}

/* Cold-path verification on fast-filter / Doppler hit:
   1. Recompute exact full 2-block SHA-256 digest (if needed for PREFIX_FAST).
   2. Verify exact base58 (single or multi) or Doppler segment count.
   3. Verify Ed25519 is_off_curve(addr); if CANONICAL, also verify every
      higher bump b' in (bump+1..255) is ON-curve!
   4. If valid, atomically claim d_done and write xi[32] || bump to d_out. */
template <bool MULTI, bool DOPPLER, bool CANONICAL>
static __device__ __noinline__ bool mldsa_k4_cold_verify(
    const uint32_t * __restrict__ pk_hash_ptr,
    uint32_t bump,
    const uint8_t * __restrict__ d_host_seed,
    uint64_t global_key_idx,
    const uint8_t * __restrict__ d_patterns,
    uint64_t patterns_len,
    uint32_t dop_required,
    int     * __restrict__ d_done,
    uint8_t * __restrict__ d_out)
{
    uint32_t pkh[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) pkh[i] = pk_hash_ptr[i];

    uint32_t dig[8];
    mldsa_derive_addr_slow(pkh, bump, dig);

    bool matched;
    if (DOPPLER) {
        matched = (mldsa_doppler_count_be(dig) >= dop_required);
    } else if (MULTI) {
        matched = fd_base58_check_match_any_32_words(dig);
    } else {
        const uint8_t *prefix = d_patterns;
        ulong prefix_len = 0UL;
        const uint8_t *suffix = d_patterns;
        ulong suffix_len = 0UL;
        if (patterns_len >= 4ULL) {
            uint32_t n_pat = 0U;
            memcpy(&n_pat, d_patterns, 4);
            if (n_pat == 1U) {
                prefix_len = d_patterns[6];
                prefix = d_patterns + 7;
                suffix_len = d_patterns[7 + prefix_len];
                suffix = d_patterns + 8 + prefix_len;
            }
        }
        matched = fd_base58_check_match_32_words(dig, prefix, prefix_len, suffix, suffix_len);
    }
    if (!matched) return false;

    /* Must be off-curve */
    if (!mldsa44_is_off_curve(dig)) return false;

    /* In canonical mode, all higher bumps in (bump+1..=255) must be ON-curve */
    if (CANONICAL) {
        for (uint32_t hi_b = bump + 1U; hi_b <= 255U; ++hi_b) {
            uint32_t hi_dig[8];
            mldsa_derive_addr_slow(pkh, hi_b, hi_dig);
            if (mldsa44_is_off_curve(hi_dig)) return false;
        }
    }

    if (atomicMax(d_done, 1) == 0) {
        uint64_t xi_le[4];
        mldsa_sha256_40_le(d_host_seed, global_key_idx, xi_le);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint64_t v = xi_le[i];
            d_out[8 * i + 0] = (uint8_t)(v      );
            d_out[8 * i + 1] = (uint8_t)(v >>  8);
            d_out[8 * i + 2] = (uint8_t)(v >> 16);
            d_out[8 * i + 3] = (uint8_t)(v >> 24);
            d_out[8 * i + 4] = (uint8_t)(v >> 32);
            d_out[8 * i + 5] = (uint8_t)(v >> 40);
            d_out[8 * i + 6] = (uint8_t)(v >> 48);
            d_out[8 * i + 7] = (uint8_t)(v >> 56);
        }
        d_out[32] = (uint8_t)bump;
        for (int i = 33; i < 40; ++i) d_out[i] = 0U;
    }
    return true;
}

/* Shared inner bump-hash body: reading directly from block/warp-uniform `sh` keeps
   all 29 hoisted constants in Uniform Registers (UR) -> 43 regs, 0 spills, 100% SM occ. */
template <bool MULTI, bool PREFIX_FAST, bool DOPPLER, bool CANONICAL>
static __device__ __forceinline__ bool mldsa_k4_eval_bump(
    const MldsaK4Precomp &sh,
    uint32_t bump,
    uint32_t one,
    const uint32_t * __restrict__ pkh_ptr,
    const uint8_t  * __restrict__ d_host_seed,
    const uint64_t * __restrict__ d_key_base,
    uint64_t batch_offset,
    uint32_t key,
    const uint8_t  * __restrict__ d_patterns,
    uint64_t patterns_len,
    uint32_t dop_required,
    int      * __restrict__ d_done,
    uint8_t  * __restrict__ d_out)
{
    const uint32_t w11 = sh.w11_base | (bump << 16);

    /* Rounds 0..11 completed in 3 adds */
    uint32_t t1_r11 = MLDSA_ADD_FMA(sh.r11_t1_base, w11, one);
    uint32_t a = MLDSA_ADD_FMA(sh.r11_t2, t1_r11, one);
    uint32_t b = sh.sr10[0], c = sh.sr10[1], d = sh.sr10[2];
    uint32_t e = MLDSA_ADD_FMA(sh.sr10[3], t1_r11, one);
    uint32_t f = sh.sr10[4], g = sh.sr10[5], h;

    /* Rounds 12..14 (W[12..14] = 0, h+K precomputed) */
    {
        uint32_t _t1 = MLDSA_ADD_FMA(sh.r12_h_k12, CH(e, f, g), one);
        _t1 = MLDSA_ADD_FMA(_t1, EP1(e), one);
        uint32_t _t2 = MLDSA_ADD_FMA(EP0(a), MAJ(a, b, c), one);
        h = g; g = f; f = e;
        e = MLDSA_ADD_FMA(d, _t1, one);
        d = c; c = b; b = a;
        a = MLDSA_ADD_FMA(_t1, _t2, one);
    }
    {
        uint32_t _t1 = MLDSA_ADD_FMA(sh.r13_h_k13, CH(e, f, g), one);
        _t1 = MLDSA_ADD_FMA(_t1, EP1(e), one);
        uint32_t _t2 = MLDSA_ADD_FMA(EP0(a), MAJ(a, b, c), one);
        h = g; g = f; f = e;
        e = MLDSA_ADD_FMA(d, _t1, one);
        d = c; c = b; b = a;
        a = MLDSA_ADD_FMA(_t1, _t2, one);
    }
    {
        uint32_t _t1 = MLDSA_ADD_FMA(sh.r14_h_k14, CH(e, f, g), one);
        _t1 = MLDSA_ADD_FMA(_t1, EP1(e), one);
        uint32_t _t2 = MLDSA_ADD_FMA(EP0(a), MAJ(a, b, c), one);
        h = g; g = f; f = e;
        e = MLDSA_ADD_FMA(d, _t1, one);
        d = c; c = b; b = a;
        a = MLDSA_ADD_FMA(_t1, _t2, one);
    }
    /* Round 15 (W[15] = 0, K[15] = 0xc19bf174U) */
    MLDSA_SHA_R_WK_FMA(0xc19bf174U, one);

    /* Rolling message schedule W[0..15] populated with W[16..31] */
    uint32_t W[16];
    W[0] = sh.w16;
    MLDSA_SHA_R_WK_FMA(sh.w16_k16, one); /* r16 */

    W[1] = sh.w17;
    MLDSA_SHA_R_WK_FMA(sh.w17_k17, one); /* r17 */

    uint32_t w18 = MLDSA_ADD_FMA(sh.c18, w11, one); W[2] = w18;
    MLDSA_SHA_R_FMA(0x0fc19dc6U, w18, one); /* r18 */

    W[3] = sh.w19;
    MLDSA_SHA_R_WK_FMA(sh.w19_k19, one); /* r19 */

    uint32_t w20 = MLDSA_ADD_FMA(SIG1(w18), sh.c20, one); W[4] = w20;
    MLDSA_SHA_R_FMA(0x2de92c6fU, w20, one); /* r20 */

    W[5] = sh.w21;
    MLDSA_SHA_R_WK_FMA(sh.w21_k21, one); /* r21 */

    uint32_t w22 = MLDSA_ADD_FMA(SIG1(w20), sh.c22, one); W[6] = w22;
    MLDSA_SHA_R_FMA(0x5cb0a9dcU, w22, one); /* r22 */

    W[7] = sh.w23;
    MLDSA_SHA_R_WK_FMA(sh.w23_k23, one); /* r23 */

    uint32_t w24 = MLDSA_ADD_FMA(SIG1(w22), sh.c24, one); W[8] = w24;
    MLDSA_SHA_R_FMA(0x983e5152U, w24, one); /* r24 */

    uint32_t w25 = MLDSA_ADD_FMA(w18, sh.c25, one); W[9] = w25;
    MLDSA_SHA_R_FMA(0xa831c66dU, w25, one); /* r25 */

    uint32_t w26 = MLDSA_ADD_FMA(MLDSA_ADD_FMA(SIG1(w24), SIG0(w11), one), sh.c26, one); W[10] = w26;
    MLDSA_SHA_R_FMA(0xb00327c8U, w26, one); /* r26 */

    uint32_t w27 = MLDSA_ADD_FMA(MLDSA_ADD_FMA(SIG1(w25), w20, one), w11, one); W[11] = w27;
    MLDSA_SHA_R_FMA(0xbf597fc7U, w27, one); /* r27 */

    uint32_t w28 = MLDSA_ADD_FMA(SIG1(w26), sh.w21, one); W[12] = w28;
    MLDSA_SHA_R_FMA(0xc6e00bf3U, w28, one); /* r28 */

    uint32_t w29 = MLDSA_ADD_FMA(SIG1(w27), w22, one); W[13] = w29;
    MLDSA_SHA_R_FMA(0xd5a79147U, w29, one); /* r29 */

    uint32_t w30 = MLDSA_ADD_FMA(SIG1(w28), sh.w23, one); W[14] = w30;
    MLDSA_SHA_R_FMA(0x06ca6351U, w30, one); /* r30 */

    uint32_t w31 = MLDSA_ADD_FMA(MLDSA_ADD_FMA(SIG1(w29), w24, one), sh.c31, one); W[15] = w31;
    MLDSA_SHA_R_FMA(0x14292967U, w31, one); /* r31 */

    /* r32 uses hoisted c32 = SIG0(w17) + w16 */
    {
        uint32_t _w32 = MLDSA_ADD_FMA(MLDSA_ADD_FMA(SIG1(w30), w25, one), sh.c32, one);
        W[0] = _w32;
        MLDSA_SHA_R_FMA(0x27b70a85U, _w32, one);
    }

    /* Block-0 rounds 33..63 */
    MLDSA_SHA_R_ROLL_FMA(0x2e1b2138U, 33, one);
    MLDSA_SHA_R_ROLL_FMA(0x4d2c6dfcU, 34, one); MLDSA_SHA_R_ROLL_FMA(0x53380d13U, 35, one);
    MLDSA_SHA_R_ROLL_FMA(0x650a7354U, 36, one); MLDSA_SHA_R_ROLL_FMA(0x766a0abbU, 37, one);
    MLDSA_SHA_R_ROLL_FMA(0x81c2c92eU, 38, one); MLDSA_SHA_R_ROLL_FMA(0x92722c85U, 39, one);
    MLDSA_SHA_R_ROLL_FMA(0xa2bfe8a1U, 40, one); MLDSA_SHA_R_ROLL_FMA(0xa81a664bU, 41, one);
    MLDSA_SHA_R_ROLL_FMA(0xc24b8b70U, 42, one); MLDSA_SHA_R_ROLL_FMA(0xc76c51a3U, 43, one);
    MLDSA_SHA_R_ROLL_FMA(0xd192e819U, 44, one); MLDSA_SHA_R_ROLL_FMA(0xd6990624U, 45, one);
    MLDSA_SHA_R_ROLL_FMA(0xf40e3585U, 46, one); MLDSA_SHA_R_ROLL_FMA(0x106aa070U, 47, one);
    MLDSA_SHA_R_ROLL_FMA(0x19a4c116U, 48, one); MLDSA_SHA_R_ROLL_FMA(0x1e376c08U, 49, one);
    MLDSA_SHA_R_ROLL_FMA(0x2748774cU, 50, one); MLDSA_SHA_R_ROLL_FMA(0x34b0bcb5U, 51, one);
    MLDSA_SHA_R_ROLL_FMA(0x391c0cb3U, 52, one); MLDSA_SHA_R_ROLL_FMA(0x4ed8aa4aU, 53, one);
    MLDSA_SHA_R_ROLL_FMA(0x5b9cca4fU, 54, one); MLDSA_SHA_R_ROLL_FMA(0x682e6ff3U, 55, one);
    MLDSA_SHA_R_ROLL_FMA(0x748f82eeU, 56, one); MLDSA_SHA_R_ROLL_FMA(0x78a5636fU, 57, one);
    MLDSA_SHA_R_ROLL_FMA(0x84c87814U, 58, one); MLDSA_SHA_R_ROLL_FMA(0x8cc70208U, 59, one);
    MLDSA_SHA_R_ROLL_FMA(0x90befffaU, 60, one); MLDSA_SHA_R_ROLL_FMA(0xa4506cebU, 61, one);
    MLDSA_SHA_R_ROLL_FMA(0xbef9a3f7U, 62, one); MLDSA_SHA_R_ROLL_FMA(0xc67178f2U, 63, one);

    uint32_t s0 = MLDSA_ADD_FMA(a, 0x6a09e667U, one);
    uint32_t s1 = MLDSA_ADD_FMA(b, 0xbb67ae85U, one);
    uint32_t s2 = MLDSA_ADD_FMA(c, 0x3c6ef372U, one);
    uint32_t s3 = MLDSA_ADD_FMA(d, 0xa54ff53aU, one);
    uint32_t s4 = MLDSA_ADD_FMA(e, 0x510e527fU, one);
    uint32_t s5 = MLDSA_ADD_FMA(f, 0x9b05688cU, one);
    uint32_t s6 = MLDSA_ADD_FMA(g, 0x1f83d9abU, one);
    uint32_t s7 = MLDSA_ADD_FMA(h, 0x5be0cd19U, one);

    /* Block 1: 100% precomputed W1[r] + K[r] in __constant__ memory */
    a = s0; b = s1; c = s2; d = s3;
    e = s4; f = s5; g = s6; h = s7;

    #pragma unroll
    for (int r = 0; r < 63; ++r) {
        MLDSA_SHA_R_WK_FMA(d_mldsa_w1_k[r], one);
    }

    bool maybe;
    if (!DOPPLER && PREFIX_FAST) {
        uint32_t t1 = MLDSA_ADD_FMA(h, d_mldsa_w1_k[63], one);
        t1 = MLDSA_ADD_FMA(t1, CH(e, f, g), one);
        t1 = MLDSA_ADD_FMA(t1, EP1(e), one);
        uint32_t t2 = MLDSA_ADD_FMA(EP0(a), MAJ(a, b, c), one);
        uint32_t o0 = MLDSA_ADD_FMA(s0, MLDSA_ADD_FMA(t1, t2, one), one);
        maybe = vanity_ff_check_prefix32(o0);
    } else {
        MLDSA_SHA_R_WK_FMA(d_mldsa_w1_k[63], one);
        uint32_t dig[8] = {
            MLDSA_ADD_FMA(s0, a, one), MLDSA_ADD_FMA(s1, b, one),
            MLDSA_ADD_FMA(s2, c, one), MLDSA_ADD_FMA(s3, d, one),
            MLDSA_ADD_FMA(s4, e, one), MLDSA_ADD_FMA(s5, f, one),
            MLDSA_ADD_FMA(s6, g, one), MLDSA_ADD_FMA(s7, h, one)
        };
        if (DOPPLER) {
            maybe = (mldsa_doppler_count_be(dig) >= dop_required);
        } else {
            maybe = vanity_ff_maybe_match(dig);
        }
    }

    if (__builtin_expect(maybe, 0)) {
        uint64_t gkey_idx = *d_key_base + batch_offset + (uint64_t)key;
        if (mldsa_k4_cold_verify<MULTI, DOPPLER, CANONICAL>(
                pkh_ptr, bump, d_host_seed, gkey_idx,
                d_patterns, patterns_len,
                dop_required, d_done, d_out)) {
            return true;
        }
    }
    return false;
}

/* K4 Any-bump mode: 1 block (128 threads) = 1 key, 2 bumps/thread, scalar block-uniform
   __shared__ MldsaK4Precomp sh -> 43 regs, 0 spills, 1024+ threads/SM! */
template <bool MULTI, bool PREFIX_FAST, bool DOPPLER>
static __global__ void __launch_bounds__(128, 8)
k_mldsa44_k4_any(
    const uint8_t  * __restrict__ d_host_seed,
    const uint64_t * __restrict__ d_key_base,
    uint64_t batch_offset,
    const uint32_t * __restrict__ d_pk_hash,
    const uint8_t  * __restrict__ d_patterns,
    uint64_t patterns_len,
    uint32_t dop_required,
    uint32_t fma_one,
    int      * __restrict__ d_done,
    unsigned long long * __restrict__ d_count,
    uint8_t  * __restrict__ d_out)
{
    if (__ldg(d_done) != 0) return;

    __shared__ MldsaK4Precomp sh;

    const uint32_t tid = threadIdx.x;
    const uint32_t key = blockIdx.x;
    const uint32_t *pkh_ptr = d_pk_hash + (size_t)key * 8;

    if (tid == 0U) {
        uint32_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = __ldg(pkh_ptr + i);
        mldsa_k4_build_precomp(h, &sh);
    }
    __syncthreads();

    for (uint32_t it = 0U; it < 2U; ++it) {
        const uint32_t bump = 255U - (tid * 2U + it);
        if (mldsa_k4_eval_bump<MULTI, PREFIX_FAST, DOPPLER, false>(
                sh, bump, fma_one, pkh_ptr, d_host_seed, d_key_base, batch_offset,
                key, d_patterns, patterns_len, dop_required, d_done, d_out)) {
            break;
        }
    }

    if (blockIdx.x == 0U && tid == 0U) {
        atomicAdd(d_count, (unsigned long long)MLDSA44_BATCH_KEYS * 256ULL);
    }
}

/* K4 Canonical-bump mode: 256 threads/block = 32 keys/block (8 threads/key,
   sweeping bumps 255..248 which cover 99.61% of canonical bumps). */
template <bool MULTI, bool PREFIX_FAST, bool DOPPLER>
static __global__ void __launch_bounds__(256, 3)
k_mldsa44_k4_canonical(
    const uint8_t  * __restrict__ d_host_seed,
    const uint64_t * __restrict__ d_key_base,
    uint64_t batch_offset,
    const uint32_t * __restrict__ d_pk_hash,
    const uint8_t  * __restrict__ d_patterns,
    uint64_t patterns_len,
    uint32_t dop_required,
    uint32_t fma_one,
    int      * __restrict__ d_done,
    unsigned long long * __restrict__ d_count,
    uint8_t  * __restrict__ d_out)
{
    if (__ldg(d_done) != 0) return;

    __shared__ MldsaK4Precomp sh[32];

    const uint32_t tid      = threadIdx.x;
    const uint32_t grp      = tid >> 3;
    const uint32_t grp_lane = tid & 7U;
    const uint32_t key      = blockIdx.x * 32U + grp;
    const uint32_t *pkh_ptr = d_pk_hash + (size_t)key * 8;

    if (grp_lane == 0U) {
        uint32_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = __ldg(pkh_ptr + i);
        mldsa_k4_build_precomp(h, &sh[grp]);
    }
    __syncwarp();

    const uint32_t bump = 255U - grp_lane;
    mldsa_k4_eval_bump<MULTI, PREFIX_FAST, DOPPLER, true>(
        sh[grp], bump, fma_one, pkh_ptr, d_host_seed, d_key_base, batch_offset,
        key, d_patterns, patterns_len, dop_required, d_done, d_out);

    if (blockIdx.x == 0U && tid == 0U) {
        atomicAdd(d_count, (unsigned long long)MLDSA44_BATCH_KEYS);
    }
}

#undef MLDSA_ADD_FMA
#undef MLDSA_SHA_R_WK_FMA
#undef MLDSA_SHA_R_FMA
#undef MLDSA_ROLL_W_FMA
#undef MLDSA_SHA_R_ROLL_FMA

static __global__ void k_mldsa44_advance_base(
    uint64_t * __restrict__ d_key_base,
    const int * __restrict__ d_done,
    uint64_t delta)
{
    if (*d_done == 0) {
        *d_key_base += delta;
    }
}

/* ─── Host persistent context & CUDA Graph double-buffered slice runner ───── */

typedef struct {
    int device_id;
    cudaStream_t stream;
    cudaEvent_t ev[2];
    int ev_in_flight[2];
    int ev_head;
    int ev_count;
    int stopping;

    /* Per-context device buffers (L2-resident intermediates + state) */
    uint8_t  *d_host_seed;   /* 32 B */
    uint8_t  *d_patterns;    /* patterns_len B (NULL for Doppler) */
    uint64_t  patterns_len;
    uint64_t *d_key_base;    /* 8 B */
    int      *d_done;        /* 4 B */
    unsigned long long *d_count; /* 8 B */
    uint8_t  *d_out;         /* 40 B: xi[32] || bump[1] || pad[7] */

    uint64_t *d_rho;         /* B * 32 B */
    uint64_t *d_rhop;        /* B * 64 B */
    int32_t  *d_s1_hat;      /* B * 4096 B ([B/8][4][256][8]) */
    uint32_t *d_s2_packed;   /* B * 512 B */
    uint32_t *d_pk_t1_be;    /* B * 1280 B (replaces 4096 B d_t_hat!) */
    uint32_t *d_pk_hash;     /* B * 32 B */

    /* Pinned host mirror for non-blocking done check after each chunk */
    int *h_done;

    /* Captured CUDA graph of MLDSA44_CHUNK_BATCHES batches */
    cudaGraph_t     graph;
    cudaGraphExec_t graph_exec;

    int multi;
    int prefix_fast;
    int doppler;
    int canonical;
    uint32_t dop_required;

    uint64_t slice_start_ns;
} GpuMldsa44Ctx;

static uint64_t mldsa44_host_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void mldsa44_check_cuda(cudaError_t err, const char *who, int dev)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "%s(%d): CUDA error: %s\n", who, dev, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

static void mldsa44_enqueue_k4(GpuMldsa44Ctx *ctx, uint64_t batch_offset, cudaStream_t stream)
{
    const uint32_t fma_one = 1U;

    #define LAUNCH_K4_ANY(M, PF, D) \
        k_mldsa44_k4_any<M, PF, D><<<MLDSA44_BATCH_KEYS, 128, 0, stream>>>( \
            ctx->d_host_seed, ctx->d_key_base, batch_offset, ctx->d_pk_hash, \
            ctx->d_patterns, ctx->patterns_len, ctx->dop_required, fma_one, \
            ctx->d_done, ctx->d_count, ctx->d_out)

    #define LAUNCH_K4_CAN(M, PF, D) \
        k_mldsa44_k4_canonical<M, PF, D><<<MLDSA44_BATCH_KEYS / 32, 256, 0, stream>>>( \
            ctx->d_host_seed, ctx->d_key_base, batch_offset, ctx->d_pk_hash, \
            ctx->d_patterns, ctx->patterns_len, ctx->dop_required, fma_one, \
            ctx->d_done, ctx->d_count, ctx->d_out)

    if (ctx->doppler) {
        if (ctx->canonical) { LAUNCH_K4_CAN(false, false, true); }
        else                { LAUNCH_K4_ANY(false, false, true); }
    } else if (ctx->multi) {
        if (ctx->prefix_fast) {
            if (ctx->canonical) { LAUNCH_K4_CAN(true, true, false); }
            else                { LAUNCH_K4_ANY(true, true, false); }
        } else {
            if (ctx->canonical) { LAUNCH_K4_CAN(true, false, false); }
            else                { LAUNCH_K4_ANY(true, false, false); }
        }
    } else {
        if (ctx->prefix_fast) {
            if (ctx->canonical) { LAUNCH_K4_CAN(false, true, false); }
            else                { LAUNCH_K4_ANY(false, true, false); }
        } else {
            if (ctx->canonical) { LAUNCH_K4_CAN(false, false, false); }
            else                { LAUNCH_K4_ANY(false, false, false); }
        }
    }
    #undef LAUNCH_K4_ANY
    #undef LAUNCH_K4_CAN
}

static void mldsa44_build_chunk_graph(GpuMldsa44Ctx *ctx)
{
    const uint32_t fma_one = 1U;

    mldsa44_check_cuda(
        cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeGlobal),
        "mldsa44_build_chunk_graph:begin", ctx->device_id);

    for (int b = 0; b < MLDSA44_CHUNK_BATCHES; ++b) {
        uint64_t boff = (uint64_t)b * (uint64_t)MLDSA44_BATCH_KEYS;

        k_mldsa44_k0_seed_expand<<<MLDSA44_BATCH_KEYS / 128, 128, 0, ctx->stream>>>(
            ctx->d_host_seed, ctx->d_key_base, boff, ctx->d_done,
            ctx->d_rho, ctx->d_rhop);

        k_mldsa44_k1_expand_s_ntt<<<MLDSA44_BATCH_KEYS / 32, 256, 0, ctx->stream>>>(
            ctx->d_done, ctx->d_rhop, ctx->d_s1_hat, ctx->d_s2_packed);

        k_mldsa44_k2_expand_a_mac<<<MLDSA44_BATCH_KEYS / 8, 128, 0, ctx->stream>>>(
            ctx->d_done, ctx->d_rho, ctx->d_s1_hat, ctx->d_s2_packed, ctx->d_pk_t1_be);

        k_mldsa44_k3_intt_pkhash<<<MLDSA44_BATCH_KEYS / 32, 32, 0, ctx->stream>>>(
            ctx->d_done, ctx->d_rho, ctx->d_pk_t1_be, ctx->d_pk_hash, fma_one);

        mldsa44_enqueue_k4(ctx, boff, ctx->stream);
    }

    k_mldsa44_advance_base<<<1, 1, 0, ctx->stream>>>(
        ctx->d_key_base, ctx->d_done,
        (uint64_t)MLDSA44_CHUNK_BATCHES * (uint64_t)MLDSA44_BATCH_KEYS);

    cudaMemcpyAsync(ctx->h_done, ctx->d_done, sizeof(int),
                    cudaMemcpyDeviceToHost, ctx->stream);

    mldsa44_check_cuda(
        cudaStreamEndCapture(ctx->stream, &ctx->graph),
        "mldsa44_build_chunk_graph:end", ctx->device_id);

    mldsa44_check_cuda(
        cudaGraphInstantiate(&ctx->graph_exec, ctx->graph, NULL, NULL, 0),
        "mldsa44_build_chunk_graph:instantiate", ctx->device_id);
}

static GpuMldsa44Ctx* mldsa44_init_common(
    int id,
    uint8_t *patterns, uint64_t patterns_len,
    bool case_insensitive,
    int doppler, uint32_t required_segments,
    int canonical_bump)
{
    mldsa44_check_cuda(cudaSetDevice(id), "mldsa44_init:setDevice", id);

    GpuMldsa44Ctx *ctx = (GpuMldsa44Ctx *)calloc(1, sizeof(GpuMldsa44Ctx));
    if (!ctx) {
        fprintf(stderr, "mldsa44_init(%d): calloc failed\n", id);
        exit(EXIT_FAILURE);
    }
    ctx->device_id    = id;
    ctx->doppler      = doppler;
    ctx->canonical    = canonical_bump ? 1 : 0;
    ctx->dop_required = required_segments;

    if (!doppler) {
        uint32_t n_pat = 0U;
        if (patterns_len >= 4ULL) memcpy(&n_pat, patterns, 4);
        ctx->multi = (n_pat > 1U) ? 1 : 0;
        if (ctx->multi) {
            vanity_upload_pattern_table(patterns, patterns_len);
        }
        vanity_upload_fast_filter(patterns, patterns_len, case_insensitive);

        uint32_t ff_mode = 0U;
        cudaMemcpyFromSymbol(&ff_mode, d_ff_mode, sizeof(ff_mode));
        ctx->prefix_fast = (ff_mode == 1U) ? 1 : 0;

        static const char alphabet_normal[59] =
            "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        static const char alphabet_ci[59] =
            "123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";
        const char *alphabet = case_insensitive ? alphabet_ci : alphabet_normal;
        uint8_t host_match_lut[58];
        for (int i = 0; i < 58; ++i) {
            host_match_lut[i] = (uint8_t)i;
            for (int j = 0; j < i; ++j) {
                if (alphabet[j] == alphabet[i]) {
                    host_match_lut[i] = (uint8_t)j;
                    break;
                }
            }
        }
        cudaMemcpyToSymbol(d_match_lut, host_match_lut, sizeof(host_match_lut));
    }

    mldsa44_check_cuda(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking),
                       "mldsa44_init:stream", id);
    mldsa44_check_cuda(cudaEventCreateWithFlags(&ctx->ev[0], cudaEventDisableTiming),
                       "mldsa44_init:ev0", id);
    mldsa44_check_cuda(cudaEventCreateWithFlags(&ctx->ev[1], cudaEventDisableTiming),
                       "mldsa44_init:ev1", id);

    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_host_seed, 32), "mldsa44_init:seed", id);
    if (!doppler && patterns_len > 0ULL) {
        mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_patterns, patterns_len), "mldsa44_init:pat", id);
        mldsa44_check_cuda(cudaMemcpy(ctx->d_patterns, patterns, patterns_len, cudaMemcpyHostToDevice),
                           "mldsa44_init:pat_cpy", id);
        ctx->patterns_len = patterns_len;
    }
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_key_base, sizeof(uint64_t)), "mldsa44_init:key_base", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_done, sizeof(int)), "mldsa44_init:done", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_count, sizeof(unsigned long long)), "mldsa44_init:count", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_out, 40), "mldsa44_init:out", id);

    const size_t B = (size_t)MLDSA44_BATCH_KEYS;
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_rho,       B * 4 * sizeof(uint64_t)),     "mldsa44_init:rho", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_rhop,      B * 8 * sizeof(uint64_t)),     "mldsa44_init:rhop", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_s1_hat,    B * 4 * 256 * sizeof(int32_t)),"mldsa44_init:s1", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_s2_packed, B * 4 * 32 * sizeof(uint32_t)),"mldsa44_init:s2", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_pk_t1_be,  B * 320 * sizeof(uint32_t)),   "mldsa44_init:t1", id);
    mldsa44_check_cuda(cudaMalloc((void **)&ctx->d_pk_hash,   B * 8 * sizeof(uint32_t)),     "mldsa44_init:pkh", id);

    mldsa44_check_cuda(cudaHostAlloc((void **)&ctx->h_done, sizeof(int), cudaHostAllocDefault),
                       "mldsa44_init:h_done", id);
    *ctx->h_done = 0;

    mldsa44_build_chunk_graph(ctx);
    return ctx;
}

static void mldsa44_enqueue_chunk(GpuMldsa44Ctx *ctx)
{
    int slot = (ctx->ev_head + ctx->ev_count) & 1;
    mldsa44_check_cuda(cudaGraphLaunch(ctx->graph_exec, ctx->stream),
                       "mldsa44_enqueue_chunk:graphLaunch", ctx->device_id);
    mldsa44_check_cuda(cudaEventRecord(ctx->ev[slot], ctx->stream),
                       "mldsa44_enqueue_chunk:eventRecord", ctx->device_id);
    ctx->ev_in_flight[slot] = 1;
    ctx->ev_count++;
}

static void mldsa44_launch_common(GpuMldsa44Ctx *ctx, uint8_t *seed)
{
    mldsa44_check_cuda(cudaSetDevice(ctx->device_id), "mldsa44_launch:setDevice", ctx->device_id);

    mldsa44_check_cuda(
        cudaMemcpyAsync(ctx->d_host_seed, seed, 32, cudaMemcpyHostToDevice, ctx->stream),
        "mldsa44_launch:seed", ctx->device_id);
    cudaMemsetAsync(ctx->d_out,      0, 40, ctx->stream);
    cudaMemsetAsync(ctx->d_done,     0, sizeof(int), ctx->stream);
    cudaMemsetAsync(ctx->d_count,    0, sizeof(unsigned long long), ctx->stream);
    cudaMemsetAsync(ctx->d_key_base, 0, sizeof(uint64_t), ctx->stream);

    *ctx->h_done = 0;
    ctx->ev_head = 0;
    ctx->ev_count = 0;
    ctx->ev_in_flight[0] = 0;
    ctx->ev_in_flight[1] = 0;
    ctx->stopping = 0;
    ctx->slice_start_ns = mldsa44_host_now_ns();

    /* Queue 2 chunks back-to-back so the GPU stays 100% saturated with zero bubbles */
    mldsa44_enqueue_chunk(ctx);
    mldsa44_enqueue_chunk(ctx);
}

static int mldsa44_query_common(GpuMldsa44Ctx *ctx)
{
    cudaSetDevice(ctx->device_id);

    while (ctx->ev_count > 0) {
        int slot = ctx->ev_head;
        cudaError_t q = cudaEventQuery(ctx->ev[slot]);
        if (q == cudaErrorNotReady) {
            return 0;
        }
        mldsa44_check_cuda(q, "mldsa44_query:eventQuery", ctx->device_id);

        ctx->ev_in_flight[slot] = 0;
        ctx->ev_head = (ctx->ev_head + 1) & 1;
        ctx->ev_count--;

        if (*ctx->h_done != 0 || (mldsa44_host_now_ns() - ctx->slice_start_ns >= MLDSA44_SLICE_NS)) {
            ctx->stopping = 1;
        }
        if (!ctx->stopping) {
            mldsa44_enqueue_chunk(ctx);
        }
    }

    return 1;
}

static void mldsa44_read_common(GpuMldsa44Ctx *ctx, uint8_t *out)
{
    cudaSetDevice(ctx->device_id);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(out, ctx->d_out, 40, cudaMemcpyDeviceToHost);
    cudaMemcpy(out + 40, ctx->d_count, 8, cudaMemcpyDeviceToHost);
}

static void mldsa44_destroy_common(GpuMldsa44Ctx *ctx)
{
    cudaSetDevice(ctx->device_id);
    cudaStreamSynchronize(ctx->stream);
    cudaGraphExecDestroy(ctx->graph_exec);
    cudaGraphDestroy(ctx->graph);
    cudaEventDestroy(ctx->ev[0]);
    cudaEventDestroy(ctx->ev[1]);
    cudaStreamDestroy(ctx->stream);
    cudaFreeHost(ctx->h_done);
    cudaFree(ctx->d_pk_hash);
    cudaFree(ctx->d_pk_t1_be);
    cudaFree(ctx->d_s2_packed);
    cudaFree(ctx->d_s1_hat);
    cudaFree(ctx->d_rhop);
    cudaFree(ctx->d_rho);
    cudaFree(ctx->d_out);
    cudaFree(ctx->d_count);
    cudaFree(ctx->d_done);
    cudaFree(ctx->d_key_base);
    if (ctx->d_patterns) cudaFree(ctx->d_patterns);
    cudaFree(ctx->d_host_seed);
    free(ctx);
}

/* ─── Public extern "C" ABI (mldsa44.h) ───────────────────────────────────── */

extern "C" void* gpu_mldsa44_init(
    int id, uint8_t *patterns, uint64_t patterns_len,
    bool case_insensitive, int canonical_bump)
{
    return (void *)mldsa44_init_common(
        id, patterns, patterns_len, case_insensitive, 0, 0U, canonical_bump);
}

extern "C" void gpu_mldsa44_launch(void *opaque, uint8_t *seed)
{
    mldsa44_launch_common((GpuMldsa44Ctx *)opaque, seed);
}

extern "C" int gpu_mldsa44_query(void *opaque)
{
    return mldsa44_query_common((GpuMldsa44Ctx *)opaque);
}

extern "C" void gpu_mldsa44_read(void *opaque, uint8_t *out)
{
    mldsa44_read_common((GpuMldsa44Ctx *)opaque, out);
}

extern "C" void gpu_mldsa44_destroy(void *opaque)
{
    mldsa44_destroy_common((GpuMldsa44Ctx *)opaque);
}

extern "C" void gpu_mldsa44_set_active_mask(void *opaque, unsigned long long mask)
{
    GpuMldsa44Ctx *ctx = (GpuMldsa44Ctx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpyToSymbol(d_active_mask, &mask, sizeof(mask));
}

extern "C" void* gpu_mldsa44_doppler_init(
    int id, uint32_t required_segments, int canonical_bump)
{
    return (void *)mldsa44_init_common(
        id, NULL, 0ULL, false, 1, required_segments, canonical_bump);
}

extern "C" void gpu_mldsa44_doppler_launch(void *opaque, uint8_t *seed)
{
    mldsa44_launch_common((GpuMldsa44Ctx *)opaque, seed);
}

extern "C" int gpu_mldsa44_doppler_query(void *opaque)
{
    return mldsa44_query_common((GpuMldsa44Ctx *)opaque);
}

extern "C" void gpu_mldsa44_doppler_read(void *opaque, uint8_t *out)
{
    mldsa44_read_common((GpuMldsa44Ctx *)opaque, out);
}

extern "C" void gpu_mldsa44_doppler_destroy(void *opaque)
{
    mldsa44_destroy_common((GpuMldsa44Ctx *)opaque);
}

/* ─── Optional standalone test hooks (only compiled with -DMLDSA44_TESTING) ─ */
#ifdef MLDSA44_TESTING

static __device__ __forceinline__ int8_t mldsa_coeff_from_nibble(uint32_t t)
{
    /* Assumes t < 15: returns 2 - (t % 5) in [-2, 2]. */
    return (int8_t)((t >= 10U) ? (12 - (int32_t)t)
                  : ((t >= 5U) ? (7 - (int32_t)t)
                               : (2 - (int32_t)t)));
}

static __global__ void k_test_kat_k1(
    const uint8_t *d_seeds, /* 32 * 32 B */
    uint64_t *d_rho, int32_t *d_s1_hat, uint32_t *d_s2_packed)
{
    __shared__ uint64_t sh_rhop[32][8];
    __shared__ int8_t   sh_s1[128][256];
    const uint32_t tid = threadIdx.x;

    if (tid < 32U) {
        const uint8_t *xi = d_seeds + tid * 32U;
        uint64_t st[25];
        for (int i = 0; i < 4; ++i) {
            uint64_t v = 0ULL;
            for (int b = 0; b < 8; ++b) v |= ((uint64_t)xi[i * 8 + b]) << (b * 8);
            st[i] = v;
        }
        st[4] = 0x00000000001F0404ULL;
        for (int i = 5; i < 16; ++i) st[i] = 0ULL;
        st[16] = 0x8000000000000000ULL;
        for (int i = 17; i < 25; ++i) st[i] = 0ULL;
        mldsa_keccak_f1600(st);
        for (int i = 0; i < 4; ++i) d_rho[tid * 4U + i] = st[i];
        for (int i = 0; i < 8; ++i) sh_rhop[tid][i] = st[4 + i];
    }
    __syncthreads();

    const uint32_t lkey  = tid >> 3;
    const uint32_t nonce = tid & 7U;
    uint64_t st[25];
    for (int i = 0; i < 8; ++i) st[i] = sh_rhop[lkey][i];
    st[8] = (uint64_t)nonce | (0x1FULL << 16);
    for (int i = 9; i < 16; ++i) st[i] = 0ULL;
    st[16] = 0x8000000000000000ULL;
    for (int i = 17; i < 25; ++i) st[i] = 0ULL;

    if (nonce < 4U) {
        int8_t *dst = sh_s1[lkey * 4U + nonce];
        uint32_t cnt = 0U;
        while (cnt < 256U) {
            mldsa_keccak_f1600(st);
            for (int w = 0; w < 17 && cnt < 256U; ++w) {
                uint64_t lw = st[w];
                for (int nib = 0; nib < 16; ++nib) {
                    uint32_t t = (uint32_t)(lw & 0xFULL);
                    lw >>= 4;
                    if (t < 15U && cnt < 256U) dst[cnt++] = mldsa_coeff_from_nibble(t);
                }
            }
        }
    } else {
        uint32_t *dst = d_s2_packed + (lkey * 4U + (nonce - 4U)) * 32U;
        uint32_t cnt = 0U, pack = 0U;
        while (cnt < 256U) {
            mldsa_keccak_f1600(st);
            for (int w = 0; w < 17 && cnt < 256U; ++w) {
                uint64_t lw = st[w];
                for (int nib = 0; nib < 16; ++nib) {
                    uint32_t t = (uint32_t)(lw & 0xFULL);
                    lw >>= 4;
                    if (t < 15U && cnt < 256U) {
                        uint32_t enc = (uint32_t)(mldsa_coeff_from_nibble(t) + 2);
                        pack |= (enc << ((cnt & 7U) << 2));
                        cnt++;
                        if ((cnt & 7U) == 0U) { dst[(cnt >> 3) - 1U] = pack; pack = 0U; }
                    }
                }
            }
        }
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31U;
    for (uint32_t p = warp_id; p < 128U; p += 8U) {
        const uint32_t lk = p >> 2;
        const uint32_t j_idx = p & 3U;
        int32_t a[8];
        for (int r = 0; r < 8; ++r) a[r] = (int32_t)sh_s1[p][lane * 8U + r];
        mldsa_warp_ntt(a, lane);
        int4 *dst4 = reinterpret_cast<int4 *>(d_s1_hat + ((size_t)lk * 4 + j_idx) * 256);
        dst4[lane * 2U + 0U] = make_int4(a[0], a[1], a[2], a[3]);
        dst4[lane * 2U + 1U] = make_int4(a[4], a[5], a[6], a[7]);
    }
}

static __global__ void k_test_k4_all_bumps(
    const uint32_t *d_pkh, uint32_t *d_addrs_fast, uint32_t *d_addrs_slow, uint8_t *d_off_curve)
{
    __shared__ MldsaK4Precomp sh;
    uint32_t tid = threadIdx.x;
    if (tid == 0U) {
        uint32_t h[8];
        for (int i = 0; i < 8; ++i) h[i] = d_pkh[i];
        mldsa_k4_build_precomp(h, &sh);
    }
    __syncthreads();

    uint32_t bump = tid;
    uint32_t one = 1U;
    uint32_t w11 = sh.w11_base | (bump << 16);

    uint32_t t1_r11 = vanity_add_fma(sh.r11_t1_base, w11, one);
    uint32_t a = vanity_add_fma(sh.r11_t2, t1_r11, one);
    uint32_t b = sh.sr10[0], c = sh.sr10[1], d = sh.sr10[2];
    uint32_t e = vanity_add_fma(sh.sr10[3], t1_r11, one);
    uint32_t f = sh.sr10[4], g = sh.sr10[5], h;

    { uint32_t _t1 = sh.r12_h_k12 + CH(e,f,g) + EP1(e), _t2 = EP0(a) + MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    { uint32_t _t1 = sh.r13_h_k13 + CH(e,f,g) + EP1(e), _t2 = EP0(a) + MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    { uint32_t _t1 = sh.r14_h_k14 + CH(e,f,g) + EP1(e), _t2 = EP0(a) + MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    { uint32_t _t1 = h + 0xc19bf174U + CH(e,f,g) + EP1(e), _t2 = EP0(a) + MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }

    uint32_t W[16];
    W[0] = sh.w16; { uint32_t _t1 = h + sh.w16_k16 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    W[1] = sh.w17; { uint32_t _t1 = h + sh.w17_k17 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w18 = sh.c18 + w11; W[2] = w18; { uint32_t _t1 = h + 0x0fc19dc6U + w18 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    W[3] = sh.w19; { uint32_t _t1 = h + sh.w19_k19 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w20 = SIG1(w18) + sh.c20; W[4] = w20; { uint32_t _t1 = h + 0x2de92c6fU + w20 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    W[5] = sh.w21; { uint32_t _t1 = h + sh.w21_k21 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w22 = SIG1(w20) + sh.c22; W[6] = w22; { uint32_t _t1 = h + 0x5cb0a9dcU + w22 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    W[7] = sh.w23; { uint32_t _t1 = h + sh.w23_k23 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w24 = SIG1(w22) + sh.c24; W[8] = w24; { uint32_t _t1 = h + 0x983e5152U + w24 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w25 = w18 + sh.c25; W[9] = w25; { uint32_t _t1 = h + 0xa831c66dU + w25 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w26 = SIG1(w24) + SIG0(w11) + sh.c26; W[10] = w26; { uint32_t _t1 = h + 0xb00327c8U + w26 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w27 = SIG1(w25) + w20 + w11; W[11] = w27; { uint32_t _t1 = h + 0xbf597fc7U + w27 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w28 = SIG1(w26) + sh.w21; W[12] = w28; { uint32_t _t1 = h + 0xc6e00bf3U + w28 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w29 = SIG1(w27) + w22; W[13] = w29; { uint32_t _t1 = h + 0xd5a79147U + w29 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w30 = SIG1(w28) + sh.w23; W[14] = w30; { uint32_t _t1 = h + 0x06ca6351U + w30 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    uint32_t w31 = SIG1(w29) + w24 + sh.c31; W[15] = w31; { uint32_t _t1 = h + 0x14292967U + w31 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }

    { uint32_t w32 = SIG1(w30) + w25 + sh.c32; W[0] = w32; uint32_t _t1 = h + 0x27b70a85U + w32 + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c); h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2; }
    for (int i = 33; i < 64; ++i) {
        uint32_t wi = W[i & 15] + SIG0(W[(i - 15) & 15]) + W[(i - 7) & 15] + SIG1(W[(i - 2) & 15]);
        W[i & 15] = wi;
        uint32_t _t1 = h + d_mldsa_sha256_k[i] + wi + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c);
        h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2;
    }

    uint32_t s0 = a + 0x6a09e667U, s1 = b + 0xbb67ae85U, s2 = c + 0x3c6ef372U, s3 = d + 0xa54ff53aU;
    uint32_t s4 = e + 0x510e527fU, s5 = f + 0x9b05688cU, s6 = g + 0x1f83d9abU, s7 = h + 0x5be0cd19U;
    a = s0; b = s1; c = s2; d = s3; e = s4; f = s5; g = s6; h = s7;
    for (int r = 0; r < 64; ++r) {
        uint32_t _t1 = h + d_mldsa_w1_k[r] + CH(e,f,g) + EP1(e), _t2 = EP0(a)+MAJ(a,b,c);
        h=g;g=f;f=e;e=d+_t1;d=c;c=b;b=a;a=_t1+_t2;
    }
    uint32_t dig[8] = { s0+a, s1+b, s2+c, s3+d, s4+e, s5+f, s6+g, s7+h };
    for (int i = 0; i < 8; ++i) d_addrs_fast[bump * 8 + i] = dig[i];

    uint32_t pkh[8], dig_slow[8];
    for (int i = 0; i < 8; ++i) pkh[i] = d_pkh[i];
    mldsa_derive_addr_slow(pkh, bump, dig_slow);
    for (int i = 0; i < 8; ++i) d_addrs_slow[bump * 8 + i] = dig_slow[i];
    d_off_curve[bump] = mldsa44_is_off_curve(dig_slow) ? 1 : 0;
}

static __global__ void k_test_off_curve_batch(const uint32_t *d_pts_be, uint8_t *d_res, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_res[idx] = mldsa44_is_off_curve(d_pts_be + idx * 8) ? 1 : 0;
    }
}

extern "C" void mldsa44_test_stage_timings(
    int canonical, float *ms_k1, float *ms_mem, float *ms_k2, float *ms_k3, float *ms_k4, int iters)
{
    cudaSetDevice(0);
    /* Build a hard 1-pattern prefix "ZZZZZZ" blob so nothing matches during timing */
    uint8_t pat[16];
    memset(pat, 0, sizeof(pat));
    uint32_t np = 1;
    memcpy(pat, &np, 4);
    pat[6] = 6;
    for (int i = 0; i < 6; ++i) pat[7 + i] = 32; /* 'Z' */
    pat[13] = 0;

    GpuMldsa44Ctx *ctx = mldsa44_init_common(0, pat, 14, false, 0, 0U, canonical);
    uint8_t seed[32];
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(i * 7 + 3);
    cudaMemcpy(ctx->d_host_seed, seed, 32, cudaMemcpyHostToDevice);
    cudaMemset(ctx->d_done, 0, sizeof(int));
    cudaMemset(ctx->d_count, 0, sizeof(unsigned long long));
    cudaMemset(ctx->d_key_base, 0, sizeof(uint64_t));

    cudaEvent_t e0, e1, e2, e3, e4, e5;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventCreate(&e3); cudaEventCreate(&e4); cudaEventCreate(&e5);

    double s1 = 0, sm = 0, s2 = 0, s3 = 0, s4 = 0;
    for (int it = -5; it < iters; ++it) {
        cudaEventRecord(e0, ctx->stream);
        k_mldsa44_k0_seed_expand<<<MLDSA44_BATCH_KEYS / 128, 128, 0, ctx->stream>>>(
            ctx->d_host_seed, ctx->d_key_base, (uint64_t)(it + 5) * MLDSA44_BATCH_KEYS,
            ctx->d_done, ctx->d_rho, ctx->d_rhop);
        cudaEventRecord(e1, ctx->stream);
        k_mldsa44_k1_expand_s_ntt<<<MLDSA44_BATCH_KEYS / 32, 256, 0, ctx->stream>>>(
            ctx->d_done, ctx->d_rhop, ctx->d_s1_hat, ctx->d_s2_packed);
        cudaEventRecord(e2, ctx->stream);
        k_mldsa44_k2_expand_a_mac<<<MLDSA44_BATCH_KEYS / 8, 128, 0, ctx->stream>>>(
            ctx->d_done, ctx->d_rho, ctx->d_s1_hat, ctx->d_s2_packed, ctx->d_pk_t1_be);
        cudaEventRecord(e3, ctx->stream);
        k_mldsa44_k3_intt_pkhash<<<MLDSA44_BATCH_KEYS / 32, 32, 0, ctx->stream>>>(
            ctx->d_done, ctx->d_rho, ctx->d_pk_t1_be, ctx->d_pk_hash, 1U);
        cudaEventRecord(e4, ctx->stream);
        mldsa44_enqueue_k4(ctx, (uint64_t)(it + 5) * MLDSA44_BATCH_KEYS, ctx->stream);
        cudaEventRecord(e5, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
        if (it >= 0) {
            float d1, dm, d2, d3, d4;
            cudaEventElapsedTime(&d1, e0, e1);
            cudaEventElapsedTime(&dm, e1, e2);
            cudaEventElapsedTime(&d2, e2, e3);
            cudaEventElapsedTime(&d3, e3, e4);
            cudaEventElapsedTime(&d4, e4, e5);
            s1 += d1; sm += dm; s2 += d2; s3 += d3; s4 += d4;
        }
    }
    *ms_k1  = (float)(s1 / iters);
    *ms_mem = (float)(sm / iters);
    *ms_k2  = (float)(s2 / iters);
    *ms_k3  = (float)(s3 / iters);
    *ms_k4  = (float)(s4 / iters);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaEventDestroy(e3); cudaEventDestroy(e4); cudaEventDestroy(e5);
    mldsa44_destroy_common(ctx);
}

#endif /* MLDSA44_TESTING */
