// mldsa44.metal — Apple Silicon Metal GPU 5-stage FIPS 204 ML-DSA-44 +
// Solana SIMD-0759 typed-signer vanity & Doppler grinder.
//
// Pipeline (adapted for Apple Silicon 32-lane simdgroups & <= 32 KB threadgroup memory):
//   K0 (mldsa44_k0_seed_expand):
//     SHA-256(host_seed || key_idx) -> xi -> H(xi || 0x04 || 0x04) -> (rho, rho')
//   K1 (mldsa44_k1_expand_s_ntt):
//     Branchless uint64 LUT ExpandS(rho') -> contiguous-8 3-mul simdgroup NTT(s1[0..3])
//     + 4-bit pack s2[0..3] (16.9 KB threadgroup memory)
//   K2 (mldsa44_k2_expand_a_mac):
//     Zero-threadgroup-barrier 16 threads/key ExpandA MAC (64 threads/TG = 4 keys/TG,
//     16.6 KB threadgroup memory for high occupancy) -> fused contiguous-8 3-mul
//     simdgroup INTT + single-load s2 + Power2Round_hi + 1-shuffle 10-bit pack t1
//   K3 (mldsa44_k3_pkhash):
//     uint4-vectorized 21-block SHA-256 -> pk_hash[8]
//   K4 (mldsa44_k4_any / mldsa44_k4_canonical):
//     Threadgroup-uniform hoisted Block-0 rounds 0..10 + precomputed Block-1 W1_K[64],
//     fast-filter / Doppler check, cold-path exact Base58 + Ed25519 Euler-criterion
//     is_off_curve verification.

#include <metal_stdlib>
using namespace metal;

// ─── Function constants for zero-overhead K4 specialization ────────────────

constant bool FC_MULTI       [[function_constant(0)]];
constant bool FC_PREFIX_FAST [[function_constant(1)]];
constant bool FC_DOPPLER     [[function_constant(2)]];
constant bool FC_CANONICAL   [[function_constant(3)]];

// ─── ML-DSA-44 & Pattern Table Constants ───────────────────────────────────

#define MLDSA_Q              8380417
#define MLDSA_QINV           58728449
#define MLDSA_F_INTT_FROM_PW 41978
#define MLDSA_F_INTT_QINV    (-8395782)

#define VANITY_MAX_PATTERNS    64
#define VANITY_MAX_PATTERN_LEN 44
#define VANITY_PT_N            0
#define VANITY_PT_PLEN         4
#define VANITY_PT_SLEN         68
#define VANITY_PT_PREF         132
#define VANITY_PT_SUF          2948
#define VANITY_PT_ACTIVE       5768

#define VANITY_FF_MAX 16

struct MldsaFastFilter {
    uint  mode;
    uint  count;
    uint  lo[VANITY_FF_MAX];
    uint  span[VANITY_FF_MAX];
    uint  suf_w[8];
    uint  suf_mod;
    uint  _pad;
    ulong suf_magic;
    ulong suf58_mask;
};

struct MldsaBatchParams {
    ulong batch_offset;
    uint  batch_keys;
    uint  dop_required;
    ulong patterns_len;
};

// ─── Constant Tables ───────────────────────────────────────────────────────

constant int c_mldsa_zetas[256] = {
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

constant int c_mldsa_zetas_qinv[256] = {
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

constant ulong c_mldsa_keccak_rc[24] = {
    0x0000000000000001UL, 0x0000000000008082UL, 0x800000000000808aUL,
    0x8000000080008000UL, 0x000000000000808bUL, 0x0000000080000001UL,
    0x8000000080008081UL, 0x8000000000008009UL, 0x000000000000008aUL,
    0x0000000000000088UL, 0x0000000080008009UL, 0x000000008000000aUL,
    0x000000008000808bUL, 0x800000000000008bUL, 0x8000000000008089UL,
    0x8000000000008003UL, 0x8000000000008002UL, 0x8000000000000080UL,
    0x000000000000800aUL, 0x800000008000000aUL, 0x8000000080008081UL,
    0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL
};

constant uint c_mldsa_sha256_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

constant uint c_mldsa_w1_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b62c17U, 0xa8be34bcU, 0xc7357763U, 0xfbb5e808U, 0xec80c347U,
    0x3d7b1e18U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf48cU,
    0xe49b69c1U, 0xf1ad4786U, 0xffde2874U, 0x97b7e8b9U, 0x61bddf34U, 0xe01621c8U, 0x8b10b133U, 0x85ec6f1aU,
    0x02ebafcfU, 0xc83a0b39U, 0x289a2209U, 0x1e25c8a0U, 0xfef85ff8U, 0xb167d04bU, 0x670f8710U, 0x972a9193U,
    0x3daddb2eU, 0xa31c417aU, 0x53837a2eU, 0x53dc5035U, 0x25171130U, 0xc08b406aU, 0x48ddee89U, 0x13ec535fU,
    0x0617d519U, 0x5983b1fdU, 0xf284f746U, 0x8b3b0151U, 0x0978f37cU, 0x35aeaad9U, 0xae0a93c0U, 0x425f28deU,
    0x48546d4fU, 0x40736a11U, 0x69db8d60U, 0x74ff0162U, 0x5cd21378U, 0xa404fd1aU, 0x44fa610cU, 0xc331f8afU,
    0x9579e40aU, 0x1293fedbU, 0x600bcfe0U, 0x55951d6aU, 0xe76c4c63U, 0x33755459U, 0xdbecaa1eU, 0xa550a33fU
};

constant uint c_enc58[8][8] = {
    {513735U, 77223048U, 437087610U, 300156666U, 605448490U, 214625350U, 141436834U, 379377856U},
    {0U, 78508U, 646269101U, 118408823U, 91512303U, 209184527U, 413102373U, 153715680U},
    {0U, 0U, 11997U, 486083817U, 3737691U, 294005210U, 247894721U, 289024608U},
    {0U, 0U, 0U, 1833U, 324463681U, 385795061U, 551597588U, 21339008U},
    {0U, 0U, 0U, 0U, 280U, 127692781U, 389432875U, 357132832U},
    {0U, 0U, 0U, 0U, 0U, 42U, 537767569U, 410450016U},
    {0U, 0U, 0U, 0U, 0U, 0U, 6U, 356826688U},
    {0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U}
};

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

// ─── Bit & SHA-256 Primitives ──────────────────────────────────────────────

static inline uint bswap32(uint x) {
    return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8)
         | ((x & 0x00FF0000u) >> 8)  | ((x & 0xFF000000u) >> 24);
}

static inline uint rotr32(uint x, uint n) { return rotate(x, 32u - n); }
static inline uint sha_ch(uint e, uint f, uint g)  { return (e & f) ^ (~e & g); }
static inline uint sha_maj(uint a, uint b, uint c) { return (a & b) ^ (a & c) ^ (b & c); }
static inline uint sha_ep0(uint x)  { return rotr32(x, 2u)  ^ rotr32(x, 13u) ^ rotr32(x, 22u); }
static inline uint sha_ep1(uint x)  { return rotr32(x, 6u)  ^ rotr32(x, 11u) ^ rotr32(x, 25u); }
static inline uint sha_sig0(uint x) { return rotr32(x, 7u)  ^ rotr32(x, 18u) ^ (x >> 3u); }
static inline uint sha_sig1(uint x) { return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u); }

// ─── Low-Register-Pressure Keccak-f[1600] for Apple GPU ────────────────────
// Kept in-place with minimal live temps and unroll-1 loop so Apple GPU dynamic
// register allocation keeps high occupancy across all SIMD units.

static inline void mldsa_keccak_f1600(thread ulong st[25]) {
    ulong a00 = st[ 0], a01 = st[ 1], a02 = st[ 2], a03 = st[ 3], a04 = st[ 4];
    ulong a05 = st[ 5], a06 = st[ 6], a07 = st[ 7], a08 = st[ 8], a09 = st[ 9];
    ulong a10 = st[10], a11 = st[11], a12 = st[12], a13 = st[13], a14 = st[14];
    ulong a15 = st[15], a16 = st[16], a17 = st[17], a18 = st[18], a19 = st[19];
    ulong a20 = st[20], a21 = st[21], a22 = st[22], a23 = st[23], a24 = st[24];

    for (int r = 0; r < 24; ++r) {
        ulong c0 = a00 ^ a05 ^ a10 ^ a15 ^ a20;
        ulong c1 = a01 ^ a06 ^ a11 ^ a16 ^ a21;
        ulong c2 = a02 ^ a07 ^ a12 ^ a17 ^ a22;
        ulong c3 = a03 ^ a08 ^ a13 ^ a18 ^ a23;
        ulong c4 = a04 ^ a09 ^ a14 ^ a19 ^ a24;

        ulong d;
        d = c4 ^ rotate(c1, 1UL);
        a00 ^= d; a05 ^= d; a10 ^= d; a15 ^= d; a20 ^= d;
        d = c0 ^ rotate(c2, 1UL);
        a01 ^= d; a06 ^= d; a11 ^= d; a16 ^= d; a21 ^= d;
        d = c1 ^ rotate(c3, 1UL);
        a02 ^= d; a07 ^= d; a12 ^= d; a17 ^= d; a22 ^= d;
        d = c2 ^ rotate(c4, 1UL);
        a03 ^= d; a08 ^= d; a13 ^= d; a18 ^= d; a23 ^= d;
        d = c3 ^ rotate(c0, 1UL);
        a04 ^= d; a09 ^= d; a14 ^= d; a19 ^= d; a24 ^= d;

        ulong t = rotate(a01, 1UL);
        ulong u;
        u = a10; a10 = t; t = rotate(u,  3UL);
        u = a07; a07 = t; t = rotate(u,  6UL);
        u = a11; a11 = t; t = rotate(u, 10UL);
        u = a17; a17 = t; t = rotate(u, 15UL);
        u = a18; a18 = t; t = rotate(u, 21UL);
        u = a03; a03 = t; t = rotate(u, 28UL);
        u = a05; a05 = t; t = rotate(u, 36UL);
        u = a16; a16 = t; t = rotate(u, 45UL);
        u = a08; a08 = t; t = rotate(u, 55UL);
        u = a21; a21 = t; t = rotate(u,  2UL);
        u = a24; a24 = t; t = rotate(u, 14UL);
        u = a04; a04 = t; t = rotate(u, 27UL);
        u = a15; a15 = t; t = rotate(u, 41UL);
        u = a23; a23 = t; t = rotate(u, 56UL);
        u = a19; a19 = t; t = rotate(u,  8UL);
        u = a13; a13 = t; t = rotate(u, 25UL);
        u = a12; a12 = t; t = rotate(u, 43UL);
        u = a02; a02 = t; t = rotate(u, 62UL);
        u = a20; a20 = t; t = rotate(u, 18UL);
        u = a14; a14 = t; t = rotate(u, 39UL);
        u = a22; a22 = t; t = rotate(u, 61UL);
        u = a09; a09 = t; t = rotate(u, 20UL);
        u = a06; a06 = t; t = rotate(u, 44UL);
        a01 = t;

        {
            ulong b0 = a00, b1 = a01;
            a00 = (b0  ^ (~b1  & a02)) ^ c_mldsa_keccak_rc[r];
            a01 =  b1  ^ (~a02 & a03);
            a02 =  a02 ^ (~a03 & a04);
            a03 =  a03 ^ (~a04 & b0);
            a04 =  a04 ^ (~b0  & b1);
        }
        {
            ulong b0 = a05, b1 = a06;
            a05 = b0  ^ (~b1  & a07);
            a06 = b1  ^ (~a07 & a08);
            a07 = a07 ^ (~a08 & a09);
            a08 = a08 ^ (~a09 & b0);
            a09 = a09 ^ (~b0  & b1);
        }
        {
            ulong b0 = a10, b1 = a11;
            a10 = b0  ^ (~b1  & a12);
            a11 = b1  ^ (~a12 & a13);
            a12 = a12 ^ (~a13 & a14);
            a13 = a13 ^ (~a14 & b0);
            a14 = a14 ^ (~b0  & b1);
        }
        {
            ulong b0 = a15, b1 = a16;
            a15 = b0  ^ (~b1  & a17);
            a16 = b1  ^ (~a17 & a18);
            a17 = a17 ^ (~a18 & a19);
            a18 = a18 ^ (~a19 & b0);
            a19 = a19 ^ (~b0  & b1);
        }
        {
            ulong b0 = a20, b1 = a21;
            a20 = b0  ^ (~b1  & a22);
            a21 = b1  ^ (~a22 & a23);
            a22 = a22 ^ (~a23 & a24);
            a23 = a23 ^ (~a24 & b0);
            a24 = a24 ^ (~b0  & b1);
        }
    }

    st[ 0] = a00; st[ 1] = a01; st[ 2] = a02; st[ 3] = a03; st[ 4] = a04;
    st[ 5] = a05; st[ 6] = a06; st[ 7] = a07; st[ 8] = a08; st[ 9] = a09;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

// ─── FIPS 204 Montgomery Arithmetic & 32-Lane Simdgroup NTT / INTT ─────────

static inline int mldsa_mont_mul(int a, int b) {
    int lo = a * b;
    int hi = mulhi(a, b);
    int t  = lo * MLDSA_QINV;
    int th = mulhi(t, MLDSA_Q);
    return hi - th;
}

static inline int mldsa_mont_mul_p(int a, int z, int z_qinv) {
    int hi = mulhi(a, z);
    int t  = a * z_qinv;
    int th = mulhi(t, MLDSA_Q);
    return hi - th;
}

static inline int mldsa_reduce32(int a) {
    int t = (a + (1 << 22)) >> 23;
    return a - t * MLDSA_Q;
}

static inline void mldsa_simd_ntt(thread int a[8], uint lane) {
    // len = 128: xor 16, k = 1
    {
        uint is_hi = (lane & 16u);
        int z  = c_mldsa_zetas[1];
        int zq = c_mldsa_zetas_qinv[1];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 16u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            int t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    // len = 64: xor 8, k = 2 + (lane >> 4)
    {
        uint is_hi = (lane & 8u);
        uint k     = 2u + (lane >> 4);
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 8u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            int t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    // len = 32: xor 4, k = 4 + (lane >> 3)
    {
        uint is_hi = (lane & 4u);
        uint k     = 4u + (lane >> 3);
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 4u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            int t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    // len = 16: xor 2, k = 8 + (lane >> 2)
    {
        uint is_hi = (lane & 2u);
        uint k     = 8u + (lane >> 2);
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 2u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            int t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    // len = 8: xor 1, k = 16 + (lane >> 1)
    {
        uint is_hi = (lane & 1u);
        uint k     = 16u + (lane >> 1);
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 1u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            int t   = mldsa_mont_mul_p(hi, z, zq);
            a[r] = is_hi ? (lo - t) : (lo + t);
        }
    }
    // len = 4 (local): k = 32 + lane
    {
        uint k = 32u + lane;
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 4; ++r) {
            int t = mldsa_mont_mul_p(a[r + 4], z, zq);
            a[r + 4] = a[r] - t;
            a[r]     = a[r] + t;
        }
    }
    // len = 2 (local): k = 64 + 2*lane + g
    for (int g = 0; g < 2; ++g) {
        uint k = 64u + (lane << 1) + (uint)g;
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        int t0 = mldsa_mont_mul_p(a[4 * g + 2], z, zq);
        a[4 * g + 2] = a[4 * g + 0] - t0;
        a[4 * g + 0] = a[4 * g + 0] + t0;
        int t1 = mldsa_mont_mul_p(a[4 * g + 3], z, zq);
        a[4 * g + 3] = a[4 * g + 1] - t1;
        a[4 * g + 1] = a[4 * g + 1] + t1;
    }
    // len = 1 (local): k = 128 + 4*lane + g
    for (int g = 0; g < 4; ++g) {
        uint k = 128u + (lane << 2) + (uint)g;
        int z  = c_mldsa_zetas[k];
        int zq = c_mldsa_zetas_qinv[k];
        int t = mldsa_mont_mul_p(a[2 * g + 1], z, zq);
        a[2 * g + 1] = a[2 * g] - t;
        a[2 * g]     = a[2 * g] + t;
    }
}

static inline void mldsa_simd_intt_from_pw(thread int a[8], uint lane) {
    // len = 1 (local): k = 255 - (4*lane + g)
    for (int g = 0; g < 4; ++g) {
        uint k = 255u - ((lane << 2) + (uint)g);
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        int t = a[2 * g];
        a[2 * g]     = t + a[2 * g + 1];
        a[2 * g + 1] = mldsa_mont_mul_p(t - a[2 * g + 1], z, zq);
    }
    // len = 2 (local): k = 127 - (2*lane + g)
    for (int g = 0; g < 2; ++g) {
        uint k = 127u - ((lane << 1) + (uint)g);
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        int t0 = a[4 * g + 0];
        a[4 * g + 0] = t0 + a[4 * g + 2];
        a[4 * g + 2] = mldsa_mont_mul_p(t0 - a[4 * g + 2], z, zq);
        int t1 = a[4 * g + 1];
        a[4 * g + 1] = t1 + a[4 * g + 3];
        a[4 * g + 3] = mldsa_mont_mul_p(t1 - a[4 * g + 3], z, zq);
    }
    // len = 4 (local): k = 63 - lane
    {
        uint k = 63u - lane;
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 4; ++r) {
            int t = a[r];
            a[r]     = t + a[r + 4];
            a[r + 4] = mldsa_mont_mul_p(t - a[r + 4], z, zq);
        }
    }
    // len = 8: xor 1, k = 31 - (lane >> 1)
    {
        uint is_hi = (lane & 1u);
        uint k     = 31u - (lane >> 1);
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 1u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    // len = 16: xor 2, k = 15 - (lane >> 2)
    {
        uint is_hi = (lane & 2u);
        uint k     = 15u - (lane >> 2);
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 2u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    // len = 32: xor 4, k = 7 - (lane >> 3)
    {
        uint is_hi = (lane & 4u);
        uint k     = 7u - (lane >> 3);
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 4u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    // len = 64: xor 8, k = 3 - (lane >> 4)
    {
        uint is_hi = (lane & 8u);
        uint k     = 3u - (lane >> 4);
        int z  = -c_mldsa_zetas[k];
        int zq = -c_mldsa_zetas_qinv[k];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 8u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    // len = 128: xor 16, k = 1
    {
        uint is_hi = (lane & 16u);
        int z  = -c_mldsa_zetas[1];
        int zq = -c_mldsa_zetas_qinv[1];
        for (int r = 0; r < 8; ++r) {
            int val = a[r];
            int p   = simd_shuffle_xor(val, 16u);
            int lo  = is_hi ? p : val;
            int hi  = is_hi ? val : p;
            a[r] = is_hi ? mldsa_mont_mul_p(lo - hi, z, zq) : (lo + hi);
        }
    }
    // Final scaling by F_INTT_FROM_PW = 41978
    for (int r = 0; r < 8; ++r) {
        a[r] = mldsa_mont_mul_p(a[r], MLDSA_F_INTT_FROM_PW, MLDSA_F_INTT_QINV);
    }
}

// ─── SHA-256 Helpers ───────────────────────────────────────────────────────

static void mldsa_sha256_40_le(
    device const uchar *host_seed, ulong idx, thread ulong out_le[4])
{
    uint W[16];
    for (int i = 0; i < 8; ++i) {
        W[i] = ((uint)host_seed[4 * i    ] << 24)
             | ((uint)host_seed[4 * i + 1] << 16)
             | ((uint)host_seed[4 * i + 2] <<  8)
             | ((uint)host_seed[4 * i + 3]      );
    }
    W[8]  = bswap32((uint)idx);
    W[9]  = bswap32((uint)(idx >> 32));
    W[10] = 0x80000000U;
    W[11] = 0U; W[12] = 0U; W[13] = 0U; W[14] = 0U;
    W[15] = 320U;

    uint a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;

    for (int i = 0; i < 64; ++i) {
        uint wi;
        if (i < 16) {
            wi = W[i];
        } else {
            wi = sha_sig1(W[(i - 2) & 15]) + W[(i - 7) & 15]
               + sha_sig0(W[(i - 15) & 15]) + W[i & 15];
            W[i & 15] = wi;
        }
        uint t1 = h + sha_ep1(e) + sha_ch(e, f, g) + c_mldsa_sha256_k[i] + wi;
        uint t2 = sha_ep0(a) + sha_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    uint s0 = bswap32(a + 0x6a09e667U);
    uint s1 = bswap32(b + 0xbb67ae85U);
    uint s2 = bswap32(c + 0x3c6ef372U);
    uint s3 = bswap32(d + 0xa54ff53aU);
    uint s4 = bswap32(e + 0x510e527fU);
    uint s5 = bswap32(f + 0x9b05688cU);
    uint s6 = bswap32(g + 0x1f83d9abU);
    uint s7 = bswap32(h + 0x5be0cd19U);

    out_le[0] = ((ulong)s1 << 32) | (ulong)s0;
    out_le[1] = ((ulong)s3 << 32) | (ulong)s2;
    out_le[2] = ((ulong)s5 << 32) | (ulong)s4;
    out_le[3] = ((ulong)s7 << 32) | (ulong)s6;
}

static void mldsa_derive_addr_slow(
    thread const uint h[8], uint bump, thread uint out_dig[8])
{
    uint W[16];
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

    uint a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, hh = 0x5be0cd19U;

    for (int i = 0; i < 64; ++i) {
        uint wi;
        if (i < 16) {
            wi = W[i];
        } else {
            wi = sha_sig1(W[(i - 2) & 15]) + W[(i - 7) & 15]
               + sha_sig0(W[(i - 15) & 15]) + W[i & 15];
            W[i & 15] = wi;
        }
        uint t1 = hh + sha_ep1(e) + sha_ch(e, f, g) + c_mldsa_sha256_k[i] + wi;
        uint t2 = sha_ep0(a) + sha_maj(a, b, c);
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    uint s0 = a + 0x6a09e667U, s1 = b + 0xbb67ae85U;
    uint s2 = c + 0x3c6ef372U, s3 = d + 0xa54ff53aU;
    uint s4 = e + 0x510e527fU, s5 = f + 0x9b05688cU;
    uint s6 = g + 0x1f83d9abU, s7 = hh + 0x5be0cd19U;

    a = s0; b = s1; c = s2; d = s3;
    e = s4; f = s5; g = s6; hh = s7;
    for (int r = 0; r < 64; ++r) {
        uint t1 = hh + sha_ep1(e) + sha_ch(e, f, g) + c_mldsa_w1_k[r];
        uint t2 = sha_ep0(a) + sha_maj(a, b, c);
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    out_dig[0] = s0 + a; out_dig[1] = s1 + b; out_dig[2] = s2 + c; out_dig[3] = s3 + d;
    out_dig[4] = s4 + e; out_dig[5] = s5 + f; out_dig[6] = s6 + g; out_dig[7] = s7 + hh;
}

// ─── Cold-Path Ed25519 Euler-Criterion is_off_curve(addr_be[8]) ────────────

static void mldsa_fe_canon(thread uint r[8]) {
    for (int pass = 0; pass < 2; ++pass) {
        ulong c = (ulong)(r[7] >> 31) * 19UL;
        r[7] &= 0x7FFFFFFFU;
        for (int i = 0; i < 8; ++i) {
            ulong cur = (ulong)r[i] + c;
            r[i] = (uint)cur;
            c = cur >> 32;
        }
    }
    uint q[8];
    ulong c = 19UL;
    for (int i = 0; i < 8; ++i) {
        ulong cur = (ulong)r[i] + c;
        q[i] = (uint)cur;
        c = cur >> 32;
    }
    if (q[7] >> 31) {
        q[7] &= 0x7FFFFFFFU;
        for (int i = 0; i < 8; ++i) r[i] = q[i];
    }
}

static void mldsa_fe_mul(thread uint r[8], thread const uint a[8], thread const uint b[8]) {
    ulong t[16];
    for (int i = 0; i < 16; ++i) t[i] = 0UL;
    for (int i = 0; i < 8; ++i) {
        ulong carry = 0UL;
        ulong ai = (ulong)a[i];
        for (int j = 0; j < 8; ++j) {
            ulong cur = t[i + j] + ai * (ulong)b[j] + carry;
            t[i + j] = (uint)cur;
            carry = cur >> 32;
        }
        t[i + 8] += carry;
    }
    ulong c = 0UL;
    for (int i = 0; i < 8; ++i) {
        ulong cur = t[i] + t[i + 8] * 38UL + c;
        t[i] = (uint)cur;
        c = cur >> 32;
    }
    ulong c2 = c * 38UL;
    for (int i = 0; i < 8; ++i) {
        ulong cur = t[i] + c2;
        r[i] = (uint)cur;
        c2 = cur >> 32;
    }
    if (c2) {
        ulong c3 = c2 * 38UL;
        for (int i = 0; i < 8; ++i) {
            ulong cur = (ulong)r[i] + c3;
            r[i] = (uint)cur;
            c3 = cur >> 32;
        }
    }
}

static bool mldsa44_is_off_curve(thread const uint addr_be[8]) {
    uint y[8];
    for (int i = 0; i < 8; ++i) y[i] = bswap32(addr_be[i]);
    uint sign_bit = (y[7] >> 31) & 1u;
    y[7] &= 0x7FFFFFFFU;
    mldsa_fe_canon(y);

    uint y2[8];
    mldsa_fe_mul(y2, y, y);
    mldsa_fe_canon(y2);

    uint u[8];
    {
        uint p_m1[8] = {
            0xFFFFFFECU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU,
            0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0x7FFFFFFFU
        };
        ulong c = 0UL;
        for (int i = 0; i < 8; ++i) {
            ulong cur = (ulong)y2[i] + (ulong)p_m1[i] + c;
            u[i] = (uint)cur;
            c = cur >> 32;
        }
        mldsa_fe_canon(u);
    }

    uint ed_d[8] = {
        0x135978a3U, 0x75eb4dcaU, 0x4141d8abU, 0x00700a4dU,
        0x7779e898U, 0x8cc74079U, 0x2b6ffe73U, 0x52036ceeU
    };
    uint v[8];
    mldsa_fe_mul(v, ed_d, y2);
    {
        ulong c = 1UL;
        for (int i = 0; i < 8; ++i) {
            ulong cur = (ulong)v[i] + c;
            v[i] = (uint)cur;
            c = cur >> 32;
        }
        if (c) {
            ulong c2 = c * 38UL;
            for (int i = 0; i < 8; ++i) {
                ulong cur = (ulong)v[i] + c2;
                v[i] = (uint)cur;
                c2 = cur >> 32;
            }
        }
        mldsa_fe_canon(v);
    }

    uint w[8];
    mldsa_fe_mul(w, u, v);
    mldsa_fe_canon(w);

    uint w_or = w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7];
    if (w_or == 0U) {
        return sign_bit != 0U;
    }

    uint r[8] = { 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U };
    uint tmp[8];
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

// ─── Exact Base58 & Fast-Filter Matching ───────────────────────────────────

static inline ulong mldsa_umulhi64(ulong a, ulong b) {
    ulong a_lo = a & 0xffffffffUL;
    ulong a_hi = a >> 32;
    ulong b_lo = b & 0xffffffffUL;
    ulong b_hi = b >> 32;
    ulong p0 = a_lo * b_lo;
    ulong p1 = a_lo * b_hi;
    ulong p2 = a_hi * b_lo;
    ulong p3 = a_hi * b_hi;
    ulong mid = (p0 >> 32) + (p1 & 0xffffffffUL) + (p2 & 0xffffffffUL);
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

static inline ulong mldsa_div_58_5(ulong n) {
    return mldsa_umulhi64(n, 0x68b2c7ad1a016ab5UL) >> 28;
}

static void mldsa_b58_raw(
    thread const uint words[8], thread uchar *raw,
    thread ulong *skip_out, thread ulong *len_out)
{
    ulong in_leading_0s = 0;
    for (int i = 0; i < 8; ++i) {
        ulong lz_bytes = (ulong)(clz(words[i]) >> 3);
        in_leading_0s += lz_bytes;
        if (lz_bytes != 4UL) break;
    }
    ulong inter[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            inter[j + 1] += (ulong)words[i] * (ulong)c_enc58[i][j];
    for (int i = 8; i > 0; --i) {
        ulong q = mldsa_div_58_5(inter[i]);
        inter[i - 1] += q;
        inter[i] -= q * 656356768UL;
    }
    for (int L = 0; L < 9; ++L) {
        uint v = (uint)inter[L];
        raw[5 * L + 4] = (uchar)(v % 58U);
        raw[5 * L + 3] = (uchar)((v / 58U) % 58U);
        raw[5 * L + 2] = (uchar)((v / 3364U) % 58U);
        raw[5 * L + 1] = (uchar)((v / 195112U) % 58U);
        raw[5 * L + 0] = (uchar)(v / 11316496U);
    }
    ulong rl = 0;
    while (rl < 45UL && raw[rl] == 0) rl++;
    if (rl == 45UL) rl = 44UL;
    ulong skip = rl - in_leading_0s;
    *skip_out = skip;
    *len_out = 45UL - skip;
}

static bool mldsa_b58_match_table(
    thread const uint words[8],
    device const uchar *patterns,
    device const uchar *lut)
{
    uchar raw[45];
    ulong skip, elen;
    mldsa_b58_raw(words, raw, &skip, &elen);
    uint n = (uint)patterns[0] | ((uint)patterns[1] << 8)
           | ((uint)patterns[2] << 16) | ((uint)patterns[3] << 24);
    if (n == 0) return true;
    ulong active = 0;
    for (uint b = 0; b < 8; ++b)
        active |= ((ulong)patterns[VANITY_PT_ACTIVE + b]) << (8u * b);
    for (uint pi = 0; pi < n; ++pi) {
        if ((active & (1UL << pi)) == 0UL) continue;
        uint plen = patterns[VANITY_PT_PLEN + pi];
        uint slen = patterns[VANITY_PT_SLEN + pi];
        bool ok = true;
        for (uint i = 0; i < plen; ++i) {
            if (lut[raw[skip + i]] != patterns[VANITY_PT_PREF + pi * VANITY_MAX_PATTERN_LEN + i]) {
                ok = false;
                break;
            }
        }
        if (ok && slen) {
            ulong tail = skip + elen - slen;
            for (uint i = 0; i < slen; ++i) {
                if (lut[raw[tail + i]] != patterns[VANITY_PT_SUF + pi * VANITY_MAX_PATTERN_LEN + i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) return true;
    }
    return false;
}

static inline bool mldsa_ff_check_prefix32(uint w0, constant MldsaFastFilter &ff) {
    uint n = ff.count;
    if (n == 1u) return (w0 - ff.lo[0]) <= ff.span[0];
    if (n == 2u) return ((w0 - ff.lo[0]) <= ff.span[0]) | ((w0 - ff.lo[1]) <= ff.span[1]);
    bool ok = false;
    for (uint i = 0; i < n; ++i)
        ok |= ((w0 - ff.lo[i]) <= ff.span[i]);
    return ok;
}

static inline bool mldsa_ff_maybe_match(thread const uint state[8], constant MldsaFastFilter &ff) {
    uint mode = ff.mode;
    if (mode == 1u) return mldsa_ff_check_prefix32(state[0], ff);
    if (mode == 2u || mode == 3u) {
        ulong acc = (ulong)state[7];
        acc += (ulong)state[6] * (ulong)ff.suf_w[6];
        acc += (ulong)state[5] * (ulong)ff.suf_w[5];
        acc += (ulong)state[4] * (ulong)ff.suf_w[4];
        acc += (ulong)state[3] * (ulong)ff.suf_w[3];
        acc += (ulong)state[2] * (ulong)ff.suf_w[2];
        acc += (ulong)state[1] * (ulong)ff.suf_w[1];
        acc += (ulong)state[0] * (ulong)ff.suf_w[0];
        ulong q = mldsa_umulhi64(acc, ff.suf_magic);
        uint M = ff.suf_mod;
        ulong r = acc - q * (ulong)M;
        if (r >= (ulong)M) r -= (ulong)M;
        uint rem = (uint)r;
        if (mode == 3u) return ((ff.suf58_mask >> rem) & 1UL) != 0UL;
        uint n = ff.count;
        if (n == 1u) return rem == ff.lo[0];
        bool ok = false;
        for (uint i = 0; i < n; ++i) ok |= (rem == ff.lo[i]);
        return ok;
    }
    return true;
}

static inline uint mldsa_doppler_count_be(thread const uint dig[8]) {
    uint m = 0u;
    if (dig[1] == (uint)((int)(dig[0] << 24) >> 31)) m++;
    if (dig[3] == (uint)((int)(dig[2] << 24) >> 31)) m++;
    if (dig[5] == (uint)((int)(dig[4] << 24) >> 31)) m++;
    if (dig[7] == (uint)((int)(dig[6] << 24) >> 31)) m++;
    return m;
}

// ─── Stage K0: Seed -> (rho, rho') Expansion ───────────────────────────────

kernel void mldsa44_k0_seed_expand(
    device const uchar  *d_host_seed [[buffer(0)]],
    device const ulong  *d_key_base  [[buffer(1)]],
    constant MldsaBatchParams &bp    [[buffer(2)]],
    device const uint   *d_done      [[buffer(3)]],
    device ulong        *d_rho       [[buffer(4)]],
    device ulong        *d_rhop      [[buffer(5)]],
    uint key [[thread_position_in_grid]])
{
    if (*d_done != 0u) return;

    ulong global_key = *d_key_base + bp.batch_offset + (ulong)key;

    ulong xi_le[4];
    mldsa_sha256_40_le(d_host_seed, global_key, xi_le);

    ulong st[25];
    st[0] = xi_le[0]; st[1] = xi_le[1]; st[2] = xi_le[2]; st[3] = xi_le[3];
    st[4] = 0x00000000001F0404UL;
    for (int i = 5; i < 16; ++i) st[i] = 0UL;
    st[16] = 0x8000000000000000UL;
    for (int i = 17; i < 25; ++i) st[i] = 0UL;

    mldsa_keccak_f1600(st);

    device ulong *rho_dst  = d_rho  + (ulong)key * 4UL;
    device ulong *rhop_dst = d_rhop + (ulong)key * 8UL;
    rho_dst[0] = st[0]; rho_dst[1] = st[1]; rho_dst[2] = st[2]; rho_dst[3] = st[3];
    for (int i = 0; i < 8; ++i) rhop_dst[i] = st[4 + i];
}

// ─── Stage K1: Branchless LUT ExpandS(rho') + Contiguous-8 Simdgroup NTT ──

static inline void mldsa_expand_s_u64_fast_tg(
    ulong lw, thread ulong &buf, thread uint &bits, threadgroup uint *dst, thread uint &wout)
{
    const ulong lut = 0x0012340123401234UL;
    for (int hidx = 0; hidx < 2; ++hidx) {
        for (int n = 0; n < 8; ++n) {
            uint t = (uint)(lw & 0xFUL);
            lw >>= 4;
            uint enc = (uint)((lut >> (t << 2)) & 0xFU);
            buf |= ((ulong)enc << bits);
            bits += (t < 15u) ? 4u : 0u;
        }
        if (bits >= 32u) {
            dst[wout++] = (uint)buf;
            buf >>= 32;
            bits -= 32u;
        }
    }
}

static inline void mldsa_expand_s_u64_safe_tg(
    ulong lw, thread ulong &buf, thread uint &bits, threadgroup uint *dst, thread uint &wout)
{
    const ulong lut = 0x0012340123401234UL;
    for (int hidx = 0; hidx < 2; ++hidx) {
        if (wout >= 32u) return;
        for (int n = 0; n < 8; ++n) {
            uint t = (uint)(lw & 0xFUL);
            lw >>= 4;
            uint enc = (uint)((lut >> (t << 2)) & 0xFU);
            buf |= ((ulong)enc << bits);
            bits += (t < 15u) ? 4u : 0u;
        }
        if (bits >= 32u && wout < 32u) {
            dst[wout++] = (uint)buf;
            buf >>= 32;
            bits -= 32u;
        }
    }
}

static inline void mldsa_expand_s_u64_fast_dev(
    ulong lw, thread ulong &buf, thread uint &bits, device uint *dst, thread uint &wout)
{
    const ulong lut = 0x0012340123401234UL;
    for (int hidx = 0; hidx < 2; ++hidx) {
        for (int n = 0; n < 8; ++n) {
            uint t = (uint)(lw & 0xFUL);
            lw >>= 4;
            uint enc = (uint)((lut >> (t << 2)) & 0xFU);
            buf |= ((ulong)enc << bits);
            bits += (t < 15u) ? 4u : 0u;
        }
        if (bits >= 32u) {
            dst[wout++] = (uint)buf;
            buf >>= 32;
            bits -= 32u;
        }
    }
}

static inline void mldsa_expand_s_u64_safe_dev(
    ulong lw, thread ulong &buf, thread uint &bits, device uint *dst, thread uint &wout)
{
    const ulong lut = 0x0012340123401234UL;
    for (int hidx = 0; hidx < 2; ++hidx) {
        if (wout >= 32u) return;
        for (int n = 0; n < 8; ++n) {
            uint t = (uint)(lw & 0xFUL);
            lw >>= 4;
            uint enc = (uint)((lut >> (t << 2)) & 0xFU);
            buf |= ((ulong)enc << bits);
            bits += (t < 15u) ? 4u : 0u;
        }
        if (bits >= 32u && wout < 32u) {
            dst[wout++] = (uint)buf;
            buf >>= 32;
            bits -= 32u;
        }
    }
}

// 256 threads/TG = 32 keys/TG (8 simdgroups), 16.9 KB threadgroup memory.
kernel void mldsa44_k1_expand_s_ntt(
    device const uint  *d_done      [[buffer(0)]],
    device const ulong *d_rhop      [[buffer(1)]],
    device int         *d_s1_hat    [[buffer(2)]],
    device uint        *d_s2_packed [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]])
{
    if (*d_done != 0u) return;

    threadgroup uint sh_s1[4][32][33]; // 16,896 B

    const uint block_key_base = tgpig * 32u;

    // Phase A: All 256 threads run ExpandS (nonce = simdgroup_id, 0..7)
    {
        const uint nonce = tid >> 5;
        const uint lkey  = tid & 31u;
        device const ulong *rp = d_rhop + (ulong)(block_key_base + lkey) * 8UL;

        ulong st[25];
        for (int i = 0; i < 8; ++i) st[i] = rp[i];
        st[8] = (ulong)nonce | (0x1FUL << 16);
        for (int i = 9; i < 16; ++i) st[i] = 0UL;
        st[16] = 0x8000000000000000UL;
        for (int i = 17; i < 25; ++i) st[i] = 0UL;

        ulong buf  = 0UL;
        uint  bits = 0u;
        uint  wout = 0u;

        if (nonce < 4u) {
            threadgroup uint *dst = sh_s1[nonce][lkey];
            mldsa_keccak_f1600(st);
            for (int w = 0; w < 15; ++w) mldsa_expand_s_u64_fast_tg(st[w], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe_tg(st[15], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe_tg(st[16], buf, bits, dst, wout);
            while (wout < 32u) {
                mldsa_keccak_f1600(st);
                for (int w = 0; w < 17 && wout < 32u; ++w)
                    mldsa_expand_s_u64_safe_tg(st[w], buf, bits, dst, wout);
            }
        } else {
            device uint *dst = d_s2_packed + ((ulong)(block_key_base + lkey) * 4UL + (nonce - 4u)) * 32UL;
            mldsa_keccak_f1600(st);
            for (int w = 0; w < 15; ++w) mldsa_expand_s_u64_fast_dev(st[w], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe_dev(st[15], buf, bits, dst, wout);
            mldsa_expand_s_u64_safe_dev(st[16], buf, bits, dst, wout);
            while (wout < 32u) {
                mldsa_keccak_f1600(st);
                for (int w = 0; w < 17 && wout < 32u; ++w)
                    mldsa_expand_s_u64_safe_dev(st[w], buf, bits, dst, wout);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase B: All 8 simdgroups run contiguous-8 3-mul simdgroup NTT over 128 s1 polys
    const uint sg_id = tid >> 5;
    const uint lane  = tid & 31u;
    for (uint p = sg_id; p < 128u; p += 8u) {
        const uint lkey  = p >> 2;
        const uint j_idx = p & 3u;
        uint w = sh_s1[j_idx][lkey][lane];
        int a[8];
        for (int r = 0; r < 8; ++r) {
            a[r] = (int)((w >> (r << 2)) & 0xFu) - 2;
        }
        mldsa_simd_ntt(a, lane);

        const uint gkey = block_key_base + lkey;
        device int4 *dst4 = reinterpret_cast<device int4 *>(
            d_s1_hat + ((ulong)gkey * 4UL + (ulong)j_idx) * 256UL);
        dst4[lane * 2u + 0u] = int4(a[0], a[1], a[2], a[3]);
        dst4[lane * 2u + 1u] = int4(a[4], a[5], a[6], a[7]);
    }
}

// ─── Stage K2: Zero-TG-Barrier ExpandA MAC + Fused INTT/s2/Power2Round/Pack ─

#define MLDSA_K2_SAMPLE_FAST(VAL) do {                                            \
    uint _v = (VAL) & 0x7FFFFFu;                                                  \
    if (_v < (uint)MLDSA_Q) {                                                     \
        int _prod = mldsa_mont_mul((int)_v, s1_ptr[cnt]);                         \
        atomic_fetch_add_explicit(&sh_row[cnt ^ bxor], _prod, memory_order_relaxed); \
        cnt++;                                                                    \
    }                                                                             \
} while (0)

#define MLDSA_K2_SAMPLE_SAFE(VAL) do {                                            \
    uint _v = (VAL) & 0x7FFFFFu;                                                  \
    if (_v < (uint)MLDSA_Q && cnt < 256u) {                                       \
        int _prod = mldsa_mont_mul((int)_v, s1_ptr[cnt]);                         \
        atomic_fetch_add_explicit(&sh_row[cnt ^ bxor], _prod, memory_order_relaxed); \
        cnt++;                                                                    \
    }                                                                             \
} while (0)

// 64 threads/TG = 2 simdgroups = 4 keys/TG, 17.0 KB threadgroup memory.
// Zero threadgroup_barrier in entire kernel — simdgroup_barrier only!
kernel void mldsa44_k2_expand_a_mac(
    device const uint  *d_done      [[buffer(0)]],
    device const ulong *d_rho       [[buffer(1)]],
    device const int   *d_s1_hat    [[buffer(2)]],
    device const uint  *d_s2_packed [[buffer(3)]],
    device uint        *d_pk_t1_be  [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]])
{
    if (*d_done != 0u) return;

    threadgroup atomic_int sh_t_hat[4][4][256]; // 16,384 B
    threadgroup uint       sh_pack[2][80];      //    640 B

    const uint sg_id = tid >> 5;           // 0..1
    const uint lane  = tid & 31u;          // 0..31
    const uint lkey  = tid >> 4;           // 0..3 (sg_id*2 + (lane>>4))
    const uint i     = (tid >> 2) & 3u;    // 0..3
    const uint j     = tid & 3u;           // 0..3
    const uint key   = tgpig * 4u + lkey;

    // Simdgroup-local zeroing of this simdgroup's 2 keys (2048 ints -> 64/lane)
    for (uint dk = 0u; dk < 2u; ++dk) {
        const uint lk = sg_id * 2u + dk;
        for (uint row = 0u; row < 4u; ++row) {
            for (uint q = 0u; q < 8u; ++q) {
                atomic_store_explicit(&sh_t_hat[lk][row][q * 32u + lane], 0, memory_order_relaxed);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const ulong *rho_ptr = d_rho + (ulong)key * 4UL;
    device const int   *s1_ptr  = d_s1_hat + ((ulong)key * 4UL + (ulong)j) * 256UL;
    threadgroup atomic_int *sh_row = sh_t_hat[lkey][i];
    const uint bxor = ((lkey & 1u) << 4) | (i << 2);

    ulong st[25];
    st[0] = rho_ptr[0]; st[1] = rho_ptr[1]; st[2] = rho_ptr[2]; st[3] = rho_ptr[3];
    st[4] = (ulong)j | ((ulong)i << 8) | (0x1FUL << 16);
    for (int k = 5; k < 20; ++k) st[k] = 0UL;
    st[20] = 0x8000000000000000UL;
    st[21] = 0UL; st[22] = 0UL; st[23] = 0UL; st[24] = 0UL;

    uint cnt = 0u;

    // Squeezes 0..3 (<= 224 samples, no cnt < 256 check needed)
    for (int sq = 0; sq < 4; ++sq) {
        mldsa_keccak_f1600(st);
        for (int g = 0; g < 7; ++g) {
            ulong w0 = st[3 * g + 0];
            ulong w1 = st[3 * g + 1];
            ulong w2 = st[3 * g + 2];
            MLDSA_K2_SAMPLE_FAST((uint)(w0));
            MLDSA_K2_SAMPLE_FAST((uint)(w0 >> 24));
            MLDSA_K2_SAMPLE_FAST((uint)(w0 >> 48) | ((uint)w1 << 16));
            MLDSA_K2_SAMPLE_FAST((uint)(w1 >>  8));
            MLDSA_K2_SAMPLE_FAST((uint)(w1 >> 32));
            MLDSA_K2_SAMPLE_FAST((uint)(w1 >> 56) | ((uint)w2 <<  8));
            MLDSA_K2_SAMPLE_FAST((uint)(w2 >> 16));
            MLDSA_K2_SAMPLE_FAST((uint)(w2 >> 40));
        }
    }

    // Squeeze 5+ until 256 coefficients accepted
    while (cnt < 256u) {
        mldsa_keccak_f1600(st);
        for (int g = 0; g < 7 && cnt < 256u; ++g) {
            ulong w0 = st[3 * g + 0];
            ulong w1 = st[3 * g + 1];
            ulong w2 = st[3 * g + 2];
            MLDSA_K2_SAMPLE_SAFE((uint)(w0));
            MLDSA_K2_SAMPLE_SAFE((uint)(w0 >> 24));
            MLDSA_K2_SAMPLE_SAFE((uint)(w0 >> 48) | ((uint)w1 << 16));
            MLDSA_K2_SAMPLE_SAFE((uint)(w1 >>  8));
            MLDSA_K2_SAMPLE_SAFE((uint)(w1 >> 32));
            MLDSA_K2_SAMPLE_SAFE((uint)(w1 >> 56) | ((uint)w2 <<  8));
            MLDSA_K2_SAMPLE_SAFE((uint)(w2 >> 16));
            MLDSA_K2_SAMPLE_SAFE((uint)(w2 >> 40));
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Fused contiguous-8 INTT + single-load s2 + Power2Round_hi + 1-shuffle 10-bit pack
    const uint pair_g = lane >> 1;
    const uint is_odd = lane & 1u;
    threadgroup uint *sh_u = sh_pack[sg_id];

    for (uint dk = 0u; dk < 2u; ++dk) {
        const uint lk = sg_id * 2u + dk;
        const uint gk = tgpig * 4u + lk;
        for (uint row = 0u; row < 4u; ++row) {
            threadgroup atomic_int *sr = sh_t_hat[lk][row];
            const uint r_bxor = ((lk & 1u) << 4) | (row << 2);
            int a[8];
            for (uint r = 0u; r < 8u; ++r) {
                int v = atomic_load_explicit(&sr[(lane * 8u + r) ^ r_bxor], memory_order_relaxed);
                a[r] = mldsa_reduce32(v);
            }

            mldsa_simd_intt_from_pw(a, lane);

            uint s2_word = d_s2_packed[((ulong)gk * 4UL + (ulong)row) * 32UL + lane];
            uint c[8];
            for (int r = 0; r < 8; ++r) {
                int s2_val = (int)((s2_word >> (r << 2)) & 0xFu) - 2;
                int v = mldsa_reduce32(a[r] + s2_val);
                v += (v >> 31) & MLDSA_Q;
                c[r] = (uint)((v + 4095) >> 13);
            }

            uint w0 = c[0] | (c[1] << 10) | (c[2] << 20) | (c[3] << 30);
            uint w1 = (c[3] >> 2) | (c[4] << 8) | (c[5] << 18) | (c[6] << 28);
            uint w2 = (c[6] >> 4) | (c[7] << 6);

            uint p0 = simd_shuffle_down(w0, 1u);
            if (!is_odd) {
                sh_u[pair_g * 5u + 0u] = bswap32(w0);
                sh_u[pair_g * 5u + 1u] = bswap32(w1);
                sh_u[pair_g * 5u + 2u] = bswap32(w2 | (p0 << 16));
            } else {
                sh_u[pair_g * 5u + 3u] = bswap32((w0 >> 16) | (w1 << 16));
                sh_u[pair_g * 5u + 4u] = bswap32((w1 >> 16) | (w2 << 16));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device uint *dst_u32 = d_pk_t1_be + (ulong)gk * 320UL + (ulong)row * 80UL;
            dst_u32[lane]      = sh_u[lane];
            dst_u32[lane + 32] = sh_u[lane + 32];
            if (lane < 16u) dst_u32[lane + 64] = sh_u[lane + 64];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#undef MLDSA_K2_SAMPLE_FAST
#undef MLDSA_K2_SAMPLE_SAFE

// ─── Stage K3: 21-Block SHA-256(pk) -> pk_hash[8] ──────────────────────────

static inline void mldsa_sha256_compress_w16(thread uint s[8], thread uint W[16]) {
    uint a = s[0], b = s[1], c = s[2], d = s[3];
    uint e = s[4], f = s[5], g = s[6], h = s[7];

    #define _K3_R(K, M) do {                                        \
        uint _t1 = h + (K) + (M) + sha_ch(e, f, g) + sha_ep1(e);    \
        uint _t2 = sha_ep0(a) + sha_maj(a, b, c);                   \
        h = g; g = f; f = e; e = d + _t1;                           \
        d = c; c = b; b = a; a = _t1 + _t2;                         \
    } while (0)

    #define _K3_ROLL(I) do {                                        \
        uint _wi = W[(I) & 15] + sha_sig0(W[((I) - 15) & 15])       \
                 + W[((I) - 7) & 15] + sha_sig1(W[((I) - 2) & 15]); \
        W[(I) & 15] = _wi;                                          \
        _K3_R(c_mldsa_sha256_k[(I)], _wi);                          \
    } while (0)

    for (int i = 0; i < 16; ++i) {
        _K3_R(c_mldsa_sha256_k[i], W[i]);
    }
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

kernel void mldsa44_k3_pkhash(
    device const uint  *d_done     [[buffer(0)]],
    device const ulong *d_rho      [[buffer(1)]],
    device const uint  *d_pk_t1_be [[buffer(2)]],
    device uint        *d_pk_hash  [[buffer(3)]],
    uint key [[thread_position_in_grid]])
{
    if (*d_done != 0u) return;

    device const ulong *rp = d_rho + (ulong)key * 4UL;
    device const uint4 *tp4 = reinterpret_cast<device const uint4 *>(d_pk_t1_be + (ulong)key * 320UL);

    uint sha[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    uint W[16];

    // Block 0: rho[0..7] || t1[0..7]
    for (int w = 0; w < 4; ++w) {
        ulong v = rp[w];
        W[2 * w + 0] = bswap32((uint)v);
        W[2 * w + 1] = bswap32((uint)(v >> 32));
    }
    {
        uint4 v0 = tp4[0];
        uint4 v1 = tp4[1];
        W[ 8]=v0.x; W[ 9]=v0.y; W[10]=v0.z; W[11]=v0.w;
        W[12]=v1.x; W[13]=v1.y; W[14]=v1.z; W[15]=v1.w;
    }
    mldsa_sha256_compress_w16(sha, W);

    // Blocks 1..19: t1[8..311]
    for (int blk = 0; blk < 19; ++blk) {
        device const uint4 *bp4 = tp4 + 2 + blk * 4;
        uint4 v0 = bp4[0];
        uint4 v1 = bp4[1];
        uint4 v2 = bp4[2];
        uint4 v3 = bp4[3];
        W[ 0]=v0.x; W[ 1]=v0.y; W[ 2]=v0.z; W[ 3]=v0.w;
        W[ 4]=v1.x; W[ 5]=v1.y; W[ 6]=v1.z; W[ 7]=v1.w;
        W[ 8]=v2.x; W[ 9]=v2.y; W[10]=v2.z; W[11]=v2.w;
        W[12]=v3.x; W[13]=v3.y; W[14]=v3.z; W[15]=v3.w;
        mldsa_sha256_compress_w16(sha, W);
    }

    // Final Block 20: t1[312..319] || 0x80000000 || 0..0 || 10496
    {
        uint4 v0 = tp4[78];
        uint4 v1 = tp4[79];
        W[0]=v0.x; W[1]=v0.y; W[2]=v0.z; W[3]=v0.w;
        W[4]=v1.x; W[5]=v1.y; W[6]=v1.z; W[7]=v1.w;
    }
    W[ 8] = 0x80000000U;
    W[ 9] = 0U; W[10] = 0U; W[11] = 0U; W[12] = 0U; W[13] = 0U; W[14] = 0U;
    W[15] = 10496U;
    mldsa_sha256_compress_w16(sha, W);

    device uint4 *out4 = reinterpret_cast<device uint4 *>(d_pk_hash + (ulong)key * 8UL);
    out4[0] = uint4(sha[0], sha[1], sha[2], sha[3]);
    out4[1] = uint4(sha[4], sha[5], sha[6], sha[7]);
}

// ─── Stage K4: Hoisted Bump Sweep + Cold Exact & Off-Curve Verify ──────────

struct MldsaK4Precomp {
    uint sr10[6];
    uint r11_t1_base, r11_t2;
    uint r12_h_k12, r13_h_k13, r14_h_k14;
    uint w11_base;
    uint w16, w17, c18, w19, c20, w21, c22, w23;
    uint c24, c25, c26, c31, c32;
    uint w16_k16, w17_k17, w19_k19, w21_k21, w23_k23;
};

static inline void mldsa_k4_build_precomp(
    thread const uint h[8], threadgroup MldsaK4Precomp *out)
{
    uint w3  = 0x01000000U | (h[0] >> 8);
    uint w4  = (h[0] << 24) | (h[1] >> 8);
    uint w5  = (h[1] << 24) | (h[2] >> 8);
    uint w6  = (h[2] << 24) | (h[3] >> 8);
    uint w7  = (h[3] << 24) | (h[4] >> 8);
    uint w8  = (h[4] << 24) | (h[5] >> 8);
    uint w9  = (h[5] << 24) | (h[6] >> 8);
    uint w10 = (h[6] << 24) | (h[7] >> 8);

    uint a = MLDSA_TS_R2_A, b = MLDSA_TS_R2_B, c = MLDSA_TS_R2_C, d = MLDSA_TS_R2_D;
    uint e = MLDSA_TS_R2_E, f = MLDSA_TS_R2_F, g = MLDSA_TS_R2_G, hh = MLDSA_TS_R2_H;

    #define _R0(K, M) do { \
        uint _t1 = hh + sha_ep1(e) + sha_ch(e, f, g) + (K) + (M); \
        uint _t2 = sha_ep0(a) + sha_maj(a, b, c); \
        hh = g; g = f; f = e; e = d + _t1; \
        d = c; c = b; b = a; a = _t1 + _t2; \
    } while (0)

    _R0(0xe9b5dba5U, w3);
    _R0(0x3956c25bU, w4);
    _R0(0x59f111f1U, w5);
    _R0(0x923f82a4U, w6);
    _R0(0xab1c5ed5U, w7);
    _R0(0xd807aa98U, w8);
    _R0(0x12835b01U, w9);
    _R0(0x243185beU, w10);
    #undef _R0

    out->sr10[0] = a; out->sr10[1] = b; out->sr10[2] = c;
    out->sr10[3] = d; out->sr10[4] = e; out->sr10[5] = f;
    out->r11_t1_base = hh + sha_ep1(e) + sha_ch(e, f, g) + 0x550c7dc3U;
    out->r11_t2      = sha_ep0(a) + sha_maj(a, b, c);
    out->r12_h_k12   = g + 0x72be5d74U;
    out->r13_h_k13   = f + 0x80deb1feU;
    out->r14_h_k14   = e + 0x9bdc06a7U;
    out->w11_base    = h[7] << 24;

    uint w16 = w9  + MLDSA_C_S0W1_W0;
    uint w17 = w10 + MLDSA_C_S0W2_W1;
    uint c18 = sha_sig1(w16) + sha_sig0(w3) + 0x676e6572U;
    uint w19 = sha_sig1(w17) + sha_sig0(w4) + w3;
    uint c20 = sha_sig0(w5) + w4;
    uint w21 = sha_sig1(w19) + sha_sig0(w6) + w5;
    uint c22 = sha_sig0(w7) + w6;
    uint w23 = sha_sig1(w21) + w16 + sha_sig0(w8) + w7;
    uint c24 = w17 + sha_sig0(w9) + w8;
    uint c25 = sha_sig1(w23) + sha_sig0(w10) + w9;
    uint c26 = w19 + w10;
    uint c31 = sha_sig0(w16);
    uint c32 = sha_sig0(w17) + w16;

    out->w16 = w16; out->w17 = w17; out->c18 = c18; out->w19 = w19;
    out->c20 = c20; out->w21 = w21; out->c22 = c22; out->w23 = w23;
    out->c24 = c24; out->c25 = c25; out->c26 = c26; out->c31 = c31; out->c32 = c32;
    out->w16_k16 = w16 + 0xe49b69c1U;
    out->w17_k17 = w17 + 0xefbe4786U;
    out->w19_k19 = w19 + 0x240ca1ccU;
    out->w21_k21 = w21 + 0x4a7484aaU;
    out->w23_k23 = w23 + 0x76f988daU;
}

static bool mldsa_k4_cold_verify(
    device const uint  *pk_hash_ptr,
    uint                bump,
    device const uchar *d_host_seed,
    ulong               global_key_idx,
    device const uchar *d_patterns,
    device const uchar *d_lut,
    uint                dop_required,
    bool                is_doppler,
    bool                is_canonical,
    device atomic_uint *d_done,
    device uchar       *d_out)
{
    uint pkh[8];
    for (int i = 0; i < 8; ++i) pkh[i] = pk_hash_ptr[i];

    uint dig[8];
    mldsa_derive_addr_slow(pkh, bump, dig);

    bool matched;
    if (is_doppler) {
        matched = (mldsa_doppler_count_be(dig) >= dop_required);
    } else {
        matched = mldsa_b58_match_table(dig, d_patterns, d_lut);
    }
    if (!matched) return false;

    if (!mldsa44_is_off_curve(dig)) return false;

    if (is_canonical) {
        for (uint hi_b = bump + 1u; hi_b <= 255u; ++hi_b) {
            uint hi_dig[8];
            mldsa_derive_addr_slow(pkh, hi_b, hi_dig);
            if (mldsa44_is_off_curve(hi_dig)) return false;
        }
    }

    if (atomic_exchange_explicit(d_done, 1u, memory_order_relaxed) == 0u) {
        ulong xi_le[4];
        mldsa_sha256_40_le(d_host_seed, global_key_idx, xi_le);
        for (int i = 0; i < 4; ++i) {
            ulong v = xi_le[i];
            d_out[8 * i + 0] = (uchar)(v      );
            d_out[8 * i + 1] = (uchar)(v >>  8);
            d_out[8 * i + 2] = (uchar)(v >> 16);
            d_out[8 * i + 3] = (uchar)(v >> 24);
            d_out[8 * i + 4] = (uchar)(v >> 32);
            d_out[8 * i + 5] = (uchar)(v >> 40);
            d_out[8 * i + 6] = (uchar)(v >> 48);
            d_out[8 * i + 7] = (uchar)(v >> 56);
        }
        d_out[32] = (uchar)bump;
        for (int i = 33; i < 40; ++i) d_out[i] = 0u;
    }
    return true;
}

#define _K4_R_WK(WK) do {                                   \
    uint _t1 = h + (WK) + sha_ch(e, f, g) + sha_ep1(e);     \
    uint _t2 = sha_ep0(a) + sha_maj(a, b, c);               \
    h = g; g = f; f = e; e = d + _t1;                       \
    d = c; c = b; b = a; a = _t1 + _t2;                     \
} while (0)

#define _K4_R(K, M) do {                                    \
    uint _t1 = h + (K) + (M) + sha_ch(e, f, g) + sha_ep1(e);\
    uint _t2 = sha_ep0(a) + sha_maj(a, b, c);               \
    h = g; g = f; f = e; e = d + _t1;                       \
    d = c; c = b; b = a; a = _t1 + _t2;                     \
} while (0)

#define _K4_ROLL(K, I) do {                                 \
    uint _wi = W[(I) & 15] + sha_sig0(W[((I) - 15) & 15])   \
             + W[((I) - 7) & 15] + sha_sig1(W[((I) - 2) & 15]); \
    W[(I) & 15] = _wi;                                      \
    _K4_R((K), _wi);                                        \
} while (0)

static inline bool mldsa_k4_eval_bump(
    threadgroup const MldsaK4Precomp &sh,
    uint bump,
    device const uint  *pkh_ptr,
    device const uchar *d_host_seed,
    device const ulong *d_key_base,
    constant MldsaBatchParams &bp,
    uint key,
    device const uchar *d_patterns,
    device const uchar *d_lut,
    constant MldsaFastFilter &ff,
    device atomic_uint *d_done,
    device uchar       *d_out)
{
    const uint w11 = sh.w11_base | (bump << 16);

    uint t1_r11 = sh.r11_t1_base + w11;
    uint a = sh.r11_t2 + t1_r11;
    uint b = sh.sr10[0], c = sh.sr10[1], d = sh.sr10[2];
    uint e = sh.sr10[3] + t1_r11;
    uint f = sh.sr10[4], g = sh.sr10[5], h;

    {
        uint _t1 = sh.r12_h_k12 + sha_ch(e, f, g) + sha_ep1(e);
        uint _t2 = sha_ep0(a) + sha_maj(a, b, c);
        h = g; g = f; f = e; e = d + _t1;
        d = c; c = b; b = a; a = _t1 + _t2;
    }
    {
        uint _t1 = sh.r13_h_k13 + sha_ch(e, f, g) + sha_ep1(e);
        uint _t2 = sha_ep0(a) + sha_maj(a, b, c);
        h = g; g = f; f = e; e = d + _t1;
        d = c; c = b; b = a; a = _t1 + _t2;
    }
    {
        uint _t1 = sh.r14_h_k14 + sha_ch(e, f, g) + sha_ep1(e);
        uint _t2 = sha_ep0(a) + sha_maj(a, b, c);
        h = g; g = f; f = e; e = d + _t1;
        d = c; c = b; b = a; a = _t1 + _t2;
    }
    _K4_R_WK(0xc19bf174U);

    uint W[16];
    W[0] = sh.w16; _K4_R_WK(sh.w16_k16);
    W[1] = sh.w17; _K4_R_WK(sh.w17_k17);
    uint w18 = sh.c18 + w11; W[2] = w18; _K4_R(0x0fc19dc6U, w18);
    W[3] = sh.w19; _K4_R_WK(sh.w19_k19);
    uint w20 = sha_sig1(w18) + sh.c20; W[4] = w20; _K4_R(0x2de92c6fU, w20);
    W[5] = sh.w21; _K4_R_WK(sh.w21_k21);
    uint w22 = sha_sig1(w20) + sh.c22; W[6] = w22; _K4_R(0x5cb0a9dcU, w22);
    W[7] = sh.w23; _K4_R_WK(sh.w23_k23);
    uint w24 = sha_sig1(w22) + sh.c24; W[8] = w24; _K4_R(0x983e5152U, w24);
    uint w25 = w18 + sh.c25; W[9] = w25; _K4_R(0xa831c66dU, w25);
    uint w26 = sha_sig1(w24) + sha_sig0(w11) + sh.c26; W[10] = w26; _K4_R(0xb00327c8U, w26);
    uint w27 = sha_sig1(w25) + w20 + w11; W[11] = w27; _K4_R(0xbf597fc7U, w27);
    uint w28 = sha_sig1(w26) + sh.w21; W[12] = w28; _K4_R(0xc6e00bf3U, w28);
    uint w29 = sha_sig1(w27) + w22; W[13] = w29; _K4_R(0xd5a79147U, w29);
    uint w30 = sha_sig1(w28) + sh.w23; W[14] = w30; _K4_R(0x06ca6351U, w30);
    uint w31 = sha_sig1(w29) + w24 + sh.c31; W[15] = w31; _K4_R(0x14292967U, w31);

    {
        uint w32 = sha_sig1(w30) + w25 + sh.c32;
        W[0] = w32;
        _K4_R(0x27b70a85U, w32);
    }

    _K4_ROLL(0x2e1b2138U, 33);
    _K4_ROLL(0x4d2c6dfcU, 34); _K4_ROLL(0x53380d13U, 35);
    _K4_ROLL(0x650a7354U, 36); _K4_ROLL(0x766a0abbU, 37);
    _K4_ROLL(0x81c2c92eU, 38); _K4_ROLL(0x92722c85U, 39);
    _K4_ROLL(0xa2bfe8a1U, 40); _K4_ROLL(0xa81a664bU, 41);
    _K4_ROLL(0xc24b8b70U, 42); _K4_ROLL(0xc76c51a3U, 43);
    _K4_ROLL(0xd192e819U, 44); _K4_ROLL(0xd6990624U, 45);
    _K4_ROLL(0xf40e3585U, 46); _K4_ROLL(0x106aa070U, 47);
    _K4_ROLL(0x19a4c116U, 48); _K4_ROLL(0x1e376c08U, 49);
    _K4_ROLL(0x2748774cU, 50); _K4_ROLL(0x34b0bcb5U, 51);
    _K4_ROLL(0x391c0cb3U, 52); _K4_ROLL(0x4ed8aa4aU, 53);
    _K4_ROLL(0x5b9cca4fU, 54); _K4_ROLL(0x682e6ff3U, 55);
    _K4_ROLL(0x748f82eeU, 56); _K4_ROLL(0x78a5636fU, 57);
    _K4_ROLL(0x84c87814U, 58); _K4_ROLL(0x8cc70208U, 59);
    _K4_ROLL(0x90befffaU, 60); _K4_ROLL(0xa4506cebU, 61);
    _K4_ROLL(0xbef9a3f7U, 62); _K4_ROLL(0xc67178f2U, 63);

    uint s0 = a + 0x6a09e667U, s1 = b + 0xbb67ae85U;
    uint s2 = c + 0x3c6ef372U, s3 = d + 0xa54ff53aU;
    uint s4 = e + 0x510e527fU, s5 = f + 0x9b05688cU;
    uint s6 = g + 0x1f83d9abU, s7 = h + 0x5be0cd19U;

    a = s0; b = s1; c = s2; d = s3;
    e = s4; f = s5; g = s6; h = s7;

    for (int r = 0; r < 63; ++r) {
        _K4_R_WK(c_mldsa_w1_k[r]);
    }

    bool maybe;
    if (!FC_DOPPLER && FC_PREFIX_FAST) {
        uint t1 = h + c_mldsa_w1_k[63] + sha_ch(e, f, g) + sha_ep1(e);
        uint t2 = sha_ep0(a) + sha_maj(a, b, c);
        uint o0 = s0 + t1 + t2;
        maybe = mldsa_ff_check_prefix32(o0, ff);
    } else {
        _K4_R_WK(c_mldsa_w1_k[63]);
        uint dig[8] = { s0 + a, s1 + b, s2 + c, s3 + d, s4 + e, s5 + f, s6 + g, s7 + h };
        if (FC_DOPPLER) {
            maybe = (mldsa_doppler_count_be(dig) >= bp.dop_required);
        } else {
            maybe = mldsa_ff_maybe_match(dig, ff);
        }
    }

    if (maybe) {
        ulong gkey_idx = *d_key_base + bp.batch_offset + (ulong)key;
        if (mldsa_k4_cold_verify(
                pkh_ptr, bump, d_host_seed, gkey_idx,
                d_patterns, d_lut, bp.dop_required, FC_DOPPLER, FC_CANONICAL, d_done, d_out)) {
            return true;
        }
    }
    return false;
}

// K4 Any-bump: 128 threads/TG = 1 key/TG, 2 bumps/thread.
kernel void mldsa44_k4_any(
    device const uchar        *d_host_seed [[buffer(0)]],
    device const ulong        *d_key_base  [[buffer(1)]],
    constant MldsaBatchParams &bp          [[buffer(2)]],
    device const uint         *d_pk_hash   [[buffer(3)]],
    device const uchar        *d_patterns  [[buffer(4)]],
    device const uchar        *d_lut       [[buffer(5)]],
    constant MldsaFastFilter  &ff          [[buffer(6)]],
    device atomic_uint        *d_done      [[buffer(7)]],
    device ulong              *d_count     [[buffer(8)]],
    device uchar              *d_out       [[buffer(9)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(d_done, memory_order_relaxed) != 0u) return;

    threadgroup MldsaK4Precomp sh;

    const uint key = tgpig;
    device const uint *pkh_ptr = d_pk_hash + (ulong)key * 8UL;

    if (tid == 0u) {
        uint h[8];
        for (int i = 0; i < 8; ++i) h[i] = pkh_ptr[i];
        mldsa_k4_build_precomp(h, &sh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < 2u; ++it) {
        const uint bump = 255u - (tid * 2u + it);
        if (mldsa_k4_eval_bump(
                sh, bump, pkh_ptr, d_host_seed, d_key_base, bp,
                key, d_patterns, d_lut, ff, d_done, d_out)) {
            break;
        }
    }

    if (tgpig == 0u && tid == 0u) {
        *d_count += (ulong)bp.batch_keys * 256UL;
    }
}

// K4 Canonical-bump: 256 threads/TG = 32 keys/TG (8 threads/key, bumps 255..248).
kernel void mldsa44_k4_canonical(
    device const uchar        *d_host_seed [[buffer(0)]],
    device const ulong        *d_key_base  [[buffer(1)]],
    constant MldsaBatchParams &bp          [[buffer(2)]],
    device const uint         *d_pk_hash   [[buffer(3)]],
    device const uchar        *d_patterns  [[buffer(4)]],
    device const uchar        *d_lut       [[buffer(5)]],
    constant MldsaFastFilter  &ff          [[buffer(6)]],
    device atomic_uint        *d_done      [[buffer(7)]],
    device ulong              *d_count     [[buffer(8)]],
    device uchar              *d_out       [[buffer(9)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(d_done, memory_order_relaxed) != 0u) return;

    threadgroup MldsaK4Precomp sh[32];

    const uint grp      = tid >> 3;
    const uint grp_lane = tid & 7u;
    const uint key      = tgpig * 32u + grp;
    device const uint *pkh_ptr = d_pk_hash + (ulong)key * 8UL;

    if (grp_lane == 0u) {
        uint h[8];
        for (int i = 0; i < 8; ++i) h[i] = pkh_ptr[i];
        mldsa_k4_build_precomp(h, &sh[grp]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint bump = 255u - grp_lane;
    mldsa_k4_eval_bump(
        sh[grp], bump, pkh_ptr, d_host_seed, d_key_base, bp,
        key, d_patterns, d_lut, ff, d_done, d_out);

    if (tgpig == 0u && tid == 0u) {
        *d_count += (ulong)bp.batch_keys;
    }
}

kernel void mldsa44_advance_base(
    device ulong       *d_key_base [[buffer(0)]],
    device const uint  *d_done     [[buffer(1)]],
    constant ulong     &delta      [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u && *d_done == 0u) {
        *d_key_base += delta;
    }
}

// ─── KAT Test Kernels (used by `cargo test --features=metal`) ─────────────

// Direct seed expansion (takes raw 32-byte FIPS 204 seeds xi[0..31] without
// SHA-256 bootstrap) so production K1 -> K2 -> K3 can be KAT-tested on the
// 4 official NIST ACVP ML-DSA-44 vectors.
kernel void mldsa44_kat_k0_direct(
    device const uchar *d_seeds [[buffer(0)]],
    device ulong       *d_rho   [[buffer(1)]],
    device ulong       *d_rhop  [[buffer(2)]],
    uint key [[thread_position_in_grid]])
{
    device const uchar *xi = d_seeds + (ulong)key * 32UL;
    ulong st[25];
    for (int i = 0; i < 4; ++i) {
        ulong v = 0UL;
        for (int b = 0; b < 8; ++b) v |= ((ulong)xi[i * 8 + b]) << (b * 8);
        st[i] = v;
    }
    st[4] = 0x00000000001F0404UL;
    for (int i = 5; i < 16; ++i) st[i] = 0UL;
    st[16] = 0x8000000000000000UL;
    for (int i = 17; i < 25; ++i) st[i] = 0UL;

    mldsa_keccak_f1600(st);

    device ulong *rho_dst  = d_rho  + (ulong)key * 4UL;
    device ulong *rhop_dst = d_rhop + (ulong)key * 8UL;
    for (int i = 0; i < 4; ++i) rho_dst[i]  = st[i];
    for (int i = 0; i < 8; ++i) rhop_dst[i] = st[4 + i];
}

// Evaluates all 256 bumps for one pk_hash via BOTH hoisted K4 fast path AND
// cold mldsa_derive_addr_slow, plus mldsa44_is_off_curve.
kernel void mldsa44_kat_k4_all_bumps(
    device const uint *d_pkh        [[buffer(0)]],
    device uint       *d_addrs_fast [[buffer(1)]],
    device uint       *d_addrs_slow [[buffer(2)]],
    device uchar      *d_off_curve  [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup MldsaK4Precomp sh;
    if (tid == 0u) {
        uint h[8];
        for (int i = 0; i < 8; ++i) h[i] = d_pkh[i];
        mldsa_k4_build_precomp(h, &sh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bump = tid;
    uint w11 = sh.w11_base | (bump << 16);

    uint t1_r11 = sh.r11_t1_base + w11;
    uint a = sh.r11_t2 + t1_r11;
    uint b = sh.sr10[0], c = sh.sr10[1], d = sh.sr10[2];
    uint e = sh.sr10[3] + t1_r11;
    uint f = sh.sr10[4], g = sh.sr10[5], h;

    { uint _t1 = sh.r12_h_k12 + sha_ch(e, f, g) + sha_ep1(e), _t2 = sha_ep0(a) + sha_maj(a, b, c); h = g; g = f; f = e; e = d + _t1; d = c; c = b; b = a; a = _t1 + _t2; }
    { uint _t1 = sh.r13_h_k13 + sha_ch(e, f, g) + sha_ep1(e), _t2 = sha_ep0(a) + sha_maj(a, b, c); h = g; g = f; f = e; e = d + _t1; d = c; c = b; b = a; a = _t1 + _t2; }
    { uint _t1 = sh.r14_h_k14 + sha_ch(e, f, g) + sha_ep1(e), _t2 = sha_ep0(a) + sha_maj(a, b, c); h = g; g = f; f = e; e = d + _t1; d = c; c = b; b = a; a = _t1 + _t2; }
    _K4_R_WK(0xc19bf174U);

    uint W[16];
    W[0] = sh.w16; _K4_R_WK(sh.w16_k16);
    W[1] = sh.w17; _K4_R_WK(sh.w17_k17);
    uint w18 = sh.c18 + w11; W[2] = w18; _K4_R(0x0fc19dc6U, w18);
    W[3] = sh.w19; _K4_R_WK(sh.w19_k19);
    uint w20 = sha_sig1(w18) + sh.c20; W[4] = w20; _K4_R(0x2de92c6fU, w20);
    W[5] = sh.w21; _K4_R_WK(sh.w21_k21);
    uint w22 = sha_sig1(w20) + sh.c22; W[6] = w22; _K4_R(0x5cb0a9dcU, w22);
    W[7] = sh.w23; _K4_R_WK(sh.w23_k23);
    uint w24 = sha_sig1(w22) + sh.c24; W[8] = w24; _K4_R(0x983e5152U, w24);
    uint w25 = w18 + sh.c25; W[9] = w25; _K4_R(0xa831c66dU, w25);
    uint w26 = sha_sig1(w24) + sha_sig0(w11) + sh.c26; W[10] = w26; _K4_R(0xb00327c8U, w26);
    uint w27 = sha_sig1(w25) + w20 + w11; W[11] = w27; _K4_R(0xbf597fc7U, w27);
    uint w28 = sha_sig1(w26) + sh.w21; W[12] = w28; _K4_R(0xc6e00bf3U, w28);
    uint w29 = sha_sig1(w27) + w22; W[13] = w29; _K4_R(0xd5a79147U, w29);
    uint w30 = sha_sig1(w28) + sh.w23; W[14] = w30; _K4_R(0x06ca6351U, w30);
    uint w31 = sha_sig1(w29) + w24 + sh.c31; W[15] = w31; _K4_R(0x14292967U, w31);
    { uint w32 = sha_sig1(w30) + w25 + sh.c32; W[0] = w32; _K4_R(0x27b70a85U, w32); }

    _K4_ROLL(0x2e1b2138U, 33);
    _K4_ROLL(0x4d2c6dfcU, 34); _K4_ROLL(0x53380d13U, 35);
    _K4_ROLL(0x650a7354U, 36); _K4_ROLL(0x766a0abbU, 37);
    _K4_ROLL(0x81c2c92eU, 38); _K4_ROLL(0x92722c85U, 39);
    _K4_ROLL(0xa2bfe8a1U, 40); _K4_ROLL(0xa81a664bU, 41);
    _K4_ROLL(0xc24b8b70U, 42); _K4_ROLL(0xc76c51a3U, 43);
    _K4_ROLL(0xd192e819U, 44); _K4_ROLL(0xd6990624U, 45);
    _K4_ROLL(0xf40e3585U, 46); _K4_ROLL(0x106aa070U, 47);
    _K4_ROLL(0x19a4c116U, 48); _K4_ROLL(0x1e376c08U, 49);
    _K4_ROLL(0x2748774cU, 50); _K4_ROLL(0x34b0bcb5U, 51);
    _K4_ROLL(0x391c0cb3U, 52); _K4_ROLL(0x4ed8aa4aU, 53);
    _K4_ROLL(0x5b9cca4fU, 54); _K4_ROLL(0x682e6ff3U, 55);
    _K4_ROLL(0x748f82eeU, 56); _K4_ROLL(0x78a5636fU, 57);
    _K4_ROLL(0x84c87814U, 58); _K4_ROLL(0x8cc70208U, 59);
    _K4_ROLL(0x90befffaU, 60); _K4_ROLL(0xa4506cebU, 61);
    _K4_ROLL(0xbef9a3f7U, 62); _K4_ROLL(0xc67178f2U, 63);

    uint s0 = a + 0x6a09e667U, s1 = b + 0xbb67ae85U;
    uint s2 = c + 0x3c6ef372U, s3 = d + 0xa54ff53aU;
    uint s4 = e + 0x510e527fU, s5 = f + 0x9b05688cU;
    uint s6 = g + 0x1f83d9abU, s7 = h + 0x5be0cd19U;

    a = s0; b = s1; c = s2; d = s3;
    e = s4; f = s5; g = s6; h = s7;
    for (int r = 0; r < 64; ++r) _K4_R_WK(c_mldsa_w1_k[r]);

    uint fast_dig[8] = { s0 + a, s1 + b, s2 + c, s3 + d, s4 + e, s5 + f, s6 + g, s7 + h };
    for (int i = 0; i < 8; ++i) d_addrs_fast[bump * 8u + i] = fast_dig[i];

    uint pkh[8];
    for (int i = 0; i < 8; ++i) pkh[i] = d_pkh[i];
    uint slow_dig[8];
    mldsa_derive_addr_slow(pkh, bump, slow_dig);
    for (int i = 0; i < 8; ++i) d_addrs_slow[bump * 8u + i] = slow_dig[i];

    d_off_curve[bump] = mldsa44_is_off_curve(slow_dig) ? 1u : 0u;
}

#undef _K4_R_WK
#undef _K4_R
#undef _K4_ROLL
