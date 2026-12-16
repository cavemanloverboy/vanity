/* fe8.cuh — RTX 4090 (sm_89) optimized Ed25519 primitives:
   - 8x32-bit unsigned field arithmetic mod 2^255-19 with native PTX carry-chain IMAD
   - 128-byte aligned AoS comb table loaded via 6x LDG.E.128 (1 cache line/entry)
   - Parallel comb table builder + normalizer
   - Compact 16-word rolling SHA-512 for 32-byte Ed25519 seeds */

#ifndef ED25519_FE8_CUH
#define ED25519_FE8_CUH

#include <stdint.h>

typedef uint32_t fe8[8];

/* ─── 8x32-bit unsigned field arithmetic mod p = 2^255 - 19 ──────────────── */

static __device__ __forceinline__ void fe8_0(fe8 h)
{
    #pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = 0U;
}

static __device__ __forceinline__ void fe8_1(fe8 h)
{
    h[0] = 1U;
    #pragma unroll
    for (int i = 1; i < 8; ++i) h[i] = 0U;
}

static __device__ __forceinline__ void fe8_copy(fe8 h, const fe8 f)
{
    #pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = f[i];
}

static __device__ __forceinline__ void fe8_add(fe8 h, const fe8 a, const fe8 b)
{
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7, _c;\n\t"
        "add.cc.u32    _r0, %8,  %16;\n\t"
        "addc.cc.u32   _r1, %9,  %17;\n\t"
        "addc.cc.u32   _r2, %10, %18;\n\t"
        "addc.cc.u32   _r3, %11, %19;\n\t"
        "addc.cc.u32   _r4, %12, %20;\n\t"
        "addc.cc.u32   _r5, %13, %21;\n\t"
        "addc.cc.u32   _r6, %14, %22;\n\t"
        "addc.cc.u32   _r7, %15, %23;\n\t"
        "addc.u32      _c,  0,   0;\n\t"
        "mad.lo.cc.u32 _r0, _c,  38, _r0;\n\t"
        "addc.cc.u32   %1,  _r1, 0;\n\t"
        "addc.cc.u32   %2,  _r2, 0;\n\t"
        "addc.cc.u32   %3,  _r3, 0;\n\t"
        "addc.cc.u32   %4,  _r4, 0;\n\t"
        "addc.cc.u32   %5,  _r5, 0;\n\t"
        "addc.cc.u32   %6,  _r6, 0;\n\t"
        "addc.cc.u32   %7,  _r7, 0;\n\t"
        "addc.u32      _c,  0,   0;\n\t"
        "mad.lo.u32    %0,  _c,  38, _r0;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
          "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
    );
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3;
    h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7;
}

static __device__ __forceinline__ void fe8_sub(fe8 h, const fe8 a, const fe8 b)
{
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7, _b;\n\t"
        "sub.cc.u32  _r0, %8,  %16;\n\t"
        "subc.cc.u32 _r1, %9,  %17;\n\t"
        "subc.cc.u32 _r2, %10, %18;\n\t"
        "subc.cc.u32 _r3, %11, %19;\n\t"
        "subc.cc.u32 _r4, %12, %20;\n\t"
        "subc.cc.u32 _r5, %13, %21;\n\t"
        "subc.cc.u32 _r6, %14, %22;\n\t"
        "subc.cc.u32 _r7, %15, %23;\n\t"
        "subc.u32    _b,  0,   0;\n\t"
        "and.b32     _b,  _b,  38;\n\t"
        "sub.cc.u32  _r0, _r0, _b;\n\t"
        "subc.cc.u32 %1,  _r1, 0;\n\t"
        "subc.cc.u32 %2,  _r2, 0;\n\t"
        "subc.cc.u32 %3,  _r3, 0;\n\t"
        "subc.cc.u32 %4,  _r4, 0;\n\t"
        "subc.cc.u32 %5,  _r5, 0;\n\t"
        "subc.cc.u32 %6,  _r6, 0;\n\t"
        "subc.cc.u32 %7,  _r7, 0;\n\t"
        "subc.u32    _b,  0,   0;\n\t"
        "and.b32     _b,  _b,  38;\n\t"
        "sub.u32     %0,  _r0, _b;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
          "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
    );
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3;
    h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7;
}

/* Negate a canonical element a < p: h = p - a (never borrows). */
static __device__ __forceinline__ void fe8_neg_canon(fe8 h, const fe8 a)
{
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7;\n\t"
        "sub.cc.u32  _r0, 0xffffffed, %8;\n\t"
        "subc.cc.u32 _r1, 0xffffffff, %9;\n\t"
        "subc.cc.u32 _r2, 0xffffffff, %10;\n\t"
        "subc.cc.u32 _r3, 0xffffffff, %11;\n\t"
        "subc.cc.u32 _r4, 0xffffffff, %12;\n\t"
        "subc.cc.u32 _r5, 0xffffffff, %13;\n\t"
        "subc.cc.u32 _r6, 0xffffffff, %14;\n\t"
        "subc.u32    _r7, 0x7fffffff, %15;\n\t"
        "mov.u32     %0, _r0;\n\t"
        "mov.u32     %1, _r1;\n\t"
        "mov.u32     %2, _r2;\n\t"
        "mov.u32     %3, _r3;\n\t"
        "mov.u32     %4, _r4;\n\t"
        "mov.u32     %5, _r5;\n\t"
        "mov.u32     %6, _r6;\n\t"
        "mov.u32     %7, _r7;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
    );
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3;
    h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7;
}

/* Unified single-block 8x32-bit modular multiplication mod (2^255 - 19).
   Separates even (i+j even) and odd (i+j odd) products into fixed 64-bit
   register pairs (e0..e7, o0..o6) so ptxas emits native IMAD.WIDE.U32.X
   with ZERO odd-pair register-alignment MOVs! */
#define FE8_EO_FIRST(ai, b0, b1, b2, b3, p0l,p0h, p1l,p1h, p2l,p2h, p3l,p3h) \
    "mul.lo.u32     " #p0l ", " ai ", " b0 ";\n\t" \
    "mul.hi.u32     " #p0h ", " ai ", " b0 ";\n\t" \
    "mul.lo.u32     " #p1l ", " ai ", " b1 ";\n\t" \
    "mul.hi.u32     " #p1h ", " ai ", " b1 ";\n\t" \
    "mul.lo.u32     " #p2l ", " ai ", " b2 ";\n\t" \
    "mul.hi.u32     " #p2h ", " ai ", " b2 ";\n\t" \
    "mul.lo.u32     " #p3l ", " ai ", " b3 ";\n\t" \
    "mul.hi.u32     " #p3h ", " ai ", " b3 ";\n\t"

#define FE8_EO_NEW(ai, b0, b1, b2, b3, p0l,p0h, p1l,p1h, p2l,p2h, p3l,p3h) \
    "mad.lo.cc.u32  " #p0l ", " ai ", " b0 ", " #p0l ";\n\t" \
    "madc.hi.cc.u32 " #p0h ", " ai ", " b0 ", " #p0h ";\n\t" \
    "madc.lo.cc.u32 " #p1l ", " ai ", " b1 ", " #p1l ";\n\t" \
    "madc.hi.cc.u32 " #p1h ", " ai ", " b1 ", " #p1h ";\n\t" \
    "madc.lo.cc.u32 " #p2l ", " ai ", " b2 ", " #p2l ";\n\t" \
    "madc.hi.cc.u32 " #p2h ", " ai ", " b2 ", " #p2h ";\n\t" \
    "madc.lo.cc.u32 " #p3l ", " ai ", " b3 ", 0;\n\t" \
    "madc.hi.u32    " #p3h ", " ai ", " b3 ", 0;\n\t"

#define FE8_EO_CARRY(ai, b0, b1, b2, b3, p0l,p0h, p1l,p1h, p2l,p2h, p3l,p3h, cl,ch) \
    "mad.lo.cc.u32  " #p0l ", " ai ", " b0 ", " #p0l ";\n\t" \
    "madc.hi.cc.u32 " #p0h ", " ai ", " b0 ", " #p0h ";\n\t" \
    "madc.lo.cc.u32 " #p1l ", " ai ", " b1 ", " #p1l ";\n\t" \
    "madc.hi.cc.u32 " #p1h ", " ai ", " b1 ", " #p1h ";\n\t" \
    "madc.lo.cc.u32 " #p2l ", " ai ", " b2 ", " #p2l ";\n\t" \
    "madc.hi.cc.u32 " #p2h ", " ai ", " b2 ", " #p2h ";\n\t" \
    "madc.lo.cc.u32 " #p3l ", " ai ", " b3 ", " #p3l ";\n\t" \
    "madc.hi.cc.u32 " #p3h ", " ai ", " b3 ", " #p3h ";\n\t" \
    "addc.u32       " #cl  ", 0, 0;\n\t" \
    "mov.u32        " #ch  ", 0;\n\t"

#define FE8_EO_LAST(ai, b0, b1, b2, b3, p0l,p0h, p1l,p1h, p2l,p2h, p3l,p3h) \
    "mad.lo.cc.u32  " #p0l ", " ai ", " b0 ", " #p0l ";\n\t" \
    "madc.hi.cc.u32 " #p0h ", " ai ", " b0 ", " #p0h ";\n\t" \
    "madc.lo.cc.u32 " #p1l ", " ai ", " b1 ", " #p1l ";\n\t" \
    "madc.hi.cc.u32 " #p1h ", " ai ", " b1 ", " #p1h ";\n\t" \
    "madc.lo.cc.u32 " #p2l ", " ai ", " b2 ", " #p2l ";\n\t" \
    "madc.hi.cc.u32 " #p2h ", " ai ", " b2 ", " #p2h ";\n\t" \
    "madc.lo.cc.u32 " #p3l ", " ai ", " b3 ", " #p3l ";\n\t" \
    "madc.hi.u32    " #p3h ", " ai ", " b3 ", " #p3h ";\n\t"

#define FE8_PTX_REDUCE_OUT                                              \
    "mad.lo.cc.u32  _t0, _t8,  38, _t0;\n\t"                            \
    "madc.hi.cc.u32 _t1, _t8,  38, _t1;\n\t"                            \
    "madc.lo.cc.u32 _t2, _t10, 38, _t2;\n\t"                            \
    "madc.hi.cc.u32 _t3, _t10, 38, _t3;\n\t"                            \
    "madc.lo.cc.u32 _t4, _t12, 38, _t4;\n\t"                            \
    "madc.hi.cc.u32 _t5, _t12, 38, _t5;\n\t"                            \
    "madc.lo.cc.u32 _t6, _t14, 38, _t6;\n\t"                            \
    "madc.hi.cc.u32 _t7, _t14, 38, _t7;\n\t"                            \
    "addc.u32       _c,  0,    0;\n\t"                                  \
    "mad.lo.cc.u32  _t1, _t9,  38, _t1;\n\t"                            \
    "madc.hi.cc.u32 _t2, _t9,  38, _t2;\n\t"                            \
    "madc.lo.cc.u32 _t3, _t11, 38, _t3;\n\t"                            \
    "madc.hi.cc.u32 _t4, _t11, 38, _t4;\n\t"                            \
    "madc.lo.cc.u32 _t5, _t13, 38, _t5;\n\t"                            \
    "madc.hi.cc.u32 _t6, _t13, 38, _t6;\n\t"                            \
    "madc.lo.cc.u32 _t7, _t15, 38, _t7;\n\t"                            \
    "madc.hi.u32    _c,  _t15, 38, _c;\n\t"                             \
    "mad.lo.cc.u32  _t0, _c,   38, _t0;\n\t"                            \
    "addc.cc.u32    %1,  _t1,  0;\n\t"                                  \
    "addc.cc.u32    %2,  _t2,  0;\n\t"                                  \
    "addc.cc.u32    %3,  _t3,  0;\n\t"                                  \
    "addc.cc.u32    %4,  _t4,  0;\n\t"                                  \
    "addc.cc.u32    %5,  _t5,  0;\n\t"                                  \
    "addc.cc.u32    %6,  _t6,  0;\n\t"                                  \
    "addc.cc.u32    %7,  _t7,  0;\n\t"                                  \
    "addc.u32       _c,  0,    0;\n\t"                                  \
    "mad.lo.u32     %0,  _c,   38, _t0;\n\t"

#ifndef FE8_MUL_ATTR
#define FE8_MUL_ATTR __forceinline__
#endif

static __device__ FE8_MUL_ATTR void fe8_mul(fe8 h, const fe8 a, const fe8 b)
{
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "{\n\t"
        ".reg .u32 e0l,e0h,e1l,e1h,e2l,e2h,e3l,e3h,e4l,e4h,e5l,e5h,e6l,e6h,e7l,e7h;\n\t"
        ".reg .u32 o0l,o0h,o1l,o1h,o2l,o2h,o3l,o3h,o4l,o4h,o5l,o5h,o6l,o6h,o7l,ce;\n\t"
        /* Even-sum products (i+j even) into e0..e7 */
        FE8_EO_FIRST("%8",  "%16","%18","%20","%22", e0l,e0h, e1l,e1h, e2l,e2h, e3l,e3h)
        FE8_EO_NEW  ("%9",  "%17","%19","%21","%23", e1l,e1h, e2l,e2h, e3l,e3h, e4l,e4h)
        FE8_EO_CARRY("%10", "%16","%18","%20","%22", e1l,e1h, e2l,e2h, e3l,e3h, e4l,e4h, e5l,e5h)
        FE8_EO_LAST ("%11", "%17","%19","%21","%23", e2l,e2h, e3l,e3h, e4l,e4h, e5l,e5h)
        FE8_EO_CARRY("%12", "%16","%18","%20","%22", e2l,e2h, e3l,e3h, e4l,e4h, e5l,e5h, e6l,e6h)
        FE8_EO_LAST ("%13", "%17","%19","%21","%23", e3l,e3h, e4l,e4h, e5l,e5h, e6l,e6h)
        FE8_EO_CARRY("%14", "%16","%18","%20","%22", e3l,e3h, e4l,e4h, e5l,e5h, e6l,e6h, e7l,e7h)
        FE8_EO_LAST ("%15", "%17","%19","%21","%23", e4l,e4h, e5l,e5h, e6l,e6h, e7l,e7h)

        /* Odd-sum products (i+j odd) into o0..o6 + o7l */
        FE8_EO_FIRST("%8",  "%17","%19","%21","%23", o0l,o0h, o1l,o1h, o2l,o2h, o3l,o3h)
        FE8_EO_CARRY("%9",  "%16","%18","%20","%22", o0l,o0h, o1l,o1h, o2l,o2h, o3l,o3h, o4l,o4h)
        FE8_EO_LAST ("%10", "%17","%19","%21","%23", o1l,o1h, o2l,o2h, o3l,o3h, o4l,o4h)
        FE8_EO_CARRY("%11", "%16","%18","%20","%22", o1l,o1h, o2l,o2h, o3l,o3h, o4l,o4h, o5l,o5h)
        FE8_EO_LAST ("%12", "%17","%19","%21","%23", o2l,o2h, o3l,o3h, o4l,o4h, o5l,o5h)
        FE8_EO_CARRY("%13", "%16","%18","%20","%22", o2l,o2h, o3l,o3h, o4l,o4h, o5l,o5h, o6l,o6h)
        FE8_EO_LAST ("%14", "%17","%19","%21","%23", o3l,o3h, o4l,o4h, o5l,o5h, o6l,o6h)
        "mad.lo.cc.u32  o3l, %15, %16, o3l;\n\t"
        "madc.hi.cc.u32 o3h, %15, %16, o3h;\n\t"
        "madc.lo.cc.u32 o4l, %15, %18, o4l;\n\t"
        "madc.hi.cc.u32 o4h, %15, %18, o4h;\n\t"
        "madc.lo.cc.u32 o5l, %15, %20, o5l;\n\t"
        "madc.hi.cc.u32 o5h, %15, %20, o5h;\n\t"
        "madc.lo.cc.u32 o6l, %15, %22, o6l;\n\t"
        "madc.hi.cc.u32 o6h, %15, %22, o6h;\n\t"
        "addc.u32       o7l, 0,   0;\n\t"

        /* Combine E_hi + O_hi first (carry out of limb 15 is 0 since a*b < 2^512),
           then reduce once with only 8 IMAD.WIDE instead of 16! */
        "add.cc.u32     e4l, e4l, o3h;\n\t"
        "addc.cc.u32    e4h, e4h, o4l;\n\t"
        "addc.cc.u32    e5l, e5l, o4h;\n\t"
        "addc.cc.u32    e5h, e5h, o5l;\n\t"
        "addc.cc.u32    e6l, e6l, o5h;\n\t"
        "addc.cc.u32    e6h, e6h, o6l;\n\t"
        "addc.cc.u32    e7l, e7l, o6h;\n\t"
        "addc.u32       e7h, e7h, o7l;\n\t"

        "mad.lo.cc.u32  e0l, e4l, 38, e0l;\n\t"
        "madc.hi.cc.u32 e0h, e4l, 38, e0h;\n\t"
        "madc.lo.cc.u32 e1l, e5l, 38, e1l;\n\t"
        "madc.hi.cc.u32 e1h, e5l, 38, e1h;\n\t"
        "madc.lo.cc.u32 e2l, e6l, 38, e2l;\n\t"
        "madc.hi.cc.u32 e2h, e6l, 38, e2h;\n\t"
        "madc.lo.cc.u32 e3l, e7l, 38, e3l;\n\t"
        "madc.hi.cc.u32 e3h, e7l, 38, e3h;\n\t"
        "addc.u32       ce,  0,   0;\n\t"

        "mad.lo.cc.u32  o0l, e4h, 38, o0l;\n\t"
        "madc.hi.cc.u32 o0h, e4h, 38, o0h;\n\t"
        "madc.lo.cc.u32 o1l, e5h, 38, o1l;\n\t"
        "madc.hi.cc.u32 o1h, e5h, 38, o1h;\n\t"
        "madc.lo.cc.u32 o2l, e6h, 38, o2l;\n\t"
        "madc.hi.cc.u32 o2h, e6h, 38, o2h;\n\t"
        "madc.lo.cc.u32 o3l, e7h, 38, o3l;\n\t"
        "madc.hi.u32    o3h, e7h, 38, 0;\n\t"

        /* Combine e0..e3 + (o0..o3l << 32) and fold total carry into %0..%7 */
        "add.cc.u32     e0h, e0h, o0l;\n\t"
        "addc.cc.u32    e1l, e1l, o0h;\n\t"
        "addc.cc.u32    e1h, e1h, o1l;\n\t"
        "addc.cc.u32    e2l, e2l, o1h;\n\t"
        "addc.cc.u32    e2h, e2h, o2l;\n\t"
        "addc.cc.u32    e3l, e3l, o2h;\n\t"
        "addc.cc.u32    e3h, e3h, o3l;\n\t"
        "addc.u32       ce,  ce,  o3h;\n\t"

        "mad.lo.cc.u32  e0l, ce,  38, e0l;\n\t"
        "addc.cc.u32    %1,  e0h, 0;\n\t"
        "addc.cc.u32    %2,  e1l, 0;\n\t"
        "addc.cc.u32    %3,  e1h, 0;\n\t"
        "addc.cc.u32    %4,  e2l, 0;\n\t"
        "addc.cc.u32    %5,  e2h, 0;\n\t"
        "addc.cc.u32    %6,  e3l, 0;\n\t"
        "addc.cc.u32    %7,  e3h, 0;\n\t"
        "addc.u32       ce,  0,   0;\n\t"
        "mad.lo.u32     %0,  ce,  38, e0l;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
          "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
    );
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3;
    h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7;
}

/* Unified single-block 8x32-bit squaring (36 muls, zero MOV overhead). */
static __device__ __forceinline__ void fe8_sq(fe8 h, const fe8 a)
{
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_t8,_t9,_t10,_t11,_t12,_t13,_t14,_t15,_c;\n\t"
        /* Row 0: a0 * a[1..7] -> t[1..8] */
        "mul.lo.u32     _t1, %8, %9;\n\t"
        "mul.hi.u32     _t2, %8, %9;\n\t"
        "mul.lo.u32     _t3, %8, %11;\n\t"
        "mul.hi.u32     _t4, %8, %11;\n\t"
        "mul.lo.u32     _t5, %8, %13;\n\t"
        "mul.hi.u32     _t6, %8, %13;\n\t"
        "mul.lo.u32     _t7, %8, %15;\n\t"
        "mul.hi.u32     _t8, %8, %15;\n\t"
        "mad.lo.cc.u32  _t2, %8, %10, _t2;\n\t"
        "madc.hi.cc.u32 _t3, %8, %10, _t3;\n\t"
        "madc.lo.cc.u32 _t4, %8, %12, _t4;\n\t"
        "madc.hi.cc.u32 _t5, %8, %12, _t5;\n\t"
        "madc.lo.cc.u32 _t6, %8, %14, _t6;\n\t"
        "madc.hi.cc.u32 _t7, %8, %14, _t7;\n\t"
        "addc.u32       _t8, _t8, 0;\n\t"
        /* Row 1: a1 * a[2..7] -> t[3..9] */
        "mad.lo.cc.u32  _t3, %9, %10, _t3;\n\t"
        "madc.hi.cc.u32 _t4, %9, %10, _t4;\n\t"
        "madc.lo.cc.u32 _t5, %9, %12, _t5;\n\t"
        "madc.hi.cc.u32 _t6, %9, %12, _t6;\n\t"
        "madc.lo.cc.u32 _t7, %9, %14, _t7;\n\t"
        "madc.hi.cc.u32 _t8, %9, %14, _t8;\n\t"
        "addc.u32       _t9, 0,  0;\n\t"
        "mad.lo.cc.u32  _t4, %9, %11, _t4;\n\t"
        "madc.hi.cc.u32 _t5, %9, %11, _t5;\n\t"
        "madc.lo.cc.u32 _t6, %9, %13, _t6;\n\t"
        "madc.hi.cc.u32 _t7, %9, %13, _t7;\n\t"
        "madc.lo.cc.u32 _t8, %9, %15, _t8;\n\t"
        "madc.hi.u32    _t9, %9, %15, _t9;\n\t"
        /* Row 2: a2 * a[3..7] -> t[5..10], carry -> t11 */
        "mad.lo.cc.u32  _t5,  %10, %11, _t5;\n\t"
        "madc.hi.cc.u32 _t6,  %10, %11, _t6;\n\t"
        "madc.lo.cc.u32 _t7,  %10, %13, _t7;\n\t"
        "madc.hi.cc.u32 _t8,  %10, %13, _t8;\n\t"
        "madc.lo.cc.u32 _t9,  %10, %15, _t9;\n\t"
        "madc.hi.u32    _t10, %10, %15, 0;\n\t"
        "mad.lo.cc.u32  _t6,  %10, %12, _t6;\n\t"
        "madc.hi.cc.u32 _t7,  %10, %12, _t7;\n\t"
        "madc.lo.cc.u32 _t8,  %10, %14, _t8;\n\t"
        "madc.hi.cc.u32 _t9,  %10, %14, _t9;\n\t"
        "addc.cc.u32    _t10, _t10, 0;\n\t"
        "addc.u32       _t11, 0,    0;\n\t"
        /* Row 3: a3 * a[4..7] -> t[7..11], carry -> t12 */
        "mad.lo.cc.u32  _t7,  %11, %12, _t7;\n\t"
        "madc.hi.cc.u32 _t8,  %11, %12, _t8;\n\t"
        "madc.lo.cc.u32 _t9,  %11, %14, _t9;\n\t"
        "madc.hi.cc.u32 _t10, %11, %14, _t10;\n\t"
        "addc.u32       _t11, _t11, 0;\n\t"
        "mad.lo.cc.u32  _t8,  %11, %13, _t8;\n\t"
        "madc.hi.cc.u32 _t9,  %11, %13, _t9;\n\t"
        "madc.lo.cc.u32 _t10, %11, %15, _t10;\n\t"
        "madc.hi.cc.u32 _t11, %11, %15, _t11;\n\t"
        "addc.u32       _t12, 0,    0;\n\t"
        /* Row 4: a4 * a[5..7] -> t[9..12], carry -> t13 */
        "mad.lo.cc.u32  _t9,  %12, %13, _t9;\n\t"
        "madc.hi.cc.u32 _t10, %12, %13, _t10;\n\t"
        "madc.lo.cc.u32 _t11, %12, %15, _t11;\n\t"
        "madc.hi.cc.u32 _t12, %12, %15, _t12;\n\t"
        "addc.u32       _t13, 0,    0;\n\t"
        "mad.lo.cc.u32  _t10, %12, %14, _t10;\n\t"
        "madc.hi.cc.u32 _t11, %12, %14, _t11;\n\t"
        "addc.cc.u32    _t12, _t12, 0;\n\t"
        "addc.u32       _t13, _t13, 0;\n\t"
        /* Row 5: a5 * a[6..7] -> t[11..13] + carry t14; Row 6: a6 * a7 -> t[13..14] */
        "mad.lo.cc.u32  _t11, %13, %14, _t11;\n\t"
        "madc.hi.cc.u32 _t12, %13, %14, _t12;\n\t"
        "addc.u32       _t13, _t13, 0;\n\t"
        "mad.lo.cc.u32  _t12, %13, %15, _t12;\n\t"
        "madc.hi.cc.u32 _t13, %13, %15, _t13;\n\t"
        "addc.u32       _t14, 0,    0;\n\t"
        "mad.lo.cc.u32  _t13, %14, %15, _t13;\n\t"
        "madc.hi.u32    _t14, %14, %15, _t14;\n\t"
        /* Double off-diagonals and add diagonals a[i]^2 */
        "add.cc.u32     _t1,  _t1,  _t1;\n\t"
        "addc.cc.u32    _t2,  _t2,  _t2;\n\t"
        "addc.cc.u32    _t3,  _t3,  _t3;\n\t"
        "addc.cc.u32    _t4,  _t4,  _t4;\n\t"
        "addc.cc.u32    _t5,  _t5,  _t5;\n\t"
        "addc.cc.u32    _t6,  _t6,  _t6;\n\t"
        "addc.cc.u32    _t7,  _t7,  _t7;\n\t"
        "addc.cc.u32    _t8,  _t8,  _t8;\n\t"
        "addc.cc.u32    _t9,  _t9,  _t9;\n\t"
        "addc.cc.u32    _t10, _t10, _t10;\n\t"
        "addc.cc.u32    _t11, _t11, _t11;\n\t"
        "addc.cc.u32    _t12, _t12, _t12;\n\t"
        "addc.cc.u32    _t13, _t13, _t13;\n\t"
        "addc.cc.u32    _t14, _t14, _t14;\n\t"
        "addc.u32       _t15, 0,    0;\n\t"
        "mul.lo.u32     _t0,  %8,   %8;\n\t"
        "mad.hi.cc.u32  _t1,  %8,   %8,   _t1;\n\t"
        "madc.lo.cc.u32 _t2,  %9,   %9,   _t2;\n\t"
        "madc.hi.cc.u32 _t3,  %9,   %9,   _t3;\n\t"
        "madc.lo.cc.u32 _t4,  %10,  %10,  _t4;\n\t"
        "madc.hi.cc.u32 _t5,  %10,  %10,  _t5;\n\t"
        "madc.lo.cc.u32 _t6,  %11,  %11,  _t6;\n\t"
        "madc.hi.cc.u32 _t7,  %11,  %11,  _t7;\n\t"
        "madc.lo.cc.u32 _t8,  %12,  %12,  _t8;\n\t"
        "madc.hi.cc.u32 _t9,  %12,  %12,  _t9;\n\t"
        "madc.lo.cc.u32 _t10, %13,  %13,  _t10;\n\t"
        "madc.hi.cc.u32 _t11, %13,  %13,  _t11;\n\t"
        "madc.lo.cc.u32 _t12, %14,  %14,  _t12;\n\t"
        "madc.hi.cc.u32 _t13, %14,  %14,  _t13;\n\t"
        "madc.lo.cc.u32 _t14, %15,  %15,  _t14;\n\t"
        "madc.hi.u32    _t15, %15,  %15,  _t15;\n\t"
        FE8_PTX_REDUCE_OUT
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
    );
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3;
    h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7;
}

static __device__ __noinline__ void fe8_invert(fe8 out, const fe8 z)
{
    fe8 t0, t1, t2, t3;
    fe8_sq(t0, z);
    fe8_sq(t1, t0);
    fe8_sq(t1, t1);
    fe8_mul(t1, z, t1);
    fe8_mul(t0, t0, t1);
    fe8_sq(t2, t0);
    fe8_mul(t1, t1, t2);
    fe8_sq(t2, t1);
    for (int i = 1; i < 5; ++i) fe8_sq(t2, t2);
    fe8_mul(t1, t2, t1);
    fe8_sq(t2, t1);
    for (int i = 1; i < 10; ++i) fe8_sq(t2, t2);
    fe8_mul(t2, t2, t1);
    fe8_sq(t3, t2);
    for (int i = 1; i < 20; ++i) fe8_sq(t3, t3);
    fe8_mul(t2, t3, t2);
    fe8_sq(t2, t2);
    for (int i = 1; i < 10; ++i) fe8_sq(t2, t2);
    fe8_mul(t1, t2, t1);
    fe8_sq(t2, t1);
    for (int i = 1; i < 50; ++i) fe8_sq(t2, t2);
    fe8_mul(t2, t2, t1);
    fe8_sq(t3, t2);
    for (int i = 1; i < 100; ++i) fe8_sq(t3, t3);
    fe8_mul(t2, t3, t2);
    fe8_sq(t2, t2);
    for (int i = 1; i < 50; ++i) fe8_sq(t2, t2);
    fe8_mul(t1, t2, t1);
    fe8_sq(t1, t1);
    for (int i = 1; i < 5; ++i) fe8_sq(t1, t1);
    fe8_mul(out, t1, t0);
}

/* Canonicalize a in [0, 2^256) to [0, p) as 8 little-endian uint32_t words. */
static __device__ __forceinline__ void fe8_canon(uint32_t out[8], const fe8 a)
{
    /* Step 1: fold bit 255 -> a' in [0, 2^255 + 18] < 2p. */
    uint32_t hi = a[7] >> 31;
    uint32_t a7 = a[7] & 0x7FFFFFFFU;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7;\n\t"
        "mad.lo.cc.u32 _r0, %8, 19, %9;\n\t"
        "addc.cc.u32   _r1, %10, 0;\n\t"
        "addc.cc.u32   _r2, %11, 0;\n\t"
        "addc.cc.u32   _r3, %12, 0;\n\t"
        "addc.cc.u32   _r4, %13, 0;\n\t"
        "addc.cc.u32   _r5, %14, 0;\n\t"
        "addc.cc.u32   _r6, %15, 0;\n\t"
        "addc.u32      _r7, %16, 0;\n\t"
        "mov.u32       %0, _r0;\n\t"
        "mov.u32       %1, _r1;\n\t"
        "mov.u32       %2, _r2;\n\t"
        "mov.u32       %3, _r3;\n\t"
        "mov.u32       %4, _r4;\n\t"
        "mov.u32       %5, _r5;\n\t"
        "mov.u32       %6, _r6;\n\t"
        "mov.u32       %7, _r7;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(hi), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a7)
    );
    /* Step 2: t = r + 19; if bit 255 of t is set, r >= p => select t & (2^255-1). */
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7;\n\t"
        "add.cc.u32  _t0, %8,  19;\n\t"
        "addc.cc.u32 _t1, %9,  0;\n\t"
        "addc.cc.u32 _t2, %10, 0;\n\t"
        "addc.cc.u32 _t3, %11, 0;\n\t"
        "addc.cc.u32 _t4, %12, 0;\n\t"
        "addc.cc.u32 _t5, %13, 0;\n\t"
        "addc.cc.u32 _t6, %14, 0;\n\t"
        "addc.u32    _t7, %15, 0;\n\t"
        "mov.u32     %0, _t0;\n\t"
        "mov.u32     %1, _t1;\n\t"
        "mov.u32     %2, _t2;\n\t"
        "mov.u32     %3, _t3;\n\t"
        "mov.u32     %4, _t4;\n\t"
        "mov.u32     %5, _t5;\n\t"
        "mov.u32     %6, _t6;\n\t"
        "mov.u32     %7, _t7;\n\t"
        "}"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(r0), "r"(r1), "r"(r2), "r"(r3),
          "r"(r4), "r"(r5), "r"(r6), "r"(r7)
    );
    uint32_t ge = t7 >> 31;
    uint32_t mask = 0U - ge;
    out[0] = (t0 & mask) | (r0 & ~mask);
    out[1] = (t1 & mask) | (r1 & ~mask);
    out[2] = (t2 & mask) | (r2 & ~mask);
    out[3] = (t3 & mask) | (r3 & ~mask);
    out[4] = (t4 & mask) | (r4 & ~mask);
    out[5] = (t5 & mask) | (r5 & ~mask);
    out[6] = (t6 & mask) | (r6 & ~mask);
    out[7] = ((t7 & 0x7FFFFFFFU) & mask) | (r7 & ~mask);
}

static __device__ __forceinline__ uint32_t fe8_is_odd(const fe8 a)
{
    uint32_t out[8];
    fe8_canon(out, a);
    return out[0] & 1U;
}

/* ─── Group ops & 128-byte aligned AoS comb table ────────────────────────── */

#ifndef COMB_W
#define COMB_W 16
#endif
#if COMB_W < 5 || COMB_W > 16
#error "COMB_W must be between 5 and 16"
#endif
/* Clamped Ed25519 scalar = 2^254 + 8 * s'' where 0 <= s'' < 2^251 (251 random bits).
   Bottom COMB_FULL_WINDOWS windows each have COMB_POS signed multiples of 2^(i*W+3)*B.
   Top window bakes +2^254*B into each entry (always non-negative, never zero). */
#define COMB_WINDOWS      ((251 + COMB_W - 1) / COMB_W)
#define COMB_FULL_WINDOWS (COMB_WINDOWS - 1)
#define COMB_POS          (1 << (COMB_W - 1))
#define COMB_TOP_BITS     (251 - COMB_FULL_WINDOWS * COMB_W)
#define COMB_TOP_ENTRIES  ((1 << COMB_TOP_BITS) + 1)
#define COMB_TOP_OFFSET   (COMB_FULL_WINDOWS * COMB_POS)
#define COMB_TABLE_LEN    (COMB_TOP_OFFSET + COMB_TOP_ENTRIES)

typedef struct { fe8 X; fe8 Y; fe8 Z; fe8 T; } ge8_p3;
typedef struct { fe8 ypx; fe8 ymx; fe8 z; fe8 t2d; } ge8_niels;

/* 96-byte packed 32-byte aligned AoS record = 3 L2 sectors (zero padding),
   loaded with 6x LDG.E.128. Every field element is 32-byte sector-aligned. */
typedef struct __align__(32) {
    uint4 ypx0, ypx1;
    uint4 ymx0, ymx1;
    uint4 t2d0, t2d1;
} ge8_affine_entry;

typedef struct {
    ge8_affine_entry entries[COMB_TABLE_LEN];
} ge8_comb_table;

static __device__ __forceinline__ void ge8_p3_dbl(ge8_p3 *r, const ge8_p3 *p)
{
    fe8 A, B, C, D, E, F, G, H;
    fe8_sq(A, p->X);
    fe8_sq(B, p->Y);
    fe8_sq(C, p->Z);
    fe8_add(C, C, C);
    fe8_add(D, p->X, p->Y);
    fe8_sq(E, D);
    fe8_add(G, B, A);
    fe8_sub(F, B, A);
    fe8_sub(E, E, G);
    fe8_sub(H, C, F);
    fe8_mul(r->X, E, H);
    fe8_mul(r->Y, G, F);
    fe8_mul(r->Z, F, H);
    fe8_mul(r->T, E, G);
}

static __device__ __forceinline__ void ge8_add_niels(ge8_p3 *r, const ge8_p3 *p, const ge8_niels *n)
{
    fe8 a, b, pp, mm, tt, zz, zz2, rx, ry, rz, rt;
    fe8_add(a, p->Y, p->X);
    fe8_sub(b, p->Y, p->X);
    fe8_mul(pp, a, n->ypx);
    fe8_mul(mm, b, n->ymx);
    fe8_mul(tt, p->T, n->t2d);
    fe8_mul(zz, p->Z, n->z);
    fe8_add(zz2, zz, zz);
    fe8_sub(rx, pp, mm);
    fe8_add(ry, pp, mm);
    fe8_add(rz, zz2, tt);
    fe8_sub(rt, zz2, tt);
    fe8_mul(r->X, rx, rt);
    fe8_mul(r->Y, ry, rz);
    fe8_mul(r->Z, rz, rt);
    fe8_mul(r->T, rx, ry);
}

static __device__ __forceinline__ void fe8_ldg(fe8 dst, const uint4 *p0, const uint4 *p1)
{
    uint4 v0 = __ldg(p0);
    uint4 v1 = __ldg(p1);
    dst[0]=v0.x; dst[1]=v0.y; dst[2]=v0.z; dst[3]=v0.w;
    dst[4]=v1.x; dst[5]=v1.y; dst[6]=v1.z; dst[7]=v1.w;
}

static __device__ __forceinline__ void ge8_add_affine_entry(
    ge8_p3 *p, const ge8_affine_entry *entry, bool neg, bool need_t)
{
    /* Issue all 6 LDG.E.128.CONSTANT from one base pointer upfront before ALU
       so all 3 sectors (96B) arrive in parallel while fe8_add/fe8_sub run. */
    uint4 v0 = __ldg(&entry->ypx0);
    uint4 v1 = __ldg(&entry->ypx1);
    uint4 v2 = __ldg(&entry->ymx0);
    uint4 v3 = __ldg(&entry->ymx1);
    uint4 v4 = __ldg(&entry->t2d0);
    uint4 v5 = __ldg(&entry->t2d1);

    fe8 a, b, tbl, pp, mm, rx, ry, rz, rt;
    fe8_add(a, p->Y, p->X);
    fe8_sub(b, p->Y, p->X);

    /* Branchless SEL on `neg`: zero warp divergence. */
    tbl[0] = neg ? v2.x : v0.x; tbl[1] = neg ? v2.y : v0.y;
    tbl[2] = neg ? v2.z : v0.z; tbl[3] = neg ? v2.w : v0.w;
    tbl[4] = neg ? v3.x : v1.x; tbl[5] = neg ? v3.y : v1.y;
    tbl[6] = neg ? v3.z : v1.z; tbl[7] = neg ? v3.w : v1.w;
    fe8_mul(pp, a, tbl);

    tbl[0] = neg ? v0.x : v2.x; tbl[1] = neg ? v0.y : v2.y;
    tbl[2] = neg ? v0.z : v2.z; tbl[3] = neg ? v0.w : v2.w;
    tbl[4] = neg ? v1.x : v3.x; tbl[5] = neg ? v1.y : v3.y;
    tbl[6] = neg ? v1.z : v3.z; tbl[7] = neg ? v1.w : v3.w;
    fe8_mul(mm, b, tbl);

    fe8_sub(rx, pp, mm);
    fe8_add(ry, pp, mm);

    /* Half-scaled comb entries store ((y+x)/2, (y-x)/2, d*x*y), so
       rx = pp-mm = X*y+Y*x, ry = pp+mm = Y*y+X*x, tt = T*d*x*y, and
       rz = Z + tt, rt = Z - tt without needing 2*Z! */
    tbl[0] = v4.x; tbl[1] = v4.y; tbl[2] = v4.z; tbl[3] = v4.w;
    tbl[4] = v5.x; tbl[5] = v5.y; tbl[6] = v5.z; tbl[7] = v5.w;
    fe8_mul(a, p->T, tbl);

    fe8 s_plus, s_minus;
    fe8_add(s_plus, p->Z, a);
    fe8_sub(s_minus, p->Z, a);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        rz[k] = neg ? s_minus[k] : s_plus[k];
        rt[k] = neg ? s_plus[k]  : s_minus[k];
    }

    fe8_mul(p->X, rx, rt);
    fe8_mul(p->Y, ry, rz);
    fe8_mul(p->Z, rz, rt);
    if (need_t) {
        fe8_mul(p->T, rx, ry);
    }
}

static __device__ __forceinline__ void ge8_scalarmult_base_comb(
    ge8_p3 *h, const uint32_t sc_in[8], const ge8_comb_table *table)
{
    /* Clamped Ed25519 scalar: bits 0..2 == 0, bit 254 == 1, bit 255 == 0.
       Extract 251-bit s'' = (sc - 2^254) >> 3. */
    uint32_t top_w = sc_in[7] & 0x3FFFFFFFU;
    uint32_t s0 = __funnelshift_r(sc_in[0], sc_in[1], 3);
    uint32_t s1 = __funnelshift_r(sc_in[1], sc_in[2], 3);
    uint32_t s2 = __funnelshift_r(sc_in[2], sc_in[3], 3);
    uint32_t s3 = __funnelshift_r(sc_in[3], sc_in[4], 3);
    uint32_t s4 = __funnelshift_r(sc_in[4], sc_in[5], 3);
    uint32_t s5 = __funnelshift_r(sc_in[5], sc_in[6], 3);
    uint32_t s6 = __funnelshift_r(sc_in[6], top_w,    3);
    uint32_t s7 = top_w >> 3;
    const uint32_t mask = (1U << COMB_W) - 1U;

    /* Window 0: initialize directly from affine (x, y, x*y) with ZERO fe8_mul! */
    int digit0 = (int)(s0 & mask);
    int carry = (digit0 + COMB_POS) >> COMB_W;
    int d0 = digit0 - (carry << COMB_W);

    if (d0 != 0) {
        bool neg = d0 < 0;
        int idx = (neg ? -d0 : d0) - 1;
        const ge8_affine_entry *ent = &table->entries[idx];
        uint4 v0 = __ldg(&ent->ypx0);
        uint4 v1 = __ldg(&ent->ypx1);
        uint4 v2 = __ldg(&ent->ymx0);
        uint4 v3 = __ldg(&ent->ymx1);
        uint4 v4 = __ldg(&ent->t2d0);
        uint4 v5 = __ldg(&ent->t2d1);
        fe8 x, xy, nx, nxy;
        x[0]    = v0.x; x[1]    = v0.y; x[2]    = v0.z; x[3]    = v0.w;
        x[4]    = v1.x; x[5]    = v1.y; x[6]    = v1.z; x[7]    = v1.w;
        h->Y[0] = v2.x; h->Y[1] = v2.y; h->Y[2] = v2.z; h->Y[3] = v2.w;
        h->Y[4] = v3.x; h->Y[5] = v3.y; h->Y[6] = v3.z; h->Y[7] = v3.w;
        xy[0]   = v4.x; xy[1]   = v4.y; xy[2]   = v4.z; xy[3]   = v4.w;
        xy[4]   = v5.x; xy[5]   = v5.y; xy[6]   = v5.z; xy[7]   = v5.w;
        fe8_neg_canon(nx, x);
        fe8_neg_canon(nxy, xy);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            h->X[k] = neg ? nx[k]  : x[k];
            h->T[k] = neg ? nxy[k] : xy[k];
        }
        fe8_1(h->Z);
    } else {
        fe8_0(h->X); fe8_1(h->Y); fe8_1(h->Z); fe8_0(h->T);
    }

    #pragma unroll 1
    for (int i = 1; i < COMB_FULL_WINDOWS; ++i) {
        s0 = __funnelshift_r(s0, s1, COMB_W);
        s1 = __funnelshift_r(s1, s2, COMB_W);
        s2 = __funnelshift_r(s2, s3, COMB_W);
        s3 = __funnelshift_r(s3, s4, COMB_W);
        s4 = __funnelshift_r(s4, s5, COMB_W);
        s5 = __funnelshift_r(s5, s6, COMB_W);
        s6 = __funnelshift_r(s6, s7, COMB_W);
        s7 >>= COMB_W;

        int digit = (int)(s0 & mask) + carry;
        carry = (digit + COMB_POS) >> COMB_W;
        int d = digit - (carry << COMB_W);
        if (d == 0) continue;
        bool neg = d < 0;
        int idx = (neg ? -d : d) - 1;
        ge8_add_affine_entry(h, &table->entries[i * COMB_POS + idx], neg, true);
    }

    /* Final top window (baked with +2^254*B): always non-negative, never zero, skip T! */
    s0 = __funnelshift_r(s0, s1, COMB_W);
    int d_top = (int)(s0 & ((1U << COMB_TOP_BITS) - 1U)) + carry;
    ge8_add_affine_entry(h, &table->entries[COMB_TOP_OFFSET + d_top], false, false);
}

/* Helper: scalar multiply small u32 k * P (P in extended coordinates). */
static __device__ void ge8_p3_mul_u32(ge8_p3 *out, const ge8_p3 *P, const fe8 d2, uint32_t k)
{
    fe8_0(out->X); fe8_1(out->Y); fe8_1(out->Z); fe8_0(out->T);
    ge8_p3 acc = *P;
    while (k > 0U) {
        if (k & 1U) {
            ge8_niels an;
            fe8_add(an.ypx, acc.Y, acc.X);
            fe8_sub(an.ymx, acc.Y, acc.X);
            fe8_copy(an.z, acc.Z);
            fe8_mul(an.t2d, acc.T, d2);
            ge8_p3 nxt;
            ge8_add_niels(&nxt, out, &an);
            *out = nxt;
        }
        k >>= 1;
        if (k > 0U) {
            ge8_p3 dbl;
            ge8_p3_dbl(&dbl, &acc);
            acc = dbl;
        }
    }
}

/* Parallel comb table builder: launch <<<COMB_WINDOWS, 128>>>!
   Builds even COMB_W=16 (493,569 entries) in a few milliseconds on RTX 4090. */
__global__ void build_comb_table8(ge8_niels *table)
{
    int w = blockIdx.x;
    if (w >= COMB_WINDOWS) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    ge8_p3 B;
    B.X[0]=0x8f25d51aU; B.X[1]=0xc9562d60U; B.X[2]=0x9525a7b2U; B.X[3]=0x692cc760U;
    B.X[4]=0xfdd6dc5cU; B.X[5]=0xc0a4e231U; B.X[6]=0xcd6e53feU; B.X[7]=0x216936d3U;
    B.Y[0]=0x66666658U; B.Y[1]=0x66666666U; B.Y[2]=0x66666666U; B.Y[3]=0x66666666U;
    B.Y[4]=0x66666666U; B.Y[5]=0x66666666U; B.Y[6]=0x66666666U; B.Y[7]=0x66666666U;
    fe8_1(B.Z);
    fe8_mul(B.T, B.X, B.Y);

    fe8 a, b, inv, d, d2;
    fe8_0(a); a[0] = 121666U;
    fe8_invert(inv, a);
    fe8_0(b); b[0] = 121665U;
    fe8_neg_canon(b, b);
    fe8_mul(d, b, inv);
    fe8_add(d2, d, d);

    int total = (w < COMB_FULL_WINDOWS) ? COMB_POS : COMB_TOP_ENTRIES;
    int chunk = (total + nthreads - 1) / nthreads;
    int k_start = tid * chunk;
    int k_end = k_start + chunk;
    if (k_end > total) k_end = total;
    if (k_start >= k_end) return;

    /* base_w = 2^(w * COMB_W + 3) * B */
    ge8_p3 base_w = B;
    int shift = w * COMB_W + 3;
    for (int s = 0; s < shift; ++s) {
        ge8_p3 tmp;
        ge8_p3_dbl(&tmp, &base_w);
        base_w = tmp;
    }

    ge8_niels step_n;
    fe8_add(step_n.ypx, base_w.Y, base_w.X);
    fe8_sub(step_n.ymx, base_w.Y, base_w.X);
    fe8_copy(step_n.z, base_w.Z);
    fe8_mul(step_n.t2d, base_w.T, d2);

    ge8_p3 mult;
    if (w < COMB_FULL_WINDOWS) {
        /* entry k stores (k + 1) * base_w */
        ge8_p3_mul_u32(&mult, &base_w, d2, (uint32_t)(k_start + 1));
    } else {
        /* top window entry k stores 2^254 * B + k * base_w */
        ge8_p3 c254 = base_w;
        for (int s = shift; s < 254; ++s) {
            ge8_p3 tmp;
            ge8_p3_dbl(&tmp, &c254);
            c254 = tmp;
        }
        if (k_start > 0) {
            ge8_p3 off;
            ge8_p3_mul_u32(&off, &base_w, d2, (uint32_t)k_start);
            ge8_niels on;
            fe8_add(on.ypx, off.Y, off.X);
            fe8_sub(on.ymx, off.Y, off.X);
            fe8_copy(on.z, off.Z);
            fe8_mul(on.t2d, off.T, d2);
            ge8_add_niels(&mult, &c254, &on);
        } else {
            mult = c254;
        }
    }

    int base_idx = (w < COMB_FULL_WINDOWS) ? (w * COMB_POS) : COMB_TOP_OFFSET;
    for (int k = k_start; k < k_end; ++k) {
        ge8_niels mn;
        fe8_add(mn.ypx, mult.Y, mult.X);
        fe8_sub(mn.ymx, mult.Y, mult.X);
        fe8_copy(mn.z, mult.Z);
        fe8_mul(mn.t2d, mult.T, d2);
        table[base_idx + k] = mn;
        if (k + 1 < k_end) {
            ge8_p3 next;
            ge8_add_niels(&next, &mult, &step_n);
            mult = next;
        }
    }
}

__global__ void normalize_comb_table8(const ge8_niels *table, ge8_comb_table *out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= COMB_TABLE_LEN) return;
    const ge8_niels *p = &table[i];
    fe8 z2, inv, ypx, ymx, t2d;
    /* Divide by 2*Z to produce half-scaled affine entries: ((y+x)/2, (y-x)/2, d*x*y). */
    fe8_add(z2, p->z, p->z);
    fe8_invert(inv, z2);
    fe8_mul(ypx, p->ypx, inv);
    fe8_mul(ymx, p->ymx, inv);

    uint32_t c0[8], c1[8], c2[8];
    if (i < COMB_POS) {
        /* Window 0 only initializes the accumulator, so store (x, y, x*y)
           directly in (ypx, ymx, t2d) to eliminate the Window-0 fe8_mul. */
        fe8 x, y, xy;
        fe8_sub(x, ypx, ymx);
        fe8_add(y, ypx, ymx);
        fe8_mul(xy, x, y);
        fe8_canon(c0, x);
        fe8_canon(c1, y);
        fe8_canon(c2, xy);
    } else {
        fe8_mul(t2d, p->t2d, inv);
        fe8_canon(c0, ypx);
        fe8_canon(c1, ymx);
        fe8_canon(c2, t2d);
    }

    ge8_affine_entry ent;
    ent.ypx0 = make_uint4(c0[0], c0[1], c0[2], c0[3]);
    ent.ypx1 = make_uint4(c0[4], c0[5], c0[6], c0[7]);
    ent.ymx0 = make_uint4(c1[0], c1[1], c1[2], c1[3]);
    ent.ymx1 = make_uint4(c1[4], c1[5], c1[6], c1[7]);
    ent.t2d0 = make_uint4(c2[0], c2[1], c2[2], c2[3]);
    ent.t2d1 = make_uint4(c2[4], c2[5], c2[6], c2[7]);
    out->entries[i] = ent;
}

/* ─── Compact 16-word rolling SHA-512 of a 32-byte seed ──────────────────── */

static __constant__ uint64_t K512_FAST[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

static __device__ __forceinline__ uint64_t ror64(uint64_t x, unsigned int n)
{
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t rlo, rhi;
    if (n < 32) {
        rlo = __funnelshift_r(lo, hi, n);
        rhi = __funnelshift_r(hi, lo, n);
    } else {
        unsigned int m = n - 32;
        rlo = __funnelshift_r(hi, lo, m);
        rhi = __funnelshift_r(lo, hi, m);
    }
    return ((uint64_t)rhi << 32) | (uint64_t)rlo;
}

static __device__ __forceinline__ uint64_t bswap64(uint64_t x)
{
    uint32_t lo = __byte_perm((uint32_t)x, 0, 0x0123);
    uint32_t hi = __byte_perm((uint32_t)(x >> 32), 0, 0x0123);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
}

static __device__ __forceinline__ uint64_t lop3_u64(uint64_t a, uint64_t b, uint64_t c, uint32_t imm)
{
    uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32);
    uint32_t bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    uint32_t cl = (uint32_t)c, ch = (uint32_t)(c >> 32);
    uint32_t rl, rh;
    if (imm == 0xca) {
        asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl));
        asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch));
    } else if (imm == 0xe8) {
        asm("lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl));
        asm("lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch));
    } else {
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch));
    }
    return ((uint64_t)rh << 32) | (uint64_t)rl;
}

static __device__ __forceinline__ uint64_t ror64_const(uint64_t x, unsigned int n)
{
    return (x >> n) | (x << (64U - n));
}

/* Takes 32-byte seed as 4 big-endian uint64_t words `seed_be[4]`.
   Zero-spill register-resident 16-word rolling SHA-512 with LOP3.B32.
   Outputs:
   - `scalar_le[8]`: clamped 32-byte little-endian Ed25519 scalar
   - `next_seed_be[4]`: SHA512(seed)[32..64] as 4 big-endian uint64_t words */
static __device__ __forceinline__ void sha512_32_fast(
    const uint64_t seed_be[4],
    uint32_t scalar_le[8],
    uint64_t next_seed_be[4])
{
    uint64_t w0 = seed_be[0], w1 = seed_be[1], w2 = seed_be[2], w3 = seed_be[3];
    uint64_t w4 = 0x8000000000000000ULL;
    uint64_t w5 = 0ULL, w6 = 0ULL, w7 = 0ULL, w8 = 0ULL, w9 = 0ULL;
    uint64_t w10 = 0ULL, w11 = 0ULL, w12 = 0ULL, w13 = 0ULL, w14 = 0ULL;
    uint64_t w15 = 256ULL;

    uint64_t a = 0x6a09e667f3bcc908ULL, b = 0xbb67ae8584caa73bULL;
    uint64_t c = 0x3c6ef372fe94f82bULL, d = 0xa54ff53a5f1d36f1ULL;
    uint64_t e = 0x510e527fade682d1ULL, f = 0x9b05688c2b3e6c1fULL;
    uint64_t g = 0x1f83d9abfb41bd6bULL, h = 0x5be0cd19137e2179ULL;

    #define S512_SIG0(x) lop3_u64(ror64((x), 28), ror64((x), 34), ror64((x), 39), 0x96)
    #define S512_SIG1(x) lop3_u64(ror64((x), 14), ror64((x), 18), ror64((x), 41), 0x96)
    #define S512_G0(x)   lop3_u64(ror64((x), 1),  ror64((x), 8),  ((x) >> 7),     0x96)
    #define S512_G1(x)   lop3_u64(ror64((x), 19), ror64((x), 61), ((x) >> 6),     0x96)
    #define S512_CH(x,y,z)  lop3_u64((x), (y), (z), 0xca)
    #define S512_MAJ(x,y,z) lop3_u64((x), (y), (z), 0xe8)

    #define S512_STEP(A,B,C,D,E,F,G,H, KV, WV) do { \
        uint64_t _t1 = (H) + S512_SIG1((E)) + S512_CH((E),(F),(G)) + (KV) + (WV); \
        uint64_t _t2 = S512_SIG0((A)) + S512_MAJ((A),(B),(C)); \
        (D) += _t1; \
        (H) = _t1 + _t2; \
    } while (0)

    #define S512_STEP0(A,B,C,D,E,F,G,H, KV) do { \
        uint64_t _t1 = (H) + S512_SIG1((E)) + S512_CH((E),(F),(G)) + (KV); \
        uint64_t _t2 = S512_SIG0((A)) + S512_MAJ((A),(B),(C)); \
        (D) += _t1; \
        (H) = _t1 + _t2; \
    } while (0)

    /* Round 0: all IV inputs are compile-time constants! */
    {
        const uint64_t r0_t1_base = 0x5be0cd19137e2179ULL
            + (ror64_const(0x510e527fade682d1ULL, 14) ^ ror64_const(0x510e527fade682d1ULL, 18) ^ ror64_const(0x510e527fade682d1ULL, 41))
            + ((0x510e527fade682d1ULL & 0x9b05688c2b3e6c1fULL) ^ (~0x510e527fade682d1ULL & 0x1f83d9abfb41bd6bULL))
            + 0x428a2f98d728ae22ULL;
        const uint64_t r0_t2 =
            (ror64_const(0x6a09e667f3bcc908ULL, 28) ^ ror64_const(0x6a09e667f3bcc908ULL, 34) ^ ror64_const(0x6a09e667f3bcc908ULL, 39))
            + ((0x6a09e667f3bcc908ULL & 0xbb67ae8584caa73bULL) ^ (0x6a09e667f3bcc908ULL & 0x3c6ef372fe94f82bULL) ^ (0xbb67ae8584caa73bULL & 0x3c6ef372fe94f82bULL));
        uint64_t _t1 = r0_t1_base + w0;
        d += _t1;
        h = _t1 + r0_t2;
    }
    S512_STEP (h,a,b,c,d,e,f,g, K512_FAST[1],  w1);
    S512_STEP (g,h,a,b,c,d,e,f, K512_FAST[2],  w2);
    S512_STEP (f,g,h,a,b,c,d,e, K512_FAST[3],  w3);
    S512_STEP0(e,f,g,h,a,b,c,d, K512_FAST[4] + 0x8000000000000000ULL);
    S512_STEP0(d,e,f,g,h,a,b,c, K512_FAST[5]);
    S512_STEP0(c,d,e,f,g,h,a,b, K512_FAST[6]);
    S512_STEP0(b,c,d,e,f,g,h,a, K512_FAST[7]);
    S512_STEP0(a,b,c,d,e,f,g,h, K512_FAST[8]);
    S512_STEP0(h,a,b,c,d,e,f,g, K512_FAST[9]);
    S512_STEP0(g,h,a,b,c,d,e,f, K512_FAST[10]);
    S512_STEP0(f,g,h,a,b,c,d,e, K512_FAST[11]);
    S512_STEP0(e,f,g,h,a,b,c,d, K512_FAST[12]);
    S512_STEP0(d,e,f,g,h,a,b,c, K512_FAST[13]);
    S512_STEP0(c,d,e,f,g,h,a,b, K512_FAST[14]);
    S512_STEP0(b,c,d,e,f,g,h,a, K512_FAST[15] + 256ULL);

    /* Rounds 16..79 in 4 register-resident 16-round chunks (ZERO local memory spills!) */
    #pragma unroll 1
    for (int base = 16; base < 80; base += 16) {
        w0  += S512_G1(w14) + w9  + S512_G0(w1);  S512_STEP(a,b,c,d,e,f,g,h, K512_FAST[base+0],  w0);
        w1  += S512_G1(w15) + w10 + S512_G0(w2);  S512_STEP(h,a,b,c,d,e,f,g, K512_FAST[base+1],  w1);
        w2  += S512_G1(w0)  + w11 + S512_G0(w3);  S512_STEP(g,h,a,b,c,d,e,f, K512_FAST[base+2],  w2);
        w3  += S512_G1(w1)  + w12 + S512_G0(w4);  S512_STEP(f,g,h,a,b,c,d,e, K512_FAST[base+3],  w3);
        w4  += S512_G1(w2)  + w13 + S512_G0(w5);  S512_STEP(e,f,g,h,a,b,c,d, K512_FAST[base+4],  w4);
        w5  += S512_G1(w3)  + w14 + S512_G0(w6);  S512_STEP(d,e,f,g,h,a,b,c, K512_FAST[base+5],  w5);
        w6  += S512_G1(w4)  + w15 + S512_G0(w7);  S512_STEP(c,d,e,f,g,h,a,b, K512_FAST[base+6],  w6);
        w7  += S512_G1(w5)  + w0  + S512_G0(w8);  S512_STEP(b,c,d,e,f,g,h,a, K512_FAST[base+7],  w7);
        w8  += S512_G1(w6)  + w1  + S512_G0(w9);  S512_STEP(a,b,c,d,e,f,g,h, K512_FAST[base+8],  w8);
        w9  += S512_G1(w7)  + w2  + S512_G0(w10); S512_STEP(h,a,b,c,d,e,f,g, K512_FAST[base+9],  w9);
        w10 += S512_G1(w8)  + w3  + S512_G0(w11); S512_STEP(g,h,a,b,c,d,e,f, K512_FAST[base+10], w10);
        w11 += S512_G1(w9)  + w4  + S512_G0(w12); S512_STEP(f,g,h,a,b,c,d,e, K512_FAST[base+11], w11);
        w12 += S512_G1(w10) + w5  + S512_G0(w13); S512_STEP(e,f,g,h,a,b,c,d, K512_FAST[base+12], w12);
        w13 += S512_G1(w11) + w6  + S512_G0(w14); S512_STEP(d,e,f,g,h,a,b,c, K512_FAST[base+13], w13);
        w14 += S512_G1(w12) + w7  + S512_G0(w15); S512_STEP(c,d,e,f,g,h,a,b, K512_FAST[base+14], w14);
        w15 += S512_G1(w13) + w8  + S512_G0(w0);  S512_STEP(b,c,d,e,f,g,h,a, K512_FAST[base+15], w15);
    }

    #undef S512_STEP
    #undef S512_STEP0
    #undef S512_SIG0
    #undef S512_SIG1
    #undef S512_G0
    #undef S512_G1
    #undef S512_CH
    #undef S512_MAJ

    uint64_t h0 = bswap64(a + 0x6a09e667f3bcc908ULL);
    uint64_t h1 = bswap64(b + 0xbb67ae8584caa73bULL);
    uint64_t h2 = bswap64(c + 0x3c6ef372fe94f82bULL);
    uint64_t h3 = bswap64(d + 0xa54ff53a5f1d36f1ULL);

    /* Clamp Ed25519 scalar in little-endian u32 words:
       byte 0 &= 248, byte 31 &= 63, byte 31 |= 64. */
    scalar_le[0] = ((uint32_t)h0) & 0xFFFFFFF8U;
    scalar_le[1] = (uint32_t)(h0 >> 32);
    scalar_le[2] = (uint32_t)h1;
    scalar_le[3] = (uint32_t)(h1 >> 32);
    scalar_le[4] = (uint32_t)h2;
    scalar_le[5] = (uint32_t)(h2 >> 32);
    scalar_le[6] = (uint32_t)h3;
    scalar_le[7] = (((uint32_t)(h3 >> 32)) & 0x3FFFFFFFU) | 0x40000000U;

    /* Next chain seed stays big-endian u64 words for zero-bswap next call! */
    next_seed_be[0] = e + 0x510e527fade682d1ULL;
    next_seed_be[1] = f + 0x9b05688c2b3e6c1fULL;
    next_seed_be[2] = g + 0x1f83d9abfb41bd6bULL;
    next_seed_be[3] = h + 0x5be0cd19137e2179ULL;
}

#endif
