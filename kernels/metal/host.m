// Metal backend. Same extern "C" ABI as the CUDA and OpenCL hosts.
//
// Frozen on an M5 Pro (20 GPU cores) after A/B of comb width, batch, dual
// chains, inline, narrow field muls, register caps, and table layout:
// width-12 affine comb, 128-byte AoS records (one cache line per entry),
// 4-key batch x 2 independent SHA-512 chains. fe_mul/fe_sq and sha512_32
// stay outlined so their temps do not spill the comb. The 32-byte SHA-512
// schedule drops the zero padding words. The stop flag is sampled every
// 64 keys. ~37M keys/s on an M5 Pro (20 GPU cores).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <stdbool.h>

#include "metal_sources.h"
#include "pattern_table.h"

#define COMB_W 12
#define KP_BATCH 4
#define DUAL 1
#define LAYOUT 1
#define KEYS_PER (KP_BATCH * (DUAL ? 2 : 1))
#define COMB_POS (1 << (COMB_W - 1))
#define COMB_WINDOWS ((256 + COMB_W - 1) / COMB_W)
#define COMB_TABLE_LEN (COMB_WINDOWS * COMB_POS)
#define COMB_STRIDE 32

#define TARGET_SEC 0.75

static id<MTLDevice> g_dev;
static id<MTLLibrary> g_lib;
static id<MTLBuffer> g_comb;
static id<MTLComputePipelineState> g_kp, g_dop, g_grind, g_kat, g_build, g_norm;

@interface GpuCtx : NSObject
@property (strong) id<MTLCommandQueue> queue;
@property (strong) id<MTLCommandBuffer> inflight;
@property (strong) id<MTLComputePipelineState> pipe;
@property (strong) id<MTLBuffer> seed;
@property (strong) id<MTLBuffer> lut;
@property (strong) id<MTLBuffer> patterns;
@property (strong) id<MTLBuffer> w0;
@property (strong) id<MTLBuffer> sr7;
@property (strong) id<MTLBuffer> w1;
@property (strong) id<MTLBuffer> glyph;
@property (strong) id<MTLBuffer> outb;
@property (strong) id<MTLBuffer> doneb;
@property (strong) id<MTLBuffer> counts;
@property (strong) id<MTLBuffer> iters;
@property (strong) id<MTLBuffer> required;
@property uint32_t *countsHost;
@property NSUInteger threads;
@property NSUInteger groups;
@property NSUInteger tg;
@property uint32_t maxIters;
@property uint32_t outBytes;
@property double launchTime;
@property int kind; // 0 grind, 1 keypair, 2 doppler
@end

@implementation GpuCtx
- (void)dealloc {
    free(_countsHost);
    _countsHost = NULL;
}
@end

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *what, NSError *err) {
    if (err)
        fprintf(stderr, "metal: %s: %s\n", what, err.localizedDescription.UTF8String);
    else
        fprintf(stderr, "metal: %s\n", what);
    exit(EXIT_FAILURE);
}

static id<MTLBuffer> make_buf(id<MTLDevice> dev, NSUInteger n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) die("buffer alloc", nil);
    return b;
}

static id<MTLComputePipelineState> make_pipe(NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [g_lib newFunctionWithName:name];
    if (!fn) die("missing kernel", nil);
    id<MTLComputePipelineState> p = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) die(name.UTF8String, err);
    return p;
}

static NSString *shader_source(void) {
    NSString *field = [NSString stringWithUTF8String:METAL_FIELD];
    NSString *rest = [NSString stringWithUTF8String:METAL_REST];
    return [NSString stringWithFormat:
        @"#define COMB_W %d\n#define KP_BATCH %d\n#define DUAL %d\n#define USE_TG 0\n"
        @"#define LAYOUT %d\n#define PREFETCH 0\n#define FE_NARROW 0\n#define BS58_MAGIC 1\n"
        @"#define REG_CAP 0\n#define FE_ATTR __attribute__((noinline))\n%@\n%@",
        COMB_W, KP_BATCH, DUAL, LAYOUT, field, rest];
}

static void build_table(id<MTLCommandQueue> queue) {
    id<MTLBuffer> scratch = make_buf(g_dev, (NSUInteger)COMB_TABLE_LEN * 40 * 4);
    g_comb = make_buf(g_dev, (NSUInteger)COMB_TABLE_LEN * COMB_STRIDE * 4);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g_build];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g_norm];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc setBuffer:g_comb offset:0 atIndex:1];
    NSUInteger tg = MIN((NSUInteger)256, g_norm.maxTotalThreadsPerThreadgroup);
    NSUInteger groups = ((NSUInteger)COMB_TABLE_LEN + tg - 1) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) die("comb build", cb.error);
}

int gpu_device_count(void) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
        if (all.count > 0) return (int)all.count;
        return MTLCreateSystemDefaultDevice() ? 1 : 0;
    }
}

static void ensure_device(int device_index) {
    @synchronized([NSProcessInfo processInfo]) {
    @autoreleasepool {
    id<MTLDevice> dev = nil;
    NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
    if (device_index >= 0 && device_index < (int)all.count) dev = all[device_index];
    if (!dev) dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device", nil);
    if (g_lib && g_dev.registryID == dev.registryID) return;

    g_dev = dev;
    g_lib = nil;
    g_comb = nil;
    NSError *err = nil;
    g_lib = [g_dev newLibraryWithSource:shader_source() options:nil error:&err];
    if (!g_lib) die("shader compile", err);
    g_kp = make_pipe(@"vanity_keypair_search");
    g_dop = make_pipe(@"vanity_doppler_search");
    g_grind = make_pipe(@"vanity_search");
    g_kat = make_pipe(@"kat_pubkeys");
    g_build = make_pipe(@"build_comb");
    g_norm = make_pipe(@"normalize_comb");
    id<MTLCommandQueue> q = [g_dev newCommandQueue];
    build_table(q);
    }
    }
}

static uint32_t adapt_iters(uint32_t cur, double elapsed, uint32_t lo, uint32_t hi, uint32_t align) {
    if (elapsed <= 1e-6) return hi;
    double factor = TARGET_SEC / elapsed;
    if (factor < 0.25) factor = 0.25;
    if (factor > 4.0) factor = 4.0;
    double next = (double)cur * factor;
    if (next < lo) next = lo;
    if (next > hi) next = hi;
    uint32_t n = (uint32_t)next;
    if (align > 1) {
        uint32_t r = n % align;
        if (r) n += align - r;
        if (n > hi) n = hi - (hi % align);
        if (n < lo) n = lo;
    }
    return n;
}

static void size_launch(GpuCtx *c) {
    NSUInteger cap = c.pipe.maxTotalThreadsPerThreadgroup;
    // 128-wide groups and 64K threads won the launch-shape sweep on M5 Pro.
    // The SHA-256 grind stays at 256, which matches the CUDA/OpenCL launch.
    NSUInteger want = (c.kind == 0) ? 256 : 128;
    c.tg = MIN(want, cap);
    if (c.tg < 1) c.tg = 1;
    c.groups = 65536 / c.tg;
    if (c.groups < 1) c.groups = 1;
    c.threads = c.groups * c.tg;
}

static uint8_t *match_lut(bool case_insensitive) {
    static const char alphabet_normal[59] =
        "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    static const char alphabet_ci[59] =
        "123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";
    const char *alphabet = case_insensitive ? alphabet_ci : alphabet_normal;
    uint8_t *lut = (uint8_t *)malloc(58);
    for (int i = 0; i < 58; i++) {
        lut[i] = (uint8_t)i;
        for (int j = 0; j < i; j++)
            if (alphabet[j] == alphabet[i]) { lut[i] = (uint8_t)j; break; }
    }
    return lut;
}

#define ROTR(a, b) (((a) >> (b)) | ((a) << (32 - (b))))
#define H_CH(x, y, z) (((x) & (y)) ^ (~(x) & (z)))
#define H_MAJ(x, y, z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define H_EP0(x) (ROTR(x, 2) ^ ROTR(x, 13) ^ ROTR(x, 22))
#define H_EP1(x) (ROTR(x, 6) ^ ROTR(x, 11) ^ ROTR(x, 25))
#define H_SIG0(x) (ROTR(x, 7) ^ ROTR(x, 18) ^ ((x) >> 3))
#define H_SIG1(x) (ROTR(x, 17) ^ ROTR(x, 19) ^ ((x) >> 10))
#define H_SHA_R(K, M)                                          \
    do {                                                       \
        uint32_t t1 = h + H_EP1(e) + H_CH(e, f, g) + (K) + (M); \
        uint32_t t2 = H_EP0(a) + H_MAJ(a, b, c);               \
        h = g; g = f; f = e; e = d + t1;                       \
        d = c; c = b; b = a; a = t1 + t2;                      \
    } while (0)

static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

// First 8 SHA-256 rounds of block 0. `base` is 32 bytes. Isolated so the
// working-state name `c` does not collide with a GpuCtx pointer.
static void sha256_rounds0_7(const uint8_t *base, uint32_t out[8]) {
    uint32_t W[8];
    for (int i = 0; i < 8; i++) W[i] = be32(base + 4 * i);
    uint32_t a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint32_t e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;
    H_SHA_R(0x428A2F98U, W[0]); H_SHA_R(0x71374491U, W[1]);
    H_SHA_R(0xB5C0FBCFU, W[2]); H_SHA_R(0xE9B5DBA5U, W[3]);
    H_SHA_R(0x3956C25BU, W[4]); H_SHA_R(0x59F111F1U, W[5]);
    H_SHA_R(0x923F82A4U, W[6]); H_SHA_R(0xAB1C5ED5U, W[7]);
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
    out[4] = e; out[5] = f; out[6] = g; out[7] = h;
}

static GpuCtx *new_ctx(int device_index, id<MTLComputePipelineState> pipe, uint32_t iters, uint32_t out_bytes, int kind) {
    ensure_device(device_index);
    GpuCtx *c = [GpuCtx new];
    c.queue = [g_dev newCommandQueue];
    c.pipe = pipe;
    c.kind = kind;
    c.maxIters = iters;
    c.outBytes = out_bytes;
    c.seed = make_buf(g_dev, 32);
    c.outb = make_buf(g_dev, out_bytes);
    c.doneb = make_buf(g_dev, 4);
    c.iters = make_buf(g_dev, 4);
    size_launch(c);
    c.counts = make_buf(g_dev, c.threads * 4);
    c.countsHost = (uint32_t *)calloc(c.threads, 4);
    return c;
}

static void launch_common(GpuCtx *c, const uint8_t *seed) {
    @autoreleasepool {
    if (c.inflight) {
        [c.inflight waitUntilCompleted];
        c.inflight = nil;
    }
    memcpy(c.seed.contents, seed, 32);
    memset(c.outb.contents, 0, c.outBytes);
    memset(c.doneb.contents, 0, 4);
    uint32_t iters_now = c.maxIters;
    memcpy(c.iters.contents, &iters_now, 4);

    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:c.pipe];
    [enc setBuffer:c.seed offset:0 atIndex:0];
    if (c.kind == 0) {
        [enc setBuffer:c.w0 offset:0 atIndex:1];
        [enc setBuffer:c.sr7 offset:0 atIndex:2];
        [enc setBuffer:c.w1 offset:0 atIndex:3];
        [enc setBuffer:c.glyph offset:0 atIndex:4];
        [enc setBuffer:c.lut offset:0 atIndex:5];
        [enc setBuffer:c.patterns offset:0 atIndex:6];
        [enc setBuffer:c.outb offset:0 atIndex:7];
        [enc setBuffer:c.doneb offset:0 atIndex:8];
        [enc setBuffer:c.counts offset:0 atIndex:9];
        [enc setBuffer:c.iters offset:0 atIndex:10];
    } else if (c.kind == 1) {
        [enc setBuffer:g_comb offset:0 atIndex:1];
        [enc setBuffer:c.lut offset:0 atIndex:2];
        [enc setBuffer:c.patterns offset:0 atIndex:3];
        [enc setBuffer:c.outb offset:0 atIndex:4];
        [enc setBuffer:c.doneb offset:0 atIndex:5];
        [enc setBuffer:c.counts offset:0 atIndex:6];
        [enc setBuffer:c.iters offset:0 atIndex:7];
    } else {
        [enc setBuffer:g_comb offset:0 atIndex:1];
        [enc setBuffer:c.outb offset:0 atIndex:2];
        [enc setBuffer:c.doneb offset:0 atIndex:3];
        [enc setBuffer:c.counts offset:0 atIndex:4];
        [enc setBuffer:c.required offset:0 atIndex:5];
        [enc setBuffer:c.iters offset:0 atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(c.groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(c.tg, 1, 1)];
    [enc endEncoding];
    c.launchTime = now_sec();
    [cb commit];
    c.inflight = cb;
    }
}

static int query_common(GpuCtx *c) {
    if (!c.inflight) return 1;
    MTLCommandBufferStatus st = c.inflight.status;
    return (st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError) ? 1 : 0;
}

static void read_common(GpuCtx *c, uint8_t *out) {
    if (c.inflight) {
        [c.inflight waitUntilCompleted];
        if (c.inflight.status != MTLCommandBufferStatusCompleted)
            die("kernel", c.inflight.error);
    }
    double elapsed = now_sec() - c.launchTime;
    memcpy(out, c.outb.contents, c.outBytes);
    memcpy(c.countsHost, c.counts.contents, c.threads * 4);
    uint64_t total = 0;
    for (NSUInteger i = 0; i < c.threads; i++) total += c.countsHost[i];
    memcpy(out + c.outBytes, &total, 8);
    c.inflight = nil;
    if (c.kind == 0)
        c.maxIters = adapt_iters(c.maxIters, elapsed, 256, 1u << 20, 1);
    else
        c.maxIters = adapt_iters(c.maxIters, elapsed, KEYS_PER, 1u << 16, KEYS_PER);
}

static void destroy_common(void *p) {
    GpuCtx *c = (__bridge_transfer GpuCtx *)p;
    if (c.inflight) [c.inflight waitUntilCompleted];
    c.inflight = nil;
}

// ─── grind ────────────────────────────────────────────────────────────────

void *gpu_grind_init(int id, uint8_t *base, uint8_t *owner, uint8_t *patterns,
                     uint64_t patterns_len, bool case_insensitive) {
    @autoreleasepool {
    ensure_device(id);
    GpuCtx *c = new_ctx(id, g_grind, 4096, 16, 0);

    uint32_t W1[64];
    uint8_t b1[64] = {0};
    memcpy(b1, owner + 16, 16);
    b1[16] = 0x80;
    b1[62] = 0x02;
    b1[63] = 0x80;
    for (int i = 0; i < 16; i++) W1[i] = be32(b1 + 4 * i);
    for (int i = 16; i < 64; i++)
        W1[i] = H_SIG1(W1[i - 2]) + W1[i - 7] + H_SIG0(W1[i - 15]) + W1[i - 16];

    uint32_t W0[16] = {0};
    for (int i = 0; i < 8; i++) W0[i] = be32(base + 4 * i);
    for (int i = 0; i < 4; i++) W0[12 + i] = be32(owner + 4 * i);

    uint32_t SR7[8];
    sha256_rounds0_7(base, SR7);

    uint8_t glyph[256];
    static const char alnum[63] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (unsigned u = 0; u < 256; u++) glyph[u] = (uint8_t)alnum[u % 62];

    uint8_t ptable[VANITY_PT_SIZE];
    vanity_unpack_patterns(patterns, patterns_len, ptable);
    uint8_t *lut = match_lut(case_insensitive);

    c.w0 = make_buf(g_dev, sizeof W0);
    c.sr7 = make_buf(g_dev, sizeof SR7);
    c.w1 = make_buf(g_dev, sizeof W1);
    c.glyph = make_buf(g_dev, sizeof glyph);
    c.lut = make_buf(g_dev, 58);
    c.patterns = make_buf(g_dev, VANITY_PT_SIZE);
    memcpy(c.w0.contents, W0, sizeof W0);
    memcpy(c.sr7.contents, SR7, sizeof SR7);
    memcpy(c.w1.contents, W1, sizeof W1);
    memcpy(c.glyph.contents, glyph, sizeof glyph);
    memcpy(c.lut.contents, lut, 58);
    memcpy(c.patterns.contents, ptable, VANITY_PT_SIZE);
    free(lut);
    return (__bridge_retained void *)c;
    }
}

void gpu_grind_launch(void *p, uint8_t *seed) { launch_common((__bridge GpuCtx *)p, seed); }
int gpu_grind_query(void *p) { return query_common((__bridge GpuCtx *)p); }
void gpu_grind_read(void *p, uint8_t *out) { read_common((__bridge GpuCtx *)p, out); }
void gpu_grind_destroy(void *p) { destroy_common(p); }

void gpu_grind_set_active_mask(void *p, unsigned long long mask) {
    GpuCtx *c = (__bridge GpuCtx *)p;
    memcpy((uint8_t *)c.patterns.contents + VANITY_PT_ACTIVE, &mask, 8);
}

// ─── keypair ──────────────────────────────────────────────────────────────

static void upload_patterns(GpuCtx *c, const uint8_t *patterns, uint64_t patterns_len, bool ci) {
    uint8_t ptable[VANITY_PT_SIZE];
    vanity_unpack_patterns(patterns, patterns_len, ptable);
    uint8_t *lut = match_lut(ci);
    c.lut = make_buf(g_dev, 58);
    c.patterns = make_buf(g_dev, VANITY_PT_SIZE);
    memcpy(c.lut.contents, lut, 58);
    memcpy(c.patterns.contents, ptable, VANITY_PT_SIZE);
    free(lut);
}

void *gpu_keypair_init(int id, uint8_t *patterns, uint64_t patterns_len, bool case_insensitive) {
    @autoreleasepool {
    ensure_device(id);
    GpuCtx *c = new_ctx(id, g_kp, 64, 32, 1);
    if (c.maxIters % KEYS_PER) c.maxIters += KEYS_PER - (c.maxIters % KEYS_PER);
    upload_patterns(c, patterns, patterns_len, case_insensitive);
    return (__bridge_retained void *)c;
    }
}

void gpu_keypair_launch(void *p, uint8_t *seed) { launch_common((__bridge GpuCtx *)p, seed); }
int gpu_keypair_query(void *p) { return query_common((__bridge GpuCtx *)p); }
void gpu_keypair_read(void *p, uint8_t *out) { read_common((__bridge GpuCtx *)p, out); }
void gpu_keypair_destroy(void *p) { destroy_common(p); }
void gpu_keypair_set_active_mask(void *p, unsigned long long mask) {
    gpu_grind_set_active_mask(p, mask);
}

// ─── doppler ──────────────────────────────────────────────────────────────

void *gpu_doppler_init(int id, uint32_t required_segments) {
    @autoreleasepool {
    ensure_device(id);
    GpuCtx *c = new_ctx(id, g_dop, 64, 32, 2);
    if (c.maxIters % KEYS_PER) c.maxIters += KEYS_PER - (c.maxIters % KEYS_PER);
    c.required = make_buf(g_dev, 4);
    memcpy(c.required.contents, &required_segments, 4);
    return (__bridge_retained void *)c;
    }
}

void gpu_doppler_launch(void *p, uint8_t *seed) { launch_common((__bridge GpuCtx *)p, seed); }
int gpu_doppler_query(void *p) { return query_common((__bridge GpuCtx *)p); }
void gpu_doppler_read(void *p, uint8_t *out) { read_common((__bridge GpuCtx *)p, out); }
void gpu_doppler_destroy(void *p) { destroy_common(p); }

// Test hook: ed25519 pubkey for one raw seed. 0 on success.
int vanity_metal_pubkey(const uint8_t *seed, uint8_t *out) {
    @autoreleasepool {
    ensure_device(0);
    id<MTLCommandQueue> q = [g_dev newCommandQueue];
    id<MTLBuffer> seeds = make_buf(g_dev, 32);
    id<MTLBuffer> pubs = make_buf(g_dev, 32);
    id<MTLBuffer> nbuf = make_buf(g_dev, 4);
    memcpy(seeds.contents, seed, 32);
    uint32_t one = 1;
    memcpy(nbuf.contents, &one, 4);
    NSUInteger tg = MIN((NSUInteger)128, g_kat.maxTotalThreadsPerThreadgroup);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g_kat];
    [enc setBuffer:g_comb offset:0 atIndex:0];
    [enc setBuffer:seeds offset:0 atIndex:1];
    [enc setBuffer:pubs offset:0 atIndex:2];
    [enc setBuffer:nbuf offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return 1;
    memcpy(out, pubs.contents, 32);
    return 0;
    }
}

// ─── ML-DSA-44 Metal Backend (11 extern "C" functions from mldsa44.h) ──────

#define MLDSA44_BATCH_KEYS    4096U
#define MLDSA44_CHUNK_BATCHES 8U
#define MLDSA44_SLICE_NS      2000000000ULL
#define MLDSA_FF_MAX          16

typedef struct {
    uint32_t mode;
    uint32_t count;
    uint32_t lo[MLDSA_FF_MAX];
    uint32_t span[MLDSA_FF_MAX];
    uint32_t suf_w[8];
    uint32_t suf_mod;
    uint32_t _pad;
    uint64_t suf_magic;
    uint64_t suf58_mask;
} MldsaFastFilterHost;

typedef struct {
    uint64_t batch_offset;
    uint32_t batch_keys;
    uint32_t dop_required;
    uint64_t patterns_len;
} MldsaBatchParamsHost;

static id<MTLDevice> g_mldsa_dev;
static id<MTLLibrary> g_mldsa_lib;
static id<MTLComputePipelineState> g_mldsa_k0, g_mldsa_k1, g_mldsa_k2, g_mldsa_k3;
static id<MTLComputePipelineState> g_mldsa_adv, g_mldsa_kat_k0, g_mldsa_kat_k4;

static id<MTLBuffer> make_priv_buf(id<MTLDevice> dev, NSUInteger n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
    if (!b) die("mldsa44 private buffer alloc", nil);
    return b;
}

static id<MTLComputePipelineState> make_mldsa_pipe(NSString *name, MTLFunctionConstantValues *fc) {
    NSError *err = nil;
    id<MTLFunction> fn = fc
        ? [g_mldsa_lib newFunctionWithName:name constantValues:fc error:&err]
        : [g_mldsa_lib newFunctionWithName:name];
    if (!fn) die(name.UTF8String, err);
    id<MTLComputePipelineState> p = [g_mldsa_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) die(name.UTF8String, err);
    return p;
}

static void ensure_mldsa_device(int device_index) {
    @synchronized([NSProcessInfo processInfo]) {
    @autoreleasepool {
    id<MTLDevice> dev = nil;
    NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
    if (device_index >= 0 && device_index < (int)all.count) dev = all[device_index];
    if (!dev) dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device", nil);
    if (g_mldsa_lib && g_mldsa_dev.registryID == dev.registryID) return;

    g_mldsa_dev = dev;
    g_mldsa_lib = nil;
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:METAL_MLDSA44];
    g_mldsa_lib = [g_mldsa_dev newLibraryWithSource:src options:nil error:&err];
    if (!g_mldsa_lib) die("mldsa44 shader compile", err);

    g_mldsa_k0     = make_mldsa_pipe(@"mldsa44_k0_seed_expand", nil);
    g_mldsa_k1     = make_mldsa_pipe(@"mldsa44_k1_expand_s_ntt", nil);
    g_mldsa_k2     = make_mldsa_pipe(@"mldsa44_k2_expand_a_mac", nil);
    g_mldsa_k3     = make_mldsa_pipe(@"mldsa44_k3_pkhash", nil);
    g_mldsa_adv    = make_mldsa_pipe(@"mldsa44_advance_base", nil);
    g_mldsa_kat_k0 = make_mldsa_pipe(@"mldsa44_kat_k0_direct", nil);
    g_mldsa_kat_k4 = make_mldsa_pipe(@"mldsa44_kat_k4_all_bumps", nil);
    }
    }
}

// Host exact u256 helpers for fast-reject filter (identical to kernels/base58.cu)
typedef struct { uint32_t w[8]; } mldsa_ff_u256;
typedef struct { uint32_t lo; uint32_t hi; } mldsa_ff_iv;

static int mldsa_ff_cmp(const mldsa_ff_u256 *a, const mldsa_ff_u256 *b) {
    for (int i = 0; i < 8; ++i) {
        if (a->w[i] < b->w[i]) return -1;
        if (a->w[i] > b->w[i]) return 1;
    }
    return 0;
}

static bool mldsa_ff_mul_u32(const mldsa_ff_u256 *a, uint32_t m, mldsa_ff_u256 *out) {
    uint64_t carry = 0;
    for (int i = 7; i >= 0; --i) {
        uint64_t prod = (uint64_t)a->w[i] * (uint64_t)m + carry;
        out->w[i] = (uint32_t)prod;
        carry = prod >> 32;
    }
    return carry != 0;
}

static bool mldsa_ff_mul_u64(const mldsa_ff_u256 *a, uint64_t m, mldsa_ff_u256 *out) {
    uint32_t mlo = (uint32_t)m, mhi = (uint32_t)(m >> 32);
    uint64_t acc[10] = {0};
    for (int i = 0; i < 8; ++i) {
        uint64_t p0 = (uint64_t)a->w[7 - i] * (uint64_t)mlo;
        acc[i] += (uint32_t)p0; acc[i + 1] += p0 >> 32;
        uint64_t p1 = (uint64_t)a->w[7 - i] * (uint64_t)mhi;
        acc[i + 1] += (uint32_t)p1; acc[i + 2] += p1 >> 32;
    }
    uint64_t carry = 0;
    for (int i = 0; i < 10; ++i) {
        uint64_t v = acc[i] + carry;
        acc[i] = (uint32_t)v;
        carry = v >> 32;
    }
    if (carry || acc[8] || acc[9]) return true;
    for (int i = 0; i < 8; ++i) out->w[7 - i] = (uint32_t)acc[i];
    return false;
}

static void mldsa_ff_sub1(mldsa_ff_u256 *a) {
    for (int i = 7; i >= 0; --i) {
        if (a->w[i] > 0) { a->w[i]--; return; }
        a->w[i] = 0xFFFFFFFFU;
    }
}

static int mldsa_ff_expand_canon(uint8_t canon, bool ci, uint8_t out[2]) {
    if (!ci) { out[0] = canon; return 1; }
    static const char alpha_ci[59] =
        "123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";
    char ch = alpha_ci[canon];
    int n = 0;
    for (int i = 0; i < 58; ++i) {
        if (alpha_ci[i] == ch) out[n++] = (uint8_t)i;
    }
    return n;
}

static void mldsa_ff_add_prefix_ivs(
    int z, const uint8_t *digits, int m,
    const mldsa_ff_u256 pow58[45], const bool pow58_ovf[45],
    mldsa_ff_iv *ivs, int *n_ivs, int max_ivs)
{
    mldsa_ff_u256 min_x = {{0}}, max_x = {{0}};
    if (z >= 4) {
        if (*n_ivs < max_ivs) { ivs[*n_ivs].lo = 0; ivs[*n_ivs].hi = 0; (*n_ivs)++; }
        return;
    }
    for (int b = z; b < 32; ++b) max_x.w[b / 4] |= 0xFFU << (24 - 8 * (b % 4));
    if (m == 0) {
        if (*n_ivs < max_ivs) { ivs[*n_ivs].lo = 0; ivs[*n_ivs].hi = max_x.w[0]; (*n_ivs)++; }
        return;
    }
    min_x.w[z / 4] |= 1U << (24 - 8 * (z % 4));
    uint64_t qval = 0;
    for (int i = 0; i < m; ++i) qval = qval * 58ULL + (uint64_t)digits[i];
    for (int L = m; L <= 44; ++L) {
        int shift = L - m;
        if (shift >= 45 || pow58_ovf[shift]) break;
        mldsa_ff_u256 low;
        if (mldsa_ff_mul_u64(&pow58[shift], qval, &low)) break;
        if (L - 1 < 45 && !pow58_ovf[L - 1]) {
            if (mldsa_ff_cmp(&low, &pow58[L - 1]) < 0) low = pow58[L - 1];
        }
        mldsa_ff_u256 high;
        if (mldsa_ff_mul_u64(&pow58[shift], qval + 1ULL, &high)) {
            high = max_x;
        } else {
            mldsa_ff_sub1(&high);
        }
        if (mldsa_ff_cmp(&low, &min_x) < 0) low = min_x;
        if (mldsa_ff_cmp(&high, &max_x) > 0) high = max_x;
        if (mldsa_ff_cmp(&low, &high) <= 0) {
            if (*n_ivs < max_ivs) {
                ivs[*n_ivs].lo = low.w[0];
                ivs[*n_ivs].hi = high.w[0];
                (*n_ivs)++;
            } else {
                *n_ivs = max_ivs + 1;
                return;
            }
        }
    }
}

static void mldsa_ff_merge_ivs(mldsa_ff_iv *ivs, int *n_ivs) {
    int n = *n_ivs;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (ivs[j].lo < ivs[i].lo) { mldsa_ff_iv t = ivs[i]; ivs[i] = ivs[j]; ivs[j] = t; }
    int out = 0;
    for (int i = 0; i < n; ++i) {
        if (out > 0 && (uint64_t)ivs[i].lo <= (uint64_t)ivs[out - 1].hi + 1ULL) {
            if (ivs[i].hi > ivs[out - 1].hi) ivs[out - 1].hi = ivs[i].hi;
        } else {
            ivs[out++] = ivs[i];
        }
    }
    *n_ivs = out;
}

static void mldsa_build_fast_filter(
    const uint8_t *flat, bool case_insensitive, MldsaFastFilterHost *ff)
{
    memset(ff, 0, sizeof(*ff));
    ff->suf_mod = 1;
    ff->suf58_mask = ~0ULL;

    uint32_t n_pat = 0;
    memcpy(&n_pat, flat + VANITY_PT_N, 4);
    const uint8_t *plens = flat + VANITY_PT_PLEN;
    const uint8_t *slens = flat + VANITY_PT_SLEN;
    const uint8_t *prefs = flat + VANITY_PT_PREF;
    const uint8_t *sufs  = flat + VANITY_PT_SUF;

    bool all_have_prefix = (n_pat > 0);
    bool all_have_suffix = (n_pat > 0);
    for (uint32_t pi = 0; pi < n_pat; ++pi) {
        if (plens[pi] == 0) all_have_prefix = false;
        if (slens[pi] == 0) all_have_suffix = false;
    }

    if (all_have_prefix) {
        mldsa_ff_u256 pow58[45];
        bool pow58_ovf[45];
        memset(pow58, 0, sizeof(pow58));
        pow58[0].w[7] = 1;
        pow58_ovf[0] = false;
        for (int k = 1; k < 45; ++k) {
            pow58_ovf[k] = pow58_ovf[k - 1]
                ? true : mldsa_ff_mul_u32(&pow58[k - 1], 58U, &pow58[k]);
        }
        mldsa_ff_iv ivs[128];
        int n_ivs = 0;
        bool overflowed = false;
        for (uint32_t pi = 0; pi < n_pat && !overflowed; ++pi) {
            const uint8_t *p = prefs + pi * VANITY_MAX_PATTERN_LEN;
            int plen = (int)plens[pi];
            int z = 0;
            while (z < plen && p[z] == 0) z++;
            int rem = plen - z;
            if (rem == 0) {
                mldsa_ff_add_prefix_ivs(z, NULL, 0, pow58, pow58_ovf, ivs, &n_ivs, 128);
            } else if (!case_insensitive) {
                int m = rem < 9 ? rem : 9;
                mldsa_ff_add_prefix_ivs(z, p + z, m, pow58, pow58_ovf, ivs, &n_ivs, 128);
            } else {
                int m = rem < 2 ? rem : 2;
                uint8_t c0[2], c1[2];
                int n0 = mldsa_ff_expand_canon(p[z], true, c0);
                int n1 = (m >= 2) ? mldsa_ff_expand_canon(p[z + 1], true, c1) : 1;
                if (m == 1) c1[0] = 0;
                for (int i0 = 0; i0 < n0 && !overflowed; ++i0) {
                    for (int i1 = 0; i1 < n1 && !overflowed; ++i1) {
                        uint8_t q[2] = { c0[i0], c1[i1] };
                        mldsa_ff_add_prefix_ivs(z, q, m, pow58, pow58_ovf, ivs, &n_ivs, 128);
                        if (n_ivs > 128) overflowed = true;
                    }
                }
            }
            if (n_ivs > 128) overflowed = true;
        }
        if (!overflowed && n_ivs > 0) {
            mldsa_ff_merge_ivs(ivs, &n_ivs);
            if (n_ivs <= MLDSA_FF_MAX) {
                ff->mode = 1;
                ff->count = (uint32_t)n_ivs;
                for (int i = 0; i < n_ivs; ++i) {
                    ff->lo[i] = ivs[i].lo;
                    ff->span[i] = ivs[i].hi - ivs[i].lo;
                }
            }
        }
    }

    if (ff->mode == 0 && all_have_suffix) {
        if (n_pat == 1) {
            const uint8_t *s = sufs;
            int slen = (int)slens[0];
            int m = case_insensitive ? (slen < 2 ? slen : 2) : (slen < 4 ? slen : 4);
            uint32_t M = 1;
            for (int i = 0; i < m; ++i) M *= 58U;
            uint32_t targets[16];
            int nt = 0;
            if (!case_insensitive) {
                uint32_t val = 0;
                for (int i = slen - m; i < slen; ++i) val = val * 58U + s[i];
                targets[nt++] = val;
            } else {
                uint8_t c0[2], c1[2];
                int n0 = mldsa_ff_expand_canon(s[slen - m], true, c0);
                int n1 = (m >= 2) ? mldsa_ff_expand_canon(s[slen - 1], true, c1) : 1;
                for (int i0 = 0; i0 < n0; ++i0)
                    for (int i1 = 0; i1 < n1; ++i1)
                        targets[nt++] = (m == 1) ? c0[i0] : ((uint32_t)c0[i0] * 58U + c1[i1]);
            }
            if (nt > 0 && nt <= MLDSA_FF_MAX) {
                ff->mode = 2;
                ff->count = (uint32_t)nt;
                for (int i = 0; i < nt; ++i) ff->lo[i] = targets[i];
                ff->suf_mod = M;
                ff->suf_magic = (~0ULL) / (uint64_t)M;
                uint64_t w = 1;
                for (int i = 7; i >= 0; --i) {
                    ff->suf_w[i] = (uint32_t)w;
                    w = (w << 32) % (uint64_t)M;
                }
            }
        } else {
            uint64_t mask = 0;
            for (uint32_t pi = 0; pi < n_pat; ++pi) {
                const uint8_t *s = sufs + pi * VANITY_MAX_PATTERN_LEN;
                uint8_t cs[2];
                int nc = mldsa_ff_expand_canon(s[slens[pi] - 1], case_insensitive, cs);
                for (int k = 0; k < nc; ++k) mask |= 1ULL << cs[k];
            }
            ff->mode = 3;
            ff->suf_mod = 58U;
            ff->suf_magic = (~0ULL) / 58ULL;
            ff->suf58_mask = mask;
            uint64_t w = 1;
            for (int i = 7; i >= 0; --i) {
                ff->suf_w[i] = (uint32_t)w;
                w = (w << 32) % 58ULL;
            }
        }
    }
}

@interface Mldsa44MetalCtx : NSObject
@property (strong) id<MTLCommandQueue> queue;
@property (strong) id<MTLComputePipelineState> k4Pipe;
@property (strong) id<MTLCommandBuffer> cb0;
@property (strong) id<MTLCommandBuffer> cb1;
@property int head;
@property int count;
@property int stopping;
@property int canonical;
@property int doppler;
@property uint32_t dopRequired;
@property uint64_t patternsLen;
@property uint64_t sliceStartNs;

@property (strong) id<MTLBuffer> hostSeed;
@property (strong) id<MTLBuffer> keyBase;
@property (strong) id<MTLBuffer> doneBuf;
@property (strong) id<MTLBuffer> countBuf;
@property (strong) id<MTLBuffer> outBuf;
@property (strong) id<MTLBuffer> patterns;
@property (strong) id<MTLBuffer> lut;
@property (strong) id<MTLBuffer> ffBuf;

// Private intermediate buffers (SLC/L2 resident)
@property (strong) id<MTLBuffer> rho;
@property (strong) id<MTLBuffer> rhop;
@property (strong) id<MTLBuffer> s1Hat;
@property (strong) id<MTLBuffer> s2Packed;
@property (strong) id<MTLBuffer> pkT1Be;
@property (strong) id<MTLBuffer> pkHash;
@end

@implementation Mldsa44MetalCtx
@end

static uint64_t mldsa44_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void mldsa44_enqueue_chunk_metal(Mldsa44MetalCtx *c) {
    @autoreleasepool {
    int slot = (c.head + c.count) & 1;
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    for (uint32_t b = 0; b < MLDSA44_CHUNK_BATCHES; ++b) {
        MldsaBatchParamsHost bp;
        bp.batch_offset = (uint64_t)b * (uint64_t)MLDSA44_BATCH_KEYS;
        bp.batch_keys   = MLDSA44_BATCH_KEYS;
        bp.dop_required = c.dopRequired;
        bp.patterns_len = c.patternsLen;

        // K0: 128 threads/TG, 1 thread/key
        [enc setComputePipelineState:g_mldsa_k0];
        [enc setBuffer:c.hostSeed offset:0 atIndex:0];
        [enc setBuffer:c.keyBase  offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        [enc setBuffer:c.doneBuf  offset:0 atIndex:3];
        [enc setBuffer:c.rho      offset:0 atIndex:4];
        [enc setBuffer:c.rhop     offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(MLDSA44_BATCH_KEYS / 128U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // K1: 256 threads/TG, 32 keys/TG
        [enc setComputePipelineState:g_mldsa_k1];
        [enc setBuffer:c.doneBuf  offset:0 atIndex:0];
        [enc setBuffer:c.rhop     offset:0 atIndex:1];
        [enc setBuffer:c.s1Hat    offset:0 atIndex:2];
        [enc setBuffer:c.s2Packed offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(MLDSA44_BATCH_KEYS / 32U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // K2: 64 threads/TG, 4 keys/TG (17 KB TG mem for high Apple GPU occupancy)
        [enc setComputePipelineState:g_mldsa_k2];
        [enc setBuffer:c.doneBuf  offset:0 atIndex:0];
        [enc setBuffer:c.rho      offset:0 atIndex:1];
        [enc setBuffer:c.s1Hat    offset:0 atIndex:2];
        [enc setBuffer:c.s2Packed offset:0 atIndex:3];
        [enc setBuffer:c.pkT1Be   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(MLDSA44_BATCH_KEYS / 4U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // K3: 64 threads/TG, 1 thread/key
        [enc setComputePipelineState:g_mldsa_k3];
        [enc setBuffer:c.doneBuf offset:0 atIndex:0];
        [enc setBuffer:c.rho     offset:0 atIndex:1];
        [enc setBuffer:c.pkT1Be  offset:0 atIndex:2];
        [enc setBuffer:c.pkHash  offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(MLDSA44_BATCH_KEYS / 64U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // K4: Any (128 threads/TG, 1 key/TG) or Canonical (256 threads/TG, 32 keys/TG)
        [enc setComputePipelineState:c.k4Pipe];
        [enc setBuffer:c.hostSeed offset:0 atIndex:0];
        [enc setBuffer:c.keyBase  offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        [enc setBuffer:c.pkHash   offset:0 atIndex:3];
        [enc setBuffer:c.patterns offset:0 atIndex:4];
        [enc setBuffer:c.lut      offset:0 atIndex:5];
        [enc setBuffer:c.ffBuf    offset:0 atIndex:6];
        [enc setBuffer:c.doneBuf  offset:0 atIndex:7];
        [enc setBuffer:c.countBuf offset:0 atIndex:8];
        [enc setBuffer:c.outBuf   offset:0 atIndex:9];
        if (c.canonical) {
            [enc dispatchThreadgroups:MTLSizeMake(MLDSA44_BATCH_KEYS / 32U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(MLDSA44_BATCH_KEYS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    uint64_t delta = (uint64_t)MLDSA44_CHUNK_BATCHES * (uint64_t)MLDSA44_BATCH_KEYS;
    [enc setComputePipelineState:g_mldsa_adv];
    [enc setBuffer:c.keyBase offset:0 atIndex:0];
    [enc setBuffer:c.doneBuf offset:0 atIndex:1];
    [enc setBytes:&delta length:sizeof(delta) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    [enc endEncoding];
    [cb commit];
    if (slot == 0) c.cb0 = cb; else c.cb1 = cb;
    c.count++;
    }
}

static void *mldsa44_metal_init_common(
    int id, uint8_t *patterns, uint64_t patterns_len,
    bool case_insensitive, int doppler, uint32_t required_segments, int canonical_bump)
{
    @autoreleasepool {
    ensure_mldsa_device(id);
    Mldsa44MetalCtx *c = [Mldsa44MetalCtx new];
    c.queue       = [g_mldsa_dev newCommandQueue];
    c.doppler     = doppler ? 1 : 0;
    c.canonical   = canonical_bump ? 1 : 0;
    c.dopRequired = required_segments;
    c.patternsLen = patterns_len;

    uint8_t ptable[VANITY_PT_SIZE];
    memset(ptable, 0, sizeof(ptable));
    MldsaFastFilterHost ff;
    memset(&ff, 0, sizeof(ff));
    ff.suf_mod = 1;
    ff.suf58_mask = ~0ULL;

    bool multi = false;
    bool prefix_fast = false;

    if (!doppler && patterns && patterns_len > 0) {
        vanity_unpack_patterns(patterns, patterns_len, ptable);
        uint32_t n_pat = 0;
        memcpy(&n_pat, ptable + VANITY_PT_N, 4);
        multi = (n_pat > 1U);
        mldsa_build_fast_filter(ptable, case_insensitive, &ff);
        prefix_fast = (ff.mode == 1U);
    }

    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    bool fc_multi = multi;
    bool fc_pfast = prefix_fast;
    bool fc_dop   = (doppler != 0);
    bool fc_can   = (canonical_bump != 0);
    [fc setConstantValue:&fc_multi type:MTLDataTypeBool atIndex:0];
    [fc setConstantValue:&fc_pfast type:MTLDataTypeBool atIndex:1];
    [fc setConstantValue:&fc_dop   type:MTLDataTypeBool atIndex:2];
    [fc setConstantValue:&fc_can   type:MTLDataTypeBool atIndex:3];
    c.k4Pipe = make_mldsa_pipe(fc_can ? @"mldsa44_k4_canonical" : @"mldsa44_k4_any", fc);

    c.hostSeed = make_buf(g_mldsa_dev, 32);
    c.keyBase  = make_buf(g_mldsa_dev, 8);
    c.doneBuf  = make_buf(g_mldsa_dev, 4);
    c.countBuf = make_buf(g_mldsa_dev, 8);
    c.outBuf   = make_buf(g_mldsa_dev, 40);
    c.patterns = make_buf(g_mldsa_dev, VANITY_PT_SIZE);
    c.lut      = make_buf(g_mldsa_dev, 58);
    c.ffBuf    = make_buf(g_mldsa_dev, sizeof(MldsaFastFilterHost));

    memcpy(c.patterns.contents, ptable, VANITY_PT_SIZE);
    uint8_t *lut = match_lut(case_insensitive);
    memcpy(c.lut.contents, lut, 58);
    free(lut);
    memcpy(c.ffBuf.contents, &ff, sizeof(ff));

    const NSUInteger B = (NSUInteger)MLDSA44_BATCH_KEYS;
    c.rho      = make_priv_buf(g_mldsa_dev, B * 4 * sizeof(uint64_t));
    c.rhop     = make_priv_buf(g_mldsa_dev, B * 8 * sizeof(uint64_t));
    c.s1Hat    = make_priv_buf(g_mldsa_dev, B * 4 * 256 * sizeof(int32_t));
    c.s2Packed = make_priv_buf(g_mldsa_dev, B * 4 * 32 * sizeof(uint32_t));
    c.pkT1Be   = make_priv_buf(g_mldsa_dev, B * 320 * sizeof(uint32_t));
    c.pkHash   = make_priv_buf(g_mldsa_dev, B * 8 * sizeof(uint32_t));

    return (__bridge_retained void *)c;
    }
}

static void mldsa44_metal_launch_common(Mldsa44MetalCtx *c, const uint8_t *seed) {
    @autoreleasepool {
    if (c.cb0) { [c.cb0 waitUntilCompleted]; c.cb0 = nil; }
    if (c.cb1) { [c.cb1 waitUntilCompleted]; c.cb1 = nil; }

    memcpy(c.hostSeed.contents, seed, 32);
    memset(c.outBuf.contents,   0, 40);
    memset(c.doneBuf.contents,  0, 4);
    memset(c.countBuf.contents, 0, 8);
    memset(c.keyBase.contents,  0, 8);

    c.head = 0;
    c.count = 0;
    c.stopping = 0;
    c.sliceStartNs = mldsa44_now_ns();

    // Double-buffer 2 chunks back-to-back so the GPU stays 100% saturated
    mldsa44_enqueue_chunk_metal(c);
    mldsa44_enqueue_chunk_metal(c);
    }
}

static int mldsa44_metal_query_common(Mldsa44MetalCtx *c) {
    @autoreleasepool {
    while (c.count > 0) {
        int slot = c.head;
        id<MTLCommandBuffer> cb = (slot == 0) ? c.cb0 : c.cb1;
        MTLCommandBufferStatus st = cb.status;
        if (st != MTLCommandBufferStatusCompleted && st != MTLCommandBufferStatusError) {
            return 0;
        }
        if (st == MTLCommandBufferStatusError) die("mldsa44 kernel", cb.error);
        if (slot == 0) c.cb0 = nil; else c.cb1 = nil;
        c.head = (c.head + 1) & 1;
        c.count--;

        uint32_t done_val = 0;
        memcpy(&done_val, c.doneBuf.contents, 4);
        if (done_val != 0 || (mldsa44_now_ns() - c.sliceStartNs >= MLDSA44_SLICE_NS)) {
            c.stopping = 1;
        }
        if (!c.stopping) {
            mldsa44_enqueue_chunk_metal(c);
        }
    }
    return 1;
    }
}

static void mldsa44_metal_read_common(Mldsa44MetalCtx *c, uint8_t *out) {
    @autoreleasepool {
    if (c.cb0) { [c.cb0 waitUntilCompleted]; c.cb0 = nil; }
    if (c.cb1) { [c.cb1 waitUntilCompleted]; c.cb1 = nil; }
    c.count = 0;
    memcpy(out, c.outBuf.contents, 40);
    memcpy(out + 40, c.countBuf.contents, 8);
    }
}

static void mldsa44_metal_destroy_common(void *p) {
    @autoreleasepool {
    Mldsa44MetalCtx *c = (__bridge_transfer Mldsa44MetalCtx *)p;
    if (c.cb0) { [c.cb0 waitUntilCompleted]; c.cb0 = nil; }
    if (c.cb1) { [c.cb1 waitUntilCompleted]; c.cb1 = nil; }
    }
}

void *gpu_mldsa44_init(int id, uint8_t *patterns, uint64_t patterns_len,
                       bool case_insensitive, int canonical_bump) {
    return mldsa44_metal_init_common(id, patterns, patterns_len, case_insensitive, 0, 0U, canonical_bump);
}
void gpu_mldsa44_launch(void *p, uint8_t *seed) { mldsa44_metal_launch_common((__bridge Mldsa44MetalCtx *)p, seed); }
int  gpu_mldsa44_query(void *p) { return mldsa44_metal_query_common((__bridge Mldsa44MetalCtx *)p); }
void gpu_mldsa44_read(void *p, uint8_t *out) { mldsa44_metal_read_common((__bridge Mldsa44MetalCtx *)p, out); }
void gpu_mldsa44_destroy(void *p) { mldsa44_metal_destroy_common(p); }
void gpu_mldsa44_set_active_mask(void *p, unsigned long long mask) {
    Mldsa44MetalCtx *c = (__bridge Mldsa44MetalCtx *)p;
    memcpy((uint8_t *)c.patterns.contents + VANITY_PT_ACTIVE, &mask, 8);
}

void *gpu_mldsa44_doppler_init(int id, uint32_t required_segments, int canonical_bump) {
    return mldsa44_metal_init_common(id, NULL, 0ULL, false, 1, required_segments, canonical_bump);
}
void gpu_mldsa44_doppler_launch(void *p, uint8_t *seed) { mldsa44_metal_launch_common((__bridge Mldsa44MetalCtx *)p, seed); }
int  gpu_mldsa44_doppler_query(void *p) { return mldsa44_metal_query_common((__bridge Mldsa44MetalCtx *)p); }
void gpu_mldsa44_doppler_read(void *p, uint8_t *out) { mldsa44_metal_read_common((__bridge Mldsa44MetalCtx *)p, out); }
void gpu_mldsa44_doppler_destroy(void *p) { mldsa44_metal_destroy_common(p); }

// ─── ML-DSA-44 Metal KAT Test Hooks ────────────────────────────────────────

// Runs production K1 -> K2 -> K3 on 32 raw FIPS 204 seeds (first n <= 32 populated)
// and returns the big-endian SHA-256(pk) bytes [n * 32]. Returns 0 on success.
int vanity_metal_mldsa44_kat_pk_hashes(const uint8_t *seeds, uint32_t n, uint8_t *out_pk_hashes) {
    @autoreleasepool {
    if (n == 0 || n > 32) return 1;
    ensure_mldsa_device(0);
    id<MTLCommandQueue> q = [g_mldsa_dev newCommandQueue];

    id<MTLBuffer> b_seeds = make_buf(g_mldsa_dev, 32 * 32);
    id<MTLBuffer> b_done  = make_buf(g_mldsa_dev, 4);
    id<MTLBuffer> b_rho   = make_buf(g_mldsa_dev, 32 * 4 * sizeof(uint64_t));
    id<MTLBuffer> b_rhop  = make_buf(g_mldsa_dev, 32 * 8 * sizeof(uint64_t));
    id<MTLBuffer> b_s1    = make_buf(g_mldsa_dev, 32 * 4 * 256 * sizeof(int32_t));
    id<MTLBuffer> b_s2    = make_buf(g_mldsa_dev, 32 * 4 * 32 * sizeof(uint32_t));
    id<MTLBuffer> b_t1    = make_buf(g_mldsa_dev, 32 * 320 * sizeof(uint32_t));
    id<MTLBuffer> b_pkh   = make_buf(g_mldsa_dev, 32 * 8 * sizeof(uint32_t));

    memset(b_seeds.contents, 0, 32 * 32);
    memcpy(b_seeds.contents, seeds, (size_t)n * 32);
    memset(b_done.contents, 0, 4);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:g_mldsa_kat_k0];
    [enc setBuffer:b_seeds offset:0 atIndex:0];
    [enc setBuffer:b_rho   offset:0 atIndex:1];
    [enc setBuffer:b_rhop  offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:g_mldsa_k1];
    [enc setBuffer:b_done offset:0 atIndex:0];
    [enc setBuffer:b_rhop offset:0 atIndex:1];
    [enc setBuffer:b_s1   offset:0 atIndex:2];
    [enc setBuffer:b_s2   offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:g_mldsa_k2];
    [enc setBuffer:b_done offset:0 atIndex:0];
    [enc setBuffer:b_rho  offset:0 atIndex:1];
    [enc setBuffer:b_s1   offset:0 atIndex:2];
    [enc setBuffer:b_s2   offset:0 atIndex:3];
    [enc setBuffer:b_t1   offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:g_mldsa_k3];
    [enc setBuffer:b_done offset:0 atIndex:0];
    [enc setBuffer:b_rho  offset:0 atIndex:1];
    [enc setBuffer:b_t1   offset:0 atIndex:2];
    [enc setBuffer:b_pkh  offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return 1;

    const uint32_t *words = (const uint32_t *)b_pkh.contents;
    for (uint32_t k = 0; k < n; ++k) {
        for (uint32_t w = 0; w < 8; ++w) {
            uint32_t v = words[k * 8 + w];
            out_pk_hashes[k * 32 + w * 4 + 0] = (uint8_t)(v >> 24);
            out_pk_hashes[k * 32 + w * 4 + 1] = (uint8_t)(v >> 16);
            out_pk_hashes[k * 32 + w * 4 + 2] = (uint8_t)(v >>  8);
            out_pk_hashes[k * 32 + w * 4 + 3] = (uint8_t)(v      );
        }
    }
    return 0;
    }
}

// Evaluates all 256 bumps for one pk_hash (32 bytes) via Metal K4 hoisted fast
// path + slow path + is_off_curve. Returns 0 on success.
int vanity_metal_mldsa44_kat_k4_all_bumps(
    const uint8_t *pk_hash_bytes,
    uint8_t *out_fast_256x32,
    uint8_t *out_slow_256x32,
    uint8_t *out_off_curve_256)
{
    @autoreleasepool {
    ensure_mldsa_device(0);
    id<MTLCommandQueue> q = [g_mldsa_dev newCommandQueue];

    id<MTLBuffer> b_pkh  = make_buf(g_mldsa_dev, 8 * sizeof(uint32_t));
    id<MTLBuffer> b_fast = make_buf(g_mldsa_dev, 256 * 8 * sizeof(uint32_t));
    id<MTLBuffer> b_slow = make_buf(g_mldsa_dev, 256 * 8 * sizeof(uint32_t));
    id<MTLBuffer> b_off  = make_buf(g_mldsa_dev, 256);

    uint32_t *pkh_w = (uint32_t *)b_pkh.contents;
    for (int i = 0; i < 8; ++i) pkh_w[i] = be32(pk_hash_bytes + 4 * i);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g_mldsa_kat_k4];
    [enc setBuffer:b_pkh  offset:0 atIndex:0];
    [enc setBuffer:b_fast offset:0 atIndex:1];
    [enc setBuffer:b_slow offset:0 atIndex:2];
    [enc setBuffer:b_off  offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return 1;

    const uint32_t *fw = (const uint32_t *)b_fast.contents;
    const uint32_t *sw = (const uint32_t *)b_slow.contents;
    for (uint32_t b = 0; b < 256; ++b) {
        for (uint32_t w = 0; w < 8; ++w) {
            uint32_t vf = fw[b * 8 + w];
            out_fast_256x32[b * 32 + w * 4 + 0] = (uint8_t)(vf >> 24);
            out_fast_256x32[b * 32 + w * 4 + 1] = (uint8_t)(vf >> 16);
            out_fast_256x32[b * 32 + w * 4 + 2] = (uint8_t)(vf >>  8);
            out_fast_256x32[b * 32 + w * 4 + 3] = (uint8_t)(vf      );
            uint32_t vs = sw[b * 8 + w];
            out_slow_256x32[b * 32 + w * 4 + 0] = (uint8_t)(vs >> 24);
            out_slow_256x32[b * 32 + w * 4 + 1] = (uint8_t)(vs >> 16);
            out_slow_256x32[b * 32 + w * 4 + 2] = (uint8_t)(vs >>  8);
            out_slow_256x32[b * 32 + w * 4 + 3] = (uint8_t)(vs      );
        }
    }
    memcpy(out_off_curve_256, b_off.contents, 256);
    return 0;
    }
}
