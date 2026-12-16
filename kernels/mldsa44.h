#ifndef MLDSA44_H
#define MLDSA44_H

#include <stdint.h>
#include <stdbool.h>

/* Output buffer layout written by gpu_mldsa44_read / gpu_mldsa44_doppler_read (48 bytes):
   - out[0..32]:  32-byte FIPS 204 seed `xi` (all zero if no match in this slice)
   - out[32]:     matched bump byte in [0, 255]
   - out[33..40]: reserved (0)
   - out[40..48]: uint64_t little-endian count of addresses evaluated in this slice
                  (canonical_bump == 0: 256 bumps/keygen; canonical_bump != 0: 1/keygen)
*/
#define MLDSA44_OUT_BYTES 48

extern "C" void* gpu_mldsa44_init(
    int id, uint8_t *patterns, uint64_t patterns_len,
    bool case_insensitive, int canonical_bump);
extern "C" void  gpu_mldsa44_launch(void *ctx, uint8_t *seed);
extern "C" int   gpu_mldsa44_query(void *ctx);
extern "C" void  gpu_mldsa44_read(void *ctx, uint8_t *out);
extern "C" void  gpu_mldsa44_destroy(void *ctx);
extern "C" void  gpu_mldsa44_set_active_mask(void *ctx, unsigned long long mask);

extern "C" void* gpu_mldsa44_doppler_init(
    int id, uint32_t required_segments, int canonical_bump);
extern "C" void  gpu_mldsa44_doppler_launch(void *ctx, uint8_t *seed);
extern "C" int   gpu_mldsa44_doppler_query(void *ctx);
extern "C" void  gpu_mldsa44_doppler_read(void *ctx, uint8_t *out);
extern "C" void  gpu_mldsa44_doppler_destroy(void *ctx);

#endif
