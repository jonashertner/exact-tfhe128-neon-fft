#ifndef PM1_COMMON_H
#define PM1_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mach/mach_time.h>

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t  i64;
typedef __uint128_t u128;
typedef __int128_t  i128;

/* 192-bit unsigned integer (used by 2-adic Nussbaumer for Z_{2^128}, needs 128 + b <= 140 bits) */
typedef struct {
    u64 lo;
    u64 mid;
    u64 hi; /* only low 16 bits are ever needed for b <= 12 */
} u192;

static inline u192 u192_from_u128(u128 x) {
    u192 r;
    r.lo = (u64)x;
    r.mid = (u64)(x >> 64);
    r.hi = 0;
    return r;
}

static inline u192 u192_from_i64(i64 x) {
    u192 r;
    u64 s = (u64)(x >> 63);
    r.lo = (u64)x;
    r.mid = s;
    r.hi = s;
    return r;
}

static inline u192 u192_zero(void) {
    u192 r = {0, 0, 0};
    return r;
}

static inline u192 u192_add(u192 a, u192 b) {
    u192 r;
    unsigned long long c0, c1;
    r.lo  = (u64)__builtin_addcll(a.lo,  b.lo,  0,  &c0);
    r.mid = (u64)__builtin_addcll(a.mid, b.mid, c0, &c1);
    r.hi  = a.hi + b.hi + (u64)c1;
    return r;
}

static inline u192 u192_sub(u192 a, u192 b) {
    u192 r;
    unsigned long long c0, c1;
    r.lo  = (u64)__builtin_subcll(a.lo,  b.lo,  0,  &c0);
    r.mid = (u64)__builtin_subcll(a.mid, b.mid, c0, &c1);
    r.hi  = a.hi - b.hi - (u64)c1;
    return r;
}

static inline u192 u192_neg(u192 a) {
    return u192_sub(u192_zero(), a);
}

static inline u192 u192_mul(u192 a, u192 b) {
    u128 p00 = (u128)a.lo * (u128)b.lo;
    u128 p01 = (u128)a.lo * (u128)b.mid;
    u128 p10 = (u128)a.mid * (u128)b.lo;
    u64 lo = (u64)p00;
    u64 carry0 = (u64)(p00 >> 64);
    unsigned long long c1, c2;
    u64 mid1 = (u64)__builtin_addcll(carry0, (u64)p01, 0, &c1);
    u64 mid  = (u64)__builtin_addcll(mid1,   (u64)p10, 0, &c2);
    u64 hi = (u64)(p01 >> 64) + (u64)(p10 >> 64) + (u64)c1 + (u64)c2
           + a.lo * b.hi + a.mid * b.mid + a.hi * b.lo;
    u192 r = {lo, mid, hi};
    return r;
}

/* Fast multiply of u192 by signed i64 (for TFHE-128 gadget 128x32 -> 128) */
static inline u192 u192_mul_i64(u192 a, i64 bs) {
    u64 b = (u64)bs;
    u64 sign = (u64)(bs >> 63); /* 0 if bs >= 0, ~0ULL if bs < 0 */
    u128 p0 = (u128)a.lo * (u128)b;
    u128 p1 = (u128)a.mid * (u128)b;
    u64 lo = (u64)p0;
    unsigned long long c1;
    u64 mid = (u64)__builtin_addcll((u64)(p0 >> 64), (u64)p1, 0, &c1);
    u64 hi = (u64)(p1 >> 64) + (u64)c1 + a.hi * b;
    if (sign) {
        /* Subtract (a << 64) because b_signed = b_u64 - 2^64 */
        unsigned long long b0;
        mid = (u64)__builtin_subcll(mid, a.lo, 0, &b0);
        hi = hi - a.mid - (u64)b0;
    }
    u192 r = {lo, mid, hi};
    return r;
}

static inline u128 u192_shr_to_u128(u192 a, int shift) {
    /* Shift right by shift (0 < shift < 64) and return low 128 bits */
    u64 lo = (a.lo >> shift) | (a.mid << (64 - shift));
    u64 hi = (a.mid >> shift) | (a.hi << (64 - shift));
    return ((u128)hi << 64) | (u128)lo;
}

/* High-resolution monotonic timer in nanoseconds (Apple Silicon) */
static inline double timer_ns(void) {
    static double scale = 0.0;
    if (scale == 0.0) {
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        scale = (double)info.numer / (double)info.denom;
    }
    return (double)mach_absolute_time() * scale;
}

/* SplitMix64 deterministic PRNG */
static u64 g_rng_state = 0x123456789abcdef0ULL;
static inline void rng_seed(u64 s) { g_rng_state = s; }
static inline u64 rng_u64(void) {
    u64 z = (g_rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline u128 rng_u128(void) {
    u64 lo = rng_u64();
    u64 hi = rng_u64();
    return ((u128)hi << 64) | (u128)lo;
}

/* Compiler barrier to prevent dead-code elimination during benchmarks */
static inline void do_not_optimize_ptr(const void *p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

/* Reference exact negacyclic schoolbook multipliers mod (X^N + 1, 2^t) */
static void ref_negacyclic_u64(u64 *c, const u64 *a, const u64 *b, int N) {
    memset(c, 0, (size_t)N * sizeof(u64));
    for (int i = 0; i < N; i++) {
        u64 ai = a[i];
        for (int j = 0; j < N - i; j++) {
            c[i + j] += ai * b[j];
        }
        for (int j = N - i; j < N; j++) {
            c[i + j - N] -= ai * b[j];
        }
    }
}

static void ref_negacyclic_u128(u128 *c, const u128 *a, const u128 *b, int N) {
    memset(c, 0, (size_t)N * sizeof(u128));
    for (int i = 0; i < N; i++) {
        u128 ai = a[i];
        for (int j = 0; j < N - i; j++) {
            c[i + j] += ai * b[j];
        }
        for (int j = N - i; j < N; j++) {
            c[i + j - N] -= ai * b[j];
        }
    }
}

static void ref_negacyclic_saber(u16 *c, const u16 *a, const u16 *b, int N) {
    const u16 mask = (1u << 13) - 1u;
    memset(c, 0, (size_t)N * sizeof(u16));
    for (int i = 0; i < N; i++) {
        u32 ai = a[i] & mask;
        for (int j = 0; j < N - i; j++) {
            c[i + j] = (u16)((c[i + j] + ai * (b[j] & mask)) & mask);
        }
        for (int j = N - i; j < N; j++) {
            c[i + j - N] = (u16)((c[i + j - N] - ai * (b[j] & mask)) & mask);
        }
    }
}

static inline void *xalloc64(size_t bytes) {
    size_t n = (bytes + 63ULL) & ~(size_t)63ULL;
    if (n == 0) n = 64;
    void *p = NULL;
    if (posix_memalign(&p, 64, n) != 0 || !p) {
        fprintf(stderr, "posix_memalign failed for %zu bytes\n", n);
        abort();
    }
    return p;
}

/* Comparison helper for qsort (median calculation) */
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

#endif /* PM1_COMMON_H */
