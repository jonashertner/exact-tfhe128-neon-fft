#ifndef PM1_ALGO_KARATSUBA_H
#define PM1_ALGO_KARATSUBA_H

#include "common.h"
#include <arm_neon.h>

/* ============================================================================
 * Optimized Recursive Even/Odd Negacyclic Karatsuba (Z_{2^t}[X]/(X^N + 1))
 * Zero heap allocations inside recursion (uses caller scratch buffer).
 * ============================================================================ */

/* Base case: unrolled negacyclic schoolbook for small N (e.g., N = 16) */
static inline void negacyclic_schoolbook_u64(u64 *restrict c, const u64 *restrict a, const u64 *restrict b, int N) {
    for (int i = 0; i < N; i++) c[i] = 0;
    for (int i = 0; i < N; i++) {
        u64 ai = a[i];
        int split = N - i;
        for (int j = 0; j < split; j++) {
            c[i + j] += ai * b[j];
        }
        for (int j = split; j < N; j++) {
            c[i + j - N] -= ai * b[j];
        }
    }
}

static void karatsuba_negacyclic_u64_rec(u64 *restrict c, const u64 *restrict a, const u64 *restrict b, int N, u64 *restrict scratch) {
    if (N <= 16) {
        negacyclic_schoolbook_u64(c, a, b, N);
        return;
    }
    int h = N >> 1;
    /* Partition scratch: ae(h), ao(h), be(h), bo(h), sa(h), sb(h), p0(h), p1(h), p2(h) = 9*h */
    u64 *ae = scratch;
    u64 *ao = ae + h;
    u64 *be = ao + h;
    u64 *bo = be + h;
    u64 *sa = bo + h;
    u64 *sb = sa + h;
    u64 *p0 = sb + h;
    u64 *p1 = p0 + h;
    u64 *p2 = p1 + h;
    u64 *next_scratch = p2 + h;

    for (int i = 0; i < h; i++) {
        u64 x0 = a[2 * i], x1 = a[2 * i + 1];
        u64 y0 = b[2 * i], y1 = b[2 * i + 1];
        ae[i] = x0; ao[i] = x1;
        be[i] = y0; bo[i] = y1;
        sa[i] = x0 + x1;
        sb[i] = y0 + y1;
    }

    karatsuba_negacyclic_u64_rec(p0, ae, be, h, next_scratch);
    karatsuba_negacyclic_u64_rec(p1, ao, bo, h, next_scratch);
    karatsuba_negacyclic_u64_rec(p2, sa, sb, h, next_scratch);

    c[0] = p0[0] - p1[h - 1];
    c[1] = p2[0] - p0[0] - p1[0];
    for (int i = 1; i < h; i++) {
        c[2 * i]     = p0[i] + p1[i - 1];
        c[2 * i + 1] = p2[i] - p0[i] - p1[i];
    }
}

static void karatsuba_negacyclic_u64(u64 *c, const u64 *a, const u64 *b, int N, u64 *scratch) {
    karatsuba_negacyclic_u64_rec(c, a, b, N, scratch);
}

/* Z_{2^128} version */
static inline void negacyclic_schoolbook_u128(u128 *restrict c, const u128 *restrict a, const u128 *restrict b, int N) {
    for (int i = 0; i < N; i++) c[i] = 0;
    for (int i = 0; i < N; i++) {
        u128 ai = a[i];
        int split = N - i;
        for (int j = 0; j < split; j++) {
            c[i + j] += ai * b[j];
        }
        for (int j = split; j < N; j++) {
            c[i + j - N] -= ai * b[j];
        }
    }
}

static void karatsuba_negacyclic_u128_rec(u128 *restrict c, const u128 *restrict a, const u128 *restrict b, int N, u128 *restrict scratch) {
    if (N <= 16) {
        negacyclic_schoolbook_u128(c, a, b, N);
        return;
    }
    int h = N >> 1;
    u128 *ae = scratch;
    u128 *ao = ae + h;
    u128 *be = ao + h;
    u128 *bo = be + h;
    u128 *sa = bo + h;
    u128 *sb = sa + h;
    u128 *p0 = sb + h;
    u128 *p1 = p0 + h;
    u128 *p2 = p1 + h;
    u128 *next_scratch = p2 + h;

    for (int i = 0; i < h; i++) {
        u128 x0 = a[2 * i], x1 = a[2 * i + 1];
        u128 y0 = b[2 * i], y1 = b[2 * i + 1];
        ae[i] = x0; ao[i] = x1;
        be[i] = y0; bo[i] = y1;
        sa[i] = x0 + x1;
        sb[i] = y0 + y1;
    }

    karatsuba_negacyclic_u128_rec(p0, ae, be, h, next_scratch);
    karatsuba_negacyclic_u128_rec(p1, ao, bo, h, next_scratch);
    karatsuba_negacyclic_u128_rec(p2, sa, sb, h, next_scratch);

    c[0] = p0[0] - p1[h - 1];
    c[1] = p2[0] - p0[0] - p1[0];
    for (int i = 1; i < h; i++) {
        c[2 * i]     = p0[i] + p1[i - 1];
        c[2 * i + 1] = p2[i] - p0[i] - p1[i];
    }
}

static void karatsuba_negacyclic_u128(u128 *c, const u128 *a, const u128 *b, int N, u128 *scratch) {
    karatsuba_negacyclic_u128_rec(c, a, b, N, scratch);
}

/* SABER Z_{2^13}[X]/(X^N + 1) using ARM64 NEON uint16x8_t Karatsuba + schoolbook */
static inline void negacyclic_schoolbook_u16_neon(u16 *restrict c, const u16 *restrict a, const u16 *restrict b, int N) {
    /* N is multiple of 8 (e.g., 16) */
    for (int i = 0; i < N; i++) c[i] = 0;
    /* Build negated-shifted b array [ -b[N-1] .. -b[1], b[0] .. b[N-1] ] for branch-free NEON dot/FMA */
    u16 b_ext[64];
    for (int j = 0; j < N; j++) {
        b_ext[j] = (u16)(-b[j]);
        b_ext[N + j] = b[j];
    }
    for (int j = 0; j < N; j += 8) {
        uint16x8_t acc = vdupq_n_u16(0);
        for (int i = 0; i < N; i++) {
            /* c[j + t] += a[i] * b_ext[N + j - i + t] */
            uint16x8_t bv = vld1q_u16(&b_ext[N + j - i]);
            acc = vmlaq_n_u16(acc, bv, a[i]);
        }
        vst1q_u16(&c[j], acc);
    }
}

static void karatsuba_negacyclic_u16_rec(u16 *restrict c, const u16 *restrict a, const u16 *restrict b, int N, u16 *restrict scratch) {
    if (N <= 16) {
        negacyclic_schoolbook_u16_neon(c, a, b, N);
        return;
    }
    int h = N >> 1;
    u16 *ae = scratch;
    u16 *ao = ae + h;
    u16 *be = ao + h;
    u16 *bo = be + h;
    u16 *sa = bo + h;
    u16 *sb = sa + h;
    u16 *p0 = sb + h;
    u16 *p1 = p0 + h;
    u16 *p2 = p1 + h;
    u16 *next_scratch = p2 + h;

    for (int i = 0; i < h; i += 8) {
        uint16x8x2_t av = vld2q_u16(&a[2 * i]);
        uint16x8x2_t bv = vld2q_u16(&b[2 * i]);
        vst1q_u16(&ae[i], av.val[0]);
        vst1q_u16(&ao[i], av.val[1]);
        vst1q_u16(&be[i], bv.val[0]);
        vst1q_u16(&bo[i], bv.val[1]);
        vst1q_u16(&sa[i], vaddq_u16(av.val[0], av.val[1]));
        vst1q_u16(&sb[i], vaddq_u16(bv.val[0], bv.val[1]));
    }

    karatsuba_negacyclic_u16_rec(p0, ae, be, h, next_scratch);
    karatsuba_negacyclic_u16_rec(p1, ao, bo, h, next_scratch);
    karatsuba_negacyclic_u16_rec(p2, sa, sb, h, next_scratch);

    /* Recombine */
    c[0] = (u16)(p0[0] - p1[h - 1]);
    c[1] = (u16)(p2[0] - p0[0] - p1[0]);
    for (int i = 1; i < h; i++) {
        c[2 * i]     = (u16)(p0[i] + p1[i - 1]);
        c[2 * i + 1] = (u16)(p2[i] - p0[i] - p1[i]);
    }
}

static void karatsuba_negacyclic_saber(u16 *c, const u16 *a, const u16 *b, int N, u16 *scratch) {
    karatsuba_negacyclic_u16_rec(c, a, b, N, scratch);
    const u16 mask = (1u << 13) - 1u;
    for (int i = 0; i < N; i++) c[i] &= mask;
}

#endif /* PM1_ALGO_KARATSUBA_H */
