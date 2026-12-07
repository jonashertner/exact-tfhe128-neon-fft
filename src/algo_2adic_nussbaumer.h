#ifndef PM1_ALGO_2ADIC_NUSSBAUMER_H
#define PM1_ALGO_2ADIC_NUSSBAUMER_H

#include "common.h"
#include "algo_karatsuba.h"
#include <arm_neon.h>

/* ============================================================================
 * Exact Negacyclic 2-Adic Nussbaumer Multiplier over Z_{2^t}[X]/(X^N + 1)
 *
 * Works in Z_{2^{t+b}}[Y] / (Y^{2k} + 1) with ZERO modular reductions and
 * ZERO outer zero-padding (tight 2N transform size!).
 *
 * Extra precision bits b = log2(M1) + log2(M2) (exact right-shift >> b):
 *   - SABER (t=13, N=256): M=8, k=32 => b=3 => 16 bits -> NATIVE uint16_t NEON!
 *   - Z_{2^64}  (N=512..4096): b = 8..10 => 72..74 bits -> native __uint128_t!
 *   - Z_{2^128} (N=512..4096): b = 8..10 => 136..138 bits -> 3-limb u192!
 *
 * 2-Level Trees (zero bit-reversal permutations via Harvey DIF/GS):
 *   N = 512  : M1=32, k1=16 (Y^32+1)  -> M2=8,  k2=4 (Y^8+1,   256 leaves, 27 muls/leaf = 6,912)
 *   N = 1024 : M1=32, k1=32 (Y^64+1)  -> M2=8,  k2=8 (Y^16+1,  256 leaves, 81 muls/leaf = 20,736)
 *   N = 2048 : M1=64, k1=32 (Y^64+1)  -> M2=8,  k2=8 (Y^16+1,  512 leaves, 81 muls/leaf = 41,472)
 *   N = 4096 : M1=64, k1=64 (Y^128+1) -> M2=16, k2=8 (Y^16+1, 1024 leaves, 81 muls/leaf = 82,944)
 * ============================================================================ */

static int nuss_bitrev(int x, int bits) {
    int r = 0;
    for (int i = 0; i < bits; i++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

/* ============================================================================
 * 1. SABER (N = 256, t = 13): 100% NATIVE uint16_t (M=8, k=32, b=3 => 16 bits!)
 * ============================================================================ */
static inline void ym_mul_yr_u16(u16 *restrict dst, const u16 *restrict src, int r, int n) {
    /* Multiply src (length n=64) by Y^r mod (Y^n + 1) */
    const int n2 = 2 * n;
    r &= (n2 - 1);
    if (r == 0) {
        memcpy(dst, src, (size_t)n * sizeof(u16));
        return;
    }
    if (r < n) {
        int s = n - r;
        for (int j = 0; j < r; j++) dst[j] = (u16)(0 - src[s + j]);
        for (int j = 0; j < s; j++) dst[r + j] = src[j];
    } else {
        int r0 = r - n;
        int s = n - r0;
        for (int j = 0; j < r0; j++) dst[j] = src[s + j];
        for (int j = 0; j < s; j++)  dst[r0 + j] = (u16)(0 - src[j]);
    }
}

static void dft2_ym_u16(u16 *restrict data, int M, int n, int inv, u16 *restrict tmp) {
    /* M = 8, n = 64; omega = Y^{2*n/M} = Y^16 */
    if (!inv) {
        int t = M;
        for (int m = 1, bits = 0; m < M; m <<= 1, bits++) {
            t >>= 1;
            for (int i = 0; i < m; i++) {
                int exp_y = (n / m) * nuss_bitrev(i, bits);
                int j1 = 2 * i * t;
                for (int j = 0; j < t; j++) {
                    u16 *a0 = data + (j1 + j) * n;
                    u16 *a1 = data + (j1 + j + t) * n;
                    ym_mul_yr_u16(tmp, a1, exp_y, n);
                    for (int u = 0; u < n; u += 8) {
                        uint16x8_t vu = vld1q_u16(a0 + u);
                        uint16x8_t vv = vld1q_u16(tmp + u);
                        vst1q_u16(a0 + u, vaddq_u16(vu, vv));
                        vst1q_u16(a1 + u, vsubq_u16(vu, vv));
                    }
                }
            }
        }
    } else {
        int t = 1;
        int bits = 0;
        for (int tmp_m = M >> 1; tmp_m > 1; tmp_m >>= 1) bits++;
        for (int m = M >> 1; m >= 1; m >>= 1, bits--) {
            int j1 = 0;
            for (int i = 0; i < m; i++) {
                int exp_y = (2 * n - ((n / m) * nuss_bitrev(i, bits)) % (2 * n)) % (2 * n);
                for (int j = 0; j < t; j++) {
                    u16 *a0 = data + (j1 + j) * n;
                    u16 *a1 = data + (j1 + j + t) * n;
                    for (int u = 0; u < n; u += 8) {
                        uint16x8_t vu = vld1q_u16(a0 + u);
                        uint16x8_t vv = vld1q_u16(a1 + u);
                        vst1q_u16(a0 + u, vaddq_u16(vu, vv));
                        vst1q_u16(tmp + u, vsubq_u16(vu, vv));
                    }
                    ym_mul_yr_u16(a1, tmp, exp_y, n);
                }
                j1 += 2 * t;
            }
            t <<= 1;
        }
    }
}

static void nussbaumer2_saber_u16(u16 *c, const u16 *a, const u16 *b, u16 *kara_scratch) {
    /* N = 256, M = 8, k = 32, 2k = 64, step = 8, b = 3 => 13+3 = 16 bits! */
    const int M = 8, k = 32, n = 64, step = 8;
    u16 A[8 * 64], B[8 * 64], C[8 * 64], tmp[64], blk[64];
    for (int i = 0; i < M; i++) {
        memcpy(blk, a + i * k, (size_t)k * sizeof(u16));
        memset(blk + k, 0, (size_t)k * sizeof(u16));
        ym_mul_yr_u16(A + i * n, blk, i * step, n);

        memcpy(blk, b + i * k, (size_t)k * sizeof(u16));
        memset(blk + k, 0, (size_t)k * sizeof(u16));
        ym_mul_yr_u16(B + i * n, blk, i * step, n);
    }
    dft2_ym_u16(A, M, n, 0, tmp);
    dft2_ym_u16(B, M, n, 0, tmp);
    for (int i = 0; i < M; i++) {
        karatsuba_negacyclic_u16_rec(C + i * n, A + i * n, B + i * n, n, kara_scratch);
    }
    dft2_ym_u16(C, M, n, 1, tmp);
    memset(c, 0, 256 * sizeof(u16));
    for (int i = 0; i < M; i++) {
        int r_inv = (2 * n - (i * step)) % (2 * n);
        ym_mul_yr_u16(blk, C + i * n, r_inv, n);
        for (int u = 0; u < k; u++) {
            c[i * k + u] = (u16)(c[i * k + u] + (blk[u] >> 3));
        }
        if (i + 1 < M) {
            for (int u = 0; u < k; u++) {
                c[(i + 1) * k + u] = (u16)(c[(i + 1) * k + u] + (blk[k + u] >> 3));
            }
        } else {
            for (int u = 0; u < k; u++) {
                c[u] = (u16)(c[u] - (blk[k + u] >> 3));
            }
        }
    }
    const u16 mask = (1u << 13) - 1u;
    for (int i = 0; i < 256; i++) c[i] &= mask;
}

/* ============================================================================
 * 2. Generic 2-Level Negacyclic 2-Adic Nussbaumer for u128 (Z_{2^64}) & u192 (Z_{2^128})
 * ============================================================================ */

/* Arithmetic abstraction macros so u64 (gadget fwd), u128, and u192 share identical verified logic */
#define ADD_u64(a, b)   ((a) + (b))
#define SUB_u64(a, b)   ((a) - (b))
#define NEG_u64(a)      ((u64)0 - (a))
#define MUL_u64(a, b)   ((a) * (b))

#define ADD_u128(a, b)  ((a) + (b))
#define SUB_u128(a, b)  ((a) - (b))
#define NEG_u128(a)     ((u128)0 - (a))
#define MUL_u128(a, b)  ((a) * (b))

#define ADD_u192(a, b)  u192_add((a), (b))
#define SUB_u192(a, b)  u192_sub((a), (b))
#define NEG_u192(a)     u192_neg((a))
#define MUL_u192(a, b)  u192_mul((a), (b))

#define DEFINE_NUSS2_RING(SFX, ELEM) \
\
static inline void ym_mul_yr_##SFX(ELEM *restrict dst, const ELEM *restrict src, int r, int n) { \
    const int n2 = 2 * n; \
    r &= (n2 - 1); \
    if (r == 0) { \
        memcpy(dst, src, (size_t)n * sizeof(ELEM)); \
        return; \
    } \
    if (r < n) { \
        const int s = n - r; \
        for (int j = 0; j < r; j++) dst[j] = NEG_##SFX(src[s + j]); \
        for (int j = 0; j < s; j++) dst[r + j] = src[j]; \
    } else { \
        const int r0 = r - n; \
        const int s = n - r0; \
        for (int j = 0; j < r0; j++) dst[j] = src[s + j]; \
        for (int j = 0; j < s; j++)  dst[r0 + j] = NEG_##SFX(src[j]); \
    } \
} \
\
/* Iterative Harvey-style DIF/GS M-point radix-2 DFT over ELEM[Y]/(Y^n + 1), M | n */ \
static void dft2_ym_##SFX(ELEM *restrict data, int M, int n, int inv, ELEM *restrict tmp) { \
    if (!inv) { \
        int t = M; \
        for (int m = 1, bits = 0; m < M; m <<= 1, bits++) { \
            t >>= 1; \
            const int stride_y = n / m; \
            for (int i = 0; i < m; i++) { \
                const int exp_y = stride_y * nuss_bitrev(i, bits); \
                const int j1 = 2 * i * t; \
                for (int j = 0; j < t; j++) { \
                    ELEM *a0 = data + (size_t)(j1 + j) * n; \
                    ELEM *a1 = data + (size_t)(j1 + j + t) * n; \
                    if (exp_y == 0) { \
                        for (int u = 0; u < n; u++) { \
                            ELEM x = a0[u], y = a1[u]; \
                            a0[u] = ADD_##SFX(x, y); \
                            a1[u] = SUB_##SFX(x, y); \
                        } \
                    } else { \
                        ym_mul_yr_##SFX(tmp, a1, exp_y, n); \
                        for (int u = 0; u < n; u++) { \
                            ELEM x = a0[u], y = tmp[u]; \
                            a0[u] = ADD_##SFX(x, y); \
                            a1[u] = SUB_##SFX(x, y); \
                        } \
                    } \
                } \
            } \
        } \
    } else { \
        int t = 1; \
        int bits = 0; \
        for (int tmp_m = M >> 1; tmp_m > 1; tmp_m >>= 1) bits++; \
        for (int m = M >> 1; m >= 1; m >>= 1, bits--) { \
            const int stride_y = n / m; \
            const int n2 = 2 * n; \
            int j1 = 0; \
            for (int i = 0; i < m; i++) { \
                const int exp_fwd = stride_y * nuss_bitrev(i, bits); \
                const int exp_y = (n2 - (exp_fwd & (n2 - 1))) & (n2 - 1); \
                for (int j = 0; j < t; j++) { \
                    ELEM *a0 = data + (size_t)(j1 + j) * n; \
                    ELEM *a1 = data + (size_t)(j1 + j + t) * n; \
                    if (exp_y == 0) { \
                        for (int u = 0; u < n; u++) { \
                            ELEM x = a0[u], y = a1[u]; \
                            a0[u] = ADD_##SFX(x, y); \
                            a1[u] = SUB_##SFX(x, y); \
                        } \
                    } else { \
                        for (int u = 0; u < n; u++) { \
                            ELEM x = a0[u], y = a1[u]; \
                            a0[u]  = ADD_##SFX(x, y); \
                            tmp[u] = SUB_##SFX(x, y); \
                        } \
                        ym_mul_yr_##SFX(a1, tmp, exp_y, n); \
                    } \
                } \
                j1 += 2 * t; \
            } \
            t <<= 1; \
        } \
    } \
} \
\
/* Flat Karatsuba Evaluation & Interpolation for Y^8+1 (27 muls) and Y^16+1 (81 muls) */ \
static inline void eval2_##SFX(ELEM *restrict out, const ELEM *restrict a) { \
    out[0] = a[0]; out[1] = a[1]; out[2] = ADD_##SFX(a[0], a[1]); \
} \
static inline void eval4_##SFX(ELEM *restrict out, const ELEM *restrict a) { \
    ELEM ae[2] = {a[0], a[2]}, ao[2] = {a[1], a[3]}; \
    ELEM sa[2] = {ADD_##SFX(ae[0], ao[0]), ADD_##SFX(ae[1], ao[1])}; \
    eval2_##SFX(out, ae); eval2_##SFX(out + 3, ao); eval2_##SFX(out + 6, sa); \
} \
static inline void eval8_##SFX(ELEM *restrict out, const ELEM *restrict a) { \
    ELEM ae[4], ao[4], sa[4]; \
    for (int i = 0; i < 4; i++) { ae[i] = a[2*i]; ao[i] = a[2*i+1]; sa[i] = ADD_##SFX(ae[i], ao[i]); } \
    eval4_##SFX(out, ae); eval4_##SFX(out + 9, ao); eval4_##SFX(out + 18, sa); \
} \
static inline void eval16_##SFX(ELEM *restrict out, const ELEM *restrict a) { \
    ELEM ae[8], ao[8], sa[8]; \
    for (int i = 0; i < 8; i++) { ae[i] = a[2*i]; ao[i] = a[2*i+1]; sa[i] = ADD_##SFX(ae[i], ao[i]); } \
    eval8_##SFX(out, ae); eval8_##SFX(out + 27, ao); eval8_##SFX(out + 54, sa); \
} \
static inline void interp2_##SFX(ELEM *restrict c, const ELEM *restrict p) { \
    c[0] = SUB_##SFX(p[0], p[1]); \
    c[1] = SUB_##SFX(SUB_##SFX(p[2], p[0]), p[1]); \
} \
static inline void interp4_##SFX(ELEM *restrict c, const ELEM *restrict p) { \
    ELEM p0[2], p1[2], p2[2]; \
    interp2_##SFX(p0, p); interp2_##SFX(p1, p + 3); interp2_##SFX(p2, p + 6); \
    c[0] = SUB_##SFX(p0[0], p1[1]); \
    c[1] = SUB_##SFX(SUB_##SFX(p2[0], p0[0]), p1[0]); \
    c[2] = ADD_##SFX(p0[1], p1[0]); \
    c[3] = SUB_##SFX(SUB_##SFX(p2[1], p0[1]), p1[1]); \
} \
static inline void interp8_##SFX(ELEM *restrict c, const ELEM *restrict p) { \
    ELEM p0[4], p1[4], p2[4]; \
    interp4_##SFX(p0, p); interp4_##SFX(p1, p + 9); interp4_##SFX(p2, p + 18); \
    c[0] = SUB_##SFX(p0[0], p1[3]); \
    c[1] = SUB_##SFX(SUB_##SFX(p2[0], p0[0]), p1[0]); \
    for (int i = 1; i < 4; i++) { \
        c[2*i]   = ADD_##SFX(p0[i], p1[i-1]); \
        c[2*i+1] = SUB_##SFX(SUB_##SFX(p2[i], p0[i]), p1[i]); \
    } \
} \
static inline void interp16_##SFX(ELEM *restrict c, const ELEM *restrict p) { \
    ELEM p0[8], p1[8], p2[8]; \
    interp8_##SFX(p0, p); interp8_##SFX(p1, p + 27); interp8_##SFX(p2, p + 54); \
    c[0] = SUB_##SFX(p0[0], p1[7]); \
    c[1] = SUB_##SFX(SUB_##SFX(p2[0], p0[0]), p1[0]); \
    for (int i = 1; i < 8; i++) { \
        c[2*i]   = ADD_##SFX(p0[i], p1[i-1]); \
        c[2*i+1] = SUB_##SFX(SUB_##SFX(p2[i], p0[i]), p1[i]); \
    } \
} \
static inline void negmul8_##SFX(ELEM *restrict c, const ELEM *restrict a, const ELEM *restrict b) { \
    ELEM ea[27], eb[27], ep[27]; \
    eval8_##SFX(ea, a); eval8_##SFX(eb, b); \
    for (int k = 0; k < 27; k++) ep[k] = MUL_##SFX(ea[k], eb[k]); \
    interp8_##SFX(c, ep); \
} \
static inline void negmul16_##SFX(ELEM *restrict c, const ELEM *restrict a, const ELEM *restrict b) { \
    ELEM ea[81], eb[81], ep[81]; \
    eval16_##SFX(ea, a); eval16_##SFX(eb, b); \
    for (int k = 0; k < 81; k++) ep[k] = MUL_##SFX(ea[k], eb[k]); \
    interp16_##SFX(c, ep); \
} \
\
/* Single-level Nussbaumer forward: N_cur = M * k -> M blocks of length 2*k */ \
static void nuss2_level_fwd_##SFX(ELEM *restrict out, const ELEM *restrict in, int M, int k, ELEM *restrict tmp) { \
    const int n = 2 * k; \
    const int step = n / M; \
    ELEM *blk = tmp; \
    ELEM *dft_tmp = tmp + n; \
    for (int i = 0; i < M; i++) { \
        memcpy(blk, in + (size_t)i * k, (size_t)k * sizeof(ELEM)); \
        memset(blk + k, 0, (size_t)k * sizeof(ELEM)); \
        ym_mul_yr_##SFX(out + (size_t)i * n, blk, i * step, n); \
    } \
    dft2_ym_##SFX(out, M, n, 0, dft_tmp); \
}

DEFINE_NUSS2_RING(u64,  u64)
DEFINE_NUSS2_RING(u128, u128)
DEFINE_NUSS2_RING(u192, u192)

/* Inverse single-level Nussbaumer with exact right-shift by b_shift */
static inline u128 shr_u128(u128 x, int s) { return x >> s; }
static inline u192 shr_u192(u192 x, int s) {
    u192 r;
    r.lo  = (x.lo >> s) | (x.mid << (64 - s));
    r.mid = (x.mid >> s) | (x.hi << (64 - s));
    r.hi  = x.hi >> s;
    return r;
}

#define DEFINE_NUSS2_INV(SFX, ELEM, SHR_FN) \
static void nuss2_level_inv_##SFX(ELEM *restrict out, ELEM *restrict in, int M, int k, int b_shift, ELEM *restrict tmp) { \
    const int n = 2 * k; \
    const int n2 = 2 * n; \
    const int step = n / M; \
    ELEM *blk = tmp; \
    ELEM *dft_tmp = tmp + n; \
    dft2_ym_##SFX(in, M, n, 1, dft_tmp); \
    memset(out, 0, (size_t)(M * k) * sizeof(ELEM)); \
    for (int i = 0; i < M; i++) { \
        int r_inv = (n2 - ((i * step) & (n2 - 1))) & (n2 - 1); \
        ym_mul_yr_##SFX(blk, in + (size_t)i * n, r_inv, n); \
        for (int u = 0; u < k; u++) { \
            ELEM v = SHR_FN(blk[u], b_shift); \
            out[i * k + u] = ADD_##SFX(out[i * k + u], v); \
        } \
        if (i + 1 < M) { \
            for (int u = 0; u < k; u++) { \
                ELEM v = SHR_FN(blk[k + u], b_shift); \
                out[(i + 1) * k + u] = ADD_##SFX(out[(i + 1) * k + u], v); \
            } \
        } else { \
            for (int u = 0; u < k; u++) { \
                ELEM v = SHR_FN(blk[k + u], b_shift); \
                out[u] = SUB_##SFX(out[u], v); \
            } \
        } \
    } \
}

DEFINE_NUSS2_INV(u128, u128, shr_u128)
DEFINE_NUSS2_INV(u192, u192, shr_u192)

/* ============================================================================
 * 2-Level Nussbaumer Plan & Drivers for Z_{2^64} (u128) & Z_{2^128} (u192)
 * ============================================================================ */
typedef struct {
    int N;
    int M1, k1, b1; /* Level 1: N = M1 * k1, sub = 2*k1 */
    int M2, k2, b2; /* Level 2: 2*k1 = M2 * k2, leaf_n = 2*k2 (8 or 16) */
    int num_leaves; /* M1 * M2 */
    int leaf_n;     /* 2 * k2 */
    void *buf_a_leaves;
    void *buf_b_leaves;
    void *buf_lvl1;
    void *buf_in;
    void *buf_tmp;
} PlanNuss2;

static void plannuss2_init(PlanNuss2 *p, int N, size_t elem_size) {
    memset(p, 0, sizeof(*p));
    p->N = N;
    if (N == 512) {
        p->M1 = 32; p->k1 = 16; p->b1 = 5;
        p->M2 = 8;  p->k2 = 4;  p->b2 = 3;
    } else if (N == 1024) {
        p->M1 = 32; p->k1 = 32; p->b1 = 5;
        p->M2 = 8;  p->k2 = 8;  p->b2 = 3;
    } else if (N == 2048) {
        p->M1 = 64; p->k1 = 32; p->b1 = 6;
        p->M2 = 8;  p->k2 = 8;  p->b2 = 3;
    } else { /* N == 4096 */
        p->M1 = 64; p->k1 = 64; p->b1 = 6;
        p->M2 = 16; p->k2 = 8;  p->b2 = 4;
    }
    p->num_leaves = p->M1 * p->M2;
    p->leaf_n = 2 * p->k2;
    size_t leaf_words = (size_t)p->num_leaves * (size_t)p->leaf_n;
    size_t lvl1_words = (size_t)p->M1 * (size_t)(2 * p->k1);
    p->buf_a_leaves = xalloc64(leaf_words * elem_size + 64);
    p->buf_b_leaves = xalloc64(leaf_words * elem_size + 64);
    p->buf_lvl1     = xalloc64(lvl1_words * elem_size + 64);
    p->buf_in       = xalloc64((size_t)N * elem_size + 64);
    p->buf_tmp      = xalloc64((size_t)(4 * (2 * p->k1) + 64) * elem_size + 64);
}

static void plannuss2_free(PlanNuss2 *p) {
    free(p->buf_a_leaves);
    free(p->buf_b_leaves);
    free(p->buf_lvl1);
    free(p->buf_in);
    free(p->buf_tmp);
}

/* --- Z_{2^64} (working in u128) --- */
static void nuss2_fwd_u64_to_u128(u128 *restrict leaves, const u64 *restrict in, PlanNuss2 *p) {
    u128 *in128 = (u128 *)p->buf_in;
    u128 *lvl1  = (u128 *)p->buf_lvl1;
    u128 *tmp   = (u128 *)p->buf_tmp;
    for (int i = 0; i < p->N; i++) in128[i] = (u128)in[i];
    nuss2_level_fwd_u128(lvl1, in128, p->M1, p->k1, tmp);
    const int n1 = 2 * p->k1;
    const int stride2 = p->M2 * p->leaf_n;
    for (int b = 0; b < p->M1; b++) {
        nuss2_level_fwd_u128(leaves + (size_t)b * stride2, lvl1 + (size_t)b * n1, p->M2, p->k2, tmp);
    }
}

static void nuss2_inv_u128_to_u64(u64 *restrict out, u128 *restrict leaves, PlanNuss2 *p) {
    u128 *lvl1 = (u128 *)p->buf_lvl1;
    u128 *out128 = (u128 *)p->buf_in;
    u128 *tmp = (u128 *)p->buf_tmp;
    const int n1 = 2 * p->k1;
    const int stride2 = p->M2 * p->leaf_n;
    for (int b = 0; b < p->M1; b++) {
        nuss2_level_inv_u128(lvl1 + (size_t)b * n1, leaves + (size_t)b * stride2, p->M2, p->k2, p->b2, tmp);
    }
    nuss2_level_inv_u128(out128, lvl1, p->M1, p->k1, p->b1, tmp);
    for (int i = 0; i < p->N; i++) out[i] = (u64)out128[i];
}

typedef struct {
    int num_leaves;
    int leaf_n;
    int eval_stride; /* 27 for leaf_n==8, 81 for leaf_n==16 */
    u128 *b_evals;   /* Pre-evaluated flat Karatsuba scalars of B! */
} CachedBNuss2_u64;

static void cache_b_nuss2_u64(CachedBNuss2_u64 *cb, const u64 *b, PlanNuss2 *p) {
    cb->num_leaves = p->num_leaves;
    cb->leaf_n = p->leaf_n;
    cb->eval_stride = (p->leaf_n == 8) ? 27 : 81;
    u128 *bl = (u128 *)p->buf_b_leaves;
    nuss2_fwd_u64_to_u128(bl, b, p);
    cb->b_evals = (u128 *)xalloc64((size_t)p->num_leaves * (size_t)cb->eval_stride * sizeof(u128) + 64);
    for (int i = 0; i < p->num_leaves; i++) {
        if (p->leaf_n == 8) eval8_u128(cb->b_evals + (size_t)i * 27, bl + (size_t)i * 8);
        else                eval16_u128(cb->b_evals + (size_t)i * 81, bl + (size_t)i * 16);
    }
}
static void cache_b_nuss2_free_u64(CachedBNuss2_u64 *cb) { free(cb->b_evals); }

static void mul_nuss2_u64(u64 *c, const u64 *a, const u64 *b, PlanNuss2 *p) {
    u128 *al = (u128 *)p->buf_a_leaves;
    u128 *bl = (u128 *)p->buf_b_leaves;
    nuss2_fwd_u64_to_u128(al, a, p);
    nuss2_fwd_u64_to_u128(bl, b, p);
    const int ln = p->leaf_n;
    for (int i = 0; i < p->num_leaves; i++) {
        u128 *ai = al + (size_t)i * ln;
        const u128 *bi = bl + (size_t)i * ln;
        u128 res[16];
        if (ln == 8) negmul8_u128(res, ai, bi);
        else         negmul16_u128(res, ai, bi);
        memcpy(ai, res, (size_t)ln * sizeof(u128));
    }
    nuss2_inv_u128_to_u64(c, al, p);
}

static void mul_nuss2_u64_cached(u64 *c, const u64 *a, const CachedBNuss2_u64 *cb, PlanNuss2 *p) {
    u128 *al = (u128 *)p->buf_a_leaves;
    u128 *cl = (u128 *)p->buf_b_leaves;
    nuss2_fwd_u64_to_u128(al, a, p);
    const int ln = p->leaf_n;
    if (ln == 8) {
        for (int i = 0; i < p->num_leaves; i++) {
            u128 ea[27], ep[27];
            eval8_u128(ea, al + (size_t)i * 8);
            const u128 *eb = cb->b_evals + (size_t)i * 27;
            for (int k = 0; k < 27; k++) ep[k] = ea[k] * eb[k];
            interp8_u128(cl + (size_t)i * 8, ep);
        }
    } else {
        for (int i = 0; i < p->num_leaves; i++) {
            u128 ea[81], ep[81];
            eval16_u128(ea, al + (size_t)i * 16);
            const u128 *eb = cb->b_evals + (size_t)i * 81;
            for (int k = 0; k < 81; k++) ep[k] = ea[k] * eb[k];
            interp16_u128(cl + (size_t)i * 16, ep);
        }
    }
    nuss2_inv_u128_to_u64(c, cl, p);
}

/* TFHE 64x16 Gadget Fast Path for 2-Adic Nussbaumer: forward transform of A runs in u64! */
static void nuss2_fwd_i64_to_i64(i64 *restrict leaves, const i64 *restrict in, PlanNuss2 *p64) {
    u64 *lvl1 = (u64 *)p64->buf_lvl1;
    u64 *tmp  = (u64 *)p64->buf_tmp;
    nuss2_level_fwd_u64(lvl1, (const u64 *)in, p64->M1, p64->k1, tmp);
    const int n1 = 2 * p64->k1;
    const int stride2 = p64->M2 * p64->leaf_n;
    for (int b = 0; b < p64->M1; b++) {
        nuss2_level_fwd_u64((u64 *)leaves + (size_t)b * stride2, lvl1 + (size_t)b * n1, p64->M2, p64->k2, tmp);
    }
}

static void mul_nuss2_u64_gadget_cached(u64 *c, const i64 *a_small, const CachedBNuss2_u64 *cb, PlanNuss2 *p128, PlanNuss2 *p64) {
    i64 *al64 = (i64 *)p64->buf_a_leaves;
    nuss2_fwd_i64_to_i64(al64, a_small, p64);
    u128 *cl = (u128 *)p128->buf_a_leaves;
    const int ln = p128->leaf_n;
    if (ln == 8) {
        for (int i = 0; i < p128->num_leaves; i++) {
            u64 ea64[27]; u128 ep[27];
            eval8_u64(ea64, (const u64 *)(al64 + (size_t)i * 8));
            const u128 *eb = cb->b_evals + (size_t)i * 27;
            for (int k = 0; k < 27; k++) ep[k] = (u128)(i128)(i64)ea64[k] * eb[k];
            interp8_u128(cl + (size_t)i * 8, ep);
        }
    } else {
        for (int i = 0; i < p128->num_leaves; i++) {
            u64 ea64[81]; u128 ep[81];
            eval16_u64(ea64, (const u64 *)(al64 + (size_t)i * 16));
            const u128 *eb = cb->b_evals + (size_t)i * 81;
            for (int k = 0; k < 81; k++) ep[k] = (u128)(i128)(i64)ea64[k] * eb[k];
            interp16_u128(cl + (size_t)i * 16, ep);
        }
    }
    nuss2_inv_u128_to_u64(c, cl, p128);
}

/* --- Z_{2^128} (working in u192) --- */
static void nuss2_fwd_u128_to_u192(u192 *restrict leaves, const u128 *restrict in, PlanNuss2 *p) {
    u192 *in192 = (u192 *)p->buf_in;
    u192 *lvl1  = (u192 *)p->buf_lvl1;
    u192 *tmp   = (u192 *)p->buf_tmp;
    for (int i = 0; i < p->N; i++) in192[i] = u192_from_u128(in[i]);
    nuss2_level_fwd_u192(lvl1, in192, p->M1, p->k1, tmp);
    const int n1 = 2 * p->k1;
    const int stride2 = p->M2 * p->leaf_n;
    for (int b = 0; b < p->M1; b++) {
        nuss2_level_fwd_u192(leaves + (size_t)b * stride2, lvl1 + (size_t)b * n1, p->M2, p->k2, tmp);
    }
}

static void nuss2_inv_u192_to_u128(u128 *restrict out, u192 *restrict leaves, PlanNuss2 *p) {
    u192 *lvl1 = (u192 *)p->buf_lvl1;
    u192 *out192 = (u192 *)p->buf_in;
    u192 *tmp = (u192 *)p->buf_tmp;
    const int n1 = 2 * p->k1;
    const int stride2 = p->M2 * p->leaf_n;
    for (int b = 0; b < p->M1; b++) {
        nuss2_level_inv_u192(lvl1 + (size_t)b * n1, leaves + (size_t)b * stride2, p->M2, p->k2, p->b2, tmp);
    }
    nuss2_level_inv_u192(out192, lvl1, p->M1, p->k1, p->b1, tmp);
    for (int i = 0; i < p->N; i++) {
        out[i] = ((u128)out192[i].mid << 64) | (u128)out192[i].lo;
    }
}

typedef struct {
    int num_leaves;
    int leaf_n;
    int eval_stride;
    u192 *b_evals;
} CachedBNuss2_u128;

static void cache_b_nuss2_u128(CachedBNuss2_u128 *cb, const u128 *b, PlanNuss2 *p) {
    cb->num_leaves = p->num_leaves;
    cb->leaf_n = p->leaf_n;
    cb->eval_stride = (p->leaf_n == 8) ? 27 : 81;
    u192 *bl = (u192 *)p->buf_b_leaves;
    nuss2_fwd_u128_to_u192(bl, b, p);
    cb->b_evals = (u192 *)xalloc64((size_t)p->num_leaves * (size_t)cb->eval_stride * sizeof(u192) + 64);
    for (int i = 0; i < p->num_leaves; i++) {
        if (p->leaf_n == 8) eval8_u192(cb->b_evals + (size_t)i * 27, bl + (size_t)i * 8);
        else                eval16_u192(cb->b_evals + (size_t)i * 81, bl + (size_t)i * 16);
    }
}
static void cache_b_nuss2_free_u128(CachedBNuss2_u128 *cb) { free(cb->b_evals); }

static void mul_nuss2_u128(u128 *c, const u128 *a, const u128 *b, PlanNuss2 *p) {
    u192 *al = (u192 *)p->buf_a_leaves;
    u192 *bl = (u192 *)p->buf_b_leaves;
    nuss2_fwd_u128_to_u192(al, a, p);
    nuss2_fwd_u128_to_u192(bl, b, p);
    const int ln = p->leaf_n;
    for (int i = 0; i < p->num_leaves; i++) {
        u192 *ai = al + (size_t)i * ln;
        const u192 *bi = bl + (size_t)i * ln;
        u192 res[16];
        if (ln == 8) negmul8_u192(res, ai, bi);
        else         negmul16_u192(res, ai, bi);
        memcpy(ai, res, (size_t)ln * sizeof(u192));
    }
    nuss2_inv_u192_to_u128(c, al, p);
}

static void mul_nuss2_u128_cached(u128 *c, const u128 *a, const CachedBNuss2_u128 *cb, PlanNuss2 *p) {
    u192 *al = (u192 *)p->buf_a_leaves;
    u192 *cl = (u192 *)p->buf_b_leaves;
    nuss2_fwd_u128_to_u192(al, a, p);
    const int ln = p->leaf_n;
    if (ln == 8) {
        for (int i = 0; i < p->num_leaves; i++) {
            u192 ea[27], ep[27];
            eval8_u192(ea, al + (size_t)i * 8);
            const u192 *eb = cb->b_evals + (size_t)i * 27;
            for (int k = 0; k < 27; k++) ep[k] = u192_mul(ea[k], eb[k]);
            interp8_u192(cl + (size_t)i * 8, ep);
        }
    } else {
        for (int i = 0; i < p->num_leaves; i++) {
            u192 ea[81], ep[81];
            eval16_u192(ea, al + (size_t)i * 16);
            const u192 *eb = cb->b_evals + (size_t)i * 81;
            for (int k = 0; k < 81; k++) ep[k] = u192_mul(ea[k], eb[k]);
            interp16_u192(cl + (size_t)i * 16, ep);
        }
    }
    nuss2_inv_u192_to_u128(c, cl, p);
}

/* TFHE-128 128x32 Gadget Fast Path for 2-Adic Nussbaumer: forward of A in i64, flat leaf mul u192 * i64! */
static void mul_nuss2_u128_gadget_cached(u128 *c, const i64 *a_small, const CachedBNuss2_u128 *cb, PlanNuss2 *p192, PlanNuss2 *p64) {
    i64 *al64 = (i64 *)p64->buf_a_leaves;
    nuss2_fwd_i64_to_i64(al64, a_small, p64);
    u192 *cl = (u192 *)p192->buf_a_leaves;
    const int ln = p192->leaf_n;
    if (ln == 8) {
        for (int i = 0; i < p192->num_leaves; i++) {
            u64 ea64[27]; u192 ep[27];
            eval8_u64(ea64, (const u64 *)(al64 + (size_t)i * 8));
            const u192 *eb = cb->b_evals + (size_t)i * 27;
            for (int k = 0; k < 27; k++) ep[k] = u192_mul_i64(eb[k], (i64)ea64[k]);
            interp8_u192(cl + (size_t)i * 8, ep);
        }
    } else {
        for (int i = 0; i < p192->num_leaves; i++) {
            u64 ea64[81]; u192 ep[81];
            eval16_u64(ea64, (const u64 *)(al64 + (size_t)i * 16));
            const u192 *eb = cb->b_evals + (size_t)i * 81;
            for (int k = 0; k < 81; k++) ep[k] = u192_mul_i64(eb[k], (i64)ea64[k]);
            interp16_u192(cl + (size_t)i * 16, ep);
        }
    }
    nuss2_inv_u192_to_u128(c, cl, p192);
}

#endif /* PM1_ALGO_2ADIC_NUSSBAUMER_H */
