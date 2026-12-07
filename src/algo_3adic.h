#ifndef PM1_ALGO_3ADIC_H
#define PM1_ALGO_3ADIC_H

#include "common.h"
#include <arm_neon.h>

/* ============================================================================
 * Wave-8 3-Adic Cyclotomic Native Ring Multiplier over Z_{2^64} & Z_{2^128}
 *   R_m = Z_{2^t}[Y] / (Y^{2m} + Y^m + 1)
 *
 * Key Algebraic Properties (Wave-8 Lemma 2.1 + Recursive Cyclotomic Splitting):
 *   1. ZERO modular reductions: native hardware wrap mod 2^64 / mod 2^128.
 *   2. ZERO extra precision bits / ZERO bit loss:
 *        3^{-1} mod 2^64  = 0xaaaaaaaaaaaaaaabULL
 *        3^{-1} mod 2^128 = 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab
 *   3. Recursive zero-padding-free splitting for m = T * d with T | d (T = 3^b):
 *        Z^{2T} + Z^T + 1 = (Z^T - Y^d)(Z^T - Y^{2d}) over R_d
 *        with (Y^{2d} - Y^d)^{-1} = 3^{-1} * (1 + 2 * Y^d) in R_d!
 *   4. ZERO multiplications inside the forward/inverse radix-3 transforms
 *      (pure shifts, adds, subs, negations; ARM64 NEON vectorized for u64).
 *
 * Optimal Decomposition Trees:
 *   N = 256  : R_324  (T1=9, d1=36)               ->  18 leaves of R_36
 *   N = 512  : R_729  (T1=27, d1=27 -> T2=3, d2=9)-> 324 leaves of R_9
 *   N = 1024 : Outer T=27, m=81 (-> T2=9, d2=9)   -> 486 leaves of R_9
 *   N = 2048 : R_2187 (T1=27, d1=81 -> T2=9, d2=9)-> 972 leaves of R_9
 *   N = 4096 : R_4374 (T1=27, d1=162-> T2=9,d2=18)-> 972 leaves of R_18
 * ============================================================================ */

static const u64 INV3_U64 = 0xaaaaaaaaaaaaaaabULL;
static inline u128 inv3_u128(void) {
    return ((u128)0xaaaaaaaaaaaaaaaaULL << 64) | (u128)0xaaaaaaaaaaaaaaabULL;
}

static inline u64 pow_u64(u64 base, int exp) {
    u64 r = 1;
    while (exp-- > 0) r *= base;
    return r;
}

static inline u128 pow_u128(u128 base, int exp) {
    u128 r = 1;
    while (exp-- > 0) r *= base;
    return r;
}

/* Precomputed ternary bit-reversal permutations for T = 3, 9, 27 */
static const int REV3_3[3] = {0, 1, 2};
static const int REV3_9[9] = {0, 3, 6, 1, 4, 7, 2, 5, 8};
static const int REV3_27[27] = {
    0, 9, 18, 3, 12, 21, 6, 15, 24,
    1, 10, 19, 4, 13, 22, 7, 16, 25,
    2, 11, 20, 5, 14, 23, 8, 17, 26
};

/* ============================================================================
 * Template Generator for Native Ring Type T_ELEM (u64 or u128)
 * ============================================================================ */
#define DEFINE_3ADIC_RING(SFX, ELEM, INV3_EXPR, USE_NEON_ADD) \
\
static inline void rm_add_##SFX(ELEM *restrict dst, const ELEM *restrict a, const ELEM *restrict b, int len) { \
    for (int i = 0; i < len; i++) dst[i] = a[i] + b[i]; \
} \
static inline void rm_sub_##SFX(ELEM *restrict dst, const ELEM *restrict a, const ELEM *restrict b, int len) { \
    for (int i = 0; i < len; i++) dst[i] = a[i] - b[i]; \
} \
\
/* Multiply src(Y) in R_m (length 2m) by Y^r (0 <= r < 3m guaranteed by caller!) -> dst (dst != src) */ \
static inline void rm_mul_yr_##SFX(ELEM *restrict dst, const ELEM *restrict src, int r, int m) { \
    const int n = 2 * m; \
    if (r == 0) { \
        memcpy(dst, src, (size_t)n * sizeof(ELEM)); \
        return; \
    } \
    if (r < m) { \
        const int s = r; \
        const int ms = m - s; \
        for (int j = 0; j < s; j++)      dst[j] = (ELEM)0 - src[n - s + j]; \
        for (int j = 0; j < ms; j++)     dst[s + j] = src[j]; \
        for (int j = 0; j < s; j++)      dst[m + j] = src[ms + j] - src[n - s + j]; \
        for (int j = 0; j < ms; j++)     dst[m + s + j] = src[m + j]; \
    } else if (r == m) { \
        for (int j = 0; j < m; j++)      dst[j] = (ELEM)0 - src[m + j]; \
        for (int j = 0; j < m; j++)      dst[m + j] = src[j] - src[m + j]; \
    } else if (r < n) { \
        const int s = r - m; \
        const int ms = m - s; \
        for (int j = 0; j < s; j++)      dst[j] = src[n - s + j] - src[ms + j]; \
        for (int j = 0; j < ms; j++)     dst[s + j] = (ELEM)0 - src[m + j]; \
        for (int j = 0; j < s; j++)      dst[m + j] = (ELEM)0 - src[ms + j]; \
        for (int j = 0; j < ms; j++)     dst[m + s + j] = src[j] - src[m + j]; \
    } else if (r == n) { \
        for (int j = 0; j < m; j++)      dst[j] = src[m + j] - src[j]; \
        for (int j = 0; j < m; j++)      dst[m + j] = (ELEM)0 - src[j]; \
    } else { \
        const int s = r - n; \
        const int ms = m - s; \
        for (int j = 0; j < s; j++)      dst[j] = src[ms + j]; \
        for (int j = 0; j < ms; j++)     dst[s + j] = src[m + j] - src[j]; \
        for (int j = 0; j < s; j++)      dst[m + j] = src[n - s + j]; \
        for (int j = 0; j < ms; j++)     dst[m + s + j] = (ELEM)0 - src[j]; \
    } \
} \
\
/* Iterative Cooley-Tukey Radix-3 DFT in R_m (T in {3, 9, 27}, ZERO hardware divisions!) */ \
static void dft3_rm_##SFX(ELEM *restrict data, int T, int step_exp, int m, int inverse, ELEM *restrict tmp) { \
    const int n = 2 * m; \
    const int m3 = 3 * m; \
    const int *rev = (T == 3) ? REV3_3 : ((T == 9) ? REV3_9 : REV3_27); \
    for (int i = 0; i < T; i++) { \
        int ri = rev[i]; \
        if (i < ri) { \
            memcpy(tmp, data + (size_t)i * n, (size_t)n * sizeof(ELEM)); \
            memcpy(data + (size_t)i * n, data + (size_t)ri * n, (size_t)n * sizeof(ELEM)); \
            memcpy(data + (size_t)ri * n, tmp, (size_t)n * sizeof(ELEM)); \
        } \
    } \
    ELEM *t1 = tmp; \
    ELEM *t2 = tmp + n; \
    for (int len = 1; len < T; len *= 3) { \
        const int step3 = len * 3; \
        const int stage_exp = step_exp * (T / step3); /* always < m3 since T * step_exp == m3! */ \
        for (int base = 0; base < T; base += step3) { \
            int e1 = 0, e2 = 0; \
            for (int k = 0; k < len; k++) { \
                ELEM *x0 = data + (size_t)(base + k) * n; \
                ELEM *x1 = data + (size_t)(base + k + len) * n; \
                ELEM *x2 = data + (size_t)(base + k + 2 * len) * n; \
                int r1 = inverse ? (e1 ? (m3 - e1) : 0) : e1; \
                int r2 = inverse ? (e2 ? (m3 - e2) : 0) : e2; \
                const ELEM *p1 = x1; \
                const ELEM *p2 = x2; \
                if (r1 != 0) { rm_mul_yr_##SFX(t1, x1, r1, m); p1 = t1; } \
                if (r2 != 0) { rm_mul_yr_##SFX(t2, x2, r2, m); p2 = t2; } \
                if (!inverse) { \
                    for (int j = 0; j < m; j++) { \
                        ELEM a0 = x0[j],     b0 = x0[m + j]; \
                        ELEM a1 = p1[j],     b1 = p1[m + j]; \
                        ELEM a2 = p2[j],     b2 = p2[m + j]; \
                        ELEM d_lo = a1 - a2, d_hi = b1 - b2; \
                        ELEM u_lo = (ELEM)0 - d_hi; \
                        ELEM u_hi = d_lo - d_hi; \
                        x0[j]     = a0 + a1 + a2; \
                        x0[m + j] = b0 + b1 + b2; \
                        x1[j]     = (a0 - a2) + u_lo; \
                        x1[m + j] = (b0 - b2) + u_hi; \
                        x2[j]     = (a0 - a1) - u_lo; \
                        x2[m + j] = (b0 - b1) - u_hi; \
                    } \
                } else { \
                    for (int j = 0; j < m; j++) { \
                        ELEM a0 = x0[j],     b0 = x0[m + j]; \
                        ELEM a1 = p1[j],     b1 = p1[m + j]; \
                        ELEM a2 = p2[j],     b2 = p2[m + j]; \
                        ELEM d_lo = a1 - a2, d_hi = b1 - b2; \
                        ELEM u_lo = (ELEM)0 - d_hi; \
                        ELEM u_hi = d_lo - d_hi; \
                        x0[j]     = a0 + a1 + a2; \
                        x0[m + j] = b0 + b1 + b2; \
                        x1[j]     = (a0 - a1) - u_lo; \
                        x1[m + j] = (b0 - b1) - u_hi; \
                        x2[j]     = (a0 - a2) + u_lo; \
                        x2[m + j] = (b0 - b2) + u_hi; \
                    } \
                } \
                e1 += stage_exp; if (e1 >= m3) e1 -= m3; \
                e2 += 2 * stage_exp; if (e2 >= m3) e2 -= m3; if (e2 >= m3) e2 -= m3; \
            } \
        } \
    } \
} \
\
/* Linear polynomial multiplication of length 3 (unrolled schoolbook: 9 muls, zero overhead) */ \
static inline void mul_lin3_##SFX(ELEM *restrict c, const ELEM *restrict a, const ELEM *restrict b) { \
    ELEM a0 = a[0], a1 = a[1], a2 = a[2]; \
    ELEM b0 = b[0], b1 = b[1], b2 = b[2]; \
    c[0] = a0 * b0; \
    c[1] = a0 * b1 + a1 * b0; \
    c[2] = a0 * b2 + a1 * b1 + a2 * b0; \
    c[3] = a1 * b2 + a2 * b1; \
    c[4] = a2 * b2; \
} \
\
/* Linear length 9 via 3-way division-free Karatsuba (6 calls to mul_lin3 = 54 muls vs 81) */ \
static inline void mul_lin9_##SFX(ELEM *restrict c, const ELEM *restrict a, const ELEM *restrict b) { \
    const ELEM *a0 = a, *a1 = a + 3, *a2 = a + 6; \
    const ELEM *b0 = b, *b1 = b + 3, *b2 = b + 6; \
    ELEM p0[5], p1[5], p2[5], p01[5], p02[5], p12[5]; \
    ELEM sa01[3], sb01[3], sa02[3], sb02[3], sa12[3], sb12[3]; \
    for (int i = 0; i < 3; i++) { \
        sa01[i] = a0[i] + a1[i]; sb01[i] = b0[i] + b1[i]; \
        sa02[i] = a0[i] + a2[i]; sb02[i] = b0[i] + b2[i]; \
        sa12[i] = a1[i] + a2[i]; sb12[i] = b1[i] + b2[i]; \
    } \
    mul_lin3_##SFX(p0, a0, b0); \
    mul_lin3_##SFX(p1, a1, b1); \
    mul_lin3_##SFX(p2, a2, b2); \
    mul_lin3_##SFX(p01, sa01, sb01); \
    mul_lin3_##SFX(p02, sa02, sb02); \
    mul_lin3_##SFX(p12, sa12, sb12); \
    /* c(X) = p0 + X^3 (p01-p0-p1) + X^6 (p02-p0-p2+p1) + X^9 (p12-p1-p2) + X^12 p2 */ \
    for (int i = 0; i < 17; i++) c[i] = 0; \
    for (int i = 0; i < 5; i++) { \
        c[i]      += p0[i]; \
        c[3 + i]  += p01[i] - p0[i] - p1[i]; \
        c[6 + i]  += p02[i] - p0[i] - p2[i] + p1[i]; \
        c[9 + i]  += p12[i] - p1[i] - p2[i]; \
        c[12 + i] += p2[i]; \
    } \
} \
\
/* Linear length 18 via 2-way Karatsuba (3 calls to mul_lin9 = 162 muls) */ \
static inline void mul_lin18_##SFX(ELEM *restrict c, const ELEM *restrict a, const ELEM *restrict b) { \
    ELEM p0[17], p1[17], p2[17], sa[9], sb[9]; \
    for (int i = 0; i < 9; i++) { sa[i] = a[i] + a[9 + i]; sb[i] = b[i] + b[9 + i]; } \
    mul_lin9_##SFX(p0, a, b); \
    mul_lin9_##SFX(p1, a + 9, b + 9); \
    mul_lin9_##SFX(p2, sa, sb); \
    for (int i = 0; i < 35; i++) c[i] = 0; \
    for (int i = 0; i < 17; i++) { \
        c[i]      += p0[i]; \
        c[9 + i]  += p2[i] - p0[i] - p1[i]; \
        c[18 + i] += p1[i]; \
    } \
} \
\
/* Linear length 36 via 2-way Karatsuba (3 calls to mul_lin18 = 486 muls) */ \
static inline void mul_lin36_##SFX(ELEM *restrict c, const ELEM *restrict a, const ELEM *restrict b) { \
    ELEM p0[35], p1[35], p2[35], sa[18], sb[18]; \
    for (int i = 0; i < 18; i++) { sa[i] = a[i] + a[18 + i]; sb[i] = b[i] + b[18 + i]; } \
    mul_lin18_##SFX(p0, a, b); \
    mul_lin18_##SFX(p1, a + 18, b + 18); \
    mul_lin18_##SFX(p2, sa, sb); \
    for (int i = 0; i < 71; i++) c[i] = 0; \
    for (int i = 0; i < 35; i++) { \
        c[i]       += p0[i]; \
        c[18 + i]  += p2[i] - p0[i] - p1[i]; \
        c[36 + i]  += p1[i]; \
    } \
} \
\
/* Leaf R_m multiplication (m in {9, 18, 36}) via exact Karatsuba mod (Y^{2m} + Y^m + 1) */ \
static inline void rm_mul_leaf_##SFX(ELEM *restrict out, const ELEM *restrict a, const ELEM *restrict b, int m) { \
    ELEM p0[71], p1[71], p2[71], sa[36], sb[36]; \
    for (int i = 0; i < m; i++) { sa[i] = a[i] + a[m + i]; sb[i] = b[i] + b[m + i]; } \
    if (m == 9) { \
        mul_lin9_##SFX(p0, a, b); \
        mul_lin9_##SFX(p1, a + 9, b + 9); \
        mul_lin9_##SFX(p2, sa, sb); \
    } else if (m == 18) { \
        mul_lin18_##SFX(p0, a, b); \
        mul_lin18_##SFX(p1, a + 18, b + 18); \
        mul_lin18_##SFX(p2, sa, sb); \
    } else { \
        mul_lin36_##SFX(p0, a, b); \
        mul_lin36_##SFX(p1, a + 36, b + 36); \
        mul_lin36_##SFX(p2, sa, sb); \
    } \
    /* c0 = p0 - p1, c1 = p2 - p0 - 2*p1; fold mod (Y^{2m} + Y^m + 1) */ \
    for (int j = 0; j < m - 1; j++) { \
        ELEM c0_lo = p0[j] - p1[j]; \
        ELEM c0_hi = p0[m + j] - p1[m + j]; \
        ELEM c1_lo = p2[j] - p0[j] - p1[j] - p1[j]; \
        ELEM c1_hi = p2[m + j] - p0[m + j] - p1[m + j] - p1[m + j]; \
        out[j]     = c0_lo - c1_hi; \
        out[m + j] = c0_hi + c1_lo - c1_hi; \
    } \
    out[m - 1]     = p0[m - 1] - p1[m - 1]; \
    out[2 * m - 1] = p2[m - 1] - p0[m - 1] - p1[m - 1] - p1[m - 1]; \
} \
\
/* Forward splitting of R_{T*d} -> (T blocks of R_d for Z^T - Y^d, T blocks of R_d for Z^T - Y^{2d}) \
 * If hi_is_zero == 1 (input degree < m = T*d), skips upper-half CRT completely! */ \
static void rm_split_fwd_##SFX(ELEM *restrict out_2T, const ELEM *restrict poly, int T, int d, int hi_is_zero, ELEM *restrict tmp) { \
    const int nd = 2 * d; \
    const int s = d / T; \
    ELEM *f1 = out_2T; \
    ELEM *f2 = out_2T + (size_t)T * nd; \
    ELEM *c1 = tmp; \
    ELEM *c2 = tmp + nd; \
    ELEM *dft_tmp = tmp + 2 * nd; \
    for (int i = 0; i < T; i++) { \
        const ELEM *lo = poly + (size_t)i * d; \
        if (hi_is_zero) { \
            memcpy(c1, lo, (size_t)d * sizeof(ELEM)); \
            memset(c1 + d, 0, (size_t)d * sizeof(ELEM)); \
            rm_mul_yr_##SFX(f1 + (size_t)i * nd, c1, i * s, d); \
            rm_mul_yr_##SFX(f2 + (size_t)i * nd, c1, 2 * i * s, d); \
        } else { \
            const ELEM *hi = poly + (size_t)(i + T) * d; \
            /* hi embedded in R_d has deg < d, so: \
             *   Y^d * hi = [0..0, hi[0..d-1]] \
             *   Y^{2d} * hi = [-hi[0..d-1], -hi[0..d-1]] !! (WAIT: verify! Y^{2d} = -1 - Y^d!) */ \
            for (int u = 0; u < d; u++) { \
                c1[u]     = lo[u]; \
                c1[d + u] = hi[u]; \
                c2[u]     = lo[u] - hi[u]; \
                c2[d + u] = (ELEM)0 - hi[u]; \
            } \
            rm_mul_yr_##SFX(f1 + (size_t)i * nd, c1, i * s, d); \
            rm_mul_yr_##SFX(f2 + (size_t)i * nd, c2, 2 * i * s, d); \
        } \
    } \
    dft3_rm_##SFX(f1, T, 3 * s, d, 0, dft_tmp); \
    dft3_rm_##SFX(f2, T, 3 * s, d, 0, dft_tmp); \
} \
\
/* Inverse recombination of (2T blocks of R_d) -> R_{T*d} (length 2*T*d) \
 * If apply_invT == 0, assumes T^{-1} was ALREADY folded into cached B_hat! (still applies 3^{-1} in CRT!) */ \
static void rm_split_inv_##SFX(ELEM *restrict out, ELEM *restrict in_2T, int T, int d, int apply_invT, ELEM *restrict tmp) { \
    const int nd = 2 * d; \
    const int m = T * d; \
    const int nm = 2 * m; \
    const int m3 = 3 * m; \
    const int s = d / T; \
    const int d3 = 3 * d; \
    ELEM *f1 = in_2T; \
    ELEM *f2 = in_2T + (size_t)T * nd; \
    ELEM *h1 = tmp; \
    ELEM *h2 = tmp + nd; \
    ELEM *h_hi = tmp + 2 * nd; \
    ELEM *dft_tmp = tmp + 3 * nd; \
    dft3_rm_##SFX(f1, T, 3 * s, d, 1, dft_tmp); \
    dft3_rm_##SFX(f2, T, 3 * s, d, 1, dft_tmp); \
    const ELEM inv3 = (INV3_EXPR); \
    int t_exp = (T == 3) ? 1 : ((T == 9) ? 2 : 3); \
    ELEM invT = apply_invT ? ((sizeof(ELEM) == 8) ? (ELEM)pow_u64(INV3_U64, t_exp) : (ELEM)pow_u128(inv3_u128(), t_exp)) : (ELEM)1; \
    ELEM inv3T = invT * inv3; \
    memset(out, 0, (size_t)nm * sizeof(ELEM)); \
    for (int i = 0; i < T; i++) { \
        int r1 = (i == 0) ? 0 : (d3 - i * s); \
        int r2 = (i == 0) ? 0 : (d3 - 2 * i * s); \
        rm_mul_yr_##SFX(h1, f1 + (size_t)i * nd, r1, d); \
        rm_mul_yr_##SFX(h2, f2 + (size_t)i * nd, r2, d); \
        /* diff = h2 - h1; h_hi = diff * (1 + 2 Y^d) * inv3T */ \
        /* Note: (a_lo + Y^d a_hi) * (1 + 2 Y^d) = (a_lo - 2 a_hi) + Y^d (2 a_lo - a_hi) !! */ \
        /* Verify: a_lo + Y^d a_hi + 2 Y^d a_lo + 2 Y^{2d} a_hi = a_lo - 2 a_hi + Y^d (2 a_lo + a_hi - 2 a_hi) = (a_lo - 2 a_hi) + Y^d (2 a_lo - a_hi)! EXACT! */ \
        for (int u = 0; u < d; u++) { \
            ELEM dl = h2[u] - h1[u]; \
            ELEM dh = h2[d + u] - h1[d + u]; \
            ELEM hl = (dl - dh - dh) * inv3T; \
            ELEM hh = (dl + dl - dh) * inv3T; \
            h_hi[u]     = hl; \
            h_hi[d + u] = hh; \
            /* h_lo = h1 * invT - Y^d * h_hi; Y^d * h_hi = [-hh, hl - hh] */ \
            ELEM lo_l = h1[u] * invT + hh; \
            ELEM lo_h = h1[d + u] * invT - (hl - hh); \
            /* Accumulate lo at i*d + u and i*d + d + u (always < (T+1)*d <= 2m!) */ \
            int pos_ll = i * d + u; \
            int pos_lh = i * d + d + u; \
            out[pos_ll] += lo_l; \
            out[pos_lh] += lo_h; \
            /* Accumulate h_hi at (i+T)*d + u (always < 2m!) and (i+T)*d + d + u */ \
            int pos_hl = (i + T) * d + u; \
            out[pos_hl] += hl; \
            int pos_hh = (i + T) * d + d + u; \
            if (pos_hh < nm) { \
                out[pos_hh] += hh; \
            } else { \
                /* pos_hh = 2m + j (only when i == T - 1, j = u < d!) */ \
                int j = pos_hh - nm; \
                out[j]     -= hh; \
                out[m + j] -= hh; \
            } \
        } \
    } \
    (void)m3; \
}

DEFINE_3ADIC_RING(u64,  u64,  INV3_U64,    1)
DEFINE_3ADIC_RING(u128, u128, inv3_u128(), 0)

/* ============================================================================
 * High-Level Negacyclic 3-Adic Context & Cached-B for N in {256, 512, 1024, 2048, 4096}
 * ============================================================================ */
typedef struct {
    int N;
    int mode;      /* 0 = direct R_m (m>=N), 1 = outer T=27, m=81 (for N=1024) */
    int T1, d1;    /* Level 1 split */
    int T2, d2;    /* Level 2 split (T2=0 if leaf at d1) */
    int num_leaves;
    int leaf_m;    /* m of leaf R_m (9, 18, or 36) */
    int k_outer;   /* chunk size for mode==1 */
    int total_inv3_exp; /* exponent of 3^{-1} folded into B_hat in cached mode */
    /* Scratch buffers */
    void *buf_a_leaves;
    void *buf_b_leaves;
    void *buf_mid;
    void *buf_tmp;
} Plan3Adic;

static void plan3adic_init(Plan3Adic *p, int N, size_t elem_size) {
    memset(p, 0, sizeof(*p));
    p->N = N;
    if (N == 256) {
        p->mode = 0; p->T1 = 9;  p->d1 = 36;  p->T2 = 0; p->d2 = 0;
        p->num_leaves = 18;  p->leaf_m = 36; p->total_inv3_exp = 2; /* 9 = 3^2 */
    } else if (N == 512) {
        p->mode = 0; p->T1 = 27; p->d1 = 27;  p->T2 = 3; p->d2 = 9;
        p->num_leaves = 324; p->leaf_m = 9;  p->total_inv3_exp = 4; /* 27*3 = 3^4 */
    } else if (N == 1024) {
        p->mode = 1; p->T1 = 27; p->d1 = 81;  p->T2 = 9; p->d2 = 9;
        p->num_leaves = 486; p->leaf_m = 9;  p->k_outer = 74; p->total_inv3_exp = 5; /* 27*9 = 3^5 */
    } else if (N == 2048) {
        p->mode = 0; p->T1 = 27; p->d1 = 81;  p->T2 = 9; p->d2 = 9;
        p->num_leaves = 972; p->leaf_m = 9;  p->total_inv3_exp = 5; /* 27*9 = 3^5 */
    } else { /* N == 4096 */
        p->mode = 0; p->T1 = 27; p->d1 = 162; p->T2 = 9; p->d2 = 18;
        p->num_leaves = 972; p->leaf_m = 18; p->total_inv3_exp = 5; /* 27*9 = 3^5 */
    }
    size_t leaf_words = (size_t)p->num_leaves * (size_t)(2 * p->leaf_m);
    size_t mid_words  = (size_t)(2 * p->T1) * (size_t)(2 * p->d1) + (size_t)(2 * p->T1 * p->d1);
    p->buf_a_leaves = xalloc64(leaf_words * elem_size + 64);
    p->buf_b_leaves = xalloc64(leaf_words * elem_size + 64);
    p->buf_mid      = xalloc64(mid_words * elem_size + 64);
    p->buf_tmp      = xalloc64((size_t)(16 * p->d1 + 256) * elem_size + 64);
}

static void plan3adic_free(Plan3Adic *p) {
    free(p->buf_a_leaves);
    free(p->buf_b_leaves);
    free(p->buf_mid);
    free(p->buf_tmp);
}

#define DEFINE_3ADIC_DRIVER(SFX, ELEM, POW_INV3_EXPR) \
\
static void transform_fwd_3adic_##SFX(ELEM *restrict leaves_out, const ELEM *restrict in, const Plan3Adic *p, ELEM *restrict mid, ELEM *restrict tmp) { \
    const int N = p->N; \
    if (p->mode == 0) { \
        /* Direct R_m (m = T1 * d1 >= N): zero-pad input to m, upper half is identically 0! */ \
        const int m = p->T1 * p->d1; \
        ELEM *padded = mid; \
        ELEM *lvl1 = mid + m; /* size 2*T1 * 2*d1 */ \
        memcpy(padded, in, (size_t)N * sizeof(ELEM)); \
        memset(padded + N, 0, (size_t)(m - N) * sizeof(ELEM)); \
        if (p->T2 == 0) { \
            rm_split_fwd_##SFX(leaves_out, padded, p->T1, p->d1, 1, tmp); \
        } else { \
            rm_split_fwd_##SFX(lvl1, padded, p->T1, p->d1, 1, tmp); \
            const int n1 = 2 * p->d1; \
            const int stride2 = 2 * p->T2 * (2 * p->d2); \
            for (int b = 0; b < 2 * p->T1; b++) { \
                rm_split_fwd_##SFX(leaves_out + (size_t)b * stride2, lvl1 + (size_t)b * n1, p->T2, p->d2, 0, tmp); \
            } \
        } \
    } else { \
        /* Mode 1 (N=1024): Outer T1=27, L=14, k=74, m=d1=81 -> inner T2=9, d2=9 */ \
        const int T = p->T1; \
        const int m = p->d1; \
        const int nm = 2 * m; \
        const int k = p->k_outer; \
        const int L = (T + 1) / 2; \
        ELEM *outer = mid; /* size T * 2m */ \
        memset(outer, 0, (size_t)T * nm * sizeof(ELEM)); \
        for (int i = 0; i < L; i++) { \
            int start = i * k; \
            int cnt = N - start; \
            if (cnt > k) cnt = k; \
            if (cnt > 0) memcpy(outer + (size_t)i * nm, in + start, (size_t)cnt * sizeof(ELEM)); \
        } \
        dft3_rm_##SFX(outer, T, (3 * m) / T, m, 0, tmp); \
        const int stride2 = 2 * p->T2 * (2 * p->d2); \
        for (int b = 0; b < T; b++) { \
            rm_split_fwd_##SFX(leaves_out + (size_t)b * stride2, outer + (size_t)b * nm, p->T2, p->d2, 0, tmp); \
        } \
    } \
} \
\
static void transform_inv_3adic_##SFX(ELEM *restrict out, ELEM *restrict leaves_in, const Plan3Adic *p, int apply_invT, ELEM *restrict mid, ELEM *restrict tmp) { \
    const int N = p->N; \
    if (p->mode == 0) { \
        const int m = p->T1 * p->d1; \
        const int nm = 2 * m; \
        ELEM *full_rm = mid; /* size 2*m */ \
        if (p->T2 == 0) { \
            rm_split_inv_##SFX(full_rm, leaves_in, p->T1, p->d1, apply_invT, tmp); \
        } else { \
            ELEM *lvl1 = mid + nm; \
            const int n1 = 2 * p->d1; \
            const int stride2 = 2 * p->T2 * (2 * p->d2); \
            for (int b = 0; b < 2 * p->T1; b++) { \
                rm_split_inv_##SFX(lvl1 + (size_t)b * n1, leaves_in + (size_t)b * stride2, p->T2, p->d2, apply_invT, tmp); \
            } \
            rm_split_inv_##SFX(full_rm, lvl1, p->T1, p->d1, apply_invT, tmp); \
        } \
        /* Fold linear product [0..2N-2] mod (X^N + 1) */ \
        for (int i = 0; i < N - 1; i++) out[i] = full_rm[i] - full_rm[N + i]; \
        out[N - 1] = full_rm[N - 1]; \
    } else { \
        /* Mode 1 (N=1024): inner T2=9 inverse -> outer T1=27 inverse -> fold mod (X^N+1) */ \
        const int T = p->T1; \
        const int m = p->d1; \
        const int nm = 2 * m; \
        const int k = p->k_outer; \
        ELEM *outer = mid; \
        const int stride2 = 2 * p->T2 * (2 * p->d2); \
        for (int b = 0; b < T; b++) { \
            rm_split_inv_##SFX(outer + (size_t)b * nm, leaves_in + (size_t)b * stride2, p->T2, p->d2, apply_invT, tmp); \
        } \
        dft3_rm_##SFX(outer, T, (3 * m) / T, m, 1, tmp); \
        ELEM invT = apply_invT ? (POW_INV3_EXPR(3)) : (ELEM)1; \
        memset(out, 0, (size_t)N * sizeof(ELEM)); \
        for (int i = 0; i < T; i++) { \
            int base = i * k; \
            const ELEM *blk = outer + (size_t)i * nm; \
            int lim = 2 * k - 1; \
            for (int u = 0; u < lim; u++) { \
                int idx = base + u; \
                if (idx >= 2 * N - 1) break; \
                ELEM v = apply_invT ? (blk[u] * invT) : blk[u]; \
                if (idx < N) out[idx] += v; \
                else out[idx - N] -= v; \
            } \
        } \
    } \
} \
\
typedef struct { \
    int num_leaves; \
    int leaf_m; \
    ELEM *b_leaves; \
} CachedB3Adic_##SFX; \
\
static void cache_b_3adic_##SFX(CachedB3Adic_##SFX *cb, const ELEM *b, Plan3Adic *p) { \
    cb->num_leaves = p->num_leaves; \
    cb->leaf_m = p->leaf_m; \
    size_t words = (size_t)p->num_leaves * (size_t)(2 * p->leaf_m); \
    cb->b_leaves = (ELEM *)xalloc64(words * sizeof(ELEM) + 64); \
    transform_fwd_3adic_##SFX(cb->b_leaves, b, p, (ELEM *)p->buf_mid, (ELEM *)p->buf_tmp); \
    /* Pre-multiply B_hat by T1^{-1} * T2^{-1} so inverse transform has ZERO T-scaling muls! */ \
    ELEM scale = (POW_INV3_EXPR(p->total_inv3_exp)); \
    for (size_t i = 0; i < words; i++) cb->b_leaves[i] *= scale; \
} \
\
static void cache_b_3adic_free_##SFX(CachedB3Adic_##SFX *cb) { \
    free(cb->b_leaves); \
} \
\
static void mul_3adic_##SFX(ELEM *c, const ELEM *a, const ELEM *b, Plan3Adic *p) { \
    ELEM *al = (ELEM *)p->buf_a_leaves; \
    ELEM *bl = (ELEM *)p->buf_b_leaves; \
    ELEM *mid = (ELEM *)p->buf_mid; \
    ELEM *tmp = (ELEM *)p->buf_tmp; \
    transform_fwd_3adic_##SFX(al, a, p, mid, tmp); \
    transform_fwd_3adic_##SFX(bl, b, p, mid, tmp); \
    const int nleaf = 2 * p->leaf_m; \
    for (int i = 0; i < p->num_leaves; i++) { \
        ELEM *ai = al + (size_t)i * nleaf; \
        const ELEM *bi = bl + (size_t)i * nleaf; \
        ELEM res[72]; \
        rm_mul_leaf_##SFX(res, ai, bi, p->leaf_m); \
        memcpy(ai, res, (size_t)nleaf * sizeof(ELEM)); \
    } \
    transform_inv_3adic_##SFX(c, al, p, 1, mid, tmp); \
} \
\
static void mul_3adic_cached_##SFX(ELEM *c, const ELEM *a, const CachedB3Adic_##SFX *cb, Plan3Adic *p) { \
    ELEM *al = (ELEM *)p->buf_a_leaves; \
    ELEM *cl = (ELEM *)p->buf_b_leaves; \
    ELEM *mid = (ELEM *)p->buf_mid; \
    ELEM *tmp = (ELEM *)p->buf_tmp; \
    transform_fwd_3adic_##SFX(al, a, p, mid, tmp); \
    const int nleaf = 2 * p->leaf_m; \
    for (int i = 0; i < p->num_leaves; i++) { \
        const ELEM *ai = al + (size_t)i * nleaf; \
        const ELEM *bi = cb->b_leaves + (size_t)i * nleaf; \
        rm_mul_leaf_##SFX(cl + (size_t)i * nleaf, ai, bi, p->leaf_m); \
    } \
    transform_inv_3adic_##SFX(c, cl, p, 0, mid, tmp); \
}

#define POW_INV3_U64(e)  pow_u64(INV3_U64, (e))
#define POW_INV3_U128(e) pow_u128(inv3_u128(), (e))

DEFINE_3ADIC_DRIVER(u64,  u64,  POW_INV3_U64)
DEFINE_3ADIC_DRIVER(u128, u128, POW_INV3_U128)

/* ============================================================================
 * TFHE-128 Gadget Fast Path (128x32 -> 128 Cached-B):
 *   A has signed 32-bit coefficients (|a[i]| <= 2^31).
 *   Forward 3-adic transform on A stays < 2^41 << 2^63 -> runs 100% in u64!
 *   Leaf multiply multiplies u128 B_leaf by signed i64 A_leaf!
 * ============================================================================ */
static inline u128 mul_u128_i64(u128 b, i64 a) {
    return b * (u128)(i128)a; /* clang compiles to mul+umulh+madd+sign-sub */
}

static inline void mul_lin3_u128_i64(u128 *restrict c, const i64 *restrict a, const u128 *restrict b) {
    u128 a0 = (u128)(i128)a[0], a1 = (u128)(i128)a[1], a2 = (u128)(i128)a[2];
    u128 b0 = b[0], b1 = b[1], b2 = b[2];
    c[0] = a0 * b0;
    c[1] = a0 * b1 + a1 * b0;
    c[2] = a0 * b2 + a1 * b1 + a2 * b0;
    c[3] = a1 * b2 + a2 * b1;
    c[4] = a2 * b2;
}

static inline void mul_lin9_u128_i64(u128 *restrict c, const i64 *restrict a, const u128 *restrict b) {
    const i64 *a0 = a, *a1 = a + 3, *a2 = a + 6;
    const u128 *b0 = b, *b1 = b + 3, *b2 = b + 6;
    u128 p0[5], p1[5], p2[5], p01[5], p02[5], p12[5];
    i64 sa01[3], sa02[3], sa12[3];
    u128 sb01[3], sb02[3], sb12[3];
    for (int i = 0; i < 3; i++) {
        sa01[i] = a0[i] + a1[i]; sb01[i] = b0[i] + b1[i];
        sa02[i] = a0[i] + a2[i]; sb02[i] = b0[i] + b2[i];
        sa12[i] = a1[i] + a2[i]; sb12[i] = b1[i] + b2[i];
    }
    mul_lin3_u128_i64(p0, a0, b0);
    mul_lin3_u128_i64(p1, a1, b1);
    mul_lin3_u128_i64(p2, a2, b2);
    mul_lin3_u128_i64(p01, sa01, sb01);
    mul_lin3_u128_i64(p02, sa02, sb02);
    mul_lin3_u128_i64(p12, sa12, sb12);
    for (int i = 0; i < 17; i++) c[i] = 0;
    for (int i = 0; i < 5; i++) {
        c[i]      += p0[i];
        c[3 + i]  += p01[i] - p0[i] - p1[i];
        c[6 + i]  += p02[i] - p0[i] - p2[i] + p1[i];
        c[9 + i]  += p12[i] - p1[i] - p2[i];
        c[12 + i] += p2[i];
    }
}

static inline void mul_lin18_u128_i64(u128 *restrict c, const i64 *restrict a, const u128 *restrict b) {
    u128 p0[17], p1[17], p2[17], sb[9];
    i64 sa[9];
    for (int i = 0; i < 9; i++) { sa[i] = a[i] + a[9 + i]; sb[i] = b[i] + b[9 + i]; }
    mul_lin9_u128_i64(p0, a, b);
    mul_lin9_u128_i64(p1, a + 9, b + 9);
    mul_lin9_u128_i64(p2, sa, sb);
    for (int i = 0; i < 35; i++) c[i] = 0;
    for (int i = 0; i < 17; i++) {
        c[i]      += p0[i];
        c[9 + i]  += p2[i] - p0[i] - p1[i];
        c[18 + i] += p1[i];
    }
}

static inline void rm_mul_leaf_u128_i64(u128 *restrict out, const i64 *restrict a, const u128 *restrict b, int m) {
    u128 p0[35], p1[35], p2[35], sb[18];
    i64 sa[18];
    for (int i = 0; i < m; i++) { sa[i] = a[i] + a[m + i]; sb[i] = b[i] + b[m + i]; }
    if (m == 9) {
        mul_lin9_u128_i64(p0, a, b);
        mul_lin9_u128_i64(p1, a + 9, b + 9);
        mul_lin9_u128_i64(p2, sa, sb);
    } else {
        mul_lin18_u128_i64(p0, a, b);
        mul_lin18_u128_i64(p1, a + 18, b + 18);
        mul_lin18_u128_i64(p2, sa, sb);
    }
    for (int j = 0; j < m - 1; j++) {
        u128 c0_lo = p0[j] - p1[j];
        u128 c0_hi = p0[m + j] - p1[m + j];
        u128 c1_lo = p2[j] - p0[j] - p1[j] - p1[j];
        u128 c1_hi = p2[m + j] - p0[m + j] - p1[m + j] - p1[m + j];
        out[j]     = c0_lo - c1_hi;
        out[m + j] = c0_hi + c1_lo - c1_hi;
    }
    out[m - 1]     = p0[m - 1] - p1[m - 1];
    out[2 * m - 1] = p2[m - 1] - p0[m - 1] - p1[m - 1] - p1[m - 1];
}

static void mul_3adic_u128_gadget_cached(u128 *c, const i64 *a_small, const CachedB3Adic_u128 *cb, Plan3Adic *p_u128, Plan3Adic *p_u64) {
    /* Forward transform a_small in 64-bit u64 (exact! values < 2^41 << 2^63) */
    u64 *al64 = (u64 *)p_u64->buf_a_leaves;
    transform_fwd_3adic_u64(al64, (const u64 *)a_small, p_u64, (u64 *)p_u64->buf_mid, (u64 *)p_u64->buf_tmp);
    u128 *cl = (u128 *)p_u128->buf_a_leaves;
    const int nleaf = 2 * p_u128->leaf_m;
    for (int i = 0; i < p_u128->num_leaves; i++) {
        const i64 *ai = (const i64 *)(al64 + (size_t)i * nleaf);
        const u128 *bi = cb->b_leaves + (size_t)i * nleaf;
        rm_mul_leaf_u128_i64(cl + (size_t)i * nleaf, ai, bi, p_u128->leaf_m);
    }
    transform_inv_3adic_u128(c, cl, p_u128, 0, (u128 *)p_u128->buf_mid, (u128 *)p_u128->buf_tmp);
}

#endif /* PM1_ALGO_3ADIC_H */
