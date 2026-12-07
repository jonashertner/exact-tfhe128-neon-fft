#ifndef PM1_ALGO_CRT_NTT_H
#define PM1_ALGO_CRT_NTT_H

#include "common.h"
#include <arm_neon.h>

/* ============================================================================
 * World-Class 60-bit Harvey-Shoup Lazy Negacyclic CRT-NTT
 * Primes p_i = 1 (mod 8192), p_i < 2^60:
 *   prod(3 primes) ~ 2^180 > 2^139 (exact for full 64x64, N<=4096 & 128x32)
 *   prod(2 primes) ~ 2^120 > 2^91  (exact for TFHE 64x16, N<=4096)
 *   prod(4 primes) ~ 2^240 > 2^203 (exact for TFHE-128 128x64, N<=4096)
 *   prod(5 primes) ~ 2^300 > 2^267 (exact for full 128x128, N<=4096)
 * ============================================================================ */

static const u64 NTT_P60[5] = {
    1152921504606830593ULL, /* 0x0fffffffffffc001 */
    1152921504606748673ULL, /* 0x0ffffffffffe8001 */
    1152921504606683137ULL, /* 0x0ffffffffffd8001 */
    1152921504606601217ULL, /* 0x0ffffffffffc4001 */
    1152921504606584833ULL  /* 0x0ffffffffffc0001 */
};

static const u64 NTT_PSI8192_60[5] = {
    431606828070683274ULL,
    395468240292063984ULL,
    964071810088508712ULL,
    1104754366399302596ULL,
    941210486309072117ULL
};

static inline u64 mod_mul64(u64 a, u64 b, u64 p) {
    return (u64)(((u128)a * (u128)b) % (u128)p);
}

static u64 mod_pow64(u64 a, u64 e, u64 p) {
    u64 r = 1;
    a %= p;
    while (e > 0) {
        if (e & 1) r = mod_mul64(r, a, p);
        a = mod_mul64(a, a, p);
        e >>= 1;
    }
    return r;
}

static inline u64 mod_inv64(u64 a, u64 p) {
    return mod_pow64(a, p - 2, p);
}

static inline u64 compute_shoup(u64 w, u64 p) {
    return (u64)(((u128)w << 64) / (u128)p);
}

static inline u64 mul_shoup(u64 y, u64 w, u64 w_shoup, u64 p) {
    u64 q = (u64)(((u128)y * (u128)w_shoup) >> 64);
    return y * w - q * p; /* result in [0, 2p) for any y < 2^64 */
}

static inline u64 mul_shoup_exact(u64 y, u64 w, u64 w_shoup, u64 p) {
    u64 r = mul_shoup(y, w, w_shoup, p);
    return (r >= p) ? (r - p) : r;
}

static int bit_reverse(int x, int logn) {
    int r = 0;
    for (int i = 0; i < logn; i++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

typedef struct {
    int N;
    int logN;
    u64 p;
    u64 two_p;
    u64 invN;
    u64 invN_shoup;
    u64 *w_fwd;       /* size N */
    u64 *w_fwd_shoup; /* size N */
    u64 *w_inv;       /* size N */
    u64 *w_inv_shoup; /* size N */
} NTT60Plan;

static void ntt60_plan_init(NTT60Plan *pl, int N, int prime_idx) {
    pl->N = N;
    int logN = 0;
    while ((1 << logN) < N) logN++;
    pl->logN = logN;
    u64 p = NTT_P60[prime_idx];
    pl->p = p;
    pl->two_p = 2ULL * p;
    pl->invN = mod_inv64((u64)N, p);
    pl->invN_shoup = compute_shoup(pl->invN, p);

    /* psi_2N = psi_8192 ^ (8192 / (2*N)) */
    u64 psi = mod_pow64(NTT_PSI8192_60[prime_idx], (u64)(8192 / (2 * N)), p);
    u64 psi_inv = mod_inv64(psi, p);

    pl->w_fwd       = (u64 *)malloc((size_t)N * sizeof(u64));
    pl->w_fwd_shoup = (u64 *)malloc((size_t)N * sizeof(u64));
    pl->w_inv       = (u64 *)malloc((size_t)N * sizeof(u64));
    pl->w_inv_shoup = (u64 *)malloc((size_t)N * sizeof(u64));

    u64 *psi_pows = (u64 *)malloc((size_t)N * sizeof(u64));
    u64 *psi_inv_pows = (u64 *)malloc((size_t)N * sizeof(u64));
    psi_pows[0] = 1;
    psi_inv_pows[0] = 1;
    for (int i = 1; i < N; i++) {
        psi_pows[i] = mod_mul64(psi_pows[i - 1], psi, p);
        psi_inv_pows[i] = mod_mul64(psi_inv_pows[i - 1], psi_inv, p);
    }

    for (int i = 0; i < N; i++) {
        int br = bit_reverse(i, logN);
        pl->w_fwd[i] = psi_pows[br];
        pl->w_fwd_shoup[i] = compute_shoup(pl->w_fwd[i], p);
        pl->w_inv[i] = psi_inv_pows[br];
        pl->w_inv_shoup[i] = compute_shoup(pl->w_inv[i], p);
    }

    free(psi_pows);
    free(psi_inv_pows);
}

static void ntt60_plan_free(NTT60Plan *pl) {
    free(pl->w_fwd);
    free(pl->w_fwd_shoup);
    free(pl->w_inv);
    free(pl->w_inv_shoup);
}

/* Forward negacyclic NTT (Cooley-Tukey, Harvey lazy, normal -> bit-reversed) */
static void ntt60_fwd(u64 *restrict a, const NTT60Plan *pl) {
    const int N = pl->N;
    const u64 p = pl->p;
    const u64 two_p = pl->two_p;
    const u64 *restrict wf = pl->w_fwd;
    const u64 *restrict wfs = pl->w_fwd_shoup;

    int t = N;
    for (int m = 1; m < N; m <<= 1) {
        t >>= 1;
        for (int i = 0; i < m; i++) {
            const int j1 = 2 * i * t;
            const u64 w = wf[m + i];
            const u64 ws = wfs[m + i];
            u64 *restrict a0 = a + j1;
            u64 *restrict a1 = a + j1 + t;
            for (int j = 0; j < t; j++) {
                u64 u = a0[j];
                if (u >= two_p) u -= two_p;
                u64 v = mul_shoup(a1[j], w, ws, p);
                a0[j] = u + v;
                a1[j] = u + two_p - v;
            }
        }
    }
    /* Final normalize to [0, p) */
    for (int i = 0; i < N; i++) {
        u64 x = a[i];
        if (x >= two_p) x -= two_p;
        if (x >= p) x -= p;
        a[i] = x;
    }
}

/* Inverse negacyclic NTT (Gentleman-Sande, Harvey lazy, bit-reversed -> normal) */
static void ntt60_inv(u64 *restrict a, const NTT60Plan *pl) {
    const int N = pl->N;
    const u64 p = pl->p;
    const u64 two_p = pl->two_p;
    const u64 *restrict wi = pl->w_inv;
    const u64 *restrict wis = pl->w_inv_shoup;

    int t = 1;
    for (int m = N >> 1; m >= 1; m >>= 1) {
        int j1 = 0;
        for (int i = 0; i < m; i++) {
            const u64 w = wi[m + i];
            const u64 ws = wis[m + i];
            u64 *restrict a0 = a + j1;
            u64 *restrict a1 = a + j1 + t;
            for (int j = 0; j < t; j++) {
                u64 u = a0[j];
                u64 v = a1[j];
                u64 s = u + v;
                if (s >= two_p) s -= two_p;
                u64 d = u + two_p - v;
                a0[j] = s;
                a1[j] = mul_shoup(d, w, ws, p);
            }
            j1 += 2 * t;
        }
        t <<= 1;
    }
    const u64 invN = pl->invN;
    const u64 invNs = pl->invN_shoup;
    for (int i = 0; i < N; i++) {
        a[i] = mul_shoup_exact(a[i], invN, invNs, p);
    }
}

static inline u64 reduce_u64_p60(u64 x, u64 p) {
    /* p = 2^60 - delta with delta < 2^19. x < 2^64 => q = x >> 60 < 16. */
    u64 delta = (1ULL << 60) - p;
    u64 r = (x & ((1ULL << 60) - 1ULL)) + (x >> 60) * delta;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

static inline u64 reduce_u128_p60(u128 x, u64 p) {
    /* Fast exact reduction of any u128 mod p = 2^60 - delta (delta < 2^19), ZERO division */
    u64 delta = (1ULL << 60) - p;
    const u64 mask60 = (1ULL << 60) - 1ULL;
    u64 x0 = (u64)x & mask60;
    u64 x1 = (u64)(x >> 60) & mask60;
    u64 x2 = (u64)(x >> 120); /* < 256 */
    u128 t = (u128)x0 + (u128)x1 * (u128)delta + (u128)x2 * (u128)(delta * delta);
    /* t < 2^60 + 2^79 + 2^46 < 2^80 */
    u64 t0 = (u64)t & mask60;
    u64 t1 = (u64)(t >> 60); /* < 2^20 */
    u64 r = t0 + t1 * delta; /* < 2^60 + 2^39 < 2p */
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

/* Pointwise multiply in bit-reversed domain: c[i] = a[i] * b[i] mod p (ZERO division!) */
static inline void ntt60_pw_mul(u64 *restrict c, const u64 *restrict a, const u64 *restrict b, const NTT60Plan *pl) {
    const int N = pl->N;
    const u64 p = pl->p;
    for (int i = 0; i < N; i++) {
        c[i] = reduce_u128_p60((u128)a[i] * (u128)b[i], p);
    }
}

/* Cached-B pointwise multiply with precomputed Shoup factors for B_hat! (ZERO divisions!) */
static inline void ntt60_pw_mul_shoup(u64 *restrict c, const u64 *restrict a, const u64 *restrict b, const u64 *restrict bs, const NTT60Plan *pl) {
    const int N = pl->N;
    const u64 p = pl->p;
    for (int i = 0; i < N; i++) {
        c[i] = mul_shoup_exact(a[i], b[i], bs[i], p);
    }
}

/* ============================================================================
 * Multi-Prime CRT-NTT Context (K primes, K in {1, 2, 3, 4, 5})
 * Exact Garner mixed-radix reconstruction into Z_{2^13}, Z_{2^64}, Z_{2^128}
 * ============================================================================ */
typedef struct {
    int N;
    int K;
    NTT60Plan pl[5];
    /* Parallel O(K) RNS-CRT precomputed tables (Bajard / Halevi-Polyakov-Shoup) */
    u64 Mi_inv[5];
    u64 Mi_inv_shoup[5];
    u64 Mi_mod64[5];
    u128 Mi_mod128[5];
    double inv_p_f64[5];
    /* M = prod_{i=0}^{K-1} p_i mod 2^64 and mod 2^128 */
    u64 M_mod64;
    u128 M_mod128;
    /* Scratch buffers */
    u64 *buf_a[5];
    u64 *buf_b[5];
} CRTNTT60Ctx;

static void crt_ntt60_init(CRTNTT60Ctx *ctx, int N, int K) {
    ctx->N = N;
    ctx->K = K;
    for (int k = 0; k < K; k++) {
        ntt60_plan_init(&ctx->pl[k], N, k);
        ctx->buf_a[k] = (u64 *)xalloc64((size_t)N * sizeof(u64));
        ctx->buf_b[k] = (u64 *)xalloc64((size_t)N * sizeof(u64));
    }
    ctx->M_mod64 = 1;
    ctx->M_mod128 = 1;
    for (int k = 0; k < K; k++) {
        u64 pk = ctx->pl[k].p;
        ctx->M_mod64 *= pk;
        ctx->M_mod128 *= (u128)pk;
        ctx->inv_p_f64[k] = 1.0 / (double)pk;
    }
    for (int k = 0; k < K; k++) {
        u64 pk = ctx->pl[k].p;
        u64 Mi_mod_pk = 1;
        u64 Mi64 = 1;
        u128 Mi128 = 1;
        for (int i = 0; i < K; i++) {
            if (i == k) continue;
            u64 pi = ctx->pl[i].p;
            Mi_mod_pk = mod_mul64(Mi_mod_pk, pi % pk, pk);
            Mi64 *= pi;
            Mi128 *= (u128)pi;
        }
        ctx->Mi_inv[k] = mod_inv64(Mi_mod_pk, pk);
        ctx->Mi_inv_shoup[k] = compute_shoup(ctx->Mi_inv[k], pk);
        ctx->Mi_mod64[k] = Mi64;
        ctx->Mi_mod128[k] = Mi128;
    }
}

static void crt_ntt60_free(CRTNTT60Ctx *ctx) {
    for (int k = 0; k < ctx->K; k++) {
        ntt60_plan_free(&ctx->pl[k]);
        free(ctx->buf_a[k]);
        free(ctx->buf_b[k]);
    }
}

/* Helper: map signed i64 into [0, p) with ZERO division and ZERO signed overflow UB */
static inline u64 signed_i64_mod_p(i64 x, u64 p) {
    if (x >= 0) {
        return reduce_u64_p60((u64)x, p);
    } else {
        u64 mag = -(u64)x;
        u64 r = reduce_u64_p60(mag, p);
        return (r == 0) ? 0 : (p - r);
    }
}

/* Helper: map signed i128 into [0, p) with ZERO division and ZERO INT128_MIN UB */
static inline u64 signed_i128_mod_p(i128 x, u64 p) {
    if (x >= 0) {
        return reduce_u128_p60((u128)x, p);
    } else {
        u128 mag = -(u128)x;
        u64 r = reduce_u128_p60(mag, p);
        return (r == 0) ? 0 : (p - r);
    }
}

/* Fast Parallel O(K) Exact RNS-CRT Reconstruction into Z_{2^64} (ZERO serial chain!) */
static void crt_ntt60_reconstruct_u64(u64 *restrict out, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    const int K = ctx->K;
    const u64 M64 = ctx->M_mod64;
    if (K == 2) {
        const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p;
        const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0], m0 = ctx->Mi_mod64[0];
        const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1], m1 = ctx->Mi_mod64[1];
        const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1];
        const u64 *restrict r0 = ctx->buf_a[0];
        const u64 *restrict r1 = ctx->buf_a[1];
        for (int i = 0; i < N; i++) {
            u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
            u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
            u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1);
            out[i] = y0 * m0 + y1 * m1 - q * M64;
        }
    } else if (K == 3) {
        const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p, p2 = ctx->pl[2].p;
        const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0], m0 = ctx->Mi_mod64[0];
        const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1], m1 = ctx->Mi_mod64[1];
        const u64 iv2 = ctx->Mi_inv[2], ivs2 = ctx->Mi_inv_shoup[2], m2 = ctx->Mi_mod64[2];
        const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1], ip2 = ctx->inv_p_f64[2];
        const u64 *restrict r0 = ctx->buf_a[0];
        const u64 *restrict r1 = ctx->buf_a[1];
        const u64 *restrict r2 = ctx->buf_a[2];
        for (int i = 0; i < N; i++) {
            u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
            u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
            u64 y2 = mul_shoup_exact(r2[i], iv2, ivs2, p2);
            u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1 + (double)y2 * ip2);
            out[i] = y0 * m0 + y1 * m1 + y2 * m2 - q * M64;
        }
    }
}

/* Fast Parallel O(K) Exact RNS-CRT Reconstruction into Z_{2^128} (K = 3, 4, 5) */
static void crt_ntt60_reconstruct_u128(u128 *restrict out, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    const int K = ctx->K;
    const u128 M128 = ctx->M_mod128;
    if (K == 3) {
        const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p, p2 = ctx->pl[2].p;
        const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0];
        const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1];
        const u64 iv2 = ctx->Mi_inv[2], ivs2 = ctx->Mi_inv_shoup[2];
        const u128 m0 = ctx->Mi_mod128[0], m1 = ctx->Mi_mod128[1], m2 = ctx->Mi_mod128[2];
        const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1], ip2 = ctx->inv_p_f64[2];
        const u64 *restrict r0 = ctx->buf_a[0], *restrict r1 = ctx->buf_a[1], *restrict r2 = ctx->buf_a[2];
        for (int i = 0; i < N; i++) {
            u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
            u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
            u64 y2 = mul_shoup_exact(r2[i], iv2, ivs2, p2);
            u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1 + (double)y2 * ip2);
            out[i] = (u128)y0 * m0 + (u128)y1 * m1 + (u128)y2 * m2 - (u128)q * M128;
        }
    } else if (K == 4) {
        const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p, p2 = ctx->pl[2].p, p3 = ctx->pl[3].p;
        const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0];
        const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1];
        const u64 iv2 = ctx->Mi_inv[2], ivs2 = ctx->Mi_inv_shoup[2];
        const u64 iv3 = ctx->Mi_inv[3], ivs3 = ctx->Mi_inv_shoup[3];
        const u128 m0 = ctx->Mi_mod128[0], m1 = ctx->Mi_mod128[1], m2 = ctx->Mi_mod128[2], m3 = ctx->Mi_mod128[3];
        const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1], ip2 = ctx->inv_p_f64[2], ip3 = ctx->inv_p_f64[3];
        const u64 *restrict r0 = ctx->buf_a[0], *restrict r1 = ctx->buf_a[1], *restrict r2 = ctx->buf_a[2], *restrict r3 = ctx->buf_a[3];
        for (int i = 0; i < N; i++) {
            u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
            u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
            u64 y2 = mul_shoup_exact(r2[i], iv2, ivs2, p2);
            u64 y3 = mul_shoup_exact(r3[i], iv3, ivs3, p3);
            u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1 + (double)y2 * ip2 + (double)y3 * ip3);
            out[i] = (u128)y0 * m0 + (u128)y1 * m1 + (u128)y2 * m2 + (u128)y3 * m3 - (u128)q * M128;
        }
    } else { /* K == 5 */
        const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p, p2 = ctx->pl[2].p, p3 = ctx->pl[3].p, p4 = ctx->pl[4].p;
        const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0];
        const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1];
        const u64 iv2 = ctx->Mi_inv[2], ivs2 = ctx->Mi_inv_shoup[2];
        const u64 iv3 = ctx->Mi_inv[3], ivs3 = ctx->Mi_inv_shoup[3];
        const u64 iv4 = ctx->Mi_inv[4], ivs4 = ctx->Mi_inv_shoup[4];
        const u128 m0 = ctx->Mi_mod128[0], m1 = ctx->Mi_mod128[1], m2 = ctx->Mi_mod128[2], m3 = ctx->Mi_mod128[3], m4 = ctx->Mi_mod128[4];
        const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1], ip2 = ctx->inv_p_f64[2], ip3 = ctx->inv_p_f64[3], ip4 = ctx->inv_p_f64[4];
        const u64 *restrict r0 = ctx->buf_a[0], *restrict r1 = ctx->buf_a[1], *restrict r2 = ctx->buf_a[2], *restrict r3 = ctx->buf_a[3], *restrict r4 = ctx->buf_a[4];
        for (int i = 0; i < N; i++) {
            u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
            u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
            u64 y2 = mul_shoup_exact(r2[i], iv2, ivs2, p2);
            u64 y3 = mul_shoup_exact(r3[i], iv3, ivs3, p3);
            u64 y4 = mul_shoup_exact(r4[i], iv4, ivs4, p4);
            u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1 + (double)y2 * ip2 + (double)y3 * ip3 + (double)y4 * ip4);
            out[i] = (u128)y0 * m0 + (u128)y1 * m1 + (u128)y2 * m2 + (u128)y3 * m3 + (u128)y4 * m4 - (u128)q * M128;
        }
    }
}

/* Direct zero-copy RNS-CRT reconstruction helpers for multi-output External Products */
static inline void crt_ntt60_reconstruct_u64_direct2(u64 *restrict out, const u64 *const r[2], const CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    const u64 M64 = ctx->M_mod64;
    const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p;
    const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0], m0 = ctx->Mi_mod64[0];
    const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1], m1 = ctx->Mi_mod64[1];
    const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1];
    const u64 *restrict r0 = r[0], *restrict r1 = r[1];
    for (int i = 0; i < N; i++) {
        u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
        u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
        u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1);
        out[i] = y0 * m0 + y1 * m1 - q * M64;
    }
}

static inline void crt_ntt60_reconstruct_u128_direct4(u128 *restrict out, const u64 *const r[4], const CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    const u128 M128 = ctx->M_mod128;
    const u64 p0 = ctx->pl[0].p, p1 = ctx->pl[1].p, p2 = ctx->pl[2].p, p3 = ctx->pl[3].p;
    const u64 iv0 = ctx->Mi_inv[0], ivs0 = ctx->Mi_inv_shoup[0];
    const u64 iv1 = ctx->Mi_inv[1], ivs1 = ctx->Mi_inv_shoup[1];
    const u64 iv2 = ctx->Mi_inv[2], ivs2 = ctx->Mi_inv_shoup[2];
    const u64 iv3 = ctx->Mi_inv[3], ivs3 = ctx->Mi_inv_shoup[3];
    const u128 m0 = ctx->Mi_mod128[0], m1 = ctx->Mi_mod128[1], m2 = ctx->Mi_mod128[2], m3 = ctx->Mi_mod128[3];
    const double ip0 = ctx->inv_p_f64[0], ip1 = ctx->inv_p_f64[1], ip2 = ctx->inv_p_f64[2], ip3 = ctx->inv_p_f64[3];
    const u64 *restrict r0 = r[0], *restrict r1 = r[1], *restrict r2 = r[2], *restrict r3 = r[3];
    for (int i = 0; i < N; i++) {
        u64 y0 = mul_shoup_exact(r0[i], iv0, ivs0, p0);
        u64 y1 = mul_shoup_exact(r1[i], iv1, ivs1, p1);
        u64 y2 = mul_shoup_exact(r2[i], iv2, ivs2, p2);
        u64 y3 = mul_shoup_exact(r3[i], iv3, ivs3, p3);
        u64 q = (u64)llround((double)y0 * ip0 + (double)y1 * ip1 + (double)y2 * ip2 + (double)y3 * ip3);
        out[i] = (u128)y0 * m0 + (u128)y1 * m1 + (u128)y2 * m2 + (u128)y3 * m3 - (u128)q * M128;
    }
}

/* Cached B structure for CRT-NTT (stores pre-transformed B_hat AND Shoup factors) */
typedef struct {
    int N;
    int K;
    u64 *b_hat[5];
    u64 *b_hat_shoup[5];
} CRTNTT60CachedB;

static void crt_ntt60_cache_u64(CRTNTT60CachedB *cb, CRTNTT60Ctx *ctx, const u64 *b) {
    cb->N = ctx->N;
    cb->K = ctx->K;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        cb->b_hat[k] = (u64 *)malloc((size_t)ctx->N * sizeof(u64));
        cb->b_hat_shoup[k] = (u64 *)malloc((size_t)ctx->N * sizeof(u64));
        for (int i = 0; i < ctx->N; i++) {
            cb->b_hat[k][i] = signed_i64_mod_p((i64)b[i], p);
        }
        ntt60_fwd(cb->b_hat[k], &ctx->pl[k]);
        for (int i = 0; i < ctx->N; i++) {
            cb->b_hat_shoup[k][i] = compute_shoup(cb->b_hat[k][i], p);
        }
    }
}

static void crt_ntt60_cache_u128(CRTNTT60CachedB *cb, CRTNTT60Ctx *ctx, const u128 *b) {
    cb->N = ctx->N;
    cb->K = ctx->K;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        cb->b_hat[k] = (u64 *)malloc((size_t)ctx->N * sizeof(u64));
        cb->b_hat_shoup[k] = (u64 *)malloc((size_t)ctx->N * sizeof(u64));
        for (int i = 0; i < ctx->N; i++) {
            cb->b_hat[k][i] = signed_i128_mod_p((i128)b[i], p);
        }
        ntt60_fwd(cb->b_hat[k], &ctx->pl[k]);
        for (int i = 0; i < ctx->N; i++) {
            cb->b_hat_shoup[k][i] = compute_shoup(cb->b_hat[k][i], p);
        }
    }
}

static void crt_ntt60_cache_free(CRTNTT60CachedB *cb) {
    for (int k = 0; k < cb->K; k++) {
        free(cb->b_hat[k]);
        free(cb->b_hat_shoup[k]);
    }
}

/* Full uncached Z_{2^64} multiply (K=3 for 64x64, K=2 for 64x16) */
static void crt_ntt60_mul_u64(u64 *c, const u64 *a, const u64 *b, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        u64 *ba = ctx->buf_a[k];
        u64 *bb = ctx->buf_b[k];
        for (int i = 0; i < N; i++) {
            ba[i] = signed_i64_mod_p((i64)a[i], p);
            bb[i] = signed_i64_mod_p((i64)b[i], p);
        }
        ntt60_fwd(ba, &ctx->pl[k]);
        ntt60_fwd(bb, &ctx->pl[k]);
        ntt60_pw_mul(ba, ba, bb, &ctx->pl[k]);
        ntt60_inv(ba, &ctx->pl[k]);
    }
    crt_ntt60_reconstruct_u64(c, ctx);
}

/* Cached-B Z_{2^64} multiply (1 fwd + Shoup pointwise + 1 inv + Garner) */
static void crt_ntt60_mul_u64_cached(u64 *c, const u64 *a, const CRTNTT60CachedB *cb, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        u64 *ba = ctx->buf_a[k];
        for (int i = 0; i < N; i++) {
            ba[i] = signed_i64_mod_p((i64)a[i], p);
        }
        ntt60_fwd(ba, &ctx->pl[k]);
        ntt60_pw_mul_shoup(ba, ba, cb->b_hat[k], cb->b_hat_shoup[k], &ctx->pl[k]);
        ntt60_inv(ba, &ctx->pl[k]);
    }
    crt_ntt60_reconstruct_u64(c, ctx);
}

/* Fast-path Cached-B Z_{2^64} when a is small signed gadget (|a[i]| < p/2: ZERO division in mod p!) */
static void crt_ntt60_mul_u64_gadget_cached(u64 *c, const i64 *a_small, const CRTNTT60CachedB *cb, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        u64 *ba = ctx->buf_a[k];
        for (int i = 0; i < N; i++) {
            i64 v = a_small[i];
            ba[i] = (v >= 0) ? (u64)v : (p + (u64)v);
        }
        ntt60_fwd(ba, &ctx->pl[k]);
        ntt60_pw_mul_shoup(ba, ba, cb->b_hat[k], cb->b_hat_shoup[k], &ctx->pl[k]);
        ntt60_inv(ba, &ctx->pl[k]);
    }
    crt_ntt60_reconstruct_u64(c, ctx);
}

/* Full uncached Z_{2^128} multiply (K=5 for 128x128, K=3 for 128x32) */
static void crt_ntt60_mul_u128(u128 *c, const u128 *a, const u128 *b, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        u64 *ba = ctx->buf_a[k];
        u64 *bb = ctx->buf_b[k];
        for (int i = 0; i < N; i++) {
            ba[i] = signed_i128_mod_p((i128)a[i], p);
            bb[i] = signed_i128_mod_p((i128)b[i], p);
        }
        ntt60_fwd(ba, &ctx->pl[k]);
        ntt60_fwd(bb, &ctx->pl[k]);
        ntt60_pw_mul(ba, ba, bb, &ctx->pl[k]);
        ntt60_inv(ba, &ctx->pl[k]);
    }
    crt_ntt60_reconstruct_u128(c, ctx);
}

/* Cached-B Z_{2^128} multiply */
static void crt_ntt60_mul_u128_cached(u128 *c, const u128 *a, const CRTNTT60CachedB *cb, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        u64 *ba = ctx->buf_a[k];
        for (int i = 0; i < N; i++) {
            ba[i] = signed_i128_mod_p((i128)a[i], p);
        }
        ntt60_fwd(ba, &ctx->pl[k]);
        ntt60_pw_mul_shoup(ba, ba, cb->b_hat[k], cb->b_hat_shoup[k], &ctx->pl[k]);
        ntt60_inv(ba, &ctx->pl[k]);
    }
    crt_ntt60_reconstruct_u128(c, ctx);
}

/* Fast-path Cached-B Z_{2^128} when a is small signed gadget (|a[i]| < p/2: ZERO division!) */
static void crt_ntt60_mul_u128_gadget_cached(u128 *c, const i64 *a_small, const CRTNTT60CachedB *cb, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    for (int k = 0; k < ctx->K; k++) {
        u64 p = ctx->pl[k].p;
        u64 *ba = ctx->buf_a[k];
        for (int i = 0; i < N; i++) {
            i64 v = a_small[i];
            ba[i] = (v >= 0) ? (u64)v : (p + (u64)v);
        }
        ntt60_fwd(ba, &ctx->pl[k]);
        ntt60_pw_mul_shoup(ba, ba, cb->b_hat[k], cb->b_hat_shoup[k], &ctx->pl[k]);
        ntt60_inv(ba, &ctx->pl[k]);
    }
    crt_ntt60_reconstruct_u128(c, ctx);
}

/* SABER 1-prime 60-bit NTT (exact mod 2^13 since max |c_i| <= 256 * 2^24 = 2^32 << 2^59!) */
static void crt_ntt60_mul_saber(u16 *c, const u16 *a, const u16 *b, CRTNTT60Ctx *ctx) {
    const int N = ctx->N;
    const u64 p = ctx->pl[0].p;
    const u64 p_half = p >> 1;
    const u16 mask = (1u << 13) - 1u;
    u64 *ba = ctx->buf_a[0];
    u64 *bb = ctx->buf_b[0];
    for (int i = 0; i < N; i++) {
        i64 xa = (i64)(a[i] & mask); if (xa >= 4096) xa -= 8192;
        i64 xb = (i64)(b[i] & mask); if (xb >= 4096) xb -= 8192;
        ba[i] = (xa >= 0) ? (u64)xa : (p + (u64)xa);
        bb[i] = (xb >= 0) ? (u64)xb : (p + (u64)xb);
    }
    ntt60_fwd(ba, &ctx->pl[0]);
    ntt60_fwd(bb, &ctx->pl[0]);
    ntt60_pw_mul(ba, ba, bb, &ctx->pl[0]);
    ntt60_inv(ba, &ctx->pl[0]);
    for (int i = 0; i < N; i++) {
        u64 r = ba[i];
        u64 val = (r > p_half) ? (r - p) : r;
        c[i] = (u16)(val & mask);
    }
}

/* ============================================================================
 * BONUS BASELINE: 30-bit ARM64 NEON sqrdmulh (4-wide SIMD) CRT-NTT!
 * Uses 5 primes for Z_{2^64} (prod ~ 2^150 > 2^139) and 9 primes for Z_{2^128}
 * Let's check honestly whether 4-wide NEON 30-bit beats 60-bit Harvey scalar!
 * ============================================================================ */
static const int32_t NTT_P30[9] = {
    1073692673, 1073668097, 1073651713, 1073643521, 1073569793,
    1073479681, 1073430529, 1073299457, 1073233921
};
static const int32_t NTT_PSI8192_30[9] = {
    510015274, 1047115509, 724005969, 917716233, 1067926601,
    371836615, 341560326, 1056364050, 424392583
};

static inline int32_t compute_barrett31(int32_t w, int32_t p) {
    /* Signed centered w in (-p/2, p/2), return round(w * 2^31 / p) */
    int64_t num = ((int64_t)w << 31);
    if (num >= 0) return (int32_t)((num + (p >> 1)) / p);
    else return (int32_t)((num - (p >> 1)) / p);
}

static inline int32_t center_s32(int32_t x, int32_t p) {
    x %= p;
    if (x < 0) x += p;
    if (x > (p >> 1)) x -= p;
    return x;
}

typedef struct {
    int N;
    int logN;
    int32_t p;
    int32_t invN;
    int32_t invN_bar;
    int32_t *w_fwd;
    int32_t *w_fwd_bar;
    int32_t *w_inv;
    int32_t *w_inv_bar;
} NTT30NeonPlan;

static void ntt30_plan_init(NTT30NeonPlan *pl, int N, int idx) {
    pl->N = N;
    int logN = 0;
    while ((1 << logN) < N) logN++;
    pl->logN = logN;
    int32_t p = NTT_P30[idx];
    pl->p = p;
    pl->invN = center_s32((int32_t)mod_inv64((u64)N, (u64)p), p);
    pl->invN_bar = compute_barrett31(pl->invN, p);

    u64 psi = mod_pow64((u64)NTT_PSI8192_30[idx], (u64)(8192 / (2 * N)), (u64)p);
    u64 psi_inv = mod_inv64(psi, (u64)p);

    pl->w_fwd     = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    pl->w_fwd_bar = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    pl->w_inv     = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    pl->w_inv_bar = (int32_t *)malloc((size_t)N * sizeof(int32_t));

    u64 *pp = (u64 *)malloc((size_t)N * sizeof(u64));
    u64 *pi = (u64 *)malloc((size_t)N * sizeof(u64));
    pp[0] = 1; pi[0] = 1;
    for (int i = 1; i < N; i++) {
        pp[i] = (pp[i - 1] * psi) % (u64)p;
        pi[i] = (pi[i - 1] * psi_inv) % (u64)p;
    }
    for (int i = 0; i < N; i++) {
        int br = bit_reverse(i, logN);
        pl->w_fwd[i] = center_s32((int32_t)pp[br], p);
        pl->w_fwd_bar[i] = compute_barrett31(pl->w_fwd[i], p);
        pl->w_inv[i] = center_s32((int32_t)pi[br], p);
        pl->w_inv_bar[i] = compute_barrett31(pl->w_inv[i], p);
    }
    free(pp); free(pi);
}

static void ntt30_plan_free(NTT30NeonPlan *pl) {
    free(pl->w_fwd); free(pl->w_fwd_bar);
    free(pl->w_inv); free(pl->w_inv_bar);
}

/* Signed NEON Barrett reduce: keeps values inside (-p/2, p/2) or (-p, p) */
static inline int32x4_t neon_mul_barrett_s32(int32x4_t a, int32x4_t w, int32x4_t w_bar, int32x4_t pv) {
    int32x4_t q = vqrdmulhq_s32(a, w_bar);
    return vmlsq_s32(vmulq_s32(a, w), q, pv);
}

static inline int32x4_t neon_barrett_red_s32(int32x4_t a, int32x4_t bar1, int32x4_t pv) {
    int32x4_t q = vqrdmulhq_s32(a, bar1);
    return vmlsq_s32(a, q, pv);
}

static inline int32_t scalar_mul_barrett_s32(int32_t a, int32_t w, int32_t w_bar, int32_t p) {
    /* Exact match to vqrdmulhq_s32 */
    int64_t prod = (int64_t)a * (int64_t)w_bar;
    int32_t q = (int32_t)((prod + (1LL << 30)) >> 31);
    return a * w - q * p;
}

static void ntt30_neon_fwd(int32_t *restrict a, const NTT30NeonPlan *pl) {
    const int N = pl->N;
    const int32_t p = pl->p;
    const int32x4_t pv = vdupq_n_s32(p);
    const int32x4_t bar1 = vdupq_n_s32(compute_barrett31(1, p));
    int t = N;
    int stage = 0;
    for (int m = 1; m < N; m <<= 1, stage++) {
        t >>= 1;
        if (t >= 4) {
            for (int i = 0; i < m; i++) {
                const int j1 = 2 * i * t;
                const int32x4_t wv = vdupq_n_s32(pl->w_fwd[m + i]);
                const int32x4_t wb = vdupq_n_s32(pl->w_fwd_bar[m + i]);
                int32_t *restrict a0 = a + j1;
                int32_t *restrict a1 = a + j1 + t;
                for (int j = 0; j < t; j += 4) {
                    int32x4_t u = vld1q_s32(a0 + j);
                    int32x4_t v = vld1q_s32(a1 + j);
                    int32x4_t tv = neon_mul_barrett_s32(v, wv, wb, pv);
                    int32x4_t r0 = vaddq_s32(u, tv);
                    int32x4_t r1 = vsubq_s32(u, tv);
                    /* Reduce to (-p/2, p/2) every stage so never overflows int32 */
                    r0 = neon_barrett_red_s32(r0, bar1, pv);
                    r1 = neon_barrett_red_s32(r1, bar1, pv);
                    vst1q_s32(a0 + j, r0);
                    vst1q_s32(a1 + j, r1);
                }
            }
        } else {
            /* Scalar tail for t = 2, 1 */
            const int32_t b1 = compute_barrett31(1, p);
            for (int i = 0; i < m; i++) {
                const int j1 = 2 * i * t;
                const int32_t w = pl->w_fwd[m + i];
                const int32_t wb = pl->w_fwd_bar[m + i];
                int32_t *restrict a0 = a + j1;
                int32_t *restrict a1 = a + j1 + t;
                for (int j = 0; j < t; j++) {
                    int32_t u = a0[j];
                    int32_t tv = scalar_mul_barrett_s32(a1[j], w, wb, p);
                    int32_t r0 = u + tv;
                    int32_t r1 = u - tv;
                    r0 = r0 - (int32_t)((((int64_t)r0 * b1) + (1LL << 30)) >> 31) * p;
                    r1 = r1 - (int32_t)((((int64_t)r1 * b1) + (1LL << 30)) >> 31) * p;
                    a0[j] = r0;
                    a1[j] = r1;
                }
            }
        }
    }
}

static void ntt30_neon_inv(int32_t *restrict a, const NTT30NeonPlan *pl) {
    const int N = pl->N;
    const int32_t p = pl->p;
    const int32x4_t pv = vdupq_n_s32(p);
    const int32_t b1 = compute_barrett31(1, p);
    const int32x4_t bar1 = vdupq_n_s32(b1);
    int t = 1;
    for (int m = N >> 1; m >= 1; m >>= 1) {
        if (t >= 4) {
            int j1 = 0;
            for (int i = 0; i < m; i++) {
                const int32x4_t wv = vdupq_n_s32(pl->w_inv[m + i]);
                const int32x4_t wb = vdupq_n_s32(pl->w_inv_bar[m + i]);
                int32_t *restrict a0 = a + j1;
                int32_t *restrict a1 = a + j1 + t;
                for (int j = 0; j < t; j += 4) {
                    int32x4_t u = vld1q_s32(a0 + j);
                    int32x4_t v = vld1q_s32(a1 + j);
                    int32x4_t s = neon_barrett_red_s32(vaddq_s32(u, v), bar1, pv);
                    int32x4_t d = vsubq_s32(u, v);
                    vst1q_s32(a0 + j, s);
                    vst1q_s32(a1 + j, neon_mul_barrett_s32(d, wv, wb, pv));
                }
                j1 += 2 * t;
            }
        } else {
            int j1 = 0;
            for (int i = 0; i < m; i++) {
                const int32_t w = pl->w_inv[m + i];
                const int32_t wb = pl->w_inv_bar[m + i];
                int32_t *restrict a0 = a + j1;
                int32_t *restrict a1 = a + j1 + t;
                for (int j = 0; j < t; j++) {
                    int32_t u = a0[j];
                    int32_t v = a1[j];
                    int32_t s = u + v;
                    s = s - (int32_t)((((int64_t)s * b1) + (1LL << 30)) >> 31) * p;
                    int32_t d = u - v;
                    a0[j] = s;
                    a1[j] = scalar_mul_barrett_s32(d, w, wb, p);
                }
                j1 += 2 * t;
            }
        }
        t <<= 1;
    }
    /* Scale by invN and map to [0, p) */
    const int32x4_t invv = vdupq_n_s32(pl->invN);
    const int32x4_t invb = vdupq_n_s32(pl->invN_bar);
    for (int i = 0; i < N; i += 4) {
        int32x4_t x = neon_mul_barrett_s32(vld1q_s32(a + i), invv, invb, pv);
        vst1q_s32(a + i, x);
    }
    for (int i = 0; i < N; i++) {
        int32_t x = a[i] % p;
        if (x < 0) x += p;
        a[i] = x;
    }
}

typedef struct {
    int N;
    int K;
    NTT30NeonPlan pl[9];
    u64 inv_prod[9];
    u64 p_mod_pk[9][9];
    u64 M_mod64;
    u128 M_mod128;
    int32_t *buf_a[9];
    int32_t *buf_b[9];
} CRTNTT30NeonCtx;

static void crt_ntt30_init(CRTNTT30NeonCtx *ctx, int N, int K) {
    ctx->N = N;
    ctx->K = K;
    ctx->M_mod64 = 1;
    ctx->M_mod128 = 1;
    for (int k = 0; k < K; k++) {
        ntt30_plan_init(&ctx->pl[k], N, k);
        ctx->buf_a[k] = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        ctx->buf_b[k] = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        u64 pk = (u64)ctx->pl[k].p;
        ctx->M_mod64 *= pk;
        ctx->M_mod128 *= (u128)pk;
        u64 prod = 1;
        for (int i = 0; i < k; i++) {
            u64 pi_m = (u64)ctx->pl[i].p % pk;
            ctx->p_mod_pk[i][k] = pi_m;
            prod = (prod * pi_m) % pk;
        }
        ctx->inv_prod[k] = (k == 0) ? 1 : mod_inv64(prod, pk);
    }
}

static void crt_ntt30_free(CRTNTT30NeonCtx *ctx) {
    for (int k = 0; k < ctx->K; k++) {
        ntt30_plan_free(&ctx->pl[k]);
        free(ctx->buf_a[k]);
        free(ctx->buf_b[k]);
    }
}

static void crt_ntt30_mul_u64(u64 *c, const u64 *a, const u64 *b, CRTNTT30NeonCtx *ctx) {
    const int N = ctx->N;
    const int K = ctx->K;
    for (int k = 0; k < K; k++) {
        int32_t p = ctx->pl[k].p;
        int32_t *ba = ctx->buf_a[k];
        int32_t *bb = ctx->buf_b[k];
        for (int i = 0; i < N; i++) {
            ba[i] = center_s32((int32_t)((i64)a[i] % (i64)p), p);
            bb[i] = center_s32((int32_t)((i64)b[i] % (i64)p), p);
        }
        ntt30_neon_fwd(ba, &ctx->pl[k]);
        ntt30_neon_fwd(bb, &ctx->pl[k]);
        for (int i = 0; i < N; i++) {
            int64_t pr = ((int64_t)ba[i] * (int64_t)bb[i]) % (int64_t)p;
            if (pr > (p >> 1)) pr -= p;
            else if (pr < -(p >> 1)) pr += p;
            ba[i] = (int32_t)pr;
        }
        ntt30_neon_inv(ba, &ctx->pl[k]);
    }
    /* Garner reconstruction into Z_{2^64} */
    const u64 p_last_half = (u64)(ctx->pl[K - 1].p >> 1);
    const u64 M64 = ctx->M_mod64;
    for (int i = 0; i < N; i++) {
        u64 v[9];
        v[0] = (u64)ctx->buf_a[0][i];
        for (int k = 1; k < K; k++) {
            u64 pk = (u64)ctx->pl[k].p;
            u64 t = v[k - 1] % pk;
            for (int j = k - 2; j >= 0; j--) {
                t = (v[j] + t * ctx->p_mod_pk[j][k]) % pk;
            }
            u64 r = (u64)ctx->buf_a[k][i];
            u64 diff = (r >= t) ? (r - t) : (r + pk - t);
            v[k] = (diff * ctx->inv_prod[k]) % pk;
        }
        u64 res = v[K - 1];
        for (int k = K - 2; k >= 0; k--) {
            res = res * (u64)ctx->pl[k].p + v[k];
        }
        if (v[K - 1] > p_last_half) res -= M64;
        c[i] = res;
    }
}

#endif /* PM1_ALGO_CRT_NTT_H */
