#ifndef PM1_ALGO_FFT_DOUBLE_H
#define PM1_ALGO_FFT_DOUBLE_H

#include "common.h"
#include <arm_neon.h>

/* ============================================================================
 * World-Class Half-Size (M = N/2) Split-Array ARM64 NEON double Negacyclic FFT
 * Exact same real-to-complex folding architecture as Zama TFHE-rs / concrete-fft:
 *   z[j] = (a[j] + i * a[j + M]) * exp(i * pi * j / N), j = 0..M-1
 *   Forward: Cooley-Tukey DIF/DIT (bit-reversed output, ZERO bit-reversal pass!)
 *   Inverse: Gentleman-Sande (bit-reversed input -> normal output, fused 1/M)
 * Split SoA layout (re[M], im[M]) gives pure 2-wide float64x2_t FMA butterflies!
 * ============================================================================ */

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    int N;
    int M;    /* N / 2 */
    int logM;
    /* Twist factors exp(+i * pi * j / N) and exp(-i * pi * j / N) / M */
    double *tw_re;
    double *tw_im;
    double *itw_re;
    double *itw_im;
    /* Stage twiddles in bit-reversed order for Cooley-Tukey fwd & Gentleman-Sande inv */
    double *wf_re;
    double *wf_im;
    double *wi_re;
    double *wi_im;
    /* Scratch buffers for multi-limb */
    double *tmp_re[8];
    double *tmp_im[8];
    double *tmpb_re[8];
    double *tmpb_im[8];
    double *acc_re[8];
    double *acc_im[8];
} FFTDoublePlan;

static int fft_bitrev(int x, int logn) {
    int r = 0;
    for (int i = 0; i < logn; i++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

static void fft_double_init(FFTDoublePlan *pl, int N) {
    pl->N = N;
    int M = N >> 1;
    pl->M = M;
    int logM = 0;
    while ((1 << logM) < M) logM++;
    pl->logM = logM;

    pl->tw_re  = (double *)xalloc64((size_t)M * sizeof(double));
    pl->tw_im  = (double *)xalloc64((size_t)M * sizeof(double));
    pl->itw_re = (double *)xalloc64((size_t)M * sizeof(double));
    pl->itw_im = (double *)xalloc64((size_t)M * sizeof(double));
    pl->wf_re  = (double *)xalloc64((size_t)M * sizeof(double));
    pl->wf_im  = (double *)xalloc64((size_t)M * sizeof(double));
    pl->wi_re  = (double *)xalloc64((size_t)M * sizeof(double));
    pl->wi_im  = (double *)xalloc64((size_t)M * sizeof(double));

    double invM = 1.0 / (double)M;
    for (int j = 0; j < M; j++) {
        double ang = M_PI * (double)j / (double)N;
        pl->tw_re[j]  = cos(ang);
        pl->tw_im[j]  = sin(ang);
        pl->itw_re[j] = cos(-ang) * invM;
        pl->itw_im[j] = sin(-ang) * invM;
    }

    /* Cooley-Tukey fwd uses exp(+2*pi*i * k / (2*len)); with bit-reversed w_table:
     * At stage m (1, 2, 4, ..., M/2), block i in [0, m) uses exp(+2*pi*i * bitrev(i, logM_stage) / (2*m))
     * Equivalent to standard Gentleman-Sande/Cooley-Tukey bitrev indexing:
     * Let's store per-stage contiguous twiddles indexed by [m + i] for m = 1, 2, ..., M/2! */
    pl->wf_re[0] = 1.0; pl->wf_im[0] = 0.0;
    pl->wi_re[0] = 1.0; pl->wi_im[0] = 0.0;
    for (int m = 1; m < M; m <<= 1) {
        int s_bits = 0;
        while ((1 << s_bits) < m) s_bits++;
        for (int i = 0; i < m; i++) {
            int br = fft_bitrev(i, s_bits);
            /* For DIF (Cooley-Tukey decimation-in-frequency):
             * Wait: standard CT decimation-in-time from t=M/2 down to 1 with w[m+i] = exp(+pi*i * bitrev(i, s_bits) / m)
             * Verify: at m=1, i=0 -> exp(0) = 1.
             * At m=2, i=0 -> 1; i=1 -> exp(+pi*i/2) = +i.
             * At m=4, i=0..3 -> br=0,2,1,3 -> exp(+pi*i*{0,2,1,3}/4).
             * This is standard DIF->bitrev or DIT? Let's verify:
             * In CT-DIT with outer m=1..M/2 (butterfly stride t = M/(2m)):
             *   Every stage splits length 2t into two halves of length t using constant twiddle w per sub-block i!
             *   That is the exact same Harvey butterfly structure as NTT60 (normal -> bit-reversed)!
             *   In Harvey NTT60, w_fwd[m + i] = psi^{bitrev(m + i, logM)} where psi^{2M} = 1 (here psi = exp(+i*pi/M), Wait: for cyclic M-point DFT, psi = exp(+i*2*pi/(2M)) = exp(+i*pi/M)?
             *   NO! For CYCLIC M-point DFT (Z^M - 1), the root is omega_M = exp(+2*pi*i/M), with omega_M^{M/2} = -1!
             *   Check at m=1 (splitting Z^M - 1 = (Z^{M/2}-1)(Z^{M/2}+1)): twiddle is 1!
             *   At m=2: sub-block 0 splits Z^{M/2}-1 (twiddle 1), sub-block 1 splits Z^{M/2}+1 (twiddle sqrt(-1) = omega_M^{M/4} = +i)!
             *   In general, at stage m, block i splits Z^{M/m} - omega^{k}, so twiddle is omega^{k/2} = exp(+pi*i * bitrev(i, s_bits) / m)! */
            double ang = M_PI * (double)br / (double)m;
            pl->wf_re[m + i] = cos(ang);
            pl->wf_im[m + i] = sin(ang);
            pl->wi_re[m + i] = cos(-ang);
            pl->wi_im[m + i] = sin(-ang);
        }
    }

    for (int l = 0; l < 8; l++) {
        pl->tmp_re[l]  = (double *)xalloc64((size_t)M * sizeof(double));
        pl->tmp_im[l]  = (double *)xalloc64((size_t)M * sizeof(double));
        pl->tmpb_re[l] = (double *)xalloc64((size_t)M * sizeof(double));
        pl->tmpb_im[l] = (double *)xalloc64((size_t)M * sizeof(double));
        pl->acc_re[l]  = (double *)xalloc64((size_t)M * sizeof(double));
        pl->acc_im[l]  = (double *)xalloc64((size_t)M * sizeof(double));
    }
}

static void fft_double_free(FFTDoublePlan *pl) {
    free(pl->tw_re); free(pl->tw_im);
    free(pl->itw_re); free(pl->itw_im);
    free(pl->wf_re); free(pl->wf_im);
    free(pl->wi_re); free(pl->wi_im);
    for (int l = 0; l < 8; l++) {
        free(pl->tmp_re[l]); free(pl->tmp_im[l]);
        free(pl->tmpb_re[l]); free(pl->tmpb_im[l]);
        free(pl->acc_re[l]); free(pl->acc_im[l]);
    }
}

/* Forward M-point complex FFT (normal -> bit-reversed), ARM64 NEON float64x2_t */
static void fft_double_fwd_core(double *restrict re, double *restrict im, const FFTDoublePlan *pl) {
    const int M = pl->M;
    const double *restrict wfr = pl->wf_re;
    const double *restrict wfi = pl->wf_im;
    int t = M;
    for (int m = 1; m < M; m <<= 1) {
        t >>= 1;
        if (t >= 2) {
            for (int i = 0; i < m; i++) {
                const int j1 = 2 * i * t;
                const float64x2_t wr = vdupq_n_f64(wfr[m + i]);
                const float64x2_t wi = vdupq_n_f64(wfi[m + i]);
                double *restrict r0 = re + j1;
                double *restrict i0 = im + j1;
                double *restrict r1 = r0 + t;
                double *restrict i1 = i0 + t;
                for (int j = 0; j < t; j += 2) {
                    float64x2_t ur = vld1q_f64(r0 + j);
                    float64x2_t ui = vld1q_f64(i0 + j);
                    float64x2_t vr = vld1q_f64(r1 + j);
                    float64x2_t vi = vld1q_f64(i1 + j);
                    /* v * w = (vr*wr - vi*wi) + i*(vr*wi + vi*wr) */
                    float64x2_t tr = vfmsq_f64(vmulq_f64(vr, wr), vi, wi);
                    float64x2_t ti = vfmaq_f64(vmulq_f64(vr, wi), vi, wr);
                    vst1q_f64(r0 + j, vaddq_f64(ur, tr));
                    vst1q_f64(i0 + j, vaddq_f64(ui, ti));
                    vst1q_f64(r1 + j, vsubq_f64(ur, tr));
                    vst1q_f64(i1 + j, vsubq_f64(ui, ti));
                }
            }
        } else {
            /* t == 1 */
            for (int i = 0; i < m; i++) {
                const int j1 = 2 * i;
                const double wr = wfr[m + i];
                const double wi = wfi[m + i];
                double ur = re[j1], ui = im[j1];
                double vr = re[j1 + 1], vi = im[j1 + 1];
                double tr = vr * wr - vi * wi;
                double ti = vr * wi + vi * wr;
                re[j1]     = ur + tr;
                im[j1]     = ui + ti;
                re[j1 + 1] = ur - tr;
                im[j1 + 1] = ui - ti;
            }
        }
    }
}

/* Inverse M-point complex FFT (bit-reversed -> normal, unscaled; 1/M folded in itw), NEON */
static void fft_double_inv_core(double *restrict re, double *restrict im, const FFTDoublePlan *pl) {
    const int M = pl->M;
    const double *restrict wir = pl->wi_re;
    const double *restrict wii = pl->wi_im;
    int t = 1;
    for (int m = M >> 1; m >= 1; m >>= 1) {
        if (t >= 2) {
            int j1 = 0;
            for (int i = 0; i < m; i++) {
                const float64x2_t wr = vdupq_n_f64(wir[m + i]);
                const float64x2_t wi = vdupq_n_f64(wii[m + i]);
                double *restrict r0 = re + j1;
                double *restrict i0 = im + j1;
                double *restrict r1 = r0 + t;
                double *restrict i1 = i0 + t;
                for (int j = 0; j < t; j += 2) {
                    float64x2_t ur = vld1q_f64(r0 + j);
                    float64x2_t ui = vld1q_f64(i0 + j);
                    float64x2_t vr = vld1q_f64(r1 + j);
                    float64x2_t vi = vld1q_f64(i1 + j);
                    float64x2_t sr = vaddq_f64(ur, vr);
                    float64x2_t si = vaddq_f64(ui, vi);
                    float64x2_t dr = vsubq_f64(ur, vr);
                    float64x2_t di = vsubq_f64(ui, vi);
                    vst1q_f64(r0 + j, sr);
                    vst1q_f64(i0 + j, si);
                    vst1q_f64(r1 + j, vfmsq_f64(vmulq_f64(dr, wr), di, wi));
                    vst1q_f64(i1 + j, vfmaq_f64(vmulq_f64(dr, wi), di, wr));
                }
                j1 += 2 * t;
            }
        } else {
            int j1 = 0;
            for (int i = 0; i < m; i++) {
                const double wr = wir[m + i];
                const double wi = wii[m + i];
                double ur = re[j1], ui = im[j1];
                double vr = re[j1 + 1], vi = im[j1 + 1];
                double dr = ur - vr, di = ui - vi;
                re[j1]     = ur + vr;
                im[j1]     = ui + vi;
                re[j1 + 1] = dr * wr - di * wi;
                im[j1 + 1] = dr * wi + di * wr;
                j1 += 2;
            }
        }
        t <<= 1;
    }
}

/* Twist real[N] into complex (re[M], im[M]) and run forward FFT */
static inline void fft_double_fwd_real(double *restrict re, double *restrict im, const double *restrict a, const FFTDoublePlan *pl) {
    const int M = pl->M;
    const double *restrict tr = pl->tw_re;
    const double *restrict ti = pl->tw_im;
    for (int j = 0; j < M; j += 2) {
        float64x2_t ar = vld1q_f64(a + j);
        float64x2_t ai = vld1q_f64(a + M + j);
        float64x2_t wr = vld1q_f64(tr + j);
        float64x2_t wi = vld1q_f64(ti + j);
        vst1q_f64(re + j, vfmsq_f64(vmulq_f64(ar, wr), ai, wi));
        vst1q_f64(im + j, vfmaq_f64(vmulq_f64(ar, wi), ai, wr));
    }
    fft_double_fwd_core(re, im, pl);
}

/* Run inverse FFT and untwist into real[N] (double) */
static inline void fft_double_inv_real(double *restrict out, double *restrict re, double *restrict im, const FFTDoublePlan *pl) {
    const int M = pl->M;
    fft_double_inv_core(re, im, pl);
    const double *restrict itr = pl->itw_re;
    const double *restrict iti = pl->itw_im;
    for (int j = 0; j < M; j += 2) {
        float64x2_t ur = vld1q_f64(re + j);
        float64x2_t ui = vld1q_f64(im + j);
        float64x2_t wr = vld1q_f64(itr + j);
        float64x2_t wi = vld1q_f64(iti + j);
        vst1q_f64(out + j,     vfmsq_f64(vmulq_f64(ur, wr), ui, wi));
        vst1q_f64(out + M + j, vfmaq_f64(vmulq_f64(ur, wi), ui, wr));
    }
}

/* Pointwise complex multiply-accumulate: acc += a * b (NEON) */
static inline void fft_double_pw_mulacc(double *restrict cr, double *restrict ci,
                                        const double *restrict ar, const double *restrict ai,
                                        const double *restrict br, const double *restrict bi,
                                        int M, int overwrite) {
    if (overwrite) {
        for (int j = 0; j < M; j += 2) {
            float64x2_t a_r = vld1q_f64(ar + j), a_i = vld1q_f64(ai + j);
            float64x2_t b_r = vld1q_f64(br + j), b_i = vld1q_f64(bi + j);
            vst1q_f64(cr + j, vfmsq_f64(vmulq_f64(a_r, b_r), a_i, b_i));
            vst1q_f64(ci + j, vfmaq_f64(vmulq_f64(a_r, b_i), a_i, b_r));
        }
    } else {
        for (int j = 0; j < M; j += 2) {
            float64x2_t a_r = vld1q_f64(ar + j), a_i = vld1q_f64(ai + j);
            float64x2_t b_r = vld1q_f64(br + j), b_i = vld1q_f64(bi + j);
            float64x2_t c_r = vld1q_f64(cr + j), c_i = vld1q_f64(ci + j);
            c_r = vfmaq_f64(c_r, a_r, b_r);
            c_r = vfmsq_f64(c_r, a_i, b_i);
            c_i = vfmaq_f64(c_i, a_r, b_i);
            c_i = vfmaq_f64(c_i, a_i, b_r);
            vst1q_f64(cr + j, c_r);
            vst1q_f64(ci + j, c_i);
        }
    }
}

/* ----------------------------------------------------------------------------
 * 1-Limb double FFT:
 *  - EXACT for SABER (13x13, N=256: max |c| <= 2^32 << 2^53)
 *  - APPROXIMATE (NON-EXACT!) for Z_{2^64} (standard TFHE-rs mode) & Z_{2^128}
 * ---------------------------------------------------------------------------- */
static void fft_double_1limb_saber(u16 *c, const u16 *a, const u16 *b, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    const u16 mask = (1u << 13) - 1u;
    double ra[4096], rb[4096];
    for (int i = 0; i < N; i++) {
        int xa = (int)(a[i] & mask); if (xa >= 4096) xa -= 8192;
        int xb = (int)(b[i] & mask); if (xb >= 4096) xb -= 8192;
        ra[i] = (double)xa;
        rb[i] = (double)xb;
    }
    fft_double_fwd_real(pl->tmp_re[0], pl->tmp_im[0], ra, pl);
    fft_double_fwd_real(pl->tmpb_re[0], pl->tmpb_im[0], rb, pl);
    fft_double_pw_mulacc(pl->acc_re[0], pl->acc_im[0],
                         pl->tmp_re[0], pl->tmp_im[0],
                         pl->tmpb_re[0], pl->tmpb_im[0], M, 1);
    fft_double_inv_real(ra, pl->acc_re[0], pl->acc_im[0], pl);
    for (int i = 0; i < N; i++) {
        i64 v = (i64)llround(ra[i]);
        c[i] = (u16)((u64)v & mask);
    }
}

/* Standard TFHE-rs-style 1-limb double FFT on Z_{2^64} (APPROXIMATE - loses precision!) */
static void fft_double_1limb_u64_approx(u64 *c, const u64 *a, const u64 *b, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[4096], rb[4096];
    for (int i = 0; i < N; i++) {
        ra[i] = (double)(i64)a[i];
        rb[i] = (double)(i64)b[i];
    }
    fft_double_fwd_real(pl->tmp_re[0], pl->tmp_im[0], ra, pl);
    fft_double_fwd_real(pl->tmpb_re[0], pl->tmpb_im[0], rb, pl);
    fft_double_pw_mulacc(pl->acc_re[0], pl->acc_im[0],
                         pl->tmp_re[0], pl->tmp_im[0],
                         pl->tmpb_re[0], pl->tmpb_im[0], M, 1);
    fft_double_inv_real(ra, pl->acc_re[0], pl->acc_im[0], pl);
    for (int i = 0; i < N; i++) {
        /* Standard torus mod 2^64 wrap via floor(x / 2^64) */
        double x = ra[i];
        double q = floor(x * 5.4210108624275221700372640043497e-20 + 0.5); /* 2^-64 */
        double rem = x - q * 18446744073709551616.0;
        c[i] = (u64)(i64)llround(rem);
    }
}

/* ----------------------------------------------------------------------------
 * Exact 4-Limb (16-bit Signed Balanced Split) double FFT for Z_{2^64}[X]/(X^N+1)
 * 16 + 16 + log2(4096) = 44 bits << 53 bits => 100% BIT-EXACT EVEN ADVERSARIALLY!
 * ---------------------------------------------------------------------------- */
static inline void split_u64_4x16(double *l0, double *l1, double *l2, double *l3, const u64 *a, int N) {
    for (int i = 0; i < N; i++) {
        /* Signed balanced 16-bit limbs mod 2^64: each in [-32768, 32767] */
        u64 u = a[i];
        int32_t v0 = (int16_t)(u & 0xFFFFULL);
        u = (u - (u64)(i64)v0) >> 16;
        int32_t v1 = (int16_t)(u & 0xFFFFULL);
        u = (u - (u64)(i64)v1) >> 16;
        int32_t v2 = (int16_t)(u & 0xFFFFULL);
        u = (u - (u64)(i64)v2) >> 16;
        int32_t v3 = (int16_t)(u & 0xFFFFULL);
        l0[i] = (double)v0;
        l1[i] = (double)v1;
        l2[i] = (double)v2;
        l3[i] = (double)v3;
    }
}

/* Note: for 2-limb 32-bit split (testing exactness failure!) */
static void fft_double_2limb_u64_test(u64 *c, const u64 *a, const u64 *b, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra0[4096], ra1[4096], rb0[4096], rb1[4096];
    for (int i = 0; i < N; i++) {
        u64 ua = a[i];
        int32_t a0 = (int32_t)(ua & 0xFFFFFFFFULL);
        int32_t a1 = (int32_t)((ua - (u64)(i64)a0) >> 32);
        ra0[i] = (double)a0; ra1[i] = (double)a1;
        u64 ub = b[i];
        int32_t b0 = (int32_t)(ub & 0xFFFFFFFFULL);
        int32_t b1 = (int32_t)((ub - (u64)(i64)b0) >> 32);
        rb0[i] = (double)b0; rb1[i] = (double)b1;
    }
    fft_double_fwd_real(pl->tmp_re[0], pl->tmp_im[0], ra0, pl);
    fft_double_fwd_real(pl->tmp_re[1], pl->tmp_im[1], ra1, pl);
    fft_double_fwd_real(pl->tmpb_re[0], pl->tmpb_im[0], rb0, pl);
    fft_double_fwd_real(pl->tmpb_re[1], pl->tmpb_im[1], rb1, pl);

    fft_double_pw_mulacc(pl->acc_re[0], pl->acc_im[0], pl->tmp_re[0], pl->tmp_im[0], pl->tmpb_re[0], pl->tmpb_im[0], M, 1);
    fft_double_pw_mulacc(pl->acc_re[1], pl->acc_im[1], pl->tmp_re[0], pl->tmp_im[0], pl->tmpb_re[1], pl->tmpb_im[1], M, 1);
    fft_double_pw_mulacc(pl->acc_re[1], pl->acc_im[1], pl->tmp_re[1], pl->tmp_im[1], pl->tmpb_re[0], pl->tmpb_im[0], M, 0);

    fft_double_inv_real(ra0, pl->acc_re[0], pl->acc_im[0], pl);
    fft_double_inv_real(ra1, pl->acc_re[1], pl->acc_im[1], pl);
    for (int i = 0; i < N; i++) {
        /* 2^32 * llround(ra1) + llround(ra0) (overflows double precision at ~53 bits!) */
        u64 v0 = (u64)(i64)llround(ra0[i]);
        u64 v1 = (u64)(i64)llround(ra1[i]);
        c[i] = v0 + (v1 << 32);
    }
}

typedef struct {
    int N;
    int limbs;
    double *re[8];
    double *im[8];
} FFTDoubleCachedB;

static void fft_double_cache_u64_4limb(FFTDoubleCachedB *cb, FFTDoublePlan *pl, const u64 *b) {
    cb->N = pl->N;
    cb->limbs = 4;
    double rb[4][4096];
    split_u64_4x16(rb[0], rb[1], rb[2], rb[3], b, pl->N);
    for (int l = 0; l < 4; l++) {
        cb->re[l] = (double *)xalloc64((size_t)pl->M * sizeof(double));
        cb->im[l] = (double *)xalloc64((size_t)pl->M * sizeof(double));
        fft_double_fwd_real(cb->re[l], cb->im[l], rb[l], pl);
    }
}

static void fft_double_cache_free(FFTDoubleCachedB *cb) {
    for (int l = 0; l < cb->limbs; l++) {
        free(cb->re[l]);
        free(cb->im[l]);
    }
}

static void fft_double_4limb_u64(u64 *c, const u64 *a, const u64 *b, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[4][4096], rb[4][4096];
    split_u64_4x16(ra[0], ra[1], ra[2], ra[3], a, N);
    split_u64_4x16(rb[0], rb[1], rb[2], rb[3], b, N);
    for (int l = 0; l < 4; l++) {
        fft_double_fwd_real(pl->tmp_re[l],  pl->tmp_im[l],  ra[l], pl);
        fft_double_fwd_real(pl->tmpb_re[l], pl->tmpb_im[l], rb[l], pl);
    }
    /* Output limb s = 0..3 receives sum_{i+j=s} A_i * B_j (10 pointwise complex muls total) */
    for (int s = 0; s < 4; s++) {
        for (int i = 0; i <= s; i++) {
            int j = s - i;
            fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                                 pl->tmp_re[i], pl->tmp_im[i],
                                 pl->tmpb_re[j], pl->tmpb_im[j], M, (i == 0));
        }
        fft_double_inv_real(ra[s], pl->acc_re[s], pl->acc_im[s], pl);
    }
    for (int i = 0; i < N; i++) {
        u64 r0 = (u64)(i64)llround(ra[0][i]);
        u64 r1 = (u64)(i64)llround(ra[1][i]);
        u64 r2 = (u64)(i64)llround(ra[2][i]);
        u64 r3 = (u64)(i64)llround(ra[3][i]);
        c[i] = r0 + (r1 << 16) + (r2 << 32) + (r3 << 48);
    }
}

static void fft_double_4limb_u64_cached(u64 *c, const u64 *a, const FFTDoubleCachedB *cb, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[4][4096];
    split_u64_4x16(ra[0], ra[1], ra[2], ra[3], a, N);
    for (int l = 0; l < 4; l++) {
        fft_double_fwd_real(pl->tmp_re[l], pl->tmp_im[l], ra[l], pl);
    }
    for (int s = 0; s < 4; s++) {
        for (int i = 0; i <= s; i++) {
            int j = s - i;
            fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                                 pl->tmp_re[i], pl->tmp_im[i],
                                 cb->re[j], cb->im[j], M, (i == 0));
        }
        fft_double_inv_real(ra[s], pl->acc_re[s], pl->acc_im[s], pl);
    }
    for (int i = 0; i < N; i++) {
        u64 r0 = (u64)(i64)llround(ra[0][i]);
        u64 r1 = (u64)(i64)llround(ra[1][i]);
        u64 r2 = (u64)(i64)llround(ra[2][i]);
        u64 r3 = (u64)(i64)llround(ra[3][i]);
        c[i] = r0 + (r1 << 16) + (r2 << 32) + (r3 << 48);
    }
}

/* Exact Cached-B TFHE 64x16 -> 64 (B_hat is 4x16-bit cached, A is 1x16-bit small signed!) */
static void fft_double_4x1_u64_gadget_cached(u64 *c, const i64 *a_small, const FFTDoubleCachedB *cb, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[4096], out_l[4][4096];
    for (int i = 0; i < N; i++) ra[i] = (double)a_small[i];
    fft_double_fwd_real(pl->tmp_re[0], pl->tmp_im[0], ra, pl);
    for (int s = 0; s < 4; s++) {
        fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                             pl->tmp_re[0], pl->tmp_im[0],
                             cb->re[s], cb->im[s], M, 1);
        fft_double_inv_real(out_l[s], pl->acc_re[s], pl->acc_im[s], pl);
    }
    for (int i = 0; i < N; i++) {
        u64 r0 = (u64)(i64)llround(out_l[0][i]);
        u64 r1 = (u64)(i64)llround(out_l[1][i]);
        u64 r2 = (u64)(i64)llround(out_l[2][i]);
        u64 r3 = (u64)(i64)llround(out_l[3][i]);
        c[i] = r0 + (r1 << 16) + (r2 << 32) + (r3 << 48);
    }
}

/* ----------------------------------------------------------------------------
 * Exact 8-Limb (16-bit Signed Balanced Split) double FFT for Z_{2^128}[X]/(X^N+1)
 * 8 fwd + 36 pointwise complex muls + 8 inv (for 128x128)
 * 2 fwd + 15 pointwise complex muls + 8 inv (for cached-B 128x32 gadget!)
 * ---------------------------------------------------------------------------- */
static inline void split_u128_8x16(double limbs[8][4096], const u128 *a, int N) {
    for (int i = 0; i < N; i++) {
        u128 u = a[i];
        for (int l = 0; l < 8; l++) {
            int32_t v = (int16_t)((u64)u & 0xFFFFULL);
            limbs[l][i] = (double)v;
            u = (u - (u128)(i128)v) >> 16;
        }
    }
}

static void fft_double_cache_u128_8limb(FFTDoubleCachedB *cb, FFTDoublePlan *pl, const u128 *b) {
    cb->N = pl->N;
    cb->limbs = 8;
    double rb[8][4096];
    split_u128_8x16(rb, b, pl->N);
    for (int l = 0; l < 8; l++) {
        cb->re[l] = (double *)xalloc64((size_t)pl->M * sizeof(double));
        cb->im[l] = (double *)xalloc64((size_t)pl->M * sizeof(double));
        fft_double_fwd_real(cb->re[l], cb->im[l], rb[l], pl);
    }
}

static void fft_double_8limb_u128(u128 *c, const u128 *a, const u128 *b, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[8][4096], rb[8][4096];
    split_u128_8x16(ra, a, N);
    split_u128_8x16(rb, b, N);
    for (int l = 0; l < 8; l++) {
        fft_double_fwd_real(pl->tmp_re[l],  pl->tmp_im[l],  ra[l], pl);
        fft_double_fwd_real(pl->tmpb_re[l], pl->tmpb_im[l], rb[l], pl);
    }
    for (int s = 0; s < 8; s++) {
        for (int i = 0; i <= s; i++) {
            int j = s - i;
            fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                                 pl->tmp_re[i], pl->tmp_im[i],
                                 pl->tmpb_re[j], pl->tmpb_im[j], M, (i == 0));
        }
        fft_double_inv_real(ra[s], pl->acc_re[s], pl->acc_im[s], pl);
    }
    for (int i = 0; i < N; i++) {
        u128 acc = 0;
        for (int s = 0; s < 8; s++) {
            u128 v = (u128)(i128)llround(ra[s][i]);
            acc += (v << (16 * s));
        }
        c[i] = acc;
    }
}

static void fft_double_8limb_u128_cached(u128 *c, const u128 *a, const FFTDoubleCachedB *cb, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[8][4096];
    split_u128_8x16(ra, a, N);
    for (int l = 0; l < 8; l++) {
        fft_double_fwd_real(pl->tmp_re[l], pl->tmp_im[l], ra[l], pl);
    }
    for (int s = 0; s < 8; s++) {
        for (int i = 0; i <= s; i++) {
            int j = s - i;
            fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                                 pl->tmp_re[i], pl->tmp_im[i],
                                 cb->re[j], cb->im[j], M, (i == 0));
        }
        fft_double_inv_real(ra[s], pl->acc_re[s], pl->acc_im[s], pl);
    }
    for (int i = 0; i < N; i++) {
        u128 acc = 0;
        for (int s = 0; s < 8; s++) {
            u128 v = (u128)(i128)llround(ra[s][i]);
            acc += (v << (16 * s));
        }
        c[i] = acc;
    }
}

/* Exact Cached-B TFHE-128 128x32 -> 128 (B_hat is 8x16 cached, A is 2x16 signed!) */
static void fft_double_8x2_u128_gadget_cached(u128 *c, const i64 *a_small, const FFTDoubleCachedB *cb, FFTDoublePlan *pl) {
    const int N = pl->N;
    const int M = pl->M;
    double ra[2][4096], out_l[8][4096];
    for (int i = 0; i < N; i++) {
        u64 u = (u64)a_small[i];
        int32_t v0 = (int16_t)(u & 0xFFFFULL);
        i64 rem = (a_small[i] - (i64)v0) >> 16;
        ra[0][i] = (double)v0;
        ra[1][i] = (double)rem;
    }
    fft_double_fwd_real(pl->tmp_re[0], pl->tmp_im[0], ra[0], pl);
    fft_double_fwd_real(pl->tmp_re[1], pl->tmp_im[1], ra[1], pl);
    for (int s = 0; s < 8; s++) {
        fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                             pl->tmp_re[0], pl->tmp_im[0],
                             cb->re[s], cb->im[s], M, 1);
        if (s >= 1) {
            fft_double_pw_mulacc(pl->acc_re[s], pl->acc_im[s],
                                 pl->tmp_re[1], pl->tmp_im[1],
                                 cb->re[s - 1], cb->im[s - 1], M, 0);
        }
        fft_double_inv_real(out_l[s], pl->acc_re[s], pl->acc_im[s], pl);
    }
    for (int i = 0; i < N; i++) {
        u128 acc = 0;
        for (int s = 0; s < 8; s++) {
            u128 v = (u128)(i128)llround(out_l[s][i]);
            acc += (v << (16 * s));
        }
        c[i] = acc;
    }
}

/* Exact signed-remainder splitters for ALL signed i64 values (including INT64_MAX / INT64_MIN!).
 * Uses (u >> 16) + (v < 0) so u - v NEVER overflows i64, and leaves top limb unmasked in [-32768, 32768]. */
static inline void split_i64_4x16_exact(double *restrict l0, double *restrict l1,
                                        double *restrict l2, double *restrict l3,
                                        const i64 *restrict a, int N) {
    for (int i = 0; i < N; i++) {
        i64 u = a[i];
        int32_t v0 = (int16_t)((u64)u & 0xFFFFULL); u = (u >> 16) + (v0 < 0);
        int32_t v1 = (int16_t)((u64)u & 0xFFFFULL); u = (u >> 16) + (v1 < 0);
        int32_t v2 = (int16_t)((u64)u & 0xFFFFULL); u = (u >> 16) + (v2 < 0);
        l0[i] = (double)v0;
        l1[i] = (double)v1;
        l2[i] = (double)v2;
        l3[i] = (double)u; /* exact in [-32768, 32768] for ALL signed i64! */
    }
}

static inline void split_i64_3x16_exact(double *restrict l0, double *restrict l1,
                                        double *restrict l2, const i64 *restrict a, int N) {
    for (int i = 0; i < N; i++) {
        i64 u = a[i];
        int32_t v0 = (int16_t)((u64)u & 0xFFFFULL); u = (u >> 16) + (v0 < 0);
        int32_t v1 = (int16_t)((u64)u & 0xFFFFULL); u = (u >> 16) + (v1 < 0);
        l0[i] = (double)v0;
        l1[i] = (double)v1;
        l2[i] = (double)u;
    }
}

static inline void split_i64_2x16_exact(double *restrict l0, double *restrict l1,
                                        const i64 *restrict a, int N) {
    for (int i = 0; i < N; i++) {
        i64 u = a[i];
        int32_t v0 = (int16_t)((u64)u & 0xFFFFULL); u = (u >> 16) + (v0 < 0);
        l0[i] = (double)v0;
        l1[i] = (double)u;
    }
}

/* NEON vcvtnq_s64_f64 (round-to-nearest-even) multi-limb output reconstructors */
static inline void reconstruct_4limbs_u64_neon(u64 *restrict out, double *const out_l[4], int N) {
    for (int i = 0; i < N; i += 2) {
        int64x2_t v0 = vcvtnq_s64_f64(vld1q_f64(out_l[0] + i));
        int64x2_t v1 = vcvtnq_s64_f64(vld1q_f64(out_l[1] + i));
        int64x2_t v2 = vcvtnq_s64_f64(vld1q_f64(out_l[2] + i));
        int64x2_t v3 = vcvtnq_s64_f64(vld1q_f64(out_l[3] + i));
        out[i]   = (u64)vgetq_lane_s64(v0, 0) + ((u64)vgetq_lane_s64(v1, 0) << 16)
                 + ((u64)vgetq_lane_s64(v2, 0) << 32) + ((u64)vgetq_lane_s64(v3, 0) << 48);
        out[i+1] = (u64)vgetq_lane_s64(v0, 1) + ((u64)vgetq_lane_s64(v1, 1) << 16)
                 + ((u64)vgetq_lane_s64(v2, 1) << 32) + ((u64)vgetq_lane_s64(v3, 1) << 48);
    }
}

static inline void reconstruct_8limbs_u128_neon(u128 *restrict out, double *const out_l[8], int N) {
    for (int i = 0; i < N; i += 2) {
        int64x2_t v0 = vcvtnq_s64_f64(vld1q_f64(out_l[0] + i));
        int64x2_t v1 = vcvtnq_s64_f64(vld1q_f64(out_l[1] + i));
        int64x2_t v2 = vcvtnq_s64_f64(vld1q_f64(out_l[2] + i));
        int64x2_t v3 = vcvtnq_s64_f64(vld1q_f64(out_l[3] + i));
        int64x2_t v4 = vcvtnq_s64_f64(vld1q_f64(out_l[4] + i));
        int64x2_t v5 = vcvtnq_s64_f64(vld1q_f64(out_l[5] + i));
        int64x2_t v6 = vcvtnq_s64_f64(vld1q_f64(out_l[6] + i));
        int64x2_t v7 = vcvtnq_s64_f64(vld1q_f64(out_l[7] + i));
        out[i]   = (u128)(i128)vgetq_lane_s64(v0, 0) + ((u128)(i128)vgetq_lane_s64(v1, 0) << 16)
                 + ((u128)(i128)vgetq_lane_s64(v2, 0) << 32) + ((u128)(i128)vgetq_lane_s64(v3, 0) << 48)
                 + ((u128)(i128)vgetq_lane_s64(v4, 0) << 64) + ((u128)(i128)vgetq_lane_s64(v5, 0) << 80)
                 + ((u128)(i128)vgetq_lane_s64(v6, 0) << 96) + ((u128)(i128)vgetq_lane_s64(v7, 0) << 112);
        out[i+1] = (u128)(i128)vgetq_lane_s64(v0, 1) + ((u128)(i128)vgetq_lane_s64(v1, 1) << 16)
                 + ((u128)(i128)vgetq_lane_s64(v2, 1) << 32) + ((u128)(i128)vgetq_lane_s64(v3, 1) << 48)
                 + ((u128)(i128)vgetq_lane_s64(v4, 1) << 64) + ((u128)(i128)vgetq_lane_s64(v5, 1) << 80)
                 + ((u128)(i128)vgetq_lane_s64(v6, 1) << 96) + ((u128)(i128)vgetq_lane_s64(v7, 1) << 112);
    }
}

static inline void f64_mod_2_64_neon(u64 *restrict out, const double *restrict ra, int N) {
    const float64x2_t INV64 = vdupq_n_f64(5.42101086242752217003726400434970855712890625e-20);
    const float64x2_t TWO64 = vdupq_n_f64(18446744073709551616.0);
    for (int i = 0; i < N; i += 2) {
        float64x2_t x = vld1q_f64(ra + i);
        float64x2_t q = vrndnq_f64(vmulq_f64(x, INV64));
        float64x2_t rem = vfmsq_f64(x, q, TWO64);
        int64x2_t v = vcvtnq_s64_f64(rem);
        vst1q_u64(out + i, vreinterpretq_u64_s64(v));
    }
}

#endif /* PM1_ALGO_FFT_DOUBLE_H */
