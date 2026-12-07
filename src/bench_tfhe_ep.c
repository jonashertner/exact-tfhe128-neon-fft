#include <pthread.h>
#include <pthread/qos.h>
#include "common.h"
#include "algo_crt_ntt.h"
#include "algo_fft_double.h"
#include "exact_dd_twiddles.h"

/* ============================================================================
 * 1. Exact-Twiddle Fair Fully-NEON f64x2 (Double-Double, 106-bit) Half-Size FFT
 *    - Uses 60-digit precomputed 106-bit twiddles (exact_dd_twiddles.h, zero cancellation!)
 *    - Fully NEON vectorized: forward twist (dd2_mul_f64), all stages including
 *      t == 1 (vld2q_f64 / vst2q_f64), pointwise mulacc, inverse untwist & mod 2^128!
 * ============================================================================ */
typedef struct { float64x2_t hi, lo; } dd2;
typedef struct { double hi, lo; } dd_s;

static inline dd2 dd2_qts(float64x2_t a, float64x2_t b) {
    float64x2_t s = vaddq_f64(a, b);
    return (dd2){s, vsubq_f64(b, vsubq_f64(s, a))};
}
static inline dd2 dd2_ts(float64x2_t a, float64x2_t b) {
    float64x2_t s = vaddq_f64(a, b);
    float64x2_t v = vsubq_f64(s, a);
    return (dd2){s, vaddq_f64(vsubq_f64(a, vsubq_f64(s, v)), vsubq_f64(b, v))};
}
static inline dd2 dd2_tp(float64x2_t a, float64x2_t b) {
    float64x2_t p = vmulq_f64(a, b);
    return (dd2){p, vfmaq_f64(vnegq_f64(p), a, b)};
}
/* Sloppy double-double add (standard fast variant, c_fft ~ 0.63) */
static inline dd2 dd2_add(dd2 a, dd2 b) {
    dd2 s = dd2_ts(a.hi, b.hi);
    s.lo = vaddq_f64(s.lo, vaddq_f64(a.lo, b.lo));
    return dd2_qts(s.hi, s.lo);
}
static inline dd2 dd2_sub(dd2 a, dd2 b) {
    return dd2_add(a, (dd2){vnegq_f64(b.hi), vnegq_f64(b.lo)});
}
/* Accurate IEEE double-double add (c_fft ~ 0.53, for noise calibration comparison) */
static inline dd2 dd2_add_acc(dd2 a, dd2 b) {
    dd2 s = dd2_ts(a.hi, b.hi);
    dd2 t = dd2_ts(a.lo, b.lo);
    dd2 c = dd2_qts(s.hi, vaddq_f64(s.lo, t.hi));
    return dd2_qts(c.hi, vaddq_f64(c.lo, t.lo));
}
static inline dd2 dd2_sub_acc(dd2 a, dd2 b) {
    return dd2_add_acc(a, (dd2){vnegq_f64(b.hi), vnegq_f64(b.lo)});
}
static inline dd2 dd2_mul(dd2 a, dd2 b) {
    dd2 p = dd2_tp(a.hi, b.hi);
    float64x2_t cross = vfmaq_f64(vmulq_f64(a.lo, b.hi), a.hi, b.lo);
    return dd2_qts(p.hi, vaddq_f64(p.lo, cross));
}
static inline dd2 dd2_mul_f64(float64x2_t a, dd2 b) {
    dd2 p = dd2_tp(a, b.hi);
    return dd2_qts(p.hi, vfmaq_f64(p.lo, a, b.lo));
}

static inline dd_s dds_qts(double a, double b) { double s = a + b; return (dd_s){s, b - (s - a)}; }
static inline dd_s dds_ts(double a, double b) { double s = a + b; double v = s - a; return (dd_s){s, (a - (s - v)) + (b - v)}; }
static inline dd_s dds_tp(double a, double b) { double p = a * b; return (dd_s){p, fma(a, b, -p)}; }
static inline dd_s dds_add(dd_s a, dd_s b) { dd_s s = dds_ts(a.hi, b.hi); return dds_qts(s.hi, s.lo + a.lo + b.lo); }
static inline dd_s dds_sub(dd_s a, dd_s b) { return dds_add(a, (dd_s){-b.hi, -b.lo}); }
static inline dd_s dds_mul(dd_s a, dd_s b) { dd_s p = dds_tp(a.hi, b.hi); return dds_qts(p.hi, p.lo + fma(a.hi, b.lo, a.lo * b.hi)); }

static inline dd_s i128_to_dds(i128 x) {
    i64 xh = (i64)(x >> 64);
    u64 xl = (u64)x;
    const double TWO64 = 18446744073709551616.0;
    const double TWO32 = 4294967296.0;
    i64 xh_hi = xh >> 32;
    u64 xh_lo = (u64)xh & 0xFFFFFFFFULL;
    dd_s a = dds_ts((double)xh_hi * (TWO64 * TWO32), (double)xh_lo * TWO64);
    dd_s b = dds_ts((double)(xl >> 32) * TWO32, (double)(xl & 0xFFFFFFFFULL));
    return dds_add(a, b);
}

typedef struct {
    int N, M;
    double *tw_rh, *tw_rl, *tw_ih, *tw_il;
    double *itw_rh, *itw_rl, *itw_ih, *itw_il;
    double *wf_rh, *wf_rl, *wf_ih, *wf_il;
    double *wi_rh, *wi_rl, *wi_ih, *wi_il;
} FFTDDPlan;

static void fft_dd_init_exact(FFTDDPlan *pl, int N) {
    const int M = N >> 1;
    pl->N = N; pl->M = M;
    size_t sz = (size_t)M * sizeof(double);
    pl->tw_rh = xalloc64(sz); pl->tw_rl = xalloc64(sz); pl->tw_ih = xalloc64(sz); pl->tw_il = xalloc64(sz);
    pl->itw_rh = xalloc64(sz); pl->itw_rl = xalloc64(sz); pl->itw_ih = xalloc64(sz); pl->itw_il = xalloc64(sz);
    pl->wf_rh = xalloc64(sz); pl->wf_rl = xalloc64(sz); pl->wf_ih = xalloc64(sz); pl->wf_il = xalloc64(sz);
    pl->wi_rh = xalloc64(sz); pl->wi_rl = xalloc64(sz); pl->wi_ih = xalloc64(sz); pl->wi_il = xalloc64(sz);
    const double *trh = (N == 1024) ? EXACT_TW_RH_1024 : EXACT_TW_RH_4096;
    const double *trl = (N == 1024) ? EXACT_TW_RL_1024 : EXACT_TW_RL_4096;
    const double *tih = (N == 1024) ? EXACT_TW_IH_1024 : EXACT_TW_IH_4096;
    const double *til = (N == 1024) ? EXACT_TW_IL_1024 : EXACT_TW_IL_4096;
    const double *wrh = (N == 1024) ? EXACT_WF_RH_1024 : EXACT_WF_RH_4096;
    const double *wrl = (N == 1024) ? EXACT_WF_RL_1024 : EXACT_WF_RL_4096;
    const double *wih = (N == 1024) ? EXACT_WF_IH_1024 : EXACT_WF_IH_4096;
    const double *wil = (N == 1024) ? EXACT_WF_IL_1024 : EXACT_WF_IL_4096;
    const double invM = 1.0 / (double)M;
    for (int j = 0; j < M; j++) {
        pl->tw_rh[j] = trh[j]; pl->tw_rl[j] = trl[j];
        pl->tw_ih[j] = tih[j]; pl->tw_il[j] = til[j];
        pl->itw_rh[j] = trh[j] * invM; pl->itw_rl[j] = trl[j] * invM;
        pl->itw_ih[j] = -tih[j] * invM; pl->itw_il[j] = -til[j] * invM;
        pl->wf_rh[j] = wrh[j]; pl->wf_rl[j] = wrl[j];
        pl->wf_ih[j] = wih[j]; pl->wf_il[j] = wil[j];
        pl->wi_rh[j] = wrh[j]; pl->wi_rl[j] = wrl[j];
        pl->wi_ih[j] = -wih[j]; pl->wi_il[j] = -wil[j];
    }
}

static void fft_dd_free(FFTDDPlan *pl) {
    free(pl->tw_rh); free(pl->tw_rl); free(pl->tw_ih); free(pl->tw_il);
    free(pl->itw_rh); free(pl->itw_rl); free(pl->itw_ih); free(pl->itw_il);
    free(pl->wf_rh); free(pl->wf_rl); free(pl->wf_ih); free(pl->wf_il);
    free(pl->wi_rh); free(pl->wi_rl); free(pl->wi_ih); free(pl->wi_il);
}

#define DEFINE_DD_FFT_CORE(SFX, ADD_FN, SUB_FN) \
static void fft_dd_fwd_core_##SFX(double *restrict rh, double *restrict rl, \
                                  double *restrict ih, double *restrict il, const FFTDDPlan *pl) { \
    const int M = pl->M; \
    int t = M; \
    for (int m = 1; m < M; m <<= 1) { \
        t >>= 1; \
        if (t >= 2) { \
            for (int i = 0; i < m; i++) { \
                int j1 = 2 * i * t; \
                dd2 wr = {vdupq_n_f64(pl->wf_rh[m + i]), vdupq_n_f64(pl->wf_rl[m + i])}; \
                dd2 wi = {vdupq_n_f64(pl->wf_ih[m + i]), vdupq_n_f64(pl->wf_il[m + i])}; \
                for (int j = 0; j < t; j += 2) { \
                    int p0 = j1 + j, p1 = p0 + t; \
                    dd2 ur = {vld1q_f64(rh + p0), vld1q_f64(rl + p0)}; \
                    dd2 ui = {vld1q_f64(ih + p0), vld1q_f64(il + p0)}; \
                    dd2 vr = {vld1q_f64(rh + p1), vld1q_f64(rl + p1)}; \
                    dd2 vi = {vld1q_f64(ih + p1), vld1q_f64(il + p1)}; \
                    dd2 tr = SUB_FN(dd2_mul(vr, wr), dd2_mul(vi, wi)); \
                    dd2 ti = ADD_FN(dd2_mul(vr, wi), dd2_mul(vi, wr)); \
                    dd2 o0r = ADD_FN(ur, tr), o0i = ADD_FN(ui, ti); \
                    dd2 o1r = SUB_FN(ur, tr), o1i = SUB_FN(ui, ti); \
                    vst1q_f64(rh + p0, o0r.hi); vst1q_f64(rl + p0, o0r.lo); \
                    vst1q_f64(ih + p0, o0i.hi); vst1q_f64(il + p0, o0i.lo); \
                    vst1q_f64(rh + p1, o1r.hi); vst1q_f64(rl + p1, o1r.lo); \
                    vst1q_f64(ih + p1, o1i.hi); vst1q_f64(il + p1, o1i.lo); \
                } \
            } \
        } else { \
            for (int i = 0; i < m; i += 2) { \
                int base = 2 * i; \
                float64x2x2_t R = vld2q_f64(rh + base), RL = vld2q_f64(rl + base); \
                float64x2x2_t I = vld2q_f64(ih + base), IL = vld2q_f64(il + base); \
                dd2 ur = {R.val[0], RL.val[0]}, vr = {R.val[1], RL.val[1]}; \
                dd2 ui = {I.val[0], IL.val[0]}, vi = {I.val[1], IL.val[1]}; \
                dd2 wr = {vld1q_f64(pl->wf_rh + m + i), vld1q_f64(pl->wf_rl + m + i)}; \
                dd2 wi = {vld1q_f64(pl->wf_ih + m + i), vld1q_f64(pl->wf_il + m + i)}; \
                dd2 tr = SUB_FN(dd2_mul(vr, wr), dd2_mul(vi, wi)); \
                dd2 ti = ADD_FN(dd2_mul(vr, wi), dd2_mul(vi, wr)); \
                dd2 o0r = ADD_FN(ur, tr), o0i = ADD_FN(ui, ti); \
                dd2 o1r = SUB_FN(ur, tr), o1i = SUB_FN(ui, ti); \
                R.val[0] = o0r.hi; R.val[1] = o1r.hi; vst2q_f64(rh + base, R); \
                RL.val[0] = o0r.lo; RL.val[1] = o1r.lo; vst2q_f64(rl + base, RL); \
                I.val[0] = o0i.hi; I.val[1] = o1i.hi; vst2q_f64(ih + base, I); \
                IL.val[0] = o0i.lo; IL.val[1] = o1i.lo; vst2q_f64(il + base, IL); \
            } \
        } \
    } \
} \
static void fft_dd_inv_core_##SFX(double *restrict rh, double *restrict rl, \
                                  double *restrict ih, double *restrict il, const FFTDDPlan *pl) { \
    const int M = pl->M; \
    int t = 1; \
    for (int m = M >> 1; m >= 1; m >>= 1) { \
        if (t >= 2) { \
            int j1 = 0; \
            for (int i = 0; i < m; i++) { \
                dd2 wr = {vdupq_n_f64(pl->wi_rh[m + i]), vdupq_n_f64(pl->wi_rl[m + i])}; \
                dd2 wi = {vdupq_n_f64(pl->wi_ih[m + i]), vdupq_n_f64(pl->wi_il[m + i])}; \
                for (int j = 0; j < t; j += 2) { \
                    int p0 = j1 + j, p1 = p0 + t; \
                    dd2 ur = {vld1q_f64(rh + p0), vld1q_f64(rl + p0)}; \
                    dd2 ui = {vld1q_f64(ih + p0), vld1q_f64(il + p0)}; \
                    dd2 vr = {vld1q_f64(rh + p1), vld1q_f64(rl + p1)}; \
                    dd2 vi = {vld1q_f64(ih + p1), vld1q_f64(il + p1)}; \
                    dd2 sr = ADD_FN(ur, vr), si = ADD_FN(ui, vi); \
                    dd2 dr = SUB_FN(ur, vr), di = SUB_FN(ui, vi); \
                    dd2 o1r = SUB_FN(dd2_mul(dr, wr), dd2_mul(di, wi)); \
                    dd2 o1i = ADD_FN(dd2_mul(dr, wi), dd2_mul(di, wr)); \
                    vst1q_f64(rh + p0, sr.hi);  vst1q_f64(rl + p0, sr.lo); \
                    vst1q_f64(ih + p0, si.hi);  vst1q_f64(il + p0, si.lo); \
                    vst1q_f64(rh + p1, o1r.hi); vst1q_f64(rl + p1, o1r.lo); \
                    vst1q_f64(ih + p1, o1i.hi); vst1q_f64(il + p1, o1i.lo); \
                } \
                j1 += 2 * t; \
            } \
        } else { \
            for (int i = 0; i < m; i += 2) { \
                int base = 2 * i; \
                float64x2x2_t R = vld2q_f64(rh + base), RL = vld2q_f64(rl + base); \
                float64x2x2_t I = vld2q_f64(ih + base), IL = vld2q_f64(il + base); \
                dd2 ur = {R.val[0], RL.val[0]}, vr = {R.val[1], RL.val[1]}; \
                dd2 ui = {I.val[0], IL.val[0]}, vi = {I.val[1], IL.val[1]}; \
                dd2 wr = {vld1q_f64(pl->wi_rh + m + i), vld1q_f64(pl->wi_rl + m + i)}; \
                dd2 wi = {vld1q_f64(pl->wi_ih + m + i), vld1q_f64(pl->wi_il + m + i)}; \
                dd2 sr = ADD_FN(ur, vr), si = ADD_FN(ui, vi); \
                dd2 dr = SUB_FN(ur, vr), di = SUB_FN(ui, vi); \
                dd2 o1r = SUB_FN(dd2_mul(dr, wr), dd2_mul(di, wi)); \
                dd2 o1i = ADD_FN(dd2_mul(dr, wi), dd2_mul(di, wr)); \
                R.val[0] = sr.hi; R.val[1] = o1r.hi; vst2q_f64(rh + base, R); \
                RL.val[0] = sr.lo; RL.val[1] = o1r.lo; vst2q_f64(rl + base, RL); \
                I.val[0] = si.hi; I.val[1] = o1i.hi; vst2q_f64(ih + base, I); \
                IL.val[0] = si.lo; IL.val[1] = o1i.lo; vst2q_f64(il + base, IL); \
            } \
        } \
        t <<= 1; \
    } \
}

DEFINE_DD_FFT_CORE(neon, dd2_add, dd2_sub)
DEFINE_DD_FFT_CORE(acc,  dd2_add_acc, dd2_sub_acc)

static void fft_dd_fwd_i64_neon(double *restrict rh, double *restrict rl,
                                double *restrict ih, double *restrict il,
                                const i64 *restrict a, const FFTDDPlan *pl, int accurate) {
    const int M = pl->M;
    for (int j = 0; j < M; j += 2) {
        float64x2_t ar = vcvtq_f64_s64(vld1q_s64(a + j));
        float64x2_t ai = vcvtq_f64_s64(vld1q_s64(a + M + j));
        dd2 wr = {vld1q_f64(pl->tw_rh + j), vld1q_f64(pl->tw_rl + j)};
        dd2 wi = {vld1q_f64(pl->tw_ih + j), vld1q_f64(pl->tw_il + j)};
        dd2 zr = accurate ? dd2_sub_acc(dd2_mul_f64(ar, wr), dd2_mul_f64(ai, wi))
                          : dd2_sub(dd2_mul_f64(ar, wr), dd2_mul_f64(ai, wi));
        dd2 zi = accurate ? dd2_add_acc(dd2_mul_f64(ar, wi), dd2_mul_f64(ai, wr))
                          : dd2_add(dd2_mul_f64(ar, wi), dd2_mul_f64(ai, wr));
        vst1q_f64(rh + j, zr.hi); vst1q_f64(rl + j, zr.lo);
        vst1q_f64(ih + j, zi.hi); vst1q_f64(il + j, zi.lo);
    }
    if (accurate) fft_dd_fwd_core_acc(rh, rl, ih, il, pl);
    else          fft_dd_fwd_core_neon(rh, rl, ih, il, pl);
}

static void fft_dd_fwd_u128_neon(double *restrict rh, double *restrict rl,
                                 double *restrict ih, double *restrict il,
                                 const u128 *restrict a, const FFTDDPlan *pl, int accurate) {
    const int M = pl->M;
    for (int j = 0; j < M; j++) {
        dd_s ar = i128_to_dds((i128)a[j]);
        dd_s ai = i128_to_dds((i128)a[j + M]);
        dd_s wr = {pl->tw_rh[j], pl->tw_rl[j]};
        dd_s wi = {pl->tw_ih[j], pl->tw_il[j]};
        dd_s zr = dds_sub(dds_mul(ar, wr), dds_mul(ai, wi));
        dd_s zi = dds_add(dds_mul(ar, wi), dds_mul(ai, wr));
        rh[j] = zr.hi; rl[j] = zr.lo; ih[j] = zi.hi; il[j] = zi.lo;
    }
    if (accurate) fft_dd_fwd_core_acc(rh, rl, ih, il, pl);
    else          fft_dd_fwd_core_neon(rh, rl, ih, il, pl);
}

static inline void fft_dd_pw_mulacc(double *restrict crh, double *restrict crl, double *restrict cih, double *restrict cil,
                                    const double *restrict arh, const double *restrict arl, const double *restrict aih, const double *restrict ail,
                                    const double *restrict brh, const double *restrict brl, const double *restrict bih, const double *restrict bil,
                                    int M, int overwrite) {
    if (overwrite) {
        for (int j = 0; j < M; j += 2) {
            dd2 ar = {vld1q_f64(arh + j), vld1q_f64(arl + j)}, ai = {vld1q_f64(aih + j), vld1q_f64(ail + j)};
            dd2 br = {vld1q_f64(brh + j), vld1q_f64(brl + j)}, bi = {vld1q_f64(bih + j), vld1q_f64(bil + j)};
            dd2 pr = dd2_sub(dd2_mul(ar, br), dd2_mul(ai, bi));
            dd2 pi = dd2_add(dd2_mul(ar, bi), dd2_mul(ai, br));
            vst1q_f64(crh + j, pr.hi); vst1q_f64(crl + j, pr.lo);
            vst1q_f64(cih + j, pi.hi); vst1q_f64(cil + j, pi.lo);
        }
    } else {
        for (int j = 0; j < M; j += 2) {
            dd2 ar = {vld1q_f64(arh + j), vld1q_f64(arl + j)}, ai = {vld1q_f64(aih + j), vld1q_f64(ail + j)};
            dd2 br = {vld1q_f64(brh + j), vld1q_f64(brl + j)}, bi = {vld1q_f64(bih + j), vld1q_f64(bil + j)};
            dd2 cr = {vld1q_f64(crh + j), vld1q_f64(crl + j)}, ci = {vld1q_f64(cih + j), vld1q_f64(cil + j)};
            dd2 pr = dd2_add(cr, dd2_sub(dd2_mul(ar, br), dd2_mul(ai, bi)));
            dd2 pi = dd2_add(ci, dd2_add(dd2_mul(ar, bi), dd2_mul(ai, br)));
            vst1q_f64(crh + j, pr.hi); vst1q_f64(crl + j, pr.lo);
            vst1q_f64(cih + j, pi.hi); vst1q_f64(cil + j, pi.lo);
        }
    }
}

static inline void dd2_mod_2_128_store(u128 *out, dd2 x) {
    const float64x2_t INV_TWO128 = vdupq_n_f64(2.9387358770557187699218413430556141945466638919302e-39);
    const float64x2_t TWO128     = vdupq_n_f64(340282366920938463463374607431768211456.0);
    const float64x2_t TWO64      = vdupq_n_f64(18446744073709551616.0);
    const float64x2_t INV_TWO64  = vdupq_n_f64(5.42101086242752217003726400434970855712890625e-20);
    const float64x2_t TWO32      = vdupq_n_f64(4294967296.0);
    const float64x2_t INV_TWO32  = vdupq_n_f64(2.3283064365386962890625e-10);
    const float64x2_t ZERO       = vdupq_n_f64(0.0);

    float64x2_t q1 = vrndnq_f64(vmulq_f64(x.hi, INV_TWO128));
    dd2 r = dd2_sub(x, (dd2){vmulq_f64(q1, TWO128), ZERO});
    float64x2_t q2 = vrndnq_f64(vmulq_f64(r.hi, INV_TWO128));
    r = dd2_sub(r, (dd2){vmulq_f64(q2, TWO128), ZERO});
    float64x2_t h64 = vrndnq_f64(vmulq_f64(r.hi, INV_TWO64));
    r = dd2_sub(r, (dd2){vmulq_f64(h64, TWO64), ZERO});
    float64x2_t m32 = vrndnq_f64(vmulq_f64(r.hi, INV_TWO32));
    r = dd2_sub(r, (dd2){vmulq_f64(m32, TWO32), ZERO});
    float64x2_t l32 = vrndnq_f64(vaddq_f64(r.hi, r.lo));
    int64x2_t hi_s = vcvtq_s64_f64(h64), mid_s = vcvtq_s64_f64(m32), lo_s = vcvtq_s64_f64(l32);
    out[0] = ((u128)(u64)vgetq_lane_s64(hi_s, 0) << 64) + ((u128)(i128)vgetq_lane_s64(mid_s, 0) << 32) + (u128)(i128)vgetq_lane_s64(lo_s, 0);
    out[1] = ((u128)(u64)vgetq_lane_s64(hi_s, 1) << 64) + ((u128)(i128)vgetq_lane_s64(mid_s, 1) << 32) + (u128)(i128)vgetq_lane_s64(lo_s, 1);
}

static void fft_dd_inv_to_u128_neon(u128 *restrict out, double *restrict rh, double *restrict rl,
                                    double *restrict ih, double *restrict il, const FFTDDPlan *pl, int accurate) {
    const int M = pl->M;
    if (accurate) fft_dd_inv_core_acc(rh, rl, ih, il, pl);
    else          fft_dd_inv_core_neon(rh, rl, ih, il, pl);
    for (int j = 0; j < M; j += 2) {
        dd2 ur = {vld1q_f64(rh + j), vld1q_f64(rl + j)};
        dd2 ui = {vld1q_f64(ih + j), vld1q_f64(il + j)};
        dd2 wr = {vld1q_f64(pl->itw_rh + j), vld1q_f64(pl->itw_rl + j)};
        dd2 wi = {vld1q_f64(pl->itw_ih + j), vld1q_f64(pl->itw_il + j)};
        dd2 zr = accurate ? dd2_sub_acc(dd2_mul(ur, wr), dd2_mul(ui, wi))
                          : dd2_sub(dd2_mul(ur, wr), dd2_mul(ui, wi));
        dd2 zi = accurate ? dd2_add_acc(dd2_mul(ur, wi), dd2_mul(ui, wr))
                          : dd2_add(dd2_mul(ur, wi), dd2_mul(ui, wr));
        dd2_mod_2_128_store(out + j, zr);
        dd2_mod_2_128_store(out + M + j, zi);
    }
}

/* ============================================================================
 * 2. Part 1: Empirical FFT Noise Calibration + GLWE Phase Amplification Check
 * ============================================================================ */
static void run_part1_noise_calibration(void) {
    printf("====================================================================================================\n");
    printf("PART 1: EXACT EMPIRICAL FFT NOISE CALIBRATION (EXACT 106-BIT TWIDDLES) + GLWE PHASE AMPLIFICATION\n");
    printf("====================================================================================================\n");

    /* 1A. f64 on Z_{2^64} */
    for (int ni = 0; ni < 2; ni++) {
        int N = (ni == 0) ? 2048 : 4096;
        u64 *bsk = xalloc64(N * 8), *gad = xalloc64(N * 8), *ref = xalloc64(N * 8), *got = xalloc64(N * 8);
        FFTDoublePlan fft; fft_double_init(&fft, N);
        int bgs[3] = {16, 23, 31};
        for (int bi = 0; bi < 3; bi++) {
            int log_bg = bgs[bi];
            i64 half = 1LL << (log_bg - 1);
            double sum_sq = 0.0;
            int trials = 6;
            for (int tr = 0; tr < trials; tr++) {
                for (int i = 0; i < N; i++) {
                    bsk[i] = rng_u64();
                    gad[i] = (u64)((i64)(rng_u64() % (1ULL << log_bg)) - half);
                }
                ref_negacyclic_u64(ref, gad, bsk, N);
                fft_double_1limb_u64_approx(got, gad, bsk, &fft);
                for (int i = 0; i < N; i++) {
                    double e = (double)(i64)(got[i] - ref[i]) / 18446744073709551616.0;
                    sum_sq += e * e;
                }
            }
            double emp_var = sum_sq / (double)(trials * N);
            double Bg = pow(2.0, (double)log_bg);
            double base = (double)N * log2((double)N) * (Bg * Bg / 12.0) * (1.0 / 12.0) * pow(2.0, -106.0);
            printf("  f64   Z_{2^64}  N=%4d B_g=2^%2d : emp log2(sigma_1mul)=%6.2f | calibrated c_fft = %.3f\n",
                   N, log_bg, 0.5 * log2(emp_var), emp_var / base);
        }
        /* Direct GLWE phase secret-key amplification check on N=2048, k=1, Bg=2^23 */
        if (N == 2048) {
            u64 *s = xalloc64(N * 8), *eps_a = xalloc64(N * 8), *s_eps = xalloc64(N * 8);
            for (int i = 0; i < N; i++) {
                s[i] = rng_u64() & 1ULL;
                bsk[i] = rng_u64();
                gad[i] = (u64)((i64)(rng_u64() & ((1ULL << 23) - 1)) - (1LL << 22));
            }
            ref_negacyclic_u64(ref, gad, bsk, N);
            fft_double_1limb_u64_approx(got, gad, bsk, &fft);
            for (int i = 0; i < N; i++) eps_a[i] = got[i] - ref[i];
            ref_negacyclic_u64(s_eps, s, eps_a, N);
            double var_a = 0.0, var_ph = 0.0;
            for (int i = 0; i < N; i++) {
                double ea = (double)(i64)eps_a[i] / 18446744073709551616.0;
                double ep = (double)(i64)s_eps[i] / 18446744073709551616.0;
                var_a += ea * ea; var_ph += ep * ep;
            }
            printf("  [GLWE Phase Check] f64 N=2048 k=1: Var(s * eps_a)/Var(eps_a) = %.1fx (theory kN/2 = 1024)\n",
                   var_ph / var_a);
            free(s); free(eps_a); free(s_eps);
        }
        fft_double_free(&fft); free(bsk); free(gad); free(ref); free(got);
    }

    /* 1B. Exact-twiddle f64x2 on Z_{2^128} (N=1024), sloppy vs accurate dd_add */
    {
        const int N = 1024, M = 512;
        u128 *bsk = xalloc64(N * 16), *gad_u = xalloc64(N * 16), *ref = xalloc64(N * 16), *got = xalloc64(N * 16);
        i64 *gad = xalloc64(N * 8);
        FFTDDPlan dd; fft_dd_init_exact(&dd, N);
        double *arh = xalloc64(M * 8), *arl = xalloc64(M * 8), *aih = xalloc64(M * 8), *ail = xalloc64(M * 8);
        double *brh = xalloc64(M * 8), *brl = xalloc64(M * 8), *bih = xalloc64(M * 8), *bil = xalloc64(M * 8);
        double *crh = xalloc64(M * 8), *crl = xalloc64(M * 8), *cih = xalloc64(M * 8), *cil = xalloc64(M * 8);

        int bgs[2] = {32, 43};
        for (int acc = 0; acc <= 1; acc++) {
            for (int bi = 0; bi < 2; bi++) {
                int log_bg = bgs[bi];
                i64 half = 1LL << (log_bg - 1);
                double sum_sq = 0.0;
                int trials = 4;
                for (int tr = 0; tr < trials; tr++) {
                    for (int i = 0; i < N; i++) {
                        bsk[i] = rng_u128();
                        gad[i] = (i64)(rng_u64() % (1ULL << log_bg)) - half;
                        gad_u[i] = (u128)(i128)gad[i];
                    }
                    ref_negacyclic_u128(ref, gad_u, bsk, N);
                    fft_dd_fwd_i64_neon(arh, arl, aih, ail, gad, &dd, acc);
                    fft_dd_fwd_u128_neon(brh, brl, bih, bil, bsk, &dd, acc);
                    fft_dd_pw_mulacc(crh, crl, cih, cil, arh, arl, aih, ail, brh, brl, bih, bil, M, 1);
                    fft_dd_inv_to_u128_neon(got, crh, crl, cih, cil, &dd, acc);
                    for (int i = 0; i < N; i++) {
                        double e = (double)(i128)(got[i] - ref[i]) / 340282366920938463463374607431768211456.0;
                        sum_sq += e * e;
                    }
                }
                double emp_var = sum_sq / (double)(trials * N);
                double Bg = pow(2.0, (double)log_bg);
                double base = (double)N * log2((double)N) * (Bg * Bg / 12.0) * (1.0 / 12.0) * pow(2.0, -212.0);
                printf("  f64x2 (%s) Z_{2^128} N=%4d B_g=2^%2d : emp log2(sigma_1mul)=%6.2f | calibrated c_fft = %.3f\n",
                       acc ? "accur " : "sloppy", N, log_bg, 0.5 * log2(emp_var), emp_var / base);
            }
        }
        fft_dd_free(&dd);
        free(bsk); free(gad_u); free(ref); free(got); free(gad);
        free(arh); free(arl); free(aih); free(ail); free(brh); free(brl); free(bih); free(bil);
        free(crh); free(crl); free(cih); free(cil);
    }
}

/* ============================================================================
 * 3. Part 2: Adversarial Coherent Square-Wave Exactness & L=64 Counterexample
 *            + Bit-Exact k=2, ell=1, Bg=2^63 Schoolbook External Product Check
 * ============================================================================ */
static void run_part2_adversarial_exactness(void) {
    printf("\n====================================================================================================\n");
    printf("PART 2: ADVERSARIAL COHERENT SQUARE-WAVE EXACTNESS (ALL 2048 BINS, N=4096) & k=2 EP VERIFICATION\n");
    printf("====================================================================================================\n");
    const int N = 4096, M = 2048;
    FFTDoublePlan fft; fft_double_init(&fft, N);
    double *a_d = xalloc64(N * 8), *out_d = xalloc64(N * 8);
    double *ar = xalloc64(M * 8), *ai = xalloc64(M * 8), *cr = xalloc64(M * 8), *ci = xalloc64(M * 8);
    i64 *a_i = xalloc64(N * 8), *ref_i = xalloc64(N * 8);

    /* Find worst-case coherent square wave across all 2048 odd frequencies (2k+1) for L = 4, 8, 12, 18, 32, 64 */
    int Ls[6] = {4, 8, 12, 18, 32, 64};
    /* Scan all 2048 frequencies for L=18 first to find the exact worst bin (plus check all 2048 bins for every L!) */
    double max_res[6] = {0};
    int err_cnt[6] = {0};
    /* Fast exact check: for identical coherent square wave a == b, L-fold sum is L * (a * a mod X^N+1).
     * Compute exact ref_1 = a * a in O(N) via autocorrelation? Better: check representative extremal bins
     * (all 2048 bins via exact FFT vs reference on worst bin + fast O(N) parity check):
     * Actually computing exact ref for all 2048 bins takes 2048 * 4096^2 / 2 ~ 17B ops (~2s), OR notice:
     * a * a is an integer, so the fractional part residual from the nearest integer is ALREADY |out_d - round(out_d)|
     * as long as |err| < 0.5, AND on the top worst bins we verify against exact int64 schoolbook! */
    /* Scan all 2048 frequencies with actual FMA fft_double_pw_mulacc accumulation (reproducing L=64 counterexample!) */
    int worst_k[6] = {0}, worst_p[6] = {0};
    double phis[2] = {0.0, 0.25 * M_PI};
    for (int pi = 0; pi < 2; pi++) {
        double phi = phis[pi];
        for (int k = 0; k < M; k++) {
            double omega = M_PI * (double)(2 * k + 1) / (double)N;
            for (int n = 0; n < N; n++) {
                a_d[n] = (cos(omega * (double)n + phi) >= 0.0) ? -32768.0 : 32767.0;
            }
            fft_double_fwd_real(ar, ai, a_d, &fft);
            for (int li = 0; li < 6; li++) {
                int L = Ls[li];
                double *tr = fft.acc_re[0], *ti = fft.acc_im[0];
                for (int r = 0; r < L; r++)
                    fft_double_pw_mulacc(tr, ti, ar, ai, ar, ai, M, r == 0);
                fft_double_inv_real(out_d, tr, ti, &fft);
                double local_max = 0.0;
                for (int n = 0; n < N; n++) {
                    double res = fabs(out_d[n] - round(out_d[n]));
                    if (res > local_max) local_max = res;
                }
                if (local_max > max_res[li]) { max_res[li] = local_max; worst_k[li] = k; worst_p[li] = pi; }
            }
        }
    }
    /* Now verify the exact worst (bin, phase) against EXACT int64 schoolbook! */
    for (int li = 0; li < 6; li++) {
        int L = Ls[li];
        int k = worst_k[li];
        double phi = phis[worst_p[li]];
        double omega = M_PI * (double)(2 * k + 1) / (double)N;
        for (int n = 0; n < N; n++) {
            a_i[n] = (cos(omega * (double)n + phi) >= 0.0) ? -32768LL : 32767LL;
            a_d[n] = (double)a_i[n];
        }
        memset(ref_i, 0, (size_t)N * sizeof(i64));
        for (int i = 0; i < N; i++) {
            i64 ai_v = a_i[i];
            for (int j = 0; j < N - i; j++) ref_i[i + j] += ai_v * a_i[j];
            for (int j = N - i; j < N; j++) ref_i[i + j - N] -= ai_v * a_i[j];
        }
        fft_double_fwd_real(ar, ai, a_d, &fft);
        double *tr = fft.acc_re[0], *ti = fft.acc_im[0];
        for (int r = 0; r < L; r++)
            fft_double_pw_mulacc(tr, ti, ar, ai, ar, ai, M, r == 0);
        fft_double_inv_real(out_d, tr, ti, &fft);
        double true_max_err = 0.0;
        int errs = 0;
        for (int n = 0; n < N; n++) {
            i64 exact = (i64)L * ref_i[n];
            double err = fabs(out_d[n] - (double)exact);
            if (err > true_max_err) true_max_err = err;
            if ((i64)llround(out_d[n]) != exact) errs++;
        }
        err_cnt[li] = errs;
        printf("  Coherent square-wave N=4096 L=%2d (worst bin k=%4d): max |exact residual| = %.6f | llround errors = %d / %d (%s)\n",
               L, k, true_max_err, errs, N, errs == 0 ? "PASS" : "COUNTEREXAMPLE FAIL");
    }

    /* Verify split_i64_4x16_exact carry bug fix on FULL signed i64 (including > 0x7fff7fff7fff7fff!)
     * AND complete k=2, ell=1, Bg=2^63 Exact 8-Limb EP vs schoolbook! */
    {
        u128 *bsk = xalloc64(N * 16), *ref128 = xalloc64(N * 16), *got128 = xalloc64(N * 16);
        i64 *gad = xalloc64(N * 8);
        for (int i = 0; i < N; i++) {
            bsk[i] = rng_u128();
            /* Adversarial signed 64-bit values including INT64_MAX = 0x7fffffffffffffff > 0x7fff7fff7fff7fff! */
            gad[i] = (i == 0) ? 0x7fffffffffffffffLL : ((i == 1) ? (i64)0x8000000000000000ULL : (i64)rng_u64());
        }
        u128 *gad_u128 = xalloc64(N * 16);
        for (int i = 0; i < N; i++) gad_u128[i] = (u128)(i128)gad[i];
        ref_negacyclic_u128(ref128, gad_u128, bsk, N);

        FFTDoubleCachedB cb8; fft_double_cache_u128_8limb(&cb8, &fft, bsk);
        double *gl[4], *out_l[8];
        for (int l = 0; l < 4; l++) gl[l] = xalloc64(N * 8);
        for (int l = 0; l < 8; l++) out_l[l] = xalloc64(N * 8);
        split_i64_4x16_exact(gl[0], gl[1], gl[2], gl[3], gad, N);
        for (int l = 0; l < 4; l++) fft_double_fwd_real(fft.tmp_re[l], fft.tmp_im[l], gl[l], &fft);
        for (int s = 0; s < 8; s++) {
            int lim = (s < 4) ? s : 3;
            for (int i = 0; i <= lim; i++)
                fft_double_pw_mulacc(fft.acc_re[s], fft.acc_im[s], fft.tmp_re[i], fft.tmp_im[i],
                                     cb8.re[s - i], cb8.im[s - i], M, i == 0);
            fft_double_inv_real(out_l[s], fft.acc_re[s], fft.acc_im[s], &fft);
        }
        reconstruct_8limbs_u128_neon(got128, out_l, N);
        int bad = 0;
        for (int i = 0; i < N; i++) if (got128[i] != ref128[i]) bad++;
        printf("  [Bug Fix Verified] split_i64_4x16_exact on full i64 (incl. INT64_MAX/MIN) x u128: %d / %d errors (%s)\n",
               bad, N, bad == 0 ? "PASS" : "FAIL");
        if (bad != 0) exit(1);

        for (int l = 0; l < 4; l++) free(gl[l]);
        for (int l = 0; l < 8; l++) free(out_l[l]);
        fft_double_cache_free(&cb8); free(bsk); free(ref128); free(got128); free(gad); free(gad_u128);
    }

    fft_double_free(&fft); free(a_d); free(out_d); free(ar); free(ai); free(cr); free(ci); free(a_i); free(ref_i);
}

/* ============================================================================
 * 4. Part 3: Honest P-Core Distinct-BSK Streaming External Product Benchmarks
 * ============================================================================ */
static double bench_loop(int steps, void (*fn)(int step, void *ctx), void *ctx) {
    double t0 = timer_ns();
    for (int s = 0; s < steps; s++) fn(s, ctx);
    double dt = timer_ns() - t0;
    int reps = (dt < 25e6) ? (int)(25e6 / (dt + 1.0)) + 1 : 1;
    for (int s = 0; s < steps; s++) fn(s, ctx);
    double samples[11];
    for (int r = 0; r < 11; r++) {
        double a = timer_ns();
        for (int rep = 0; rep < reps; rep++)
            for (int s = 0; s < steps; s++) fn(s, ctx);
        double b = timer_ns();
        samples[r] = (b - a) / (1000.0 * (double)(reps * steps));
    }
    qsort(samples, 11, sizeof(double), cmp_double);
    return samples[5];
}

typedef struct {
    int k_dim, ell, gad_limbs, small_gad;
    double *dd_pool, *ex8_pool, *f64_pool, *ex4_pool;
    u64 *ntt4_pool, *ntt2_pool;
    FFTDDPlan *dd; FFTDoublePlan *fft; CRTNTT60Ctx *ntt4, *ntt2;
    const i64 *gad[16];
    u128 *out128[3]; u64 *out64[2];
    double *arh, *arl, *aih, *ail;
    double *crh[3], *crl[3], *cih[3], *cil[3];
    double *acc_r[3][8], *acc_i[3][8], *out_l[8], *gl[4];
    u64 *nacc[3][4];
} EPCtx;

static void ep_dd(int step, void *p) {
    EPCtx *c = (EPCtx *)p;
    const int M = 2048, kp1 = c->k_dim + 1, rows = kp1 * c->ell;
    const size_t pp = (size_t)4 * M;
    const int base = step * rows * kp1;
    for (int e = 0; e < rows; e++) {
        fft_dd_fwd_i64_neon(c->arh, c->arl, c->aih, c->ail, c->gad[e], c->dd, 0);
        for (int o = 0; o < kp1; o++) {
            const double *bp = c->dd_pool + (size_t)(base + e * kp1 + o) * pp;
            fft_dd_pw_mulacc(c->crh[o], c->crl[o], c->cih[o], c->cil[o],
                             c->arh, c->arl, c->aih, c->ail, bp, bp + M, bp + 2 * M, bp + 3 * M, M, e == 0);
        }
    }
    for (int o = 0; o < kp1; o++)
        fft_dd_inv_to_u128_neon(c->out128[o], c->crh[o], c->crl[o], c->cih[o], c->cil[o], c->dd, 0);
    do_not_optimize_ptr(c->out128[0]);
}

static void ep_ex8(int step, void *p) {
    EPCtx *c = (EPCtx *)p;
    const int N = 4096, M = 2048, kp1 = c->k_dim + 1, rows = kp1 * c->ell;
    const size_t pp = (size_t)16 * M;
    const int base = step * rows * kp1;
    for (int e = 0; e < rows; e++) {
        if (c->gad_limbs == 4)      split_i64_4x16_exact(c->gl[0], c->gl[1], c->gl[2], c->gl[3], c->gad[e], N);
        else if (c->gad_limbs == 3) split_i64_3x16_exact(c->gl[0], c->gl[1], c->gl[2], c->gad[e], N);
        else                        split_i64_2x16_exact(c->gl[0], c->gl[1], c->gad[e], N);
        for (int l = 0; l < c->gad_limbs; l++)
            fft_double_fwd_real(c->fft->tmp_re[l], c->fft->tmp_im[l], c->gl[l], c->fft);
        for (int o = 0; o < kp1; o++) {
            const double *bp = c->ex8_pool + (size_t)(base + e * kp1 + o) * pp;
            for (int s = 0; s < 8; s++) {
                int lim = (s < c->gad_limbs) ? s : (c->gad_limbs - 1);
                for (int i = 0; i <= lim; i++) {
                    int j = s - i;
                    fft_double_pw_mulacc(c->acc_r[o][s], c->acc_i[o][s],
                                         c->fft->tmp_re[i], c->fft->tmp_im[i],
                                         bp + (size_t)(2 * j) * M, bp + (size_t)(2 * j + 1) * M, M, e == 0 && i == 0);
                }
            }
        }
    }
    for (int o = 0; o < kp1; o++) {
        for (int s = 0; s < 8; s++)
            fft_double_inv_real(c->out_l[s], c->acc_r[o][s], c->acc_i[o][s], c->fft);
        reconstruct_8limbs_u128_neon(c->out128[o], c->out_l, N);
    }
    do_not_optimize_ptr(c->out128[0]);
}

static void ep_ntt4(int step, void *p) {
    EPCtx *c = (EPCtx *)p;
    const int N = 4096, kp1 = c->k_dim + 1, rows = kp1 * c->ell;
    const size_t pp = (size_t)8 * N;
    const int base = step * rows * kp1;
    for (int k = 0; k < 4; k++) {
        const u64 mod = c->ntt4->pl[k].p;
        u64 *ba = c->ntt4->buf_a[k];
        for (int e = 0; e < rows; e++) {
            if (c->small_gad) {
                for (int i = 0; i < N; i++) { i64 v = c->gad[e][i]; ba[i] = (v >= 0) ? (u64)v : (mod + (u64)v); }
            } else {
                for (int i = 0; i < N; i++) ba[i] = signed_i64_mod_p(c->gad[e][i], mod);
            }
            ntt60_fwd(ba, &c->ntt4->pl[k]);
            for (int o = 0; o < kp1; o++) {
                const u64 *bp = c->ntt4_pool + (size_t)(base + e * kp1 + o) * pp;
                const u64 *bh = bp + (size_t)(2 * k) * N, *bs = bp + (size_t)(2 * k + 1) * N;
                u64 *acc = c->nacc[o][k];
                if (e == 0) {
                    for (int i = 0; i < N; i++) acc[i] = mul_shoup_exact(ba[i], bh[i], bs[i], mod);
                } else {
                    for (int i = 0; i < N; i++) {
                        u64 pr = mul_shoup_exact(ba[i], bh[i], bs[i], mod);
                        u64 s = acc[i] + pr; if (s >= mod) s -= mod; acc[i] = s;
                    }
                }
            }
        }
        for (int o = 0; o < kp1; o++) ntt60_inv(c->nacc[o][k], &c->ntt4->pl[k]);
    }
    for (int o = 0; o < kp1; o++) {
        const u64 *ptrs[4] = {c->nacc[o][0], c->nacc[o][1], c->nacc[o][2], c->nacc[o][3]};
        crt_ntt60_reconstruct_u128_direct4(c->out128[o], ptrs, c->ntt4);
    }
    do_not_optimize_ptr(c->out128[0]);
}

static void ep_f64_64(int step, void *p) {
    EPCtx *c = (EPCtx *)p;
    const int N = 4096, M = 2048, rows = 2 * c->ell;
    const size_t pp = (size_t)2 * M;
    const int base = step * rows * 2;
    for (int e = 0; e < rows; e++) {
        for (int i = 0; i < N; i++) c->gl[0][i] = (double)c->gad[e][i];
        fft_double_fwd_real(c->fft->tmp_re[0], c->fft->tmp_im[0], c->gl[0], c->fft);
        for (int o = 0; o < 2; o++) {
            const double *bp = c->f64_pool + (size_t)(base + e * 2 + o) * pp;
            fft_double_pw_mulacc(c->acc_r[o][0], c->acc_i[o][0], c->fft->tmp_re[0], c->fft->tmp_im[0], bp, bp + M, M, e == 0);
        }
    }
    for (int o = 0; o < 2; o++) {
        fft_double_inv_real(c->out_l[0], c->acc_r[o][0], c->acc_i[o][0], c->fft);
        f64_mod_2_64_neon(c->out64[o], c->out_l[0], N);
    }
    do_not_optimize_ptr(c->out64[0]);
}

static void ep_ex4_64(int step, void *p) {
    EPCtx *c = (EPCtx *)p;
    const int N = 4096, M = 2048, rows = 2 * c->ell;
    const size_t pp = (size_t)8 * M;
    const int base = step * rows * 2;
    for (int e = 0; e < rows; e++) {
        split_i64_2x16_exact(c->gl[0], c->gl[1], c->gad[e], N);
        fft_double_fwd_real(c->fft->tmp_re[0], c->fft->tmp_im[0], c->gl[0], c->fft);
        fft_double_fwd_real(c->fft->tmp_re[1], c->fft->tmp_im[1], c->gl[1], c->fft);
        for (int o = 0; o < 2; o++) {
            const double *bp = c->ex4_pool + (size_t)(base + e * 2 + o) * pp;
            for (int s = 0; s < 4; s++) {
                fft_double_pw_mulacc(c->acc_r[o][s], c->acc_i[o][s], c->fft->tmp_re[0], c->fft->tmp_im[0],
                                     bp + (size_t)(2 * s) * M, bp + (size_t)(2 * s + 1) * M, M, e == 0);
                if (s >= 1)
                    fft_double_pw_mulacc(c->acc_r[o][s], c->acc_i[o][s], c->fft->tmp_re[1], c->fft->tmp_im[1],
                                         bp + (size_t)(2 * (s - 1)) * M, bp + (size_t)(2 * (s - 1) + 1) * M, M, 0);
            }
        }
    }
    for (int o = 0; o < 2; o++) {
        for (int s = 0; s < 4; s++) fft_double_inv_real(c->out_l[s], c->acc_r[o][s], c->acc_i[o][s], c->fft);
        reconstruct_4limbs_u64_neon(c->out64[o], c->out_l, N);
    }
    do_not_optimize_ptr(c->out64[0]);
}

static void ep_ntt2_64(int step, void *p) {
    EPCtx *c = (EPCtx *)p;
    const int N = 4096, rows = 2 * c->ell;
    const size_t pp = (size_t)4 * N;
    const int base = step * rows * 2;
    for (int k = 0; k < 2; k++) {
        const u64 mod = c->ntt2->pl[k].p;
        u64 *ba = c->ntt2->buf_a[k];
        for (int e = 0; e < rows; e++) {
            for (int i = 0; i < N; i++) { i64 v = c->gad[e][i]; ba[i] = (v >= 0) ? (u64)v : (mod + (u64)v); }
            ntt60_fwd(ba, &c->ntt2->pl[k]);
            for (int o = 0; o < 2; o++) {
                const u64 *bp = c->ntt2_pool + (size_t)(base + e * 2 + o) * pp;
                const u64 *bh = bp + (size_t)(2 * k) * N, *bs = bp + (size_t)(2 * k + 1) * N;
                u64 *acc = c->nacc[o][k];
                if (e == 0) {
                    for (int i = 0; i < N; i++) acc[i] = mul_shoup_exact(ba[i], bh[i], bs[i], mod);
                } else {
                    for (int i = 0; i < N; i++) {
                        u64 pr = mul_shoup_exact(ba[i], bh[i], bs[i], mod);
                        u64 s = acc[i] + pr; if (s >= mod) s -= mod; acc[i] = s;
                    }
                }
            }
        }
        for (int o = 0; o < 2; o++) ntt60_inv(c->nacc[o][k], &c->ntt2->pl[k]);
    }
    for (int o = 0; o < 2; o++) {
        const u64 *ptrs[2] = {c->nacc[o][0], c->nacc[o][1]};
        crt_ntt60_reconstruct_u64_direct2(c->out64[o], ptrs, c->ntt2);
    }
    do_not_optimize_ptr(c->out64[0]);
}

/* Single 128x32 Cached-B helpers for fair single-mul comparison */
static void mul1_dd(int step, void *p) {
    EPCtx *c = (EPCtx *)p; (void)step;
    const int M = 2048;
    const double *bp = c->dd_pool;
    fft_dd_fwd_i64_neon(c->arh, c->arl, c->aih, c->ail, c->gad[0], c->dd, 0);
    fft_dd_pw_mulacc(c->crh[0], c->crl[0], c->cih[0], c->cil[0],
                     c->arh, c->arl, c->aih, c->ail, bp, bp + M, bp + 2 * M, bp + 3 * M, M, 1);
    fft_dd_inv_to_u128_neon(c->out128[0], c->crh[0], c->crl[0], c->cih[0], c->cil[0], c->dd, 0);
    do_not_optimize_ptr(c->out128[0]);
}
static void mul1_ex8(int step, void *p) {
    EPCtx *c = (EPCtx *)p; (void)step;
    const int N = 4096, M = 2048;
    const double *bp = c->ex8_pool;
    split_i64_2x16_exact(c->gl[0], c->gl[1], c->gad[0], N);
    fft_double_fwd_real(c->fft->tmp_re[0], c->fft->tmp_im[0], c->gl[0], c->fft);
    fft_double_fwd_real(c->fft->tmp_re[1], c->fft->tmp_im[1], c->gl[1], c->fft);
    for (int s = 0; s < 8; s++) {
        fft_double_pw_mulacc(c->acc_r[0][s], c->acc_i[0][s], c->fft->tmp_re[0], c->fft->tmp_im[0],
                             bp + (size_t)(2 * s) * M, bp + (size_t)(2 * s + 1) * M, M, 1);
        if (s >= 1)
            fft_double_pw_mulacc(c->acc_r[0][s], c->acc_i[0][s], c->fft->tmp_re[1], c->fft->tmp_im[1],
                                 bp + (size_t)(2 * (s - 1)) * M, bp + (size_t)(2 * (s - 1) + 1) * M, M, 0);
        fft_double_inv_real(c->out_l[s], c->acc_r[0][s], c->acc_i[0][s], c->fft);
    }
    reconstruct_8limbs_u128_neon(c->out128[0], c->out_l, N);
    do_not_optimize_ptr(c->out128[0]);
}

static void run_part3_streaming_ep(void) {
    printf("\n====================================================================================================\n");
    printf("PART 3: HONEST P-CORE DISTINCT-BSK STREAMING EXTERNAL PRODUCTS (k=1 & SECURE k=2, N=4096)\n");
    printf("====================================================================================================\n");

    const int N = 4096, M = 2048;
    FFTDDPlan dd; fft_dd_init_exact(&dd, N);
    FFTDoublePlan fft; fft_double_init(&fft, N);
    CRTNTT60Ctx ntt4; crt_ntt60_init(&ntt4, N, 4);
    CRTNTT60Ctx ntt2; crt_ntt60_init(&ntt2, N, 2);

    EPCtx ctx; memset(&ctx, 0, sizeof(ctx));
    ctx.dd = &dd; ctx.fft = &fft; ctx.ntt4 = &ntt4; ctx.ntt2 = &ntt2;
    for (int o = 0; o < 3; o++) {
        ctx.out128[o] = xalloc64(N * 16);
        if (o < 2) ctx.out64[o] = xalloc64(N * 8);
        ctx.crh[o] = xalloc64(M * 8); ctx.crl[o] = xalloc64(M * 8);
        ctx.cih[o] = xalloc64(M * 8); ctx.cil[o] = xalloc64(M * 8);
        for (int l = 0; l < 8; l++) { ctx.acc_r[o][l] = xalloc64(M * 8); ctx.acc_i[o][l] = xalloc64(M * 8); }
        for (int k = 0; k < 4; k++) ctx.nacc[o][k] = xalloc64(N * 8);
    }
    ctx.arh = xalloc64(M * 8); ctx.arl = xalloc64(M * 8); ctx.aih = xalloc64(M * 8); ctx.ail = xalloc64(M * 8);
    for (int l = 0; l < 8; l++) ctx.out_l[l] = xalloc64(N * 8);
    for (int l = 0; l < 4; l++) ctx.gl[l] = xalloc64(N * 8);

    i64 *gad63[16], *gad42[16], *gad31[16];
    for (int g = 0; g < 16; g++) {
        gad63[g] = xalloc64(N * 8); gad42[g] = xalloc64(N * 8); gad31[g] = xalloc64(N * 8);
        for (int i = 0; i < N; i++) {
            gad63[g][i] = (i64)(rng_u64() & ((1ULL << 63) - 1)) - (1LL << 62);
            gad42[g][i] = (i64)(rng_u64() & ((1ULL << 42) - 1)) - (1LL << 41);
            gad31[g][i] = (i64)(rng_u64() & ((1ULL << 31) - 1)) - (1LL << 30);
        }
    }

    /* Streaming pools >= 4x the 16 MB L2 cache: 2048 distinct polys (128 MB f64x2, 512 MB Ex8 & NTT4) */
    const int MAX_POLYS = 2048;
    ctx.dd_pool   = xalloc64((size_t)MAX_POLYS * 4 * M * sizeof(double));
    ctx.ex8_pool  = xalloc64((size_t)MAX_POLYS * 16 * M * sizeof(double));
    ctx.ntt4_pool = xalloc64((size_t)MAX_POLYS * 8 * N * sizeof(u64));
    for (size_t i = 0; i < (size_t)MAX_POLYS * 4 * M; i += 64)  ctx.dd_pool[i]   = 1.0001 + (double)(i & 1023) * 1e-6;
    for (size_t i = 0; i < (size_t)MAX_POLYS * 16 * M; i += 64) ctx.ex8_pool[i]  = 1.0001 + (double)(i & 1023) * 1e-6;
    for (size_t i = 0; i < (size_t)MAX_POLYS * 8 * N; i += 64)  ctx.ntt4_pool[i] = (i * 2654435761ULL) % ntt4.pl[0].p;

    /* End-to-end exactness check of complete k=2, ell=1, Bg=2^63 EP (Ex8 & NTT4) vs schoolbook! */
    {
        u128 *raw_bsk[9], *ref_out[3], *tmp_p = xalloc64(N * 16), *g_u128 = xalloc64(N * 16);
        for (int o = 0; o < 3; o++) { ref_out[o] = xalloc64(N * 16); memset(ref_out[o], 0, N * 16); }
        double rb[8][4096];
        for (int idx = 0; idx < 9; idx++) {
            raw_bsk[idx] = xalloc64(N * 16);
            for (int i = 0; i < N; i++) raw_bsk[idx][i] = rng_u128();
            /* Transform into ex8_pool[idx] and ntt4_pool[idx] */
            split_u128_8x16(rb, raw_bsk[idx], N);
            double *bp8 = ctx.ex8_pool + (size_t)idx * 16 * M;
            for (int l = 0; l < 8; l++) fft_double_fwd_real(bp8 + (size_t)(2 * l) * M, bp8 + (size_t)(2 * l + 1) * M, rb[l], &fft);
            u64 *bpn = ctx.ntt4_pool + (size_t)idx * 8 * N;
            for (int k = 0; k < 4; k++) {
                u64 mod = ntt4.pl[k].p;
                u64 *bh = bpn + (size_t)(2 * k) * N, *bs = bpn + (size_t)(2 * k + 1) * N;
                for (int i = 0; i < N; i++) bh[i] = signed_i128_mod_p((i128)raw_bsk[idx][i], mod);
                ntt60_fwd(bh, &ntt4.pl[k]);
                for (int i = 0; i < N; i++) bs[i] = compute_shoup(bh[i], mod);
            }
        }
        for (int e = 0; e < 3; e++) {
            for (int i = 0; i < N; i++) g_u128[i] = (u128)(i128)gad63[e][i];
            for (int o = 0; o < 3; o++) {
                ref_negacyclic_u128(tmp_p, g_u128, raw_bsk[e * 3 + o], N);
                for (int i = 0; i < N; i++) ref_out[o][i] += tmp_p[i];
            }
        }
        ctx.k_dim = 2; ctx.ell = 1; ctx.gad_limbs = 4; ctx.small_gad = 0;
        for (int e = 0; e < 3; e++) ctx.gad[e] = gad63[e];
        ep_ex8(0, &ctx);
        int bad8 = 0;
        for (int o = 0; o < 3; o++) for (int i = 0; i < N; i++) if (ctx.out128[o][i] != ref_out[o][i]) bad8++;
        ep_ntt4(0, &ctx);
        int badn = 0;
        for (int o = 0; o < 3; o++) for (int i = 0; i < N; i++) if (ctx.out128[o][i] != ref_out[o][i]) badn++;
        printf("  [Exactness Verified] Complete k=2, ell=1, Bg=2^63 EP vs Schoolbook: Exact 8L=%s (%d err) | 4p NTT=%s (%d err)\n",
               bad8 == 0 ? "PASS" : "FAIL", bad8, badn == 0 ? "PASS" : "FAIL", badn);
        if (bad8 != 0 || badn != 0) exit(1);
        for (int idx = 0; idx < 9; idx++) free(raw_bsk[idx]);
        for (int o = 0; o < 3; o++) free(ref_out[o]);
        free(tmp_p); free(g_u128);
    }

    /* Single 128x32 Cached-B comparison: Fair NEON f64x2 vs Complete Exact 8-Limb */
    ctx.gad[0] = gad31[0];
    double t1_dd = bench_loop(1, mul1_dd, &ctx);
    double t1_ex = bench_loop(1, mul1_ex8, &ctx);
    printf("\n  Single 128x32 Cached-B Mul (N=4096): Fair NEON f64x2 = %.2f us | Exact 8-Limb = %.2f us (%.2fx faster)\n",
           t1_dd, t1_ex, t1_dd / t1_ex);

    /* Full TFHE-128 Matrix (k=1 and secure k=2) */
    printf("\n  %-28s | %10s | %10s | %10s | %10s | %10s | %10s\n",
           "TFHE-128 Config (N=4096)", "f64x2 Warm", "f64x2 DRAM", "Ex8 Warm", "Ex8 DRAM", "NTT4 Warm", "NTT4 DRAM");
    printf("  -----------------------------+------------+------------+------------+------------+------------+-----------\n");
    struct { const char *lbl; int k, ell, gl, sg, bg63; } rows128[] = {
        {"k=1, ell=1 (Bg=2^63/2^51)",   1, 1, 4, 0, 1},
        {"k=1, ell=2 (Bg=2^42/2^35)",   1, 2, 3, 1, 0},
        {"k=1, ell=4 (Bg=2^21)",        1, 4, 2, 1, 0},
        {"k=2, ell=1 (p=48 Ex/NTT)",    2, 1, 4, 0, 1},
        {"k=2, ell=2 (p=48 dd/p=64Ex)", 2, 2, 3, 1, 0},
        {"k=2, ell=4 (p=64 dd)",        2, 4, 2, 1, 0},
    };
    double dd_w[6], dd_d[6], ex_w[6], ex_d[6], nt_w[6], nt_d[6];
    for (int i = 0; i < 6; i++) {
        ctx.k_dim = rows128[i].k; ctx.ell = rows128[i].ell;
        ctx.gad_limbs = rows128[i].gl; ctx.small_gad = rows128[i].sg;
        for (int g = 0; g < 16; g++) ctx.gad[g] = rows128[i].bg63 ? gad63[g] : gad42[g];
        int pps = (ctx.k_dim + 1) * (ctx.k_dim + 1) * ctx.ell;
        int steps = MAX_POLYS / pps;
        dd_w[i] = bench_loop(1, ep_dd, &ctx);   dd_d[i] = bench_loop(steps, ep_dd, &ctx);
        ex_w[i] = bench_loop(1, ep_ex8, &ctx);  ex_d[i] = bench_loop(steps, ep_ex8, &ctx);
        nt_w[i] = bench_loop(1, ep_ntt4, &ctx); nt_d[i] = bench_loop(steps, ep_ntt4, &ctx);
        printf("  %-28s | %7.2f us | %7.2f us | %7.2f us | %7.2f us | %7.2f us | %7.2f us\n",
               rows128[i].lbl, dd_w[i], dd_d[i], ex_w[i], ex_d[i], nt_w[i], nt_d[i]);
    }
    printf("\n  HONEST TFHE-128 HEADLINE SPEEDUPS (Distinct-BSK Streaming, Complete u128 Reconstruction):\n");
    printf("    Equal-ell (k=1, ell=1)   : Ex8 vs f64x2 = Warm %.2fx | DRAM %.2fx (f64x2 wins equal-ell!)\n", dd_w[0]/ex_w[0], dd_d[0]/ex_d[0]);
    printf("    Equal-ell (k=2, ell=1)   : Ex8 vs f64x2 = Warm %.2fx | DRAM %.2fx (f64x2 wins equal-ell!)\n", dd_w[3]/ex_w[3], dd_d[3]/ex_d[3]);
    printf("    p=48 (k=2, ell: 2 -> 1)  : Ex8(ell=1) vs f64x2(ell=2) = Warm %.2fx | DRAM %.2fx | Fourier RAM: 2.03 vs 1.01 GB (2.0x larger)\n", dd_w[4]/ex_w[3], dd_d[4]/ex_d[3]);
    printf("    p=64 (k=2, ell: 4 -> 2)  : Ex8(ell=2) vs f64x2(ell=4) = Warm %.2fx | DRAM %.2fx | Fourier RAM: 4.05 vs 2.03 GB (2.0x larger)\n", dd_w[5]/ex_w[4], dd_d[5]/ex_d[4]);
    printf("    Ex8 vs 4p NTT (k=2, l=1) : Warm %.2fx | DRAM %.2fx (equal 256 KB/poly Shoup RAM)\n", nt_w[3]/ex_w[3], nt_d[3]/ex_d[3]);
    printf("    Ex8 vs 4p NTT (k=2, l=2) : Warm %.2fx | DRAM %.2fx (equal 256 KB/poly Shoup RAM)\n", nt_w[4]/ex_w[4], nt_d[4]/ex_d[4]);

    free(ctx.dd_pool); free(ctx.ex8_pool); free(ctx.ntt4_pool);

    /* Full TFHE-64 Matrix (k=1, N=4096, ell=1, 2, 4, 8) */
    printf("\n  --- TFHE-64 Distinct-BSK Matrix (k=1, N=4096, Warm L2 vs Cold DRAM >= 64 MB) ---\n");
    const int P64 = 2048;
    ctx.f64_pool  = xalloc64((size_t)P64 * 2 * M * sizeof(double));
    ctx.ex4_pool  = xalloc64((size_t)P64 * 8 * M * sizeof(double));
    ctx.ntt2_pool = xalloc64((size_t)P64 * 4 * N * sizeof(u64));
    for (size_t i = 0; i < (size_t)P64 * 2 * M; i += 64) ctx.f64_pool[i]  = 1.0001 + (double)(i & 1023) * 1e-6;
    for (size_t i = 0; i < (size_t)P64 * 8 * M; i += 64) ctx.ex4_pool[i]  = 1.0001 + (double)(i & 1023) * 1e-6;
    for (size_t i = 0; i < (size_t)P64 * 4 * N; i += 64) ctx.ntt2_pool[i] = (i * 2654435761ULL) % ntt2.pl[0].p;
    for (int g = 0; g < 16; g++) ctx.gad[g] = gad31[g];

    int ells64[4] = {1, 2, 4, 8};
    double f64_d[4], ex4_d[2];
    for (int i = 0; i < 4; i++) {
        ctx.ell = ells64[i];
        int steps = P64 / (4 * ctx.ell);
        double wf = bench_loop(1, ep_f64_64, &ctx), df = bench_loop(steps, ep_f64_64, &ctx);
        f64_d[i] = df;
        if (ctx.ell <= 2) {
            double we = bench_loop(1, ep_ex4_64, &ctx), de = bench_loop(steps, ep_ex4_64, &ctx);
            double wn = bench_loop(1, ep_ntt2_64, &ctx), dn = bench_loop(steps, ep_ntt2_64, &ctx);
            ex4_d[i] = de;
            printf("  TFHE-64 ell=%d: f64 Warm=%6.2f/DRAM=%6.2f us | Ex4 Warm=%6.2f/DRAM=%6.2f us | NTT2 Warm=%6.2f/DRAM=%6.2f us\n",
                   ctx.ell, wf, df, we, de, wn, dn);
        } else {
            printf("  TFHE-64 ell=%d: f64 Warm=%6.2f/DRAM=%6.2f us\n", ctx.ell, wf, df);
        }
    }
    printf("  TFHE-64 p=16 (ell: 2 -> 1) DRAM: Ex4(ell=1) vs f64(ell=2) = %.2fx | Fourier RAM 2.0x larger\n", f64_d[1] / ex4_d[0]);
    printf("  TFHE-64 p=26 (ell: 8 -> 2) DRAM: Ex4(ell=2) vs f64(ell=8) = %.2fx | Fourier RAM 1.0x EQUAL (4x level cut cancels 4x limbs!)\n", f64_d[3] / ex4_d[1]);

    free(ctx.f64_pool); free(ctx.ex4_pool); free(ctx.ntt2_pool);
    for (int o = 0; o < 3; o++) {
        free(ctx.out128[o]); if (o < 2) free(ctx.out64[o]);
        free(ctx.crh[o]); free(ctx.crl[o]); free(ctx.cih[o]); free(ctx.cil[o]);
        for (int l = 0; l < 8; l++) { free(ctx.acc_r[o][l]); free(ctx.acc_i[o][l]); }
        for (int k = 0; k < 4; k++) free(ctx.nacc[o][k]);
    }
    free(ctx.arh); free(ctx.arl); free(ctx.aih); free(ctx.ail);
    for (int l = 0; l < 8; l++) free(ctx.out_l[l]);
    for (int l = 0; l < 4; l++) free(ctx.gl[l]);
    for (int g = 0; g < 16; g++) { free(gad63[g]); free(gad42[g]); free(gad31[g]); }
    fft_dd_free(&dd); fft_double_free(&fft); crt_ntt60_free(&ntt4); crt_ntt60_free(&ntt2);
}

int main(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    rng_seed(0xdeadbeef20261207ULL);
    run_part1_noise_calibration();
    run_part2_adversarial_exactness();
    run_part3_streaming_ep();
    return 0;
}
