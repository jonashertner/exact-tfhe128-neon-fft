#include "common.h"
#include "algo_karatsuba.h"
#include "algo_crt_ntt.h"
#include "algo_fft_double.h"
#include "algo_3adic.h"
#include "algo_2adic_nussbaumer.h"

/* ============================================================================
 * Adversarial & Random Exactness Verification Helpers
 * ============================================================================ */
static void fill_u64_case(u64 *a, u64 *b, int N, int mode) {
    if (mode == 0) { /* random full 64-bit */
        for (int i = 0; i < N; i++) { a[i] = rng_u64(); b[i] = rng_u64(); }
    } else if (mode == 1) { /* adversarial max 2^64 - 1 */
        for (int i = 0; i < N; i++) { a[i] = ~0ULL; b[i] = ~0ULL; }
    } else if (mode == 2) { /* adversarial signed extremal (-2^63, +2^63-1) */
        for (int i = 0; i < N; i++) {
            a[i] = (i & 1) ? 0x8000000000000000ULL : 0x7fffffffffffffffULL;
            b[i] = (i & 2) ? 0x8000000000000000ULL : 0x7fffffffffffffffULL;
        }
    } else { /* sparse + boundary */
        memset(a, 0, (size_t)N * sizeof(u64));
        memset(b, 0, (size_t)N * sizeof(u64));
        a[0] = ~0ULL; a[N - 1] = 0x8000000000000001ULL; a[N / 2] = 1;
        b[0] = ~0ULL; b[N - 1] = 0x7fffffffffffffffULL; b[N / 3] = ~0ULL;
    }
}

static void fill_u128_case(u128 *a, u128 *b, int N, int mode) {
    const u128 ALL1 = ~(u128)0;
    const u128 SMIN = ((u128)1 << 127);
    const u128 SMAX = SMIN - 1;
    if (mode == 0) {
        for (int i = 0; i < N; i++) { a[i] = rng_u128(); b[i] = rng_u128(); }
    } else if (mode == 1) {
        for (int i = 0; i < N; i++) { a[i] = ALL1; b[i] = ALL1; }
    } else if (mode == 2) {
        for (int i = 0; i < N; i++) {
            a[i] = (i & 1) ? SMIN : SMAX;
            b[i] = (i & 2) ? SMIN : SMAX;
        }
    } else {
        memset(a, 0, (size_t)N * sizeof(u128));
        memset(b, 0, (size_t)N * sizeof(u128));
        a[0] = ALL1; a[N - 1] = SMIN + 1; a[N / 2] = 1;
        b[0] = ALL1; b[N - 1] = SMAX;     b[N / 3] = ALL1;
    }
}

static int eq_u64(const u64 *x, const u64 *y, int N) {
    for (int i = 0; i < N; i++) if (x[i] != y[i]) return 0;
    return 1;
}

static int eq_u128(const u128 *x, const u128 *y, int N) {
    for (int i = 0; i < N; i++) if (x[i] != y[i]) return 0;
    return 1;
}

static int eq_u16(const u16 *x, const u16 *y, int N) {
    for (int i = 0; i < N; i++) if (x[i] != y[i]) return 0;
    return 1;
}

/* Measure max modular signed error in bits for approximate double FFT */
static double max_log2_err_u64(const u64 *got, const u64 *ref, int N) {
    double max_err = 0.0;
    for (int i = 0; i < N; i++) {
        i64 diff = (i64)(got[i] - ref[i]);
        double ad = fabs((double)diff);
        if (ad > max_err) max_err = ad;
    }
    return (max_err == 0.0) ? -1.0 : log2(max_err);
}

/* Timing macro: runs warmup, then 15 batches of `inner` reps, returns median us/op */
#define BENCH_US(OUT_US, INNER_DEFAULT, EXPR) do { \
    /* Warmup & auto-calibrate inner loop so each batch >= 1.5 ms */ \
    int _inner = (INNER_DEFAULT); \
    double _t0 = timer_ns(); \
    for (int _w = 0; _w < _inner; _w++) { EXPR; } \
    double _dt = timer_ns() - _t0; \
    if (_dt < 1.0e6) { \
        int _scale = (int)(1.5e6 / (_dt + 1.0)) + 1; \
        _inner *= _scale; \
    } \
    double _samples[15]; \
    for (int _s = 0; _s < 15; _s++) { \
        double _s0 = timer_ns(); \
        for (int _r = 0; _r < _inner; _r++) { EXPR; } \
        double _s1 = timer_ns(); \
        _samples[_s] = (_s1 - _s0) / (1000.0 * (double)_inner); \
    } \
    qsort(_samples, 15, sizeof(double), cmp_double); \
    (OUT_US) = _samples[7]; \
} while (0)

/* ============================================================================
 * 1. SABER Z_{2^13}[X]/(X^256 + 1) Shootout
 * ============================================================================ */
static void run_saber_suite(void) {
    const int N = 256;
    const u16 mask = (1u << 13) - 1u;
    u16 a[256], b[256], ref[256], out[256];
    u16 kara_scr[4096];
    u64 a64[256], b64[256], c64[256];

    CRTNTT60Ctx ntt1;
    crt_ntt60_init(&ntt1, N, 1);
    FFTDoublePlan fft;
    fft_double_init(&fft, N);
    Plan3Adic p3;
    plan3adic_init(&p3, N, sizeof(u64));

    printf("\n================================================================================\n");
    printf("SECTION 1: SABER Z_{2^13}[X]/(X^256 + 1) EXACTNESS & BENCHMARK\n");
    printf("================================================================================\n");

    int ok_kara = 1, ok_nuss = 1, ok_ntt = 1, ok_fft = 1, ok_3ad = 1;
    for (int tc = 0; tc < 4; tc++) {
        for (int i = 0; i < N; i++) {
            if (tc == 0) { a[i] = (u16)(rng_u64() & mask); b[i] = (u16)(rng_u64() & mask); }
            else if (tc == 1) { a[i] = mask; b[i] = mask; }
            else if (tc == 2) { a[i] = (i & 1) ? 4096 : 4095; b[i] = (i & 2) ? 4096 : 4095; }
            else { a[i] = (i == 0 || i == 255) ? mask : 0; b[i] = (i == 0 || i == 255) ? 4095 : 0; }
            a64[i] = a[i]; b64[i] = b[i];
        }
        ref_negacyclic_saber(ref, a, b, N);

        karatsuba_negacyclic_saber(out, a, b, N, kara_scr);
        if (!eq_u16(out, ref, N)) ok_kara = 0;

        nussbaumer2_saber_u16(out, a, b, kara_scr);
        if (!eq_u16(out, ref, N)) ok_nuss = 0;

        crt_ntt60_mul_saber(out, a, b, &ntt1);
        if (!eq_u16(out, ref, N)) ok_ntt = 0;

        fft_double_1limb_saber(out, a, b, &fft);
        if (!eq_u16(out, ref, N)) ok_fft = 0;

        mul_3adic_u64(c64, a64, b64, &p3);
        for (int i = 0; i < N; i++) out[i] = (u16)(c64[i] & mask);
        if (!eq_u16(out, ref, N)) ok_3ad = 0;
    }
    printf("Exactness (random + adversarial max): Kara=%s  Nuss2-u16=%s  1p-NTT=%s  1L-FFT=%s  3Adic-u64=%s\n",
           ok_kara ? "PASS" : "FAIL", ok_nuss ? "PASS" : "FAIL", ok_ntt ? "PASS" : "FAIL",
           ok_fft ? "PASS" : "FAIL", ok_3ad ? "PASS" : "FAIL");
    if (!(ok_kara && ok_nuss && ok_ntt && ok_fft && ok_3ad)) exit(1);

    /* Benchmark on random inputs */
    for (int i = 0; i < N; i++) { a[i] = (u16)(rng_u64() & mask); b[i] = (u16)(rng_u64() & mask); a64[i] = a[i]; b64[i] = b[i]; }
    double t_kara, t_nuss, t_ntt, t_fft, t_3ad;
    BENCH_US(t_kara, 500, { karatsuba_negacyclic_saber(out, a, b, N, kara_scr); do_not_optimize_ptr(out); });
    BENCH_US(t_nuss, 500, { nussbaumer2_saber_u16(out, a, b, kara_scr); do_not_optimize_ptr(out); });
    BENCH_US(t_ntt,  500, { crt_ntt60_mul_saber(out, a, b, &ntt1); do_not_optimize_ptr(out); });
    BENCH_US(t_fft,  500, { fft_double_1limb_saber(out, a, b, &fft); do_not_optimize_ptr(out); });
    BENCH_US(t_3ad,  200, { mul_3adic_u64(c64, a64, b64, &p3); do_not_optimize_ptr(c64); });

    printf("SABER N=256 (us/mul, median):\n");
    printf("  NEON Karatsuba (u16)          : %8.3f us\n", t_kara);
    printf("  2-Adic Nussbaumer (u16 NEON!) : %8.3f us\n", t_nuss);
    printf("  1-Prime 60-bit Harvey NTT     : %8.3f us\n", t_ntt);
    printf("  1-Limb NEON double FFT        : %8.3f us\n", t_fft);
    printf("  3-Adic Cyclotomic (u64)       : %8.3f us\n", t_3ad);

    crt_ntt60_free(&ntt1);
    fft_double_free(&fft);
    plan3adic_free(&p3);
}

/* ============================================================================
 * 2. Z_{2^64}[X]/(X^N + 1) Shootout (N = 512, 1024, 2048, 4096)
 * ============================================================================ */
static void run_u64_suite(void) {
    const int Ns[4] = {512, 1024, 2048, 4096};
    u64 *a = (u64 *)xalloc64(4096 * sizeof(u64));
    u64 *b = (u64 *)xalloc64(4096 * sizeof(u64));
    u64 *ref = (u64 *)xalloc64(4096 * sizeof(u64));
    u64 *out = (u64 *)xalloc64(4096 * sizeof(u64));
    i64 *a_g16 = (i64 *)xalloc64(4096 * sizeof(i64));
    u64 *a_g16_u = (u64 *)xalloc64(4096 * sizeof(u64));
    u64 *kara_scr = (u64 *)xalloc64(16 * 4096 * sizeof(u64));

    printf("\n================================================================================\n");
    printf("SECTION 2: Z_{2^64}[X]/(X^N + 1) EXACTNESS & BENCHMARK (FULL 64x64 + TFHE 64x16)\n");
    printf("================================================================================\n");

    for (int ni = 0; ni < 4; ni++) {
        int N = Ns[ni];
        Plan3Adic p3; plan3adic_init(&p3, N, sizeof(u64));
        PlanNuss2 pn2; plannuss2_init(&pn2, N, sizeof(u128));
        PlanNuss2 pn2_64; plannuss2_init(&pn2_64, N, sizeof(u64));
        CRTNTT60Ctx ntt3; crt_ntt60_init(&ntt3, N, 3);
        CRTNTT60Ctx ntt2; crt_ntt60_init(&ntt2, N, 2);
        CRTNTT30NeonCtx ntt30; crt_ntt30_init(&ntt30, N, 5);
        FFTDoublePlan fft; fft_double_init(&fft, N);

        /* Verify FULL 64x64 exactness across 4 adversarial+random test cases */
        int ok3 = 1, ok2 = 1, ok_ntt3 = 1, ok_ntt30 = 1, ok_fft4 = 1, ok_kara = 1;
        double err_1L_rand = 0.0, err_2L_rand = 0.0, err_1L_g16 = 0.0;
        for (int tc = 0; tc < 4; tc++) {
            fill_u64_case(a, b, N, tc);
            ref_negacyclic_u64(ref, a, b, N);

            mul_3adic_u64(out, a, b, &p3);
            if (!eq_u64(out, ref, N)) { ok3 = 0; printf("FAIL 3adic u64 N=%d tc=%d\n", N, tc); }

            mul_nuss2_u64(out, a, b, &pn2);
            if (!eq_u64(out, ref, N)) { ok2 = 0; printf("FAIL nuss2 u64 N=%d tc=%d\n", N, tc); }

            crt_ntt60_mul_u64(out, a, b, &ntt3);
            if (!eq_u64(out, ref, N)) { ok_ntt3 = 0; printf("FAIL ntt60-3p u64 N=%d tc=%d\n", N, tc); }

            crt_ntt30_mul_u64(out, a, b, &ntt30);
            if (!eq_u64(out, ref, N)) { ok_ntt30 = 0; printf("FAIL ntt30-5p u64 N=%d tc=%d\n", N, tc); }

            fft_double_4limb_u64(out, a, b, &fft);
            if (!eq_u64(out, ref, N)) { ok_fft4 = 0; printf("FAIL fft-4L u64 N=%d tc=%d\n", N, tc); }

            karatsuba_negacyclic_u64(out, a, b, N, kara_scr);
            if (!eq_u64(out, ref, N)) { ok_kara = 0; printf("FAIL kara u64 N=%d tc=%d\n", N, tc); }

            if (tc == 0) {
                fft_double_1limb_u64_approx(out, a, b, &fft);
                err_1L_rand = max_log2_err_u64(out, ref, N);
                fft_double_2limb_u64_test(out, a, b, &fft);
                err_2L_rand = max_log2_err_u64(out, ref, N);
            }
        }

        /* Verify Cached-B (full 64x64 + TFHE gadget 64x16) exactness */
        fill_u64_case(a, b, N, 0);
        for (int i = 0; i < N; i++) {
            a_g16[i] = (i == 0) ? 32768 : ((i == 1) ? -32768 : (i64)((int16_t)(rng_u64() & 0xFFFF)));
            a_g16_u[i] = (u64)a_g16[i];
        }
        CachedB3Adic_u64 cb3; cache_b_3adic_u64(&cb3, b, &p3);
        CachedBNuss2_u64 cb2; cache_b_nuss2_u64(&cb2, b, &pn2);
        CRTNTT60CachedB cb_ntt3; crt_ntt60_cache_u64(&cb_ntt3, &ntt3, b);
        CRTNTT60CachedB cb_ntt2; crt_ntt60_cache_u64(&cb_ntt2, &ntt2, b);
        FFTDoubleCachedB cb_fft4; fft_double_cache_u64_4limb(&cb_fft4, &fft, b);

        ref_negacyclic_u64(ref, a, b, N);
        mul_3adic_cached_u64(out, a, &cb3, &p3); if (!eq_u64(out, ref, N)) ok3 = 0;
        mul_nuss2_u64_cached(out, a, &cb2, &pn2); if (!eq_u64(out, ref, N)) ok2 = 0;
        crt_ntt60_mul_u64_cached(out, a, &cb_ntt3, &ntt3); if (!eq_u64(out, ref, N)) ok_ntt3 = 0;
        fft_double_4limb_u64_cached(out, a, &cb_fft4, &fft); if (!eq_u64(out, ref, N)) ok_fft4 = 0;

        /* Gadget 64x16 exactness */
        ref_negacyclic_u64(ref, a_g16_u, b, N);
        int ok_g_ntt2 = 1, ok_g_nuss2 = 1, ok_g_fft4 = 1, ok_g_3ad = 1;
        crt_ntt60_mul_u64_gadget_cached(out, a_g16, &cb_ntt2, &ntt2); if (!eq_u64(out, ref, N)) ok_g_ntt2 = 0;
        mul_nuss2_u64_gadget_cached(out, a_g16, &cb2, &pn2, &pn2_64); if (!eq_u64(out, ref, N)) ok_g_nuss2 = 0;
        fft_double_4x1_u64_gadget_cached(out, a_g16, &cb_fft4, &fft); if (!eq_u64(out, ref, N)) ok_g_fft4 = 0;
        mul_3adic_cached_u64(out, a_g16_u, &cb3, &p3); if (!eq_u64(out, ref, N)) ok_g_3ad = 0;
        /* Check 1-limb double FFT error on TFHE 64x16! */
        fft_double_1limb_u64_approx(out, a_g16_u, b, &fft);
        err_1L_g16 = max_log2_err_u64(out, ref, N);

        printf("\n--- Z_{2^64}[X]/(X^%d + 1) ---\n", N);
        printf("Exactness (64x64): 3Adic=%s  Nuss2=%s  NTT60-3p=%s  NTT30-5p=%s  FFT-4L=%s  Kara=%s\n",
               ok3?"PASS":"FAIL", ok2?"PASS":"FAIL", ok_ntt3?"PASS":"FAIL",
               ok_ntt30?"PASS":"FAIL", ok_fft4?"PASS":"FAIL", ok_kara?"PASS":"FAIL");
        printf("Exactness (64x16): 3Adic=%s  Nuss2=%s  NTT60-2p=%s  FFT-4x1=%s\n",
               ok_g_3ad?"PASS":"FAIL", ok_g_nuss2?"PASS":"FAIL", ok_g_ntt2?"PASS":"FAIL", ok_g_fft4?"PASS":"FAIL");
        printf("Non-Exact double FFT max |error|: 1-Limb(64x64)=2^%.1f  2-Limb(64x64)=2^%.1f  1-Limb(64x16)=2^%.1f (FAILS exactness!)\n",
               err_1L_rand, err_2L_rand, err_1L_g16);
        if (!(ok3 && ok2 && ok_ntt3 && ok_ntt30 && ok_fft4 && ok_kara && ok_g_ntt2 && ok_g_nuss2 && ok_g_fft4 && ok_g_3ad)) exit(1);

        /* Benchmark FULL 64x64 Uncached & Cached-B, plus TFHE 64x16 Cached-B */
        double t3, t2, t_ntt3, t_ntt30, t_fft4, t_kara, t_fft1_approx;
        double tc3, tc2, tc_ntt3, tc_fft4;
        double tg3, tg2, tg_ntt2, tg_fft4;

        BENCH_US(t3,       50, { mul_3adic_u64(out, a, b, &p3); do_not_optimize_ptr(out); });
        BENCH_US(t2,       50, { mul_nuss2_u64(out, a, b, &pn2); do_not_optimize_ptr(out); });
        BENCH_US(t_ntt3,   50, { crt_ntt60_mul_u64(out, a, b, &ntt3); do_not_optimize_ptr(out); });
        BENCH_US(t_ntt30,  50, { crt_ntt30_mul_u64(out, a, b, &ntt30); do_not_optimize_ptr(out); });
        BENCH_US(t_fft4,   50, { fft_double_4limb_u64(out, a, b, &fft); do_not_optimize_ptr(out); });
        BENCH_US(t_kara,   20, { karatsuba_negacyclic_u64(out, a, b, N, kara_scr); do_not_optimize_ptr(out); });
        BENCH_US(t_fft1_approx, 100, { fft_double_1limb_u64_approx(out, a, b, &fft); do_not_optimize_ptr(out); });

        BENCH_US(tc3,      50, { mul_3adic_cached_u64(out, a, &cb3, &p3); do_not_optimize_ptr(out); });
        BENCH_US(tc2,      50, { mul_nuss2_u64_cached(out, a, &cb2, &pn2); do_not_optimize_ptr(out); });
        BENCH_US(tc_ntt3,  50, { crt_ntt60_mul_u64_cached(out, a, &cb_ntt3, &ntt3); do_not_optimize_ptr(out); });
        BENCH_US(tc_fft4,  50, { fft_double_4limb_u64_cached(out, a, &cb_fft4, &fft); do_not_optimize_ptr(out); });

        BENCH_US(tg3,      50, { mul_3adic_cached_u64(out, a_g16_u, &cb3, &p3); do_not_optimize_ptr(out); });
        BENCH_US(tg2,      50, { mul_nuss2_u64_gadget_cached(out, a_g16, &cb2, &pn2, &pn2_64); do_not_optimize_ptr(out); });
        BENCH_US(tg_ntt2,  50, { crt_ntt60_mul_u64_gadget_cached(out, a_g16, &cb_ntt2, &ntt2); do_not_optimize_ptr(out); });
        BENCH_US(tg_fft4,  50, { fft_double_4x1_u64_gadget_cached(out, a_g16, &cb_fft4, &fft); do_not_optimize_ptr(out); });

        printf("  %-34s | %9s | %9s | %9s\n", "Algorithm (Z_{2^64})", "64x64 unC", "64x64 C-B", "64x16 C-B");
        printf("  -----------------------------------+-----------+-----------+----------\n");
        printf("  %-34s | %7.2f us | %7.2f us | %7.2f us\n", "3-Adic Cyclotomic (native u64)", t3, tc3, tg3);
        printf("  %-34s | %7.2f us | %7.2f us | %7.2f us\n", "2-Adic Nussbaumer (u128, b=8..10)", t2, tc2, tg2);
        printf("  %-34s | %7.2f us | %7.2f us | %7.2f us\n", "60-bit Harvey CRT-NTT (3p / 2p)", t_ntt3, tc_ntt3, tg_ntt2);
        printf("  %-34s | %7.2f us |       --- |       ---\n", "30-bit NEON sqrdmulh CRT-NTT (5p)", t_ntt30);
        printf("  %-34s | %7.2f us | %7.2f us | %7.2f us\n", "Exact 4-Limb NEON double FFT", t_fft4, tc_fft4, tg_fft4);
        printf("  %-34s | %7.2f us |       --- |       ---\n", "Karatsuba negacyclic (u64)", t_kara);
        printf("  %-34s | %7.2f us |  [APPROX] |  [APPROX]\n", "1-Limb double FFT (NON-EXACT!)", t_fft1_approx);

        cache_b_3adic_free_u64(&cb3);
        cache_b_nuss2_free_u64(&cb2);
        crt_ntt60_cache_free(&cb_ntt3);
        crt_ntt60_cache_free(&cb_ntt2);
        fft_double_cache_free(&cb_fft4);
        plan3adic_free(&p3);
        plannuss2_free(&pn2);
        plannuss2_free(&pn2_64);
        crt_ntt60_free(&ntt3);
        crt_ntt60_free(&ntt2);
        crt_ntt30_free(&ntt30);
        fft_double_free(&fft);
    }

    free(a); free(b); free(ref); free(out); free(a_g16); free(a_g16_u); free(kara_scr);
}

/* ============================================================================
 * 3. Z_{2^128}[X]/(X^N + 1) Shootout (N = 512, 1024, 2048, 4096)
 * ============================================================================ */
static void run_u128_suite(void) {
    const int Ns[4] = {512, 1024, 2048, 4096};
    u128 *a = (u128 *)xalloc64(4096 * sizeof(u128));
    u128 *b = (u128 *)xalloc64(4096 * sizeof(u128));
    u128 *ref = (u128 *)xalloc64(4096 * sizeof(u128));
    u128 *out = (u128 *)xalloc64(4096 * sizeof(u128));
    i64  *a_g32 = (i64 *)xalloc64(4096 * sizeof(i64));
    u128 *a_g32_u = (u128 *)xalloc64(4096 * sizeof(u128));
    u128 *kara_scr = (u128 *)xalloc64(16 * 4096 * sizeof(u128));

    printf("\n================================================================================\n");
    printf("SECTION 3: Z_{2^128}[X]/(X^N + 1) EXACTNESS & BENCHMARK (128x128 + TFHE 128x32)\n");
    printf("================================================================================\n");

    for (int ni = 0; ni < 4; ni++) {
        int N = Ns[ni];
        Plan3Adic p3; plan3adic_init(&p3, N, sizeof(u128));
        Plan3Adic p3_64; plan3adic_init(&p3_64, N, sizeof(u64));
        PlanNuss2 pn2; plannuss2_init(&pn2, N, sizeof(u192));
        PlanNuss2 pn2_64; plannuss2_init(&pn2_64, N, sizeof(u64));
        CRTNTT60Ctx ntt5; crt_ntt60_init(&ntt5, N, 5);
        CRTNTT60Ctx ntt3; crt_ntt60_init(&ntt3, N, 3);
        CRTNTT60Ctx ntt4; crt_ntt60_init(&ntt4, N, 4); /* for 128x64 large gadget base */
        FFTDoublePlan fft; fft_double_init(&fft, N);

        int ok3 = 1, ok2 = 1, ok_ntt5 = 1, ok_fft8 = 1, ok_kara = 1;
        for (int tc = 0; tc < 4; tc++) {
            fill_u128_case(a, b, N, tc);
            ref_negacyclic_u128(ref, a, b, N);

            mul_3adic_u128(out, a, b, &p3);
            if (!eq_u128(out, ref, N)) { ok3 = 0; printf("FAIL 3adic u128 N=%d tc=%d\n", N, tc); }

            mul_nuss2_u128(out, a, b, &pn2);
            if (!eq_u128(out, ref, N)) { ok2 = 0; printf("FAIL nuss2 u128 N=%d tc=%d\n", N, tc); }

            crt_ntt60_mul_u128(out, a, b, &ntt5);
            if (!eq_u128(out, ref, N)) { ok_ntt5 = 0; printf("FAIL ntt60-5p u128 N=%d tc=%d\n", N, tc); }

            fft_double_8limb_u128(out, a, b, &fft);
            if (!eq_u128(out, ref, N)) { ok_fft8 = 0; printf("FAIL fft-8L u128 N=%d tc=%d\n", N, tc); }

            if (N <= 2048 || tc == 0) {
                karatsuba_negacyclic_u128(out, a, b, N, kara_scr);
                if (!eq_u128(out, ref, N)) { ok_kara = 0; printf("FAIL kara u128 N=%d tc=%d\n", N, tc); }
            }
        }

        /* Cached-B + TFHE-128 gadget 128x32 exactness */
        fill_u128_case(a, b, N, 0);
        for (int i = 0; i < N; i++) {
            a_g32[i] = (i == 0) ? (1LL << 31) : ((i == 1) ? -(1LL << 31) : (i64)((int32_t)(rng_u64() & 0xFFFFFFFFULL)));
            a_g32_u[i] = (u128)(i128)a_g32[i];
        }
        CachedB3Adic_u128 cb3; cache_b_3adic_u128(&cb3, b, &p3);
        CachedBNuss2_u128 cb2; cache_b_nuss2_u128(&cb2, b, &pn2);
        CRTNTT60CachedB cb_ntt5; crt_ntt60_cache_u128(&cb_ntt5, &ntt5, b);
        CRTNTT60CachedB cb_ntt3; crt_ntt60_cache_u128(&cb_ntt3, &ntt3, b);
        CRTNTT60CachedB cb_ntt4; crt_ntt60_cache_u128(&cb_ntt4, &ntt4, b);
        FFTDoubleCachedB cb_fft8; fft_double_cache_u128_8limb(&cb_fft8, &fft, b);

        ref_negacyclic_u128(ref, a, b, N);
        mul_3adic_cached_u128(out, a, &cb3, &p3); if (!eq_u128(out, ref, N)) ok3 = 0;
        mul_nuss2_u128_cached(out, a, &cb2, &pn2); if (!eq_u128(out, ref, N)) ok2 = 0;
        crt_ntt60_mul_u128_cached(out, a, &cb_ntt5, &ntt5); if (!eq_u128(out, ref, N)) ok_ntt5 = 0;
        fft_double_8limb_u128_cached(out, a, &cb_fft8, &fft); if (!eq_u128(out, ref, N)) ok_fft8 = 0;

        ref_negacyclic_u128(ref, a_g32_u, b, N);
        int ok_g3 = 1, ok_g2 = 1, ok_g_ntt3 = 1, ok_g_fft8 = 1;
        mul_3adic_u128_gadget_cached(out, a_g32, &cb3, &p3, &p3_64); if (!eq_u128(out, ref, N)) ok_g3 = 0;
        mul_nuss2_u128_gadget_cached(out, a_g32, &cb2, &pn2, &pn2_64); if (!eq_u128(out, ref, N)) ok_g2 = 0;
        crt_ntt60_mul_u128_gadget_cached(out, a_g32, &cb_ntt3, &ntt3); if (!eq_u128(out, ref, N)) ok_g_ntt3 = 0;
        fft_double_8x2_u128_gadget_cached(out, a_g32, &cb_fft8, &fft); if (!eq_u128(out, ref, N)) ok_g_fft8 = 0;

        printf("\n--- Z_{2^128}[X]/(X^%d + 1) ---\n", N);
        printf("Exactness (128x128): 3Adic=%s  Nuss2=%s  NTT60-5p=%s  FFT-8L=%s  Kara=%s\n",
               ok3?"PASS":"FAIL", ok2?"PASS":"FAIL", ok_ntt5?"PASS":"FAIL", ok_fft8?"PASS":"FAIL", ok_kara?"PASS":"FAIL");
        printf("Exactness (128x32) : 3Adic=%s  Nuss2=%s  NTT60-3p=%s  FFT-8x2=%s\n",
               ok_g3?"PASS":"FAIL", ok_g2?"PASS":"FAIL", ok_g_ntt3?"PASS":"FAIL", ok_g_fft8?"PASS":"FAIL");
        if (!(ok3 && ok2 && ok_ntt5 && ok_fft8 && ok_kara && ok_g3 && ok_g2 && ok_g_ntt3 && ok_g_fft8)) exit(1);

        double t3, t2, t_ntt5, t_fft8, t_kara;
        double tc3, tc2, tc_ntt5, tc_fft8;
        double tg3, tg2, tg_ntt3, tg_ntt4, tg_fft8;

        BENCH_US(t3,      20, { mul_3adic_u128(out, a, b, &p3); do_not_optimize_ptr(out); });
        BENCH_US(t2,      20, { mul_nuss2_u128(out, a, b, &pn2); do_not_optimize_ptr(out); });
        BENCH_US(t_ntt5,  20, { crt_ntt60_mul_u128(out, a, b, &ntt5); do_not_optimize_ptr(out); });
        BENCH_US(t_fft8,  20, { fft_double_8limb_u128(out, a, b, &fft); do_not_optimize_ptr(out); });
        BENCH_US(t_kara,  10, { karatsuba_negacyclic_u128(out, a, b, N, kara_scr); do_not_optimize_ptr(out); });

        BENCH_US(tc3,     20, { mul_3adic_cached_u128(out, a, &cb3, &p3); do_not_optimize_ptr(out); });
        BENCH_US(tc2,     20, { mul_nuss2_u128_cached(out, a, &cb2, &pn2); do_not_optimize_ptr(out); });
        BENCH_US(tc_ntt5, 20, { crt_ntt60_mul_u128_cached(out, a, &cb_ntt5, &ntt5); do_not_optimize_ptr(out); });
        BENCH_US(tc_fft8, 20, { fft_double_8limb_u128_cached(out, a, &cb_fft8, &fft); do_not_optimize_ptr(out); });

        BENCH_US(tg3,     20, { mul_3adic_u128_gadget_cached(out, a_g32, &cb3, &p3, &p3_64); do_not_optimize_ptr(out); });
        BENCH_US(tg2,     20, { mul_nuss2_u128_gadget_cached(out, a_g32, &cb2, &pn2, &pn2_64); do_not_optimize_ptr(out); });
        BENCH_US(tg_ntt3, 20, { crt_ntt60_mul_u128_gadget_cached(out, a_g32, &cb_ntt3, &ntt3); do_not_optimize_ptr(out); });
        BENCH_US(tg_ntt4, 20, { crt_ntt60_mul_u128_gadget_cached(out, a_g32, &cb_ntt4, &ntt4); do_not_optimize_ptr(out); });
        BENCH_US(tg_fft8, 20, { fft_double_8x2_u128_gadget_cached(out, a_g32, &cb_fft8, &fft); do_not_optimize_ptr(out); });

        printf("  %-36s | %9s | %9s | %9s\n", "Algorithm (Z_{2^128})", "128x128 u", "128x128 C", "128x32 C");
        printf("  -------------------------------------+-----------+-----------+----------\n");
        printf("  %-36s | %7.2f us | %7.2f us | %7.2f us\n", "3-Adic Cyclotomic (native u128)", t3, tc3, tg3);
        printf("  %-36s | %7.2f us | %7.2f us | %7.2f us\n", "2-Adic Nussbaumer (u192, b=8..10)", t2, tc2, tg2);
        printf("  %-36s | %7.2f us | %7.2f us | %7.2f us\n", "60-bit Harvey CRT-NTT (5p / 3p)", t_ntt5, tc_ntt5, tg_ntt3);
        printf("  %-36s |       --- |       --- | %7.2f us\n", "60-bit Harvey CRT-NTT (4p: 128x64)", tg_ntt4);
        printf("  %-36s | %7.2f us | %7.2f us | %7.2f us\n", "Exact 8-Limb NEON double FFT", t_fft8, tc_fft8, tg_fft8);
        printf("  %-36s | %7.2f us |       --- |       ---\n", "Karatsuba negacyclic (u128)", t_kara);

        cache_b_3adic_free_u128(&cb3);
        cache_b_nuss2_free_u128(&cb2);
        crt_ntt60_cache_free(&cb_ntt5);
        crt_ntt60_cache_free(&cb_ntt3);
        crt_ntt60_cache_free(&cb_ntt4);
        fft_double_cache_free(&cb_fft8);
        plan3adic_free(&p3);
        plan3adic_free(&p3_64);
        plannuss2_free(&pn2);
        plannuss2_free(&pn2_64);
        crt_ntt60_free(&ntt5);
        crt_ntt60_free(&ntt3);
        crt_ntt60_free(&ntt4);
        fft_double_free(&fft);
    }

    free(a); free(b); free(ref); free(out); free(a_g32); free(a_g32_u); free(kara_scr);
}

int main(void) {
    rng_seed(0x20261207deadbeefULL);
    printf("PM1 Live Benchmark Suite on Apple Silicon (clang -O3 -mcpu=native)\n");
    run_saber_suite();
    run_u64_suite();
    run_u128_suite();
    return 0;
}
