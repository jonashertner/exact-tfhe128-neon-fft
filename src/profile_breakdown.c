#include "common.h"
#include "algo_3adic.h"
#include "algo_2adic_nussbaumer.h"
#include "algo_crt_ntt.h"
#include "algo_fft_double.h"

#define TIME_US(OUT, REPS, CODE) do { \
    for (int _w = 0; _w < 20; _w++) { CODE; } \
    double _s[9]; \
    for (int _k = 0; _k < 9; _k++) { \
        double _t0 = timer_ns(); \
        for (int _r = 0; _r < (REPS); _r++) { CODE; } \
        double _t1 = timer_ns(); \
        _s[_k] = (_t1 - _t0) / (1000.0 * (REPS)); \
    } \
    qsort(_s, 9, sizeof(double), cmp_double); \
    (OUT) = _s[4]; \
} while (0)

int main(void) {
    rng_seed(999);
    const int N = 1024;
    u64 *a64 = xalloc64(N * sizeof(u64));
    u64 *b64 = xalloc64(N * sizeof(u64));
    u64 *c64 = xalloc64(N * sizeof(u64));
    u128 *a128 = xalloc64(N * sizeof(u128));
    u128 *b128 = xalloc64(N * sizeof(u128));
    u128 *c128 = xalloc64(N * sizeof(u128));
    for (int i = 0; i < N; i++) {
        a64[i] = rng_u64(); b64[i] = rng_u64();
        a128[i] = rng_u128(); b128[i] = rng_u128();
    }

    /* 1. Profile 3-Adic u64 & u128 at N=1024 */
    Plan3Adic p3_64;  plan3adic_init(&p3_64, N, sizeof(u64));
    Plan3Adic p3_128; plan3adic_init(&p3_128, N, sizeof(u128));
    double t_fwd, t_leaf, t_inv;

    TIME_US(t_fwd, 200, {
        transform_fwd_3adic_u64((u64*)p3_64.buf_a_leaves, a64, &p3_64, (u64*)p3_64.buf_mid, (u64*)p3_64.buf_tmp);
        do_not_optimize_ptr(p3_64.buf_a_leaves);
    });
    transform_fwd_3adic_u64((u64*)p3_64.buf_b_leaves, b64, &p3_64, (u64*)p3_64.buf_mid, (u64*)p3_64.buf_tmp);
    TIME_US(t_leaf, 200, {
        u64 *al = (u64*)p3_64.buf_a_leaves;
        const u64 *bl = (const u64*)p3_64.buf_b_leaves;
        for (int i = 0; i < p3_64.num_leaves; i++) {
            u64 res[18];
            rm_mul_leaf_u64(res, al + i*18, bl + i*18, 9);
            memcpy(al + i*18, res, 18 * sizeof(u64));
        }
        do_not_optimize_ptr(al);
    });
    TIME_US(t_inv, 200, {
        transform_inv_3adic_u64(c64, (u64*)p3_64.buf_a_leaves, &p3_64, 1, (u64*)p3_64.buf_mid, (u64*)p3_64.buf_tmp);
        do_not_optimize_ptr(c64);
    });
    printf("3-Adic u64  N=1024 breakdown: Fwd=%.2f us, Leaf(486xR9)=%.2f us, Inv=%.2f us (sum=%.2f)\n",
           t_fwd, t_leaf, t_inv, 2*t_fwd + t_leaf + t_inv);

    TIME_US(t_fwd, 100, {
        transform_fwd_3adic_u128((u128*)p3_128.buf_a_leaves, a128, &p3_128, (u128*)p3_128.buf_mid, (u128*)p3_128.buf_tmp);
        do_not_optimize_ptr(p3_128.buf_a_leaves);
    });
    transform_fwd_3adic_u128((u128*)p3_128.buf_b_leaves, b128, &p3_128, (u128*)p3_128.buf_mid, (u128*)p3_128.buf_tmp);
    TIME_US(t_leaf, 100, {
        u128 *al = (u128*)p3_128.buf_a_leaves;
        const u128 *bl = (const u128*)p3_128.buf_b_leaves;
        for (int i = 0; i < p3_128.num_leaves; i++) {
            u128 res[18];
            rm_mul_leaf_u128(res, al + i*18, bl + i*18, 9);
            memcpy(al + i*18, res, 18 * sizeof(u128));
        }
        do_not_optimize_ptr(al);
    });
    TIME_US(t_inv, 100, {
        transform_inv_3adic_u128(c128, (u128*)p3_128.buf_a_leaves, &p3_128, 1, (u128*)p3_128.buf_mid, (u128*)p3_128.buf_tmp);
        do_not_optimize_ptr(c128);
    });
    printf("3-Adic u128 N=1024 breakdown: Fwd=%.2f us, Leaf(486xR9)=%.2f us, Inv=%.2f us (sum=%.2f)\n",
           t_fwd, t_leaf, t_inv, 2*t_fwd + t_leaf + t_inv);

    /* 2. Profile 2-Adic Nussbaumer u128 (Z_2^64) & u192 (Z_2^128) at N=1024 */
    PlanNuss2 pn128; plannuss2_init(&pn128, N, sizeof(u128));
    PlanNuss2 pn192; plannuss2_init(&pn192, N, sizeof(u192));

    TIME_US(t_fwd, 200, { nuss2_fwd_u64_to_u128((u128*)pn128.buf_a_leaves, a64, &pn128); do_not_optimize_ptr(pn128.buf_a_leaves); });
    nuss2_fwd_u64_to_u128((u128*)pn128.buf_b_leaves, b64, &pn128);
    TIME_US(t_leaf, 200, {
        u128 *al = (u128*)pn128.buf_a_leaves;
        const u128 *bl = (const u128*)pn128.buf_b_leaves;
        for (int i = 0; i < pn128.num_leaves; i++) {
            u128 res[16];
            negmul16_u128(res, al + i*16, bl + i*16);
            memcpy(al + i*16, res, 16 * sizeof(u128));
        }
        do_not_optimize_ptr(al);
    });
    TIME_US(t_inv, 200, { nuss2_inv_u128_to_u64(c64, (u128*)pn128.buf_a_leaves, &pn128); do_not_optimize_ptr(c64); });
    printf("Nuss2  u64  N=1024 breakdown: Fwd=%.2f us, Leaf(256x16)=%.2f us, Inv=%.2f us (sum=%.2f)\n",
           t_fwd, t_leaf, t_inv, 2*t_fwd + t_leaf + t_inv);

    TIME_US(t_fwd, 100, { nuss2_fwd_u128_to_u192((u192*)pn192.buf_a_leaves, a128, &pn192); do_not_optimize_ptr(pn192.buf_a_leaves); });
    nuss2_fwd_u128_to_u192((u192*)pn192.buf_b_leaves, b128, &pn192);
    TIME_US(t_leaf, 100, {
        u192 *al = (u192*)pn192.buf_a_leaves;
        const u192 *bl = (const u192*)pn192.buf_b_leaves;
        for (int i = 0; i < pn192.num_leaves; i++) {
            u192 res[16];
            negmul16_u192(res, al + i*16, bl + i*16);
            memcpy(al + i*16, res, 16 * sizeof(u192));
        }
        do_not_optimize_ptr(al);
    });
    TIME_US(t_inv, 100, { nuss2_inv_u192_to_u128(c128, (u192*)pn192.buf_a_leaves, &pn192); do_not_optimize_ptr(c128); });
    printf("Nuss2  u128 N=1024 breakdown: Fwd=%.2f us, Leaf(256x16)=%.2f us, Inv=%.2f us (sum=%.2f)\n",
           t_fwd, t_leaf, t_inv, 2*t_fwd + t_leaf + t_inv);

    /* 3. Profile CRT-NTT (1 prime) & Garner */
    CRTNTT60Ctx ntt5; crt_ntt60_init(&ntt5, N, 5);
    double t_ntt_f, t_ntt_i, t_garner5;
    TIME_US(t_ntt_f, 500, { ntt60_fwd(ntt5.buf_a[0], &ntt5.pl[0]); do_not_optimize_ptr(ntt5.buf_a[0]); });
    TIME_US(t_ntt_i, 500, { ntt60_inv(ntt5.buf_a[0], &ntt5.pl[0]); do_not_optimize_ptr(ntt5.buf_a[0]); });
    TIME_US(t_garner5, 500, { crt_ntt60_reconstruct_u128(c128, &ntt5); do_not_optimize_ptr(c128); });
    printf("NTT60  1-pr N=1024 breakdown: Fwd=%.2f us, Inv=%.2f us, 5p-Garner=%.2f us\n", t_ntt_f, t_ntt_i, t_garner5);

    /* 4. Profile FFT-Double (1 limb) */
    FFTDoublePlan fft; fft_double_init(&fft, N);
    double ra[1024]; for (int i = 0; i < N; i++) ra[i] = (double)i;
    TIME_US(t_ntt_f, 1000, { fft_double_fwd_real(fft.tmp_re[0], fft.tmp_im[0], ra, &fft); do_not_optimize_ptr(fft.tmp_re[0]); });
    TIME_US(t_ntt_i, 1000, { fft_double_inv_real(ra, fft.tmp_re[0], fft.tmp_im[0], &fft); do_not_optimize_ptr(ra); });
    printf("FFT-D  1-Lb N=1024 breakdown: Fwd=%.2f us, Inv=%.2f us\n", t_ntt_f, t_ntt_i);

    return 0;
}
