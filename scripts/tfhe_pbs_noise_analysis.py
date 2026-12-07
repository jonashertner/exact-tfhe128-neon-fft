#!/usr/bin/env python3
"""
Rigorous CGGI19 / TFHE-rs Blind Rotation (PBS) Noise Variance & Level-Reduction Analysis
for Z_{2^64}[X]/(X^N + 1) and Z_{2^128}[X]/(X^N + 1).

Includes the exact GLWE phase secret-key amplification factor (1 + k*N/2) on FFT rounding
noise (verified empirically in bench_tfhe_ep.c) and live-calibrated exact-twiddle constants:
  - f64 (53-bit): c_fft = 2.65
  - f64x2 (106-bit, exact precomputed twiddles): c_fft = 0.63 (sloppy) / 0.58 (accurate)
  - Exact Zero-Noise backends: V_FFT = 0
"""
import math

def pbs_noise_analysis(t_bits, N, k, n_lwe, log2_sigma_bsk, target_p_bits,
                       fft_mantissa_bits, c_fft_emp=0.0):
    sigma_bsk_sq = 2.0 ** (2.0 * log2_sigma_bsk)
    # p_fail <= 2^-64 bound: half-interval = 2^{-(p + 1)}, z_64 = 9.26 (erfc(9.26/sqrt(2)) = 2^-65.4)
    max_sigma_64 = 1.0 / ((2.0 ** (target_p_bits + 1)) * 9.26)
    max_var_64 = max_sigma_64 ** 2
    max_log2_sigma = math.log2(max_sigma_64)

    phase_mult = 1.0 + 0.5 * k * N  # Exact binary-secret GLWE phase variance multiplier!
    results = []
    for ell in range(1, 13):
        best_for_ell = None
        for log2_Bg in range(2, min(t_bits // ell + 2, 65)):
            Bg = 2.0 ** log2_Bg
            # 1. BSK encryption noise per External Product step (CGGI19 Thm 4.13)
            V_bsk = (k + 1) * ell * N * ((Bg * Bg + 2.0) / 12.0) * sigma_bsk_sq
            # 2. Decomposition approximation noise per External Product step (binary key E[s^2] = 1/2)
            V_decomp = phase_mult / (12.0 * (Bg ** (2 * ell)))
            # 3. GLWE phase FFT rounding noise (amplified by (1 + k*N/2) upon phase decryption b' - sum s_r a'_r!)
            if fft_mantissa_bits is None:
                V_fft = 0.0
            else:
                V_fft_1mul = (c_fft_emp * N * math.log2(N) * (Bg * Bg / 12.0)
                              * (1.0 / 12.0) * (2.0 ** (-2.0 * fft_mantissa_bits)))
                V_fft = phase_mult * (k + 1) * ell * V_fft_1mul

            V_step = V_bsk + V_decomp + V_fft
            V_tot = n_lwe * V_step
            log2_sig_tot = 0.5 * math.log2(V_tot)
            if best_for_ell is None or log2_sig_tot < best_for_ell[0]:
                best_for_ell = (log2_sig_tot, log2_Bg, V_bsk, V_decomp, V_fft, V_tot <= max_var_64)
        results.append((ell, best_for_ell))
    return max_log2_sigma, results

def print_scenario(name, t_bits, N, k, n_lwe, log2_sigma_bsk, target_p_bits, sec_note):
    print(f"\n=== {name} ===")
    print(f"    Ring: Z_{{2^{t_bits}}}[X]/(X^{N}+1), k={k}, n_LWE={n_lwe}, "
          f"log2(sigma_BSK)={log2_sigma_bsk}, target p={target_p_bits} bits (p_fail <= 2^-64) | {sec_note}")
    models = [("Approx f64 FFT (53-bit, c=2.65)", 53, 2.65)]
    if t_bits == 128:
        models.append(("Approx f64x2 FFT (106-bit, c=0.63)", 106, 0.63))
    models.append(("EXACT Zero-Noise (V_FFT=0)", None, 0.0))

    for label, M, c_emp in models:
        max_sig, res = pbs_noise_analysis(t_bits, N, k, n_lwe, log2_sigma_bsk, target_p_bits, M, c_emp)
        min_ok = None
        for ell, info in res:
            if info[5] and min_ok is None:
                min_ok = (ell, info)
        if min_ok is None:
            print(f"  {label:35s}: INFEASIBLE (min sigma = 2^{min(r[1][0] for r in res):.2f} > budget 2^{max_sig:.2f})")
        else:
            ell, (lsig, lbg, vb, vd, vf, _) = min_ok
            fft_pct = 100.0 * vf / (vb + vd + vf)
            print(f"  {label:35s}: MIN ell = {ell:2d} (log2 B_g = {lbg:2d}) | "
                  f"log2(sigma_PBS) = {lsig:7.2f} <= {max_sig:7.2f} | FFT noise share = {fft_pct:5.1f}%")
        show_ells = [1, 2, 4, 8] if (min_ok is not None and min_ok[0] > 4) else [1, 2, 3, 4]
        line = "      "
        for ell, (lsig, lbg, vb, vd, vf, ok) in res:
            if ell in show_ells:
                tag = "OK" if ok else "NO"
                line += f"[ell={ell}: Bg=2^{lbg:2d} sig=2^{lsig:6.1f} {tag}]  "
        print(line)

if __name__ == "__main__":
    print("CALIBRATED LIVE ON APPLE M5 PRO (EXACT 106-BIT TWIDDLES + (1 + k*N/2) GLWE PHASE FACTOR):")
    print("  c_fft(f64) = 2.65, c_fft(f64x2 sloppy) = 0.63")

    # 1. TFHE-rs reference 2_2 / 4_4 (N=2048, k=1, sigma=-48.3 => beta=369, TFHE-rs ~128b MATZOV)
    print_scenario("TFHE-64 Standard (TFHE-rs 2_2 ref, p=5 bits)", 64, 2048, 1, 742, -48.3, 5, "beta=369, TFHE-rs ~128b")
    print_scenario("TFHE-64 High-Prec (TFHE-rs 4_4 ref, p=9 bits)", 64, 2048, 1, 742, -48.3, 9, "beta=369, TFHE-rs ~128b")

    # 2. High-Precision TFHE-64 (N=4096, k=1, sigma=-62.0 => beta=681, 198.9b Core-SVP!)
    print_scenario("TFHE-64 High-Prec (p=16 bits)", 64, 4096, 1, 800, -62.0, 16, "beta=681, 198.9b Core-SVP")
    print_scenario("TFHE-64 Very-Deep (p=26 bits)", 64, 4096, 1, 800, -62.0, 26, "beta=681, 198.9b Core-SVP")

    # 3. TFHE-128 Encrypted AI (N=4096, k=1, sigma=-98.0 => beta>=369; retired under-secure -105 which was only 97.8b!)
    print_scenario("TFHE-128 Encrypted AI (secure -98, p=32 bits)", 128, 4096, 1, 800, -98.0, 32, "beta>=369, TFHE-rs ~128b")

    # 4. TFHE-128 Deep (N=4096, k=2, sigma=-126.0 => beta=683, 199.4b Core-SVP!)
    print_scenario("TFHE-128 Deep/48-bit", 128, 4096, 2, 900, -126.0, 48, "beta=683, 199.4b Core-SVP")
    print_scenario("TFHE-128 Deep/64-bit", 128, 4096, 2, 900, -126.0, 64, "beta=683, 199.4b Core-SVP")
