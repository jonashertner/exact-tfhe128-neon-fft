# `exact-tfhe128-neon-fft`: Exact Negacyclic Polynomial Multiplication over `Z_{2^64}` and `Z_{2^128}` on Apple Silicon

Self-contained C11 + ARM64 NEON benchmark suite, calibrated CGGI19 TFHE bootstrapping noise analyzer, and standalone zero-dependency Lean 4.36.0 algebraic verification accompanying the paper:

> **Exact Negacyclic Polynomial Multiplication over `Z_{2^64}` and `Z_{2^128}` on Apple Silicon: Six-Paradigm Shootout, High-Precision TFHE-128 Bootstrapping Speedups, and Formal Verification** (preprint in `paper/2026-12-07_paperE_exact_tfhe128_neon_fft.pdf`).

## Six Evaluated Paradigms

All six multipliers target exact (or calibrated approximate) negacyclic polynomial multiplication in `R_{t,N} = Z_{2^t}[X]/(X^N + 1)` (`t in {13, 64, 128}`, `N in {256, 512, 1024, 2048, 4096}`) on Apple Silicon ARM64 NEON:

1. **Wave-8 3-Adic Cyclotomic Native Ring Multiplier (`src/algo_3adic.h`):** Operates natively in `Z_{2^t}[Y]/(Y^{2m} + Y^m + 1)` using `3^(-1) mod 2^t` (zero extra bits `b = 0`, zero modular reductions).
2. **2-Adic Negacyclic Nussbaumer (`src/algo_2adic_nussbaumer.h`):** Harvey DIF/GS butterfly ordering with flat Karatsuba leaves (`u16` NEON for SABER, `u128` for `Z_{2^64}`, custom `u192` for `Z_{2^128}`).
3. **60-Bit Harvey-Shoup Lazy NTT + Parallel RNS-CRT (`src/algo_crt_ntt.h`):** Five 60-bit NTT primes (`p_r = 1 mod 8192`) with parallel `O(K)` floating-point quotient reconstruction (plus 30-bit NEON NTT).
4. **Exact Signed-Balanced 16-Bit Split-Limb Half-Size NEON `double` FFT (`src/algo_fft_double.h`):** 4-limb (`Z_{2^64}`) and 8-limb (`Z_{2^128}`) exact split-limb complex folding with ARM64 NEON FP64 FMAs.
5. **Fair Fully-NEON Exact-Twiddle `f64` / `f64x2` FFT (`src/algo_fft_double.h`, `src/exact_dd_twiddles.h`, `src/bench_tfhe_ep.c`):** 53-bit `f64` and 106-bit double-double `f64x2` with precomputed 60-digit Decimal twiddles (`c_fft = 0.63` sloppy / `0.58` accurate).
6. **Recursive Even/Odd Negacyclic Karatsuba (`src/algo_karatsuba.h`):** NEON-vectorized baseline (including 8-wide `u16` SABER).

## Headline Post-Audit Findings & Honest Trade-Offs

- **High-Security (199.4-Bit Core-SVP) TFHE-128 External Product Speedups (DRAM Streaming):** Under the live-calibrated CGGI19 noise model with exact `(1 + k * N / 2)` GLWE phase secret-key amplification (`N = 4096, k = 2, n_LWE = 900, sigma_BSK = 2^(-126)`), eliminating FFT rounding noise cuts gadget level `ell: 2 -> 1` (`p = 48`) and `ell: 4 -> 2` (`p = 64`). On Apple M5 Pro P-core distinct-BSK DRAM streaming (`128 MB` to `512 MB` pools), Complete Exact 8-Limb NEON FFT beats fair fully-NEON exact-twiddle `f64x2` by **`1.15x` to `1.33x`** (`p = 48`) and **`1.28x` to `1.38x`** (`p = 64`), and beats 4-Prime Harvey NTT by **`1.28x` to `1.46x`**. At equal gadget level `ell`, fair NEON `f64x2` remains faster (`0.75x - 0.86x` for Exact 8-Limb).
- **Explicit Memory Trade-Off (Serialized vs. Pre-Transformed Fourier BSK):** Halving `ell` makes the **raw serialized BSK `2.0x` smaller**, while the **pre-transformed Fourier BSK in RAM becomes `2.0x` larger** (`2.03 GB` vs. `1.01 GB` for `p = 48`; `4.05 GB` vs. `2.03 GB` for `p = 64` at `n_LWE = 900`), because Exact 8-Limb stores `256 KB` per transformed polynomial versus `64 KB` for `f64x2`.
- **High-Precision TFHE-64 (`p = 26`) Parity:** At `N = 4096, k = 1, sigma_BSK = 2^(-62)` (`198.9`-bit Core-SVP), GLWE phase amplification pushes `f64` to `ell = 8` versus Exact 4-Limb `ell = 2` (`4.0x` level cut), reaching `0.93x` DRAM parity (`147.5 us` vs. `136.9 us`) at `1.0x` equal Fourier RAM and `4.0x` smaller serialized BSK. For standard low-precision TFHE-64 (`2_2`/`4_4`), 1-limb `f64` remains `4x - 5x` faster.
- **Exactness Boundary & `L = 64` Counterexample:** Exhaustive 2,048-bin coherent odd-frequency square-wave testing at `N = 4096` confirms zero bit errors for Exact 8-Limb across all TFHE accumulation regimes `L <= 32` (`max |res| = 0.132812` at `L = 18`, `0.312500` at `L = 32`), and exhibits an explicit **`L = 64` counterexample** (`max |res| = 17/32 = 0.531250 > 0.5`, `41 / 4096` `llround()` errors despite `5` full integer guard bits below `2^53`), proving that integer dynamic-range bounds alone cannot establish IEEE-754 FFT exactness.
- **Wave-8 3-Adic Cyclotomic (`SPDZ2k` MPC Niche):** On Apple Silicon CPU, Wave-8 3-adic loses to FFT and CRT-NTT because ARM64 NEON lacks 64x64 integer vector multiply instructions (though its native `u64` leaf kernel runs `2.19x` faster than `u128` 2-adic Nussbaumer at `N = 1024`). Its uncontested domain is dishonest-majority `SPDZ2k` / Overdrive2k MPC, zkVMs, and FP64-less `Z_{2^k}` ASICs: zero online transform communication, zero bit-decomposition or truncation (`b = 0` extra bits), and **`20.0x` to `53.3x` fewer Beaver triples** than schoolbook multiplication for `N = 1024 .. 4096`.
- **Honest Formal Verification Scope Boundary:** `lean/PM1_3AdicRing.lean` (standalone, zero-dependency Lean 4.36.0, 0 `sorry`, 0 custom `axiom`, 0 `native_decide`) formally proves 12 audited headline theorems covering the exact 3-adic ring algebra (`3^(-1) mod 2^t`, CRT split roundtrip, multiplication-free `DFT_3`, 3-product Eisenstein Karatsuba, Wave-8 unit lemmas, and signed 16-bit limb reconstruction) plus the exact integer magnitude bound `split_limb16_guard_bound` (`L * N * 32768^2 <= 2^45`). It does **not** formalize IEEE-754 floating-point FFT rounding. Companion `< 2^(-128)` TFHE-128 bootstrapping failure certificates live in `DyadCert` (`DyadCert/TFHENoise.lean`).

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/common.h` | Shared types (`u16`, `u64`, `u128`, `u192`), timing, and RNG helpers. |
| `src/algo_3adic.h` | Wave-8 3-adic cyclotomic ring multiplier over `Z_{2^t}[Y]/(Y^{2m} + Y^m + 1)`. |
| `src/algo_2adic_nussbaumer.h` | 2-adic negacyclic Nussbaumer multiplier (`u16` / `u128` / `u192`). |
| `src/algo_crt_ntt.h` | 60-bit Harvey-Shoup lazy NTT + parallel `O(K)` RNS-CRT (and 30-bit NEON NTT). |
| `src/algo_fft_double.h` | Signed-balanced 16-bit split-limb half-size ARM64 NEON `double` FFT & 1-limb `f64`. |
| `src/algo_karatsuba.h` | Recursive even/odd negacyclic Karatsuba (including NEON `u16` SABER). |
| `src/exact_dd_twiddles.h` | Exact 106-bit double-double `(hi, lo)` twiddle tables for `N = 1024, 4096`. |
| `src/bench_main.c` | Six-paradigm single-multiplication exactness and latency shootout. |
| `src/bench_tfhe_ep.c` | Noise calibration, GLWE phase test, 2,048-bin coherent square-wave test (`L <= 64`), and distinct-BSK DRAM-streaming EP shootout. |
| `src/profile_breakdown.c` | Stage-by-stage `N = 1024` micro-profiler diagnosing NEON FP64 vs. integer asymmetry. |
| `scripts/plan_and_verify.py` | 3-adic decomposition tree optimizer and exactness verifier. |
| `scripts/tfhe_pbs_noise_analysis.py` | Calibrated CGGI19 blind-rotation variance and gadget-level solver. |
| `scripts/gen_exact_dd_twiddles.py` | 60-digit Decimal generator for `src/exact_dd_twiddles.h`. |
| `lean/PM1_3AdicRing.lean` | Standalone zero-dependency Lean 4.36.0 formalization (12 audited theorems). |
| `lean/lean-toolchain` | Pinned Lean toolchain (`leanprover/lean4:v4.36.0`). |
| `paper/` | LaTeX source and compiled PDF preprint (`2026-12-07_paperE_exact_tfhe128_neon_fft.{tex,pdf}`). |

## Build & Run Commands

Requires Apple Silicon (ARM64 NEON) with Apple `clang` (tested with Apple `clang` 21.0.0), Python 3.10+ (standard library only), and optionally Lean 4.36.0 (`elan`) for the formal proofs.

```bash
# 1. Build all three C11 / ARM64 NEON benchmark binaries
make all

# 2. Run the TFHE-128/64 External Product, noise calibration, and L=64 adversarial suite
./bench_tfhe_ep

# 3. Run the six-paradigm single-multiplication shootout and N=1024 stage profiler
./bench_main
./profile_breakdown

# 4. Run Python algebraic tree verifier and CGGI19 noise/level solver
python3 scripts/plan_and_verify.py
python3 scripts/tfhe_pbs_noise_analysis.py

# 5. Machine-check the standalone Lean 4.36.0 algebraic proofs (exit 0, 0 warnings)
export PATH="$HOME/.elan/bin:$PATH"
make lean

# 6. Clean compiled binaries
make clean
```

## Provenance & License

Authored and directed by Jonas Hertner with AI-assisted C11/NEON kernel engineering, noise modeling, hostile-audit verification, and Lean 4.36.0 formalization; all performance measurements were executed live on Apple M5 Pro hardware and all formal theorems are independently checked by the Lean 4.36.0 kernel. Released under the Apache 2.0 license (`LICENSE`).
