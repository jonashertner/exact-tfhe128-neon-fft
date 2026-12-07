#!/usr/bin/env python3
"""
Algebraic verification and parameter optimization for PM1:
Exact negacyclic polynomial multiplication in Z_{2^t}[X]/(X^N + 1)
for t in {13, 64, 128} and N in {256, 512, 1024, 2048, 4096}.
"""
import random
import math

# ==============================================================================
# 1. Exact Reference Negacyclic Multiplication mod (X^N + 1, 2^t)
# ==============================================================================
def negacyclic_mul_ref(a, b, N, mod):
    c = [0] * N
    for i in range(N):
        ai = a[i]
        for j in range(N):
            k = i + j
            if k < N:
                c[k] = (c[k] + ai * b[j]) % mod
            else:
                c[k - N] = (c[k - N] - ai * b[j]) % mod
    return c

# ==============================================================================
# 2. Recursive 3-Adic Cyclotomic Ring R_m = Z_{2^t}[Y] / (Y^{2m} + Y^m + 1)
# ==============================================================================
def rm_add(a, b, mod):
    return [(x + y) % mod for x, y in zip(a, b)]

def rm_sub(a, b, mod):
    return [(x - y) % mod for x, y in zip(a, b)]

def rm_mul_yr(a, r, m, mod):
    """Multiply a(Y) in R_m = Z_{mod}[Y]/(Y^{2m} + Y^m + 1) by Y^r (0 <= r < 3m)."""
    r %= (3 * m)
    if r == 0:
        return list(a)
    n = 2 * m
    res = [0] * n
    for i, val in enumerate(a):
        if val == 0:
            continue
        pos = (i + r) % (3 * m)
        if pos < n:
            res[pos] = (res[pos] + val) % mod
        else:
            # Y^{2m + j} = -Y^j - Y^{m + j}
            j = pos - n
            res[j] = (res[j] - val) % mod
            res[m + j] = (res[m + j] - val) % mod
    return res

def rm_mul_schoolbook(a, b, m, mod):
    n = 2 * m
    tmp = [0] * (2 * n)
    for i in range(n):
        ai = a[i]
        for j in range(n):
            tmp[i + j] = (tmp[i + j] + ai * b[j]) % mod
    # Reduce mod (Y^{2m} + Y^m + 1), using Y^{3m} = 1 and Y^{2m+j} = -Y^j - Y^{m+j}
    res = [0] * n
    for idx, val in enumerate(tmp):
        pos = idx % (3 * m)
        if pos < n:
            res[pos] = (res[pos] + val) % mod
        else:
            j = pos - n
            res[j] = (res[j] - val) % mod
            res[m + j] = (res[m + j] - val) % mod
    return res

def dft3_radix3(arr, T, step_exp, m, mod, inverse=False):
    """
    Exact T-point 3-adic DFT over R_m (T = 3^mu), omega = Y^{step_exp} with T*step_exp = 3m.
    """
    n = len(arr)
    assert n == T
    if n == 1:
        return [list(arr[0])]
    # Cooley-Tukey decimation in time (recursive radix-3 for algebraic test)
    n3 = n // 3
    e0 = dft3_radix3(arr[0::3], n3, (step_exp * 3) % (3 * m), m, mod, inverse)
    e1 = dft3_radix3(arr[1::3], n3, (step_exp * 3) % (3 * m), m, mod, inverse)
    e2 = dft3_radix3(arr[2::3], n3, (step_exp * 3) % (3 * m), m, mod, inverse)
    out = [None] * n
    sign = -1 if inverse else 1
    w_m = m if not inverse else 2 * m  # Y^m or Y^{2m}
    for k in range(n3):
        t1 = rm_mul_yr(e1[k], (sign * k * step_exp) % (3 * m), m, mod)
        t2 = rm_mul_yr(e2[k], (sign * 2 * k * step_exp) % (3 * m), m, mod)
        # Butterfly:
        # y0 = x0 + t1 + t2
        # y1 = x0 + w*t1 + w^2*t2 = (x0 - t2) + w*(t1 - t2)
        # y2 = x0 + w^2*t1 + w*t2 = (x0 - t1) - w*(t1 - t2)
        x0 = e0[k]
        s = rm_add(t1, t2, mod)
        diff = rm_sub(t1, t2, mod)
        u = rm_mul_yr(diff, w_m, m, mod)
        out[k] = rm_add(x0, s, mod)
        out[k + n3] = rm_add(rm_sub(x0, t2, mod), u, mod)
        out[k + 2 * n3] = rm_sub(rm_sub(x0, t1, mod), u, mod)
    return out

def rm_mul_recursive(a, b, m, mod):
    """
    Recursive 3-adic Schoenhage multiplication in R_m = Z_{mod}[Y]/(Y^{2m} + Y^m + 1)
    using Z^{2T} + Z^T + 1 = (Z^T - Y^d)(Z^T - Y^{2d}) when m = T * d and T | d.
    """
    # Find largest power of 3, T = 3^b >= 3, such that T^2 | m
    T = 1
    while m % ((T * 3) ** 2) == 0:
        T *= 3
    if T == 1 or m <= 9:
        return rm_mul_schoolbook(a, b, m, mod)
    d = m // T
    assert d % T == 0
    s = d // T  # zeta = Y^s, zeta^T = Y^d, omega = Y^{3s}
    inv_3T = pow(3 * T, -1, mod)

    # Split a, b into 2T chunks of length d, embedded in R_d (length 2d)
    def to_eval(poly):
        chunks = [poly[i * d:(i + 1) * d] + [0] * d for i in range(2 * T)]
        # CRT mod (Z^T - Y^d) and (Z^T - Y^{2d})
        f1 = [None] * T
        f2 = [None] * T
        for i in range(T):
            hi_yd = rm_mul_yr(chunks[i + T], d, d, mod)
            hi_y2d = rm_mul_yr(chunks[i + T], 2 * d, d, mod)
            c1 = rm_add(chunks[i], hi_yd, mod)
            c2 = rm_add(chunks[i], hi_y2d, mod)
            # Twist by zeta^i = Y^{i*s} and zeta^{2i} = Y^{2*i*s}
            f1[i] = rm_mul_yr(c1, i * s, d, mod)
            f2[i] = rm_mul_yr(c2, 2 * i * s, d, mod)
        return dft3_radix3(f1, T, 3 * s, d, mod, False), dft3_radix3(f2, T, 3 * s, d, mod, False)

    A1, A2 = to_eval(a)
    B1, B2 = to_eval(b)
    C1_hat = [rm_mul_recursive(A1[j], B1[j], d, mod) for j in range(T)]
    C2_hat = [rm_mul_recursive(A2[j], B2[j], d, mod) for j in range(T)]

    h1_tw = dft3_radix3(C1_hat, T, 3 * s, d, mod, True)
    h2_tw = dft3_radix3(C2_hat, T, 3 * s, d, mod, True)

    # Untwist and inverse CRT:
    # (Y^{2d} - Y^d)^{-1} = 3^{-1} * (1 + 2 Y^d)
    # Note h1_tw, h2_tw are scaled by T. So h_hi_unscaled = (h2 - h1) * (1 + 2 Y^d) * (3T)^{-1}
    # And h_lo = h1 * T^{-1} - Y^d * h_hi
    inv_T = (3 * inv_3T) % mod
    res = [0] * (2 * m)
    for i in range(T):
        h1 = rm_mul_yr(h1_tw[i], (3 * d - (i * s) % (3 * d)) % (3 * d), d, mod)
        h2 = rm_mul_yr(h2_tw[i], (3 * d - (2 * i * s) % (3 * d)) % (3 * d), d, mod)
        diff = rm_sub(h2, h1, mod)
        # diff * (1 + 2 Y^d) * inv_3T
        diff_yd = rm_mul_yr(diff, d, d, mod)
        h_hi = [((diff[u] + 2 * diff_yd[u]) * inv_3T) % mod for u in range(2 * d)]
        h_hi_yd = rm_mul_yr(h_hi, d, d, mod)
        h_lo = [(h1[u] * inv_T - h_hi_yd[u]) % mod for u in range(2 * d)]
        # Recombine: h_lo at Z^i (= Y^{i*d}), h_hi at Z^{i+T} (= Y^{(i+T)*d})
        for u in range(2 * d):
            # Add h_lo[u] at position i*d + u mod (Y^{2m}+Y^m+1)
            for base, val in ((i * d + u, h_lo[u]), ((i + T) * d + u, h_hi[u])):
                pos = base % (3 * m)
                if pos < 2 * m:
                    res[pos] = (res[pos] + val) % mod
                else:
                    j = pos - 2 * m
                    res[j] = (res[j] - val) % mod
                    res[m + j] = (res[m + j] - val) % mod
    return res

def negacyclic_3adic(a, b, N, mod, T, m):
    """Exact negacyclic mul in Z_{mod}[X]/(X^N+1) via outer T-point 3-adic FFT over R_m."""
    L = (T + 1) // 2
    k = (N + L - 1) // L
    assert m >= k and (m % (T // 3) == 0)
    step_exp = (3 * m) // T
    inv_T = pow(T, -1, mod)

    def split(poly):
        blocks = []
        for i in range(T):
            blk = [0] * (2 * m)
            if i < L:
                start = i * k
                end = min(start + k, N)
                for u in range(end - start):
                    blk[u] = poly[start + u]
            blocks.append(blk)
        return blocks

    A_hat = dft3_radix3(split(a), T, step_exp, m, mod, False)
    B_hat = dft3_radix3(split(b), T, step_exp, m, mod, False)
    C_hat = [rm_mul_recursive(A_hat[j], B_hat[j], m, mod) for j in range(T)]
    C_blk = dft3_radix3(C_hat, T, step_exp, m, mod, True)

    out = [0] * N
    for i in range(T):
        base = i * k
        for u in range(2 * k - 1):
            idx = base + u
            if idx >= 2 * N - 1:
                continue
            val = (C_blk[i][u] * inv_T) % mod
            if idx < N:
                out[idx] = (out[idx] + val) % mod
            else:
                out[idx - N] = (out[idx - N] - val) % mod
    return out

# ==============================================================================
# 3. Recursive 2-Adic Negacyclic Nussbaumer in Z_{2^{t+b}}[Y]/(Y^{2k} + 1)
# ==============================================================================
def negacyclic_2adic_nussbaumer(a, b, N, t_bits, M):
    """Exact negacyclic mul in Z_{2^{t_bits}}[X]/(X^N + 1) via 1-level 2-adic Nussbaumer."""
    assert N % M == 0
    k = N // M
    b_extra = M.bit_length() - 1
    assert (1 << b_extra) == M
    assert (2 * k) % M == 0
    mod_ext = 1 << (t_bits + b_extra)
    mod_out = 1 << t_bits
    step = (2 * k) // M  # psi = Y^step, psi^M = Y^{2k} = -1, omega = Y^{2*step}

    def ym_mul_yr(poly, r):
        # Multiply mod (Y^{2k} + 1) by Y^r
        n = 2 * k
        r %= (2 * n)
        res = [0] * n
        for i, v in enumerate(poly):
            pos = (i + r) % (2 * n)
            if pos < n:
                res[pos] = (res[pos] + v) % mod_ext
            else:
                res[pos - n] = (res[pos - n] - v) % mod_ext
        return res

    def dft2(arr, n, s_exp, inv=False):
        if n == 1:
            return [list(arr[0])]
        n2 = n // 2
        e0 = dft2(arr[0::2], n2, (s_exp * 2) % (4 * k), inv)
        e1 = dft2(arr[1::2], n2, (s_exp * 2) % (4 * k), inv)
        out = [None] * n
        sign = -1 if inv else 1
        for j in range(n2):
            tw = ym_mul_yr(e1[j], (sign * j * s_exp) % (4 * k))
            out[j] = [(e0[j][u] + tw[u]) % mod_ext for u in range(2 * k)]
            out[j + n2] = [(e0[j][u] - tw[u]) % mod_ext for u in range(2 * k)]
        return out

    def to_hat(poly):
        blocks = []
        for i in range(M):
            blk = poly[i * k:(i + 1) * k] + [0] * k
            blocks.append(ym_mul_yr(blk, i * step))
        return dft2(blocks, M, 2 * step, False)

    A_hat = to_hat(a)
    B_hat = to_hat(b)
    C_hat = [negacyclic_mul_ref(A_hat[j], B_hat[j], 2 * k, mod_ext) for j in range(M)]
    C_tw = dft2(C_hat, M, 2 * step, True)

    out = [0] * N
    for i in range(M):
        blk = ym_mul_yr(C_tw[i], (4 * k - (i * step) % (4 * k)) % (4 * k))
        # Exact division by M = 2^{b_extra} (low b_extra bits MUST be 0!)
        for u in range(2 * k):
            assert (blk[u] & ((1 << b_extra) - 1)) == 0, f"Non-zero low bits at i={i}, u={u}"
            val = (blk[u] >> b_extra) % mod_out
            if u < k:
                out[i * k + u] = (out[i * k + u] + val) % mod_out
            else:
                if i + 1 < M:
                    out[(i + 1) * k + (u - k)] = (out[(i + 1) * k + (u - k)] + val) % mod_out
                else:
                    out[u - k] = (out[u - k] - val) % mod_out
    return out

# ==============================================================================
# 4. Run Exact Verification Tests
# ==============================================================================
def run_tests():
    rng = random.Random(42)
    print("=== Algebraic Verification: Recursive 3-Adic & 2-Adic Nussbaumer ===")
    # Test recursive R_m over Z_{2^64} and Z_{2^128}
    for t_bits in (64, 128):
        mod = 1 << t_bits
        for m in (9, 18, 27, 81):
            a = [rng.randrange(mod) for _ in range(2 * m)]
            b = [rng.randrange(mod) for _ in range(2 * m)]
            # Also adversarial max-value
            if m == 27:
                a[0] = mod - 1; b[0] = mod - 1
            got = rm_mul_recursive(a, b, m, mod)
            ref = rm_mul_schoolbook(a, b, m, mod)
            assert got == ref, f"FAIL R_{m} mod 2^{t_bits}"
        print(f"  [PASS] Recursive R_m (m=9,18,27,81) exact mod 2^{t_bits}")

    # Test full negacyclic 3-adic & 2-adic on N=64, 128, 256 over Z_{2^64} and Z_{2^128}
    for t_bits in (13, 64, 128):
        mod = 1 << t_bits
        for N, T, m, M2 in [(64, 9, 15, 8), (64, 27, 9, 8), (128, 27, 18, 16)]:
            a = [rng.randrange(mod) for _ in range(N)]
            b = [rng.randrange(mod) for _ in range(N)]
            # adversarial max
            a[0] = mod - 1; a[N - 1] = mod - 1
            b[0] = mod - 1; b[N - 1] = mod - 1
            ref = negacyclic_mul_ref(a, b, N, mod)
            got3 = negacyclic_3adic(a, b, N, mod, T, m)
            got2 = negacyclic_2adic_nussbaumer(a, b, N, t_bits, M2)
            assert got3 == ref, f"FAIL 3-adic N={N}, T={T}, m={m}, t={t_bits}"
            assert got2 == ref, f"FAIL 2-adic N={N}, M={M2}, t={t_bits}"
        print(f"  [PASS] Full negacyclic 3-adic & 2-adic exact mod 2^{t_bits} (random + adversarial max)")

# ==============================================================================
# 5. Find Optimal 60-bit & 30-bit NTT-Friendly Primes (p = 1 mod 8192)
# ==============================================================================
def is_prime(n):
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p: return True
        if n % p == 0: return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def find_primitive_root_2N(p, twoN):
    assert (p - 1) % twoN == 0
    exp = (p - 1) // twoN
    for g in range(2, 1000):
        w = pow(g, exp, p)
        if pow(w, twoN // 2, p) == p - 1:
            return w
    raise RuntimeError("No root found")

def find_primes():
    print("\n=== NTT-Friendly Primes (p = 1 mod 8192) ===")
    # 5 primes < 2^60 (Harvey lazy NTT requires 4p < 2^64, actually p < 2^62; < 2^60 is super safe!)
    p60 = []
    cand = (1 << 60) - 8192 + 1
    while len(p60) < 5:
        if is_prime(cand):
            w = find_primitive_root_2N(cand, 8192)
            p60.append((cand, w))
        cand -= 8192
    prod3 = math.prod(x[0] for x in p60[:3])
    prod5 = math.prod(x[0] for x in p60[:5])
    print(f"  60-bit primes (prod3 = 2^{math.log2(prod3):.2f} > 2^139, prod5 = 2^{math.log2(prod5):.2f} > 2^267):")
    for idx, (p, w) in enumerate(p60):
        print(f"    P60[{idx}] = {p}ULL (0x{p:016x}ULL), psi_8192 = {w}ULL")

    # 9 primes < 2^30 for NEON 32-bit sqrdmulh NTT (if needed)
    p30 = []
    cand = (1 << 30) - 8192 + 1
    while len(p30) < 9:
        if is_prime(cand):
            w = find_primitive_root_2N(cand, 8192)
            p30.append((cand, w))
        cand -= 8192
    prod5_30 = math.prod(x[0] for x in p30[:5])
    prod9_30 = math.prod(x[0] for x in p30[:9])
    print(f"  30-bit primes (prod5 = 2^{math.log2(prod5_30):.2f} > 2^139, prod9 = 2^{math.log2(prod9_30):.2f} > 2^267):")
    for idx, (p, w) in enumerate(p30):
        print(f"    P30[{idx}] = {p}, psi_8192 = {w}")

# ==============================================================================
# 6. Parameter & Operation Count Optimization for 3-Adic and 2-Adic Trees
# ==============================================================================
def analyze_3adic_trees():
    print("\n=== Optimal 3-Adic Decomposition Trees for N = 256..4096 ===")
    # Cost of leaf R_m (degree 2m):
    # f = f0 + Y^m f1 -> 3 products of length m via Karatsuba
    def poly_mul_cost(n):
        if n <= 4:
            return {1: 1, 2: 3, 3: 6, 4: 9}[n]
        if n % 3 == 0 and n <= 27:
            # 3-way Karatsuba = 6 products of size n/3
            return 6 * poly_mul_cost(n // 3)
        if n % 2 == 0:
            return 3 * poly_mul_cost(n // 2)
        return n * n

    def rm_cost(m, allow_rec=True):
        # Karatsuba directly on R_m: 3 * poly_mul_cost(m)
        best = (3 * poly_mul_cost(m), f"Kara({m})")
        if allow_rec:
            T = 3
            while m % (T * T) == 0:
                d = m // T
                sub_c, sub_desc = rm_cost(d, True)
                tot = 2 * T * sub_c
                if tot < best[0]:
                    best = (tot, f"Rec(T={T}, d={d})->{sub_desc}")
                T *= 3
        return best

    for N in (256, 512, 1024, 2048, 4096):
        print(f"  N = {N}:")
        cands = []
        for mu in range(2, 7):
            T = 3 ** mu
            L = (T + 1) // 2
            k = (N + L - 1) // L
            step = T // 3
            m_min = ((k + step - 1) // step) * step
            # Also try slightly larger m that are divisible by 9*step or 27*step for better inner split!
            for mult in range(1, 5):
                m = m_min + (mult - 1) * step
                if m > 4 * k + 81:
                    continue
                leaf_c, desc = rm_cost(m, True)
                total_muls = T * leaf_c
                state_words = T * 2 * m
                cands.append((total_muls, state_words, T, L, k, m, desc))
        cands.sort()
        for total_muls, state_words, T, L, k, m, desc in cands[:4]:
            print(f"    T={T:3d} L={L:3d} k={k:3d} m={m:3d} | state={state_words:6d} ({state_words/N:4.2f}N) | muls={total_muls:7d} | {desc}")

if __name__ == "__main__":
    run_tests()
    find_primes()
    analyze_3adic_trees()
