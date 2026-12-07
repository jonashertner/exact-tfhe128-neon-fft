#!/usr/bin/env python3
"""
Generate exact 106-bit double-double (hi, lo) sin/cos twiddle tables for
N = 1024 and N = 4096 using 60-digit Decimal arithmetic (zero Taylor cancellation).
"""
from decimal import Decimal, getcontext
import os

getcontext().prec = 60

def dec_pi():
    def atan_inv(m):
        m = Decimal(m)
        m2 = m * m
        term = Decimal(1) / m
        s = term
        k = 1
        while True:
            term = -term / m2
            add = term / (2 * k + 1)
            if abs(add) < Decimal("1e-55"):
                break
            s += add
            k += 1
        return s
    return Decimal(16) * atan_inv(5) - Decimal(4) * atan_inv(239)

def dec_sincos(x):
    x2 = x * x
    s = x
    st = x
    c = Decimal(1)
    ct = Decimal(1)
    k = 1
    while True:
        ct = -ct * x2 / Decimal((2 * k - 1) * (2 * k))
        c += ct
        st = -st * x2 / Decimal((2 * k) * (2 * k + 1))
        s += st
        if abs(ct) < Decimal("1e-55") and abs(st) < Decimal("1e-55"):
            break
        k += 1
    return s, c

def to_dd(val):
    hi = float(val)
    rem = val - Decimal.from_float(hi)
    lo = float(rem)
    return hi, lo

def bitrev(x, bits):
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r

def emit_table(f, pi_val, N):
    M = N // 2
    tw_rh, tw_rl, tw_ih, tw_il = [], [], [], []
    max_unit_err = Decimal(0)
    for j in range(M):
        ang = pi_val * Decimal(j) / Decimal(N)
        s, c = dec_sincos(ang)
        ch, cl = to_dd(c)
        sh, sl = to_dd(s)
        tw_rh.append(ch); tw_rl.append(cl); tw_ih.append(sh); tw_il.append(sl)
        cd = Decimal.from_float(ch) + Decimal.from_float(cl)
        sd = Decimal.from_float(sh) + Decimal.from_float(sl)
        err = abs(cd * cd + sd * sd - Decimal(1))
        if err > max_unit_err:
            max_unit_err = err
    wf_rh = [0.0] * M; wf_rl = [0.0] * M; wf_ih = [0.0] * M; wf_il = [0.0] * M
    wf_rh[0] = 1.0
    m = 1
    s_bits = 0
    while m < M:
        for i in range(m):
            br = bitrev(i, s_bits)
            ang = pi_val * Decimal(br) / Decimal(m)
            s, c = dec_sincos(ang)
            ch, cl = to_dd(c)
            sh, sl = to_dd(s)
            wf_rh[m + i] = ch; wf_rl[m + i] = cl; wf_ih[m + i] = sh; wf_il[m + i] = sl
        m <<= 1
        s_bits += 1
    def dump(name, arr):
        f.write(f"static const double {name}_{N}[{len(arr)}] = {{\n")
        for i in range(0, len(arr), 4):
            chunk = ", ".join(f"{v.hex()}" for v in arr[i:i + 4])
            f.write(f"    {chunk},\n")
        f.write("};\n")
    dump("EXACT_TW_RH", tw_rh); dump("EXACT_TW_RL", tw_rl)
    dump("EXACT_TW_IH", tw_ih); dump("EXACT_TW_IL", tw_il)
    dump("EXACT_WF_RH", wf_rh); dump("EXACT_WF_RL", wf_rl)
    dump("EXACT_WF_IH", wf_ih); dump("EXACT_WF_IL", wf_il)
    return float(max_unit_err)

if __name__ == "__main__":
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "src",
        "exact_dd_twiddles.h",
    )
    pi_val = dec_pi()
    with open(out_path, "w") as f:
        f.write("#ifndef PM1_EXACT_DD_TWIDDLES_H\n#define PM1_EXACT_DD_TWIDDLES_H\n")
        e1024 = emit_table(f, pi_val, 1024)
        e4096 = emit_table(f, pi_val, 4096)
        f.write("#endif /* PM1_EXACT_DD_TWIDDLES_H */\n")
    print(f"Generated exact_dd_twiddles.h (max |cos^2+sin^2-1|: N=1024 -> {e1024:.3e}, N=4096 -> {e4096:.3e})")
