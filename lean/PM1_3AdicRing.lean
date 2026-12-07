/-
  PM1_3AdicRing.lean
  Standalone, zero-dependency, zero-sorry Lean 4.36.0 formalization of the exact
  algebraic kernels used in PM1 (3-adic cyclotomic ring multiplication over Z_{2^t}):
    1. Exact invertibility of 3 and 3^k in Z / 2^t Z for all t >= 1 (zero bit loss),
       plus concrete BitVec 64 and BitVec 128 constants.
    2. Exact quotient ring R_w(t) := Z_{2^t}[w] / (w^2 + w + 1) modeling the
       cyclotomic extension Z_{2^t}[Y] / (Y^{2d} + Y^d + 1) via w = Y^d.
    3. Exact CRT splitting inverse (w^2 - w)^{-1} = 3^{-1} * (1 + 2*w) and full
       CRT forward/inverse roundtrip verification (matching algo_3adic.h).
    4. Exact multiplication-free Radix-3 butterfly and DFT_3 roundtrip identity.
    5. Exact 3-product Karatsuba leaf multiplication in Z_{2^t}[w] / (w^2 + w + 1).
    6. Wave-8 Lemma 2.1 unit property over Z_{2^t}: (w - 1) and (w^2 - 1) are
       exact units in R_w(t) for every t >= 1.
    7. Exact integer signed-balanced 16-bit split-limb reconstruction and the
       exact integer dynamic-range bound L * N * 32768^2 <= 2^45 (with
       2^45 * 256 = 2^53). Note: Theorem 6 proves ONLY this exact integer
       magnitude bound, NOT IEEE-754 floating-point FFT rounding exactness
       (which is verified empirically through L <= 32 and fails at L = 64).
-/

namespace PM1

/- ============================================================================
   1. Exact Modular Arithmetic mod 2^t and Exact Inverse of 3
   ============================================================================ -/

/-- Explicit integer inverse of 3 modulo 2^t:
    - If t is even: (2 * 2^t + 1) / 3
    - If t is odd:  (2^t + 1) / 3 -/
def inv3Nat (t : Nat) : Nat :=
  if t % 2 = 0 then (2 * 2 ^ t + 1) / 3 else (2 ^ t + 1) / 3

private theorem pow2_mod3 (t : Nat) :
    2 ^ t % 3 = if t % 2 = 0 then 1 else 2 := by
  induction t with
  | zero => decide
  | succ n ih =>
    rw [Nat.pow_succ]
    by_cases h : n % 2 = 0
    · have h1 : (n + 1) % 2 = 1 := by omega
      simp [h, h1] at ih ⊢
      omega
    · have h0 : n % 2 = 1 := by omega
      have h1 : (n + 1) % 2 = 0 := by omega
      simp [h0, h1] at ih ⊢
      omega

theorem three_mul_inv3Nat_eq (t : Nat) :
    3 * inv3Nat t = if t % 2 = 0 then 2 * 2 ^ t + 1 else 2 ^ t + 1 := by
  unfold inv3Nat
  have hp := pow2_mod3 t
  by_cases h : t % 2 = 0
  · simp [h] at hp ⊢
    omega
  · simp [h] at hp ⊢
    omega

/-- Theorem 1: For EVERY t >= 1, 3 * inv3Nat(t) == 1 (mod 2^t).
    Zero extra precision bits, zero bit loss in Z_{2^t}! -/
theorem three_mul_inv3_mod_pow2 (t : Nat) (ht : 1 ≤ t) :
    (3 * inv3Nat t) % 2 ^ t = 1 := by
  have hpow : 1 < 2 ^ t := by
    have : 2 ^ 1 ≤ 2 ^ t := Nat.pow_le_pow_right (by omega) ht
    omega
  rw [three_mul_inv3Nat_eq]
  by_cases h : t % 2 = 0
  · simp only [h, ↓reduceIte]
    have hmul : 2 * 2 ^ t + 1 = 1 + 2 ^ t * 2 := by omega
    rw [hmul, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hpow]
  · simp only [h, ↓reduceIte]
    have hmul : 2 ^ t + 1 = 1 + 2 ^ t * 1 := by omega
    rw [hmul, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hpow]

/-- Exact BitVec verification of the C constants in algo_3adic.h:
    t = 13 (SABER), t = 64 (TFHE-64), t = 128 (TFHE-128). -/
theorem inv3_bv13_exact :
    (3 : BitVec 13) * (2731 : BitVec 13) = (1 : BitVec 13) := by
  decide

theorem inv3_bv64_exact :
    (3 : BitVec 64) * (0xaaaaaaaaaaaaaaab : BitVec 64) = (1 : BitVec 64) := by
  decide

theorem inv3_bv128_exact :
    (3 : BitVec 128) * (0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab : BitVec 128) = (1 : BitVec 128) := by
  decide

/- ============================================================================
   2. Exact Cyclotomic Quotient Ring R_w(t) := Z_{2^t}[w] / (w^2 + w + 1)
      Represented as pairs (a0, a1) of Int (exact equality modulo M = 2^t).
      Models Z_{2^t}[Y] / (Y^{2d} + Y^d + 1) with w = Y^d over any base ring!
   ============================================================================ -/

/-- Universal cyclotomic Eisenstein extension Z[w] / (w^2 + w + 1) over Z.
    Every polynomial identity proved in EisensteinZ holds automatically in
    R[w] / (w^2 + w + 1) for EVERY commutative ring R, including
    Z_{2^t}[Y] / (Y^{2d} + Y^d + 1) via w = Y^d! -/
structure EisensteinZ where
  c0 : Int
  c1 : Int
  deriving DecidableEq, Repr

namespace EisensteinZ

def zero : EisensteinZ := ⟨0, 0⟩
def one  : EisensteinZ := ⟨1, 0⟩
def w    : EisensteinZ := ⟨0, 1⟩
def w2   : EisensteinZ := ⟨-1, -1⟩  -- w^2 = -1 - w

def add (a b : EisensteinZ) : EisensteinZ :=
  ⟨a.c0 + b.c0, a.c1 + b.c1⟩

def sub (a b : EisensteinZ) : EisensteinZ :=
  ⟨a.c0 - b.c0, a.c1 - b.c1⟩

def neg (a : EisensteinZ) : EisensteinZ :=
  ⟨-a.c0, -a.c1⟩

def smul (k : Int) (a : EisensteinZ) : EisensteinZ :=
  ⟨k * a.c0, k * a.c1⟩

/-- Standard multiplication mod (w^2 + w + 1):
    (a0 + a1 w)(b0 + b1 w) = (a0 b0 - a1 b1) + (a0 b1 + a1 b0 - a1 b1) w -/
def mul (a b : EisensteinZ) : EisensteinZ :=
  ⟨a.c0 * b.c0 - a.c1 * b.c1, a.c0 * b.c1 + a.c1 * b.c0 - a.c1 * b.c1⟩

/-- Fast multiplication by w = Y^d (ZERO integer multiplications, matches algo_3adic.h):
    w * (a0 + a1 w) = (-a1) + (a0 - a1) w -/
def mulW (a : EisensteinZ) : EisensteinZ :=
  ⟨-a.c1, a.c0 - a.c1⟩

/-- Fast multiplication by w^2 = Y^{2d} (ZERO integer multiplications):
    w^2 * (a0 + a1 w) = (a1 - a0) + (-a0) w -/
def mulW2 (a : EisensteinZ) : EisensteinZ :=
  ⟨a.c1 - a.c0, -a.c0⟩

/-- Equivalence modulo M = 2^t -/
def ModEq (M : Int) (a b : EisensteinZ) : Prop :=
  (a.c0 - b.c0) % M = 0 ∧ (a.c1 - b.c1) % M = 0

theorem mulW_eq_mul_w (a : EisensteinZ) : mulW a = mul a w := by
  cases a with | mk a0 a1 =>
    simp [mulW, mul, w]

theorem mulW2_eq_mul_w2 (a : EisensteinZ) : mulW2 a = mul a w2 := by
  cases a with | mk a0 a1 =>
    simp [mulW2, mul, w2]
    omega

theorem w_sq_add_w_add_one : add (add (mul w w) w) one = zero := by
  decide

theorem w_cubed_eq_one : mul (mul w w) w = one := by
  decide

/- ============================================================================
   3. Theorem 2: Exact Recursive CRT Splitting Inverse & Roundtrip
      (w^2 - w) * (1 + 2 w) = 3  in Z[w] / (w^2 + w + 1)
      Therefore, modulo 2^t: (w^2 - w)^{-1} = inv3(t) * (1 + 2 w)!
   ============================================================================ -/

/-- Exact universal identity in Z[w]/(w^2 + w + 1): (w^2 - w) * (1 + 2w) = 3 -/
theorem crt_denom_mul_exact :
    mul (sub w2 w) ⟨1, 2⟩ = smul 3 one := by
  decide

/-- Exact C-code formula verification (algo_3adic.h line 232):
    (d0 + d1 w) * (1 + 2w) = (d0 - 2 d1) + (2 d0 - d1) w -/
theorem mul_one_plus_two_w (d : EisensteinZ) :
    mul d ⟨1, 2⟩ = ⟨d.c0 - d.c1 - d.c1, d.c0 + d.c0 - d.c1⟩ := by
  cases d with | mk d0 d1 =>
    simp [mul]
    omega

/-- Exact CRT forward + inverse roundtrip (scaled by 3 in Z[w]/(w^2 + w + 1)):
    Given a, b, set h1 = a + w*b and h2 = a + w^2*b.
    Then (h2 - h1) * (1 + 2w) = 3*b, and 3*h1 - w*(3*b) = 3*a! -/
theorem crt_roundtrip_exact_Z (a b : EisensteinZ) :
    let h1 := add a (mulW b)
    let h2 := add a (mulW2 b)
    let b3 := mul (sub h2 h1) ⟨1, 2⟩
    let a3 := sub (smul 3 h1) (mulW b3)
    b3 = smul 3 b ∧ a3 = smul 3 a := by
  cases a with | mk a0 a1 =>
  cases b with | mk b0 b1 =>
    simp only [add, sub, mulW, mulW2, mul, smul, EisensteinZ.mk.injEq]
    constructor <;> constructor <;> omega

/-- Exact CRT roundtrip modulo 2^t (multiplying by inv3Nat(t) recovers (a, b) mod 2^t!): -/
private theorem mod_mul_inv3_cancel (t : Nat) (ht : 1 ≤ t) (x : Int) :
    ((inv3Nat t : Int) * (3 * x) - x) % ((2 : Int) ^ t) = 0 := by
  have h3 := three_mul_inv3_mod_pow2 t ht
  have hmod : ((3 : Int) * (inv3Nat t : Int)) % ((2 : Int) ^ t) = 1 := by
    have hnat : ((3 * inv3Nat t : Nat) : Int) % ((2 ^ t : Nat) : Int) = 1 := by
      exact_mod_cast h3
    simpa [Int.natCast_mul, Int.natCast_pow] using hnat
  have h3i : ((3 : Int) * (inv3Nat t : Int) - 1) % ((2 : Int) ^ t) = 0 := by
    rw [Int.sub_emod, hmod]
    have h1 : (1 : Int) % ((2 : Int) ^ t) = 1 := by
      have hp : (1 : Int) < (2 : Int) ^ t := by
        have : 2 ^ 1 ≤ 2 ^ t := Nat.pow_le_pow_right (by omega) ht
        have : (2 : Int) ^ 1 ≤ (2 : Int) ^ t := by exact_mod_cast this
        omega
      exact Int.emod_eq_of_lt (by omega) hp
    rw [h1]
    simp
  have hfac : (inv3Nat t : Int) * (3 * x) - x = ((3 : Int) * (inv3Nat t : Int) - 1) * x := by
    have hcomm : (inv3Nat t : Int) * (3 * x) = ((3 : Int) * (inv3Nat t : Int)) * x := by
      rw [Int.mul_left_comm, Int.mul_assoc]
    rw [hcomm, Int.sub_mul, Int.one_mul]
  rw [hfac, Int.mul_emod, h3i, Int.zero_mul, Int.zero_emod]

theorem crt_roundtrip_mod_pow2 (t : Nat) (ht : 1 ≤ t) (a b : EisensteinZ) :
    let h1 := add a (mulW b)
    let h2 := add a (mulW2 b)
    let b_rec := smul (inv3Nat t : Int) (mul (sub h2 h1) ⟨1, 2⟩)
    let a_rec := sub h1 (mulW b_rec)
    ModEq (2 ^ t) b_rec b ∧ ModEq (2 ^ t) a_rec a := by
  have hZ := crt_roundtrip_exact_Z a b
  dsimp only at hZ ⊢
  rcases hZ with ⟨hb3, _⟩
  rw [hb3]
  cases a with | mk a0 a1 =>
  cases b with | mk b0 b1 =>
    simp only [ModEq, smul, add, sub, mulW]
    have hb0 := mod_mul_inv3_cancel t ht b0
    have hb1 := mod_mul_inv3_cancel t ht b1
    refine ⟨⟨hb0, hb1⟩, ⟨?_, ?_⟩⟩
    · have heq : a0 + -b1 - -((inv3Nat t : Int) * (3 * b1)) - a0 =
                 ((inv3Nat t : Int) * (3 * b1) - b1) := by omega
      rw [heq]; exact hb1
    · have heq : a1 + (b0 - b1) - ((inv3Nat t : Int) * (3 * b0) - (inv3Nat t : Int) * (3 * b1)) - a1 =
                 -((inv3Nat t : Int) * (3 * b0) - b0) + ((inv3Nat t : Int) * (3 * b1) - b1) := by omega
      rw [heq, Int.add_emod, Int.neg_emod]
      simp [hb0, hb1]
      split <;> simp

/- ============================================================================
   4. Theorem 3: Exact Multiplication-Free Radix-3 Butterfly & DFT_3 Inversion
      (Matches dft3_rm in algo_3adic.h!)
   ============================================================================ -/

/-- Forward Radix-3 butterfly using ONLY 1 mulW + adds/subs (ZERO multiplications!) -/
def radix3Fwd (x0 x1 x2 : EisensteinZ) : EisensteinZ × EisensteinZ × EisensteinZ :=
  let u := mulW (sub x1 x2)
  (add x0 (add x1 x2), add (sub x0 x2) u, sub (sub x0 x1) u)

/-- Inverse Radix-3 butterfly (swaps y1 and y2 because w^{-1} = w^2) -/
def radix3Inv (y0 y1 y2 : EisensteinZ) : EisensteinZ × EisensteinZ × EisensteinZ :=
  let u := mulW (sub y1 y2)
  (add y0 (add y1 y2), sub (sub y0 y1) u, add (sub y0 y2) u)

/-- Verify forward butterfly equals exact Vandermonde evaluation at {1, w, w^2} -/
theorem radix3Fwd_eq_vandermonde (x0 x1 x2 : EisensteinZ) :
    let (y0, y1, y2) := radix3Fwd x0 x1 x2
    y0 = add (add x0 x1) x2 ∧
    y1 = add (add x0 (mulW x1)) (mulW2 x2) ∧
    y2 = add (add x0 (mulW2 x1)) (mulW x2) := by
  cases x0 with | mk a0 a1 =>
  cases x1 with | mk b0 b1 =>
  cases x2 with | mk c0 c1 =>
    simp only [radix3Fwd, add, sub, mulW, mulW2, EisensteinZ.mk.injEq]
    refine ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩

/-- Exact DFT_3 roundtrip in Z[w]/(w^2 + w + 1): radix3Inv (radix3Fwd x) = 3 * x -/
theorem radix3_roundtrip_Z (x0 x1 x2 : EisensteinZ) :
    let (y0, y1, y2) := radix3Fwd x0 x1 x2
    let (z0, z1, z2) := radix3Inv y0 y1 y2
    z0 = smul 3 x0 ∧ z1 = smul 3 x1 ∧ z2 = smul 3 x2 := by
  cases x0 with | mk a0 a1 =>
  cases x1 with | mk b0 b1 =>
  cases x2 with | mk c0 c1 =>
    simp only [radix3Fwd, radix3Inv, add, sub, mulW, smul, EisensteinZ.mk.injEq]
    refine ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩

/-- Exact DFT_3 roundtrip modulo 2^t (with exact scaling by inv3Nat(t)): -/
theorem radix3_roundtrip_mod_pow2 (t : Nat) (ht : 1 ≤ t) (x0 x1 x2 : EisensteinZ) :
    let (y0, y1, y2) := radix3Fwd x0 x1 x2
    let (z0, z1, z2) := radix3Inv y0 y1 y2
    ModEq (2 ^ t) (smul (inv3Nat t : Int) z0) x0 ∧
    ModEq (2 ^ t) (smul (inv3Nat t : Int) z1) x1 ∧
    ModEq (2 ^ t) (smul (inv3Nat t : Int) z2) x2 := by
  have hZ := radix3_roundtrip_Z x0 x1 x2
  dsimp only at hZ ⊢
  rcases hZ with ⟨hz0, hz1, hz2⟩
  rw [hz0, hz1, hz2]
  refine ⟨?_, ?_, ?_⟩
  · cases x0 with | mk a0 a1 =>
      exact ⟨mod_mul_inv3_cancel t ht a0, mod_mul_inv3_cancel t ht a1⟩
  · cases x1 with | mk b0 b1 =>
      exact ⟨mod_mul_inv3_cancel t ht b0, mod_mul_inv3_cancel t ht b1⟩
  · cases x2 with | mk c0 c1 =>
      exact ⟨mod_mul_inv3_cancel t ht c0, mod_mul_inv3_cancel t ht c1⟩

/- ============================================================================
   5. Theorem 4: Exact 3-Product Karatsuba Leaf Formula in R_m
      (Matches rm_mul_leaf in algo_3adic.h!)
   ============================================================================ -/

def karatsubaMul (a b : EisensteinZ) : EisensteinZ :=
  let p0 := a.c0 * b.c0
  let p1 := a.c1 * b.c1
  let p2 := (a.c0 + a.c1) * (b.c0 + b.c1)
  ⟨p0 - p1, p2 - p0 - p1 - p1⟩

theorem karatsubaMul_eq_mul (a b : EisensteinZ) :
    karatsubaMul a b = mul a b := by
  cases a with | mk a0 a1 =>
  cases b with | mk b0 b1 =>
    simp only [karatsubaMul, mul, EisensteinZ.mk.injEq]
    constructor
    · trivial
    · have hexp : (a0 + a1) * (b0 + b1) = a0 * b0 + a0 * b1 + a1 * b0 + a1 * b1 := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        omega
      omega

/- ============================================================================
   6. Theorem 5: Wave-8 Lemma 2.1 Unit Property over Z_{2^t}
      Both (w - 1) and (w^2 - 1) divide 3 in Z[w]/(w^2 + w + 1), hence are
      UNITS in Z_{2^t}[w]/(w^2 + w + 1) for every t >= 1!
   ============================================================================ -/

theorem w_sub_one_mul_exact :
    mul (sub w one) ⟨-2, -1⟩ = smul 3 one := by
  decide

theorem w2_sub_one_mul_exact :
    mul (sub w2 one) ⟨-1, 1⟩ = smul 3 one := by
  decide

theorem w_sub_one_is_unit_mod_pow2 (t : Nat) (ht : 1 ≤ t) :
    ModEq (2 ^ t) (mul (sub w one) (smul (inv3Nat t : Int) ⟨-2, -1⟩)) one := by
  have h1 : mul (sub w one) (smul (inv3Nat t : Int) ⟨-2, -1⟩) =
            smul (inv3Nat t : Int) (smul 3 one) := by
    simp only [sub, mul, smul, w, one, EisensteinZ.mk.injEq]
    constructor <;> omega
  rw [h1]
  simp only [ModEq, smul, one]
  exact ⟨mod_mul_inv3_cancel t ht 1, mod_mul_inv3_cancel t ht 0⟩

theorem w2_sub_one_is_unit_mod_pow2 (t : Nat) (ht : 1 ≤ t) :
    ModEq (2 ^ t) (mul (sub w2 one) (smul (inv3Nat t : Int) ⟨-1, 1⟩)) one := by
  have h1 : mul (sub w2 one) (smul (inv3Nat t : Int) ⟨-1, 1⟩) =
            smul (inv3Nat t : Int) (smul 3 one) := by
    simp only [sub, mul, smul, w2, one, EisensteinZ.mk.injEq]
    constructor <;> omega
  rw [h1]
  simp only [ModEq, smul, one]
  exact ⟨mod_mul_inv3_cancel t ht 1, mod_mul_inv3_cancel t ht 0⟩

end EisensteinZ

/- ============================================================================
   7. Theorem 6: Exact Signed-Balanced 16-Bit Split-Limb Integer Reconstruction
      and Integer Dynamic-Range Bound (NOT an IEEE-754 floating-point FFT proof!)
   ============================================================================ -/

/-- Exact signed balanced 16-bit limb extraction step:
    Given u : Int, v0 = ((u + 2^15) mod 2^16) - 2^15 lies in [-2^15, 2^15 - 1]
    and u = v0 + 2^16 * ((u - v0) / 2^16) identically! -/
def limb16 (u : Int) : Int :=
  (u + 32768) % 65536 - 32768

def nextLimb16 (u : Int) : Int :=
  (u - limb16 u) / 65536

theorem limb16_bounds (u : Int) : -32768 ≤ limb16 u ∧ limb16 u ≤ 32767 := by
  unfold limb16
  omega

theorem limb16_reconstruct (u : Int) :
    u = limb16 u + 65536 * nextLimb16 u := by
  unfold nextLimb16
  have hq : u - limb16 u = 65536 * ((u + 32768) / 65536) := by
    unfold limb16
    omega
  rw [hq, Int.mul_ediv_cancel_left _ (by omega)]
  omega

/-- Exact integer dynamic-range bound for L <= 8 signed 16-bit balanced limbs
    (|a|, |b| <= 2^15) and degree N <= 4096:
      L * N * (2^15)^2 <= 8 * 4096 * 2^30 = 2^45, with 2^45 * 256 = 2^53.
    SCOPE NOTE: This theorem certifies ONLY the exact integer output-magnitude
    bound below 2^53; it does NOT model IEEE-754 binary64 FFT rounding error
    or intermediate spectral growth (which exceeds 2^53 for L >= 8 and causes
    llround() failure at L = 64). -/
theorem split_limb16_guard_bound (N L : Nat) (hN : N ≤ 4096) (hL : L ≤ 8) :
    L * N * (32768 * 32768) ≤ 2 ^ 45 ∧ 2 ^ 45 * 256 = 2 ^ 53 := by
  constructor
  · have h1 : L * N ≤ 8 * 4096 := Nat.mul_le_mul hL hN
    have h2 : L * N * (32768 * 32768) ≤ 8 * 4096 * (32768 * 32768) :=
      Nat.mul_le_mul_right _ h1
    omega
  · decide

end PM1

-- Verify ZERO non-standard axioms across all theorems!
#print axioms PM1.three_mul_inv3_mod_pow2
#print axioms PM1.inv3_bv13_exact
#print axioms PM1.inv3_bv64_exact
#print axioms PM1.inv3_bv128_exact
#print axioms PM1.EisensteinZ.crt_roundtrip_mod_pow2
#print axioms PM1.EisensteinZ.radix3_roundtrip_mod_pow2
#print axioms PM1.EisensteinZ.karatsubaMul_eq_mul
#print axioms PM1.EisensteinZ.w_sub_one_is_unit_mod_pow2
#print axioms PM1.EisensteinZ.w2_sub_one_is_unit_mod_pow2
#print axioms PM1.limb16_bounds
#print axioms PM1.limb16_reconstruct
#print axioms PM1.split_limb16_guard_bound
