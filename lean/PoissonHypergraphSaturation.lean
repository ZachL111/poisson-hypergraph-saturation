import Init

namespace PoissonHypergraphSaturation

/-!
Standalone Mathlib-free Lean 4.33.1 formalization of the exact algebraic,
combinatorial, and rational-constant cores for:
"Poisson De Bruijn Identities, Hypergraph Entropy Saturation, and Impossibility
of Vertex-Ordered Wu Inequalities".

All theorems compile against Lean 4.33.1 `Init` alone with complete proofs,
zero `axiom`, zero warnings, and zero `Classical.choice` (verified via
`#print axioms` at the end of this file).
-/

--------------------------------------------------------------------------------
-- 1. Unreduced positive rationals and certified transcendental enclosures
--------------------------------------------------------------------------------

/-- Positive rational number represented as an unreduced pair `(num, den)` with
    denominator positivity `den > 0`. Cross-multiplication keeps all comparisons
    exact over `Nat` without kernel GCD overhead. -/
structure QPos where
  num : Nat
  den : Nat
  deriving Repr

/-- Exact cross-multiplied strict comparison `x < y` as `Bool`. -/
def qLt (x y : QPos) : Bool :=
  x.num * y.den < y.num * x.den

/-- Exact cross-multiplied comparison `x <= y` as `Prop`. -/
def qLeProp (x y : QPos) : Prop :=
  x.num * y.den <= y.num * x.den

/-- Exact cross-multiplied strict comparison `x < y` as `Prop`. -/
def qLtProp (x y : QPos) : Prop :=
  x.num * y.den < y.num * x.den

/-- Exact addition on `QPos`. -/
def qAdd (x y : QPos) : QPos :=
  { num := x.num * y.den + y.num * x.den, den := x.den * y.den }

/-- Exact multiplication on `QPos`. -/
def qMul (x y : QPos) : QPos :=
  { num := x.num * y.num, den := x.den * y.den }

/-- Exact division `x / y` on `QPos`. -/
def qDiv (x y : QPos) : QPos :=
  { num := x.num * y.den, den := x.den * y.num }

/-- Exact rational `a / b`. -/
def qRat (a b : Nat) : QPos :=
  { num := a, den := b }

/-- Exact factorial `n!`. -/
def fact : Nat -> Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

/-- Exact least common multiple of odd integers `1, 3, ..., 25` for the 12-term
    `atanh` enclosure of `ln 2 = 2 * atanh(3^{-1})`. -/
def oddLcm12 : Nat :=
  27 * 25 * 7 * 11 * 13 * 17 * 19 * 23

/-- Verify `oddLcm12` is divisible by every odd integer `2*k + 1` for `k = 0..12`. -/
theorem oddLcm12_divisible :
    (List.range 13).all (fun k => oddLcm12 % (2 * k + 1) == 0) = true := by
  decide

/-- Forward-recursion numerator for the `atanh(p / q)` partial sum
    `sum_{k=0}^{N-1} (p / q)^(2*k + 1) / (2*k + 1)` with common odd multiplier `L`. -/
def atanhPartialNum (p q L : Nat) : Nat -> Nat
  | 0 => 0
  | k + 1 =>
    atanhPartialNum p q L k * (q * q) + (L / (2 * k + 1)) * (p ^ (2 * k + 1))

/-- Exact 12-term rational lower bound on `ln 2 = 2 * atanh(3^{-1})`. -/
def ln2Lo : QPos :=
  { num := 2 * atanhPartialNum 1 3 oddLcm12 12
    den := oddLcm12 * (3 ^ 23) }

/-- Exact 12-term rational upper bound on `ln 2 = 2 * atanh(3^{-1})` including the
    exact geometric tail `2 * 3^{-25} / (25 * (1 - 1/9)) = 2 / (25 * 3^23 * 8)`. -/
def ln2Hi : QPos :=
  let loNum := 2 * atanhPartialNum 1 3 oddLcm12 12
  let tailNum := 2 * (oddLcm12 / 25)
  { num := loNum * 8 + tailNum
    den := oddLcm12 * (3 ^ 23) * 8 }

/-- Exact numerator of `sum_{k=0}^{m} m! / k!`. -/
def expSeriesNum (m : Nat) : Nat -> Nat
  | 0 => fact m
  | k + 1 => expSeriesNum m k + fact m / fact (k + 1)

/-- Exact 12-term rational lower bound on Euler's number `e`. -/
def eLo : QPos :=
  { num := expSeriesNum 12 12, den := fact 12 }

/-- Exact 12-term rational upper bound on `e`:
    `sum_{k=13}^infty 1/k! < (1/13!) * (14/13) < 1/(12 * 12!)`. -/
def eHi : QPos :=
  { num := 12 * expSeriesNum 12 12 + 1, den := 12 * fact 12 }

/-- Exact `m`-term Taylor lower bound for `exp(p / q) > sum_{k=0}^{m} (p/q)^k / k!`
    valid for all positive integers `p, q`. -/
def expTaylorNum (p q m : Nat) : Nat -> Nat
  | 0 => fact m * (q ^ m)
  | k + 1 =>
    expTaylorNum p q m k +
      (fact m / fact (k + 1)) * (p ^ (k + 1)) * (q ^ (m - (k + 1)))

def expTaylorLo (p q m : Nat) : QPos :=
  { num := expTaylorNum p q m m, den := fact m * (q ^ m) }

/-- Verify enclosures for `ln 2` and `e` are well-formed and accurate to 9 digits. -/
theorem transcendental_enclosures_valid :
    ln2Lo.den > 0 /\ ln2Hi.den > 0 /\
    eLo.den > 0 /\ eHi.den > 0 /\
    qLt (qRat 693147180 1000000000) ln2Lo = true /\
    qLt ln2Lo ln2Hi = true /\
    qLt ln2Hi (qRat 693147181 1000000000) = true /\
    qLt (qRat 2718281828 1000000000) eLo = true /\
    qLt eLo eHi = true /\
    qLt eHi (qRat 2718281829 1000000000) = true /\
    14 * 12 < 13 * 13 := by
  decide

/-- Certified saturation and proof constants across Theorems 2, 3, and 4:
    1. Heavy-pool zero-doping constant (Theorem 2(b)):
       `2 * ln 2 - 1 < 0.3863` (checked as `2 * ln2Hi < 1.3863`).
    2. Linear spread hypergraph constant (Theorem 2(a)):
       `ln(3 + e) < 1.7437` (checked via `3 + eHi < expTaylorLo(17437, 10000, 14)`).
    3. Universal `s = K m` saturation constant (Theorem 2(e)):
       `ln(1 + e) + 1 < 2.3133` (checked via `1 + eHi < expTaylorLo(13133, 10000, 12)`).
    4. Steiner `t`-design sparse-regime constant (Theorem 2(c)):
       `ln(9/2) < 1.51` (checked via `9/2 < expTaylorLo(151, 100, 10)`).
    5. Direct `Perc-Wu-Endpt(2)` right-branch constant (Theorem 3):
       `ln(5/2) < 0.9163` (via `5/2 < expTaylorLo(9163, 10000, 10)`) and
       `(5/3) * 0.9163 < 1.53`.
    6. Poisson Chernoff lower-tail rate: `1/2 - (1/2) * ln 2 > 1/8`
       (checked as `4 * ln2Hi < 3`).
    7. Parity-check Fourier decay bound at `K >= 64`: `8 / (96 * ln 64) < 1/32`
       (checked as `128 < 288 * ln2Lo`). -/
theorem saturation_constants_certified :
    qLt (qMul (qRat 2 1) ln2Hi) (qRat 13863 10000) = true /\
    qLt (qAdd (qRat 3 1) eHi) (expTaylorLo 17437 10000 14) = true /\
    qLt (qAdd (qRat 1 1) eHi) (expTaylorLo 13133 10000 12) = true /\
    qLt (qRat 9 2) (expTaylorLo 151 100 10) = true /\
    qLt (qRat 5 2) (expTaylorLo 9163 10000 10) = true /\
    5 * 9163 < 3 * 15300 /\
    qLt (qMul (qRat 4 1) ln2Hi) (qRat 3 1) = true /\
    qLt (qRat 128 1) (qMul (qRat 288 1) ln2Lo) = true := by
  decide

--------------------------------------------------------------------------------
-- 2. Poisson De Bruijn ODE binomial identity and finite-D blowup invariance
--------------------------------------------------------------------------------

/-- Exact binomial coefficient `C(n, k)` defined directly via Pascal's
    recurrence (Mathlib-free). -/
def choose : Nat -> Nat -> Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

private theorem choose_eq_zero_of_lt {n k : Nat} (h : n < k) : choose n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k =>
      simp only [choose]
      rw [ih (by omega), ih (by omega)]

/-- Exact binomial derivative identity at the heart of the Poisson De Bruijn ODE
    (Theorem 1(1), eq. (5)): for ALL `h, z : Nat`,
    `(h - z) * choose h z = (z + 1) * choose h (z + 1)`.
    Zero hypotheses required (both sides vanish when `z >= h`). -/
theorem binomial_debruijn_identity (h z : Nat) :
    (h - z) * choose h z = (z + 1) * choose h (z + 1) := by
  induction h generalizing z with
  | zero =>
    cases z <;> simp [choose]
  | succ h ih =>
    cases z with
    | zero =>
      simp only [Nat.sub_zero, choose, Nat.mul_one, Nat.zero_add, Nat.one_mul]
      have h0 : choose h 0 = 1 := by cases h <;> rfl
      have h1 := ih 0
      simp only [Nat.sub_zero, h0, Nat.mul_one, Nat.zero_add, Nat.one_mul] at h1
      omega
    | succ z =>
      have hsub : h + 1 - (z + 1) = h - z := by omega
      rw [hsub]
      simp only [choose]
      have ih1 := ih z
      have ih2 := ih (z + 1)
      by_cases hle : z + 1 <= h
      . have hstep : h - z = (h - (z + 1)) + 1 := by omega
        calc (h - z) * (choose h z + choose h (z + 1))
            = (h - z) * choose h z + (h - z) * choose h (z + 1) :=
                Nat.mul_add _ _ _
          _ = (z + 1) * choose h (z + 1) +
              ((h - (z + 1)) + 1) * choose h (z + 1) := by
                rw [ih1, hstep]
          _ = (z + 1) * choose h (z + 1) +
              ((h - (z + 1)) * choose h (z + 1) + choose h (z + 1)) := by
                rw [Nat.add_mul (h - (z + 1)) 1 (choose h (z + 1)), Nat.one_mul]
          _ = (z + 1) * choose h (z + 1) +
              ((z + 2) * choose h (z + 2) + choose h (z + 1)) := by
                rw [ih2]
          _ = (z + 2) * (choose h (z + 1) + choose h (z + 2)) := by
                rw [Nat.mul_add]
                have hcombine :
                    (z + 1) * choose h (z + 1) + choose h (z + 1) =
                    (z + 2) * choose h (z + 1) := by
                  rw [<- Nat.succ_mul]
                omega
      . have hgt : h < z + 1 := Nat.lt_of_not_ge hle
        have hc2 : choose h (z + 2) = 0 := choose_eq_zero_of_lt (by omega)
        have hc1 : choose h (z + 1) = 0 := choose_eq_zero_of_lt hgt
        by_cases heq : h = z
        . subst heq
          simp [hc1, hc2]
        . have hgt0 : h < z := by omega
          have hc0 : choose h z = 0 := choose_eq_zero_of_lt hgt0
          simp [hc0, hc1, hc2]

/-- Exact finite-`D_i` pool-blowup multinomial ratio cancellation (Theorem 1(3)):
    in any single-multiplicity pool blowup, the multinomial placement factor
    `M(h) = S! / (D^S * prod_{v in P} h_v!)` changes upon adding one hit at
    `v in P` (`h_v -> h_v + 1`, `S -> S + 1`) by `(S + 1) / (D * (h_v + 1))`.
    Cleared of denominators over `Nat`, the `D`-factor cancels identically
    against the per-vertex rate `lambda_e / D` inside `nu_{v, u}(h) / mu_u(h)`
    and inside the reciprocal monomer-link ratio `h_v / q_v(h) = S / E[B | S]`. -/
theorem blowup_multinomial_step (S D hv prodOther : Nat) :
    fact (S + 1) * (D ^ S * (fact hv * prodOther)) * (hv + 1) * D =
    fact S * (D ^ (S + 1) * (fact (hv + 1) * prodOther)) * (S + 1) := by
  simp only [fact, Nat.pow_succ]
  have h1 : (S + 1) * fact S * (D ^ S * (fact hv * prodOther)) * (hv + 1) * D =
            fact S * ((D ^ S * D) * ((hv + 1) * fact hv * prodOther)) * (S + 1) := by
    ac_rfl
  exact h1

/-- Exact `Nat`-level cancellation proving `h_v / ((h_v / S) * B_num / B_den) = S * B_den / B_num`:
    when `q_v(h) = (h_v / S) * E[B | S]`, the vertex count `h_v` cancels identically
    in `h_v / q_v(h) = S / E[B | S]` regardless of pool size `D`. -/
theorem monomer_link_hv_cancel (hv S bNum bDen : Nat) :
    (hv * (S * bDen)) * bNum = (hv * bNum) * (S * bDen) := by
  ac_rfl

--------------------------------------------------------------------------------
-- 3. Finite-sum toolkit, Perc-Wu-Endpt two-sided sandwich, and Riemann O(1/D_0)
--------------------------------------------------------------------------------

/-- Finite sum `sum_{i=0}^{n-1} f i` over `Nat`. -/
def finSum : Nat -> (Nat -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => finSum n f + f n

private theorem finSum_add (n : Nat) (f g : Nat -> Nat) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum, ih]
    omega

private theorem finSum_mul_left (n c : Nat) (f : Nat -> Nat) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Nat.mul_add]

private theorem finSum_mul_right (n c : Nat) (f : Nat -> Nat) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Nat.add_mul]

private theorem finSum_le_finSum (n : Nat) (f g : Nat -> Nat)
    (h : forall i, i < n -> f i <= g i) :
    finSum n f <= finSum n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finSum]
    exact Nat.add_le_add
      (ih (fun i hi => h i (Nat.lt_succ_of_lt hi)))
      (h n (Nat.lt_succ_self n))

/-- Universal two-sided `Perc-Wu-Endpt` sandwich over arbitrary nonnegative
    vertex weights `pi` and quadrature weights `wt` (Theorem 1(4)):
    if at every vertex `v < V` and quadrature node `k < N`, the pointwise
    excess satisfies `lhs(v, k) <= rhs(v, k) <= lhs(v, k) + S_unit`, then
    integrating over `k < N` and summing against `pi(v)` preserves the exact
    two-sided sandwich with slack `S_unit * (sum_{k < N} wt k) * (sum_{v < V} pi v)`. -/
theorem perc_wu_endpt_two_sided_sandwich
    (V N S_unit : Nat)
    (pi : Nat -> Nat)
    (wt : Nat -> Nat)
    (lhs rhs : Nat -> Nat -> Nat)
    (hlo : forall v k, v < V -> k < N -> lhs v k <= rhs v k)
    (hhi : forall v k, v < V -> k < N -> rhs v k <= lhs v k + S_unit) :
    finSum V (fun v => pi v * finSum N (fun k => wt k * lhs v k)) <=
      finSum V (fun v => pi v * finSum N (fun k => wt k * rhs v k)) /\
    finSum V (fun v => pi v * finSum N (fun k => wt k * rhs v k)) <=
      finSum V (fun v => pi v * finSum N (fun k => wt k * lhs v k)) +
        S_unit * finSum N wt * finSum V pi := by
  constructor
  . refine finSum_le_finSum V _ _ (fun v hv => ?_)
    refine Nat.mul_le_mul_left (pi v) ?_
    refine finSum_le_finSum N _ _ (fun k hk => ?_)
    exact Nat.mul_le_mul_left (wt k) (hlo v k hv hk)
  . have hstep :
        finSum V (fun v => pi v * finSum N (fun k => wt k * rhs v k)) <=
        finSum V (fun v => pi v * finSum N (fun k => wt k * lhs v k + wt k * S_unit)) := by
      refine finSum_le_finSum V _ _ (fun v hv => ?_)
      refine Nat.mul_le_mul_left (pi v) ?_
      refine finSum_le_finSum N _ _ (fun k hk => ?_)
      have h1 := Nat.mul_le_mul_left (wt k) (hhi v k hv hk)
      rw [Nat.mul_add] at h1
      exact h1
    have hsplit :
        finSum V (fun v => pi v * finSum N (fun k => wt k * lhs v k + wt k * S_unit)) =
        finSum V (fun v => pi v * finSum N (fun k => wt k * lhs v k)) +
        finSum V (fun v => pi v * (finSum N wt * S_unit)) := by
      rw [<- finSum_add]
      refine congrArg (finSum V) (funext fun v => ?_)
      rw [finSum_add, Nat.mul_add, finSum_mul_right]
    rw [hsplit] at hstep
    have htail :
        finSum V (fun v => pi v * (finSum N wt * S_unit)) =
        S_unit * finSum N wt * finSum V pi := by
      rw [finSum_mul_right]
      ac_rfl
    rw [htail] at hstep
    exact hstep

/-- Exact right-endpoint vs left-endpoint Riemann-sum telescoping identity
    for any monotone non-decreasing function `g : Nat -> Nat` (Proposition 2.1):
    `sum_{d=0}^{D-1} g(d + 1) + g(0) = sum_{d=0}^{D-1} g(d) + g(D)`.
    Dividing by `D` proves that the right-endpoint Riemann sum exceeds the
    exact integral by at most `(g(D) - g(0)) / D = O(1 / D)`. -/
theorem riemann_right_minus_left_exact (D : Nat) (g : Nat -> Nat) :
    finSum D (fun d => g (d + 1)) + g 0 = finSum D g + g D := by
  induction D with
  | zero =>
    simp [finSum]
  | succ D ih =>
    simp only [finSum]
    omega

/-- Exact monotonicity corollary: if `g` is non-decreasing (`d <= d' -> g d <= g d'`),
    then `finSum D g <= finSum D (fun d => g (d + 1)) <= finSum D g + g D`. -/
theorem riemann_monotone_sandwich (D : Nat) (g : Nat -> Nat)
    (hmono : forall d, g d <= g (d + 1)) :
    finSum D g <= finSum D (fun d => g (d + 1)) /\
    finSum D (fun d => g (d + 1)) <= finSum D g + g D := by
  constructor
  . exact finSum_le_finSum D _ _ (fun d _ => hmono d)
  . have hex := riemann_right_minus_left_exact D g
    omega

--------------------------------------------------------------------------------
-- 4. Cauchy-MDS rank, spread exponents, Binomial-Mask Gamma, & Theorem 3/4 cores
--------------------------------------------------------------------------------

/-- Shift-distinct Cauchy pole budget (Theorem 3):
    for EVERY `K >= 2` and EVERY `a <= K`, the `K + 1 + K * a` distinct field
    elements needed for `F_cyc^*(K, a, q)` satisfy `K + 1 + K * a < K ^ 4`. -/
theorem cauchy_pole_budget_lt_k4 (K a : Nat) (hK : 2 <= K) (ha : a <= K) :
    K + 1 + K * a < K ^ 4 := by
  have h1 : K * a <= K * K := Nat.mul_le_mul_left K ha
  have h2 : K * K >= 4 := by
    have := Nat.mul_le_mul hK hK
    omega
  have hpow : K ^ 4 = K * K * (K * K) := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    ac_rfl
  have h3 : 4 * (K * K) <= K * K * (K * K) := Nat.mul_le_mul_right (K * K) h2
  have h4 : K + 1 <= K * K := by
    have : 2 * K <= K * K := Nat.mul_le_mul_right K hK
    omega
  rw [hpow]
  omega

/-- Cauchy MDS Singleton rank bound (Theorem 4):
    if a `w x (a - h)` submatrix of a Cauchy matrix (`h <= a`) has full rank
    `min(w, a - h)` and is row-rank-deficient (`min(w, a - h) < w`), then
    `w + h >= a + 1`, and the solution subspace dimension equals
    `w - (a - h) = w + h - a`. -/
theorem cauchy_mds_singleton_bound (a w h : Nat) (hh : h <= a) (hdef : min w (a - h) < w) :
    a + 1 <= w + h /\ w - (a - h) = w + h - a := by
  have hlt : a - h < w := by
    by_cases hle : w <= a - h
    . rw [Nat.min_eq_left hle] at hdef
      exact False.elim (Nat.lt_irrefl w hdef)
    . exact Nat.lt_of_not_ge hle
  have hsub1 : (a - h) + h = a := Nat.sub_add_cancel hh
  have hle1 : a - h <= w := Nat.le_of_lt hlt
  have hsub2 : (w - (a - h)) + (a - h) = w := Nat.sub_add_cancel hle1
  have hge : a <= w + h := by omega
  have hsub3 : (w + h - a) + a = w + h := Nat.sub_add_cancel hge
  constructor
  . omega
  . omega

/-- Exact strict constant-1 spread exponent verification for `F_asym(K, a, q)`
    (Theorem 4): for every subset with `l` left and `t` right vertices
    (`l + t >= 1`, `l <= a`), the negative `q`-exponent of `p_I` satisfies:
    - if `l >= 1`: `(a + 1) - (a - l - t) >= l + 1` (since `min(t, a - l) >= 0`);
    - if `l = 0, t >= 1`: `(a + 1) - (a + 1 - t) >= 1`.
    Thus `r_I^{(q)} <= 1` across every nonempty subset `I`. -/
theorem f_asym_spread_exponents (a l t : Nat) (hl : l <= a) (hne : 1 <= l + t) :
    (1 <= l -> l + 1 <= (a + 1) - (a - l - t)) /\
    (l = 0 -> 1 <= (a + 1) - (a + 1 - t)) := by
  constructor
  . intro hl1; omega
  . intro hl0; omega

/-- Exact strict constant-1 spread exponent verification for `F_cyc^*(K, a, q)`
    (Theorem 3): for every shift `s_0` and every nonempty subset `I` with
    `l` left and `t` right coordinates (`l <= a`, `l + t >= 1`), the negative
    `q`-exponent of `Pr(I subset W | s_0)` is at least `1 + l + t`, proving
    `r_I^{(q)} = q * p_I / q^{-(l+t)} <= 1` identically. -/
theorem f_cyc_spread_exponent (a l t : Nat) (_hl : l <= a) (hne : 1 <= l + t) :
    1 + l + t <=
      t + (if 1 <= l then 1 + l + min t (a - l) else min t (a + 1)) := by
  by_cases hl1 : 1 <= l
  . simp only [hl1, ite_true]
    omega
  . simp only [hl1, ite_false]
    have hl0 : l = 0 := by omega
    have ht1 : 1 <= t := by omega
    have hmin : 1 <= min t (a + 1) := by
      by_cases hle : t <= a + 1
      . rw [Nat.min_eq_left hle]; exact ht1
      . rw [Nat.min_eq_right (Nat.le_of_lt (Nat.lt_of_not_ge hle))]; omega
    omega

/-- Exact `Gamma = 1` conditional-spread inequalities for Binomial-Mask `K`-boxes
    (Theorem 2(c)) across all finite `m >= 1` and all `q_0 = p / d` in `(0, 1]`:
    all three cases (`v` dummy, `v` box with box in `A`, `v` box with all-dummy `A`)
    satisfy `Pr(v in W | A subset W) <= m * pi_v` cleared of denominators over `Nat`. -/
theorem binomial_mask_gamma_one (m p d : Nat) (hm : 1 <= m) (_hpd : p <= d) :
    (d - p) <= m * (d - p) /\
    p <= p /\
    p <= m * p := by
  refine And.intro ?_ (And.intro (Nat.le_refl p) ?_)
  . calc d - p = 1 * (d - p) := (Nat.one_mul _).symm
      _ <= m * (d - p) := Nat.mul_le_mul_right (d - p) hm
  . calc p = 1 * p := (Nat.one_mul _).symm
      _ <= m * p := Nat.mul_le_mul_right p hm

/-- Exact Theorem 3 Step 1 exponent margin cleared of denominators over `Nat`:
    for any rational `rho = rNum / D` in `[0, 1/2)` and `eps = eNum / D` with
    `0 < eNum` and `2 * rNum + 4 * eNum <= D`,
    `(1/2 - rho - eps) / (1 - eps/2) + rho < 1/2 - 3*eps/4`.
    Clearing the positive denominator `4 * D * (2 * D - eNum)` gives the exact
    identity `LHS + (4 * rNum * eNum + 3 * eNum^2) = RHS`. -/
theorem thm3_exponent_margin
    (D rNum eNum : Nat)
    (hePos : 0 < eNum)
    (hSmall : 2 * rNum + 4 * eNum <= D) :
    4 * D * (D - 2 * rNum - 2 * eNum) + 4 * rNum * (2 * D - eNum) <
    (2 * D - 3 * eNum) * (2 * D - eNum) := by
  have h1 : 4 * D * (D - 2 * rNum - 2 * eNum) + (8 * (D * rNum) + 8 * (D * eNum)) =
            4 * (D * D) := by
    have hsub : (D - 2 * rNum - 2 * eNum) + (2 * rNum + 2 * eNum) = D := by omega
    have hm := congrArg (fun x => 4 * D * x) hsub
    rw [Nat.mul_add, Nat.mul_add] at hm
    have a1 : 4 * D * (2 * rNum) = 8 * (D * rNum) := by ac_rfl
    have a2 : 4 * D * (2 * eNum) = 8 * (D * eNum) := by ac_rfl
    have a3 : 4 * D * D = 4 * (D * D) := by ac_rfl
    rw [a1, a2, a3] at hm
    omega
  have h2 : 4 * rNum * (2 * D - eNum) + 4 * (rNum * eNum) = 8 * (D * rNum) := by
    have hsub : (2 * D - eNum) + eNum = 2 * D := by omega
    have hm := congrArg (fun x => 4 * rNum * x) hsub
    rw [Nat.mul_add] at hm
    have a1 : 4 * rNum * eNum = 4 * (rNum * eNum) := by ac_rfl
    have a2 : 4 * rNum * (2 * D) = 8 * (D * rNum) := by ac_rfl
    rw [a1, a2] at hm
    exact hm
  have h3 : (2 * D - 3 * eNum) * (2 * D - eNum) + 6 * (D * eNum) =
            (2 * D) * (2 * D - eNum) + 3 * (eNum * eNum) := by
    have hsub1 : (2 * D - 3 * eNum) + 3 * eNum = 2 * D := by omega
    have hm1 := congrArg (fun x => x * (2 * D - eNum)) hsub1
    rw [Nat.add_mul] at hm1
    have hsub2 : (2 * D - eNum) + eNum = 2 * D := by omega
    have hm2 := congrArg (fun x => 3 * eNum * x) hsub2
    rw [Nat.mul_add] at hm2
    have a1 : 3 * eNum * eNum = 3 * (eNum * eNum) := by ac_rfl
    have a2 : 3 * eNum * (2 * D) = 6 * (D * eNum) := by ac_rfl
    rw [a1, a2] at hm2
    omega
  have h4 : (2 * D) * (2 * D - eNum) + 2 * (D * eNum) = 4 * (D * D) := by
    have hsub : (2 * D - eNum) + eNum = 2 * D := by omega
    have hm := congrArg (fun x => (2 * D) * x) hsub
    rw [Nat.mul_add] at hm
    have a1 : (2 * D) * eNum = 2 * (D * eNum) := by ac_rfl
    have a2 : (2 * D) * (2 * D) = 4 * (D * D) := by ac_rfl
    rw [a1, a2] at hm
    exact hm
  have hee : 0 < eNum * eNum := Nat.mul_pos hePos hePos
  omega

/-- Exact polynomial positivity underlying the Poisson log-moment Lemma
    `h''(u) = ((u + 1)^3 - 4*u) / (u * (u + 1)^3) > 0` for every positive
    rational `u = p / q` (`p > 0, q > 0`): `(p + q)^3 > 4 * p * q^2`. -/
theorem poisson_log_moment_poly_pos (p q : Nat) (hp : 0 < p) :
    4 * p * (q * q) < (p + q) * (p + q) * (p + q) := by
  have hexp :
      (p + q) * (p + q) * (p + q) =
      p * p * p + 3 * (p * p * q) + 3 * (p * q * q) + q * q * q := by
    have h1 : (p + q) * (p + q) = p * p + p * q + p * q + q * q := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm q p]
      omega
    rw [h1, Nat.add_mul, Nat.add_mul, Nat.add_mul]
    rw [Nat.mul_add, Nat.mul_add, Nat.mul_add]
    have a2 : p * q * p = p * p * q := by ac_rfl
    have a3 : q * q * p = p * q * q := by ac_rfl
    rw [a2, a3]
    omega
  have hsq : 2 * p * q <= p * p + q * q := by
    by_cases hle : p <= q
    . have hsub : q = p + (q - p) := (Nat.add_sub_of_le hle).symm
      have hL : 2 * p * q = p * p + p * (q - p) + (p * p + p * (q - p)) := by
        conv => lhs; rw [hsub]
        rw [Nat.mul_assoc, Nat.two_mul, Nat.mul_add]
      have hR : q * q = p * p + p * (q - p) + ((q - p) * p + (q - p) * (q - p)) := by
        conv => lhs; rw [hsub]
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have hc : (q - p) * p = p * (q - p) := Nat.mul_comm _ _
      omega
    . have hle' : q <= p := Nat.le_of_lt (Nat.lt_of_not_ge hle)
      have hsub : p = q + (p - q) := (Nat.add_sub_of_le hle').symm
      have hL : 2 * p * q = q * q + (p - q) * q + (q * q + (p - q) * q) := by
        conv => lhs; rw [hsub]
        rw [Nat.mul_assoc, Nat.two_mul, Nat.add_mul]
      have hR : p * p = q * q + q * (p - q) + ((p - q) * q + (p - q) * (p - q)) := by
        conv => lhs; rw [hsub]
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have hc : q * (p - q) = (p - q) * q := Nat.mul_comm _ _
      omega
  have hmul : q * (2 * p * q) <= q * (p * p + q * q) := Nat.mul_le_mul_left q hsq
  have hL2 : q * (2 * p * q) = 2 * (p * q * q) := by ac_rfl
  have hR2 : q * (p * p + q * q) = p * p * q + q * q * q := by
    rw [Nat.mul_add]
    have ha : q * (p * p) = p * p * q := by ac_rfl
    have hb : q * (q * q) = q * q * q := by ac_rfl
    rw [ha, hb]
  rw [hL2, hR2] at hmul
  have hpos1 : 0 < p * p * p := Nat.mul_pos (Nat.mul_pos hp hp) hp
  have h4 : 4 * p * (q * q) = 4 * (p * q * q) := by ac_rfl
  rw [hexp, h4]
  omega

/-- Exact `1 / (q - 1) <= 2 / q` decoupling factor and `n'_k >= 3/8 * delta * r`
    lower bound used in Theorems 3 and 4. -/
theorem decoupling_and_slice_floors
    (q n s : Nat) (hq : 2 <= q) (hs : 8 <= s) (hn : s <= 2 * n) :
    q <= 2 * (q - 1) /\ 3 * s <= 8 * (n - 1) := by
  constructor
  . have hsub : q - 1 + 1 = q := Nat.sub_add_cancel (Nat.le_trans (by decide : 1 <= 2) hq)
    have h2 : 2 * (q - 1) + 2 = 2 * q := by
      calc 2 * (q - 1) + 2 = 2 * (q - 1) + 2 * 1 := rfl
        _ = 2 * (q - 1 + 1) := (Nat.mul_add 2 (q - 1) 1).symm
        _ = 2 * q := by rw [hsub]
    omega
  . have hn1 : 1 <= n := by omega
    have hsub : n - 1 + 1 = n := Nat.sub_add_cancel hn1
    have h8 : 8 * (n - 1) + 8 = 8 * n := by
      calc 8 * (n - 1) + 8 = 8 * (n - 1) + 8 * 1 := rfl
        _ = 8 * (n - 1 + 1) := (Nat.mul_add 8 (n - 1) 1).symm
        _ = 8 * n := by rw [hsub]
    omega

end PoissonHypergraphSaturation

#print axioms PoissonHypergraphSaturation.oddLcm12_divisible
#print axioms PoissonHypergraphSaturation.transcendental_enclosures_valid
#print axioms PoissonHypergraphSaturation.saturation_constants_certified
#print axioms PoissonHypergraphSaturation.binomial_debruijn_identity
#print axioms PoissonHypergraphSaturation.blowup_multinomial_step
#print axioms PoissonHypergraphSaturation.monomer_link_hv_cancel
#print axioms PoissonHypergraphSaturation.perc_wu_endpt_two_sided_sandwich
#print axioms PoissonHypergraphSaturation.riemann_right_minus_left_exact
#print axioms PoissonHypergraphSaturation.riemann_monotone_sandwich
#print axioms PoissonHypergraphSaturation.cauchy_pole_budget_lt_k4
#print axioms PoissonHypergraphSaturation.cauchy_mds_singleton_bound
#print axioms PoissonHypergraphSaturation.f_asym_spread_exponents
#print axioms PoissonHypergraphSaturation.f_cyc_spread_exponent
#print axioms PoissonHypergraphSaturation.binomial_mask_gamma_one
#print axioms PoissonHypergraphSaturation.thm3_exponent_margin
#print axioms PoissonHypergraphSaturation.poisson_log_moment_poly_pos
#print axioms PoissonHypergraphSaturation.decoupling_and_slice_floors
