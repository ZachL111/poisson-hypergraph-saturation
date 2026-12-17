# Poisson De Bruijn Identities, Hypergraph Entropy Saturation, and Impossibility of Vertex-Ordered Wu Inequalities

**Zachary J. Lewis** | Independent researcher

[zachthinksmedia@gmail.com](mailto:zachthinksmedia@gmail.com) | December 2026

[Read the paper](poisson-hypergraph-saturation.pdf) | [LaTeX source](poisson-hypergraph-saturation.tex) | [Python verifier](verify.py) | [Lean 4 checks](lean/PoissonHypergraphSaturation.lean)

## Abstract

Let $W$ be a random nonempty subset of a finite vertex set $\mathcal{A}$ with
$1 \le |W| \le K$ almost surely, marginal inclusion probabilities
$\pi_v := \Pr(v \in W) > 0$, and subset inclusion probabilities
$p_I := \Pr(I \subset W)$. For a rate scale $s > 0$, let
$H_1^{(s)} := \sum_{w \neq \emptyset} N_w \mathbf{1}_w \sim \mathrm{CP}(s, \mathcal{L}(W))$
be the compound Poisson hypergraph count vector, with independent-Poisson
reference entropy scale $P_s := \sum_{v \in \mathcal{A}} \pi_v \log(1 / (s\pi_v))$.
Under the Uniform Subset-Spread Condition (S), namely
$m p_I \le e \prod_{v \in I}(m\pi_v)$ for every nonempty $I \subset \mathcal{A}$
at critical scale $m > 0$, across the multiplicity regime $s = r m$ with
$r = K^\rho$, this paper develops a unified theory connecting continuous-time
Poisson vertex percolation, Wu's Poisson modified logarithmic Sobolev inequality
(MLSI), and sublinear hypergraph entropy saturation
$P_s - H(H_1^{(s)})/s = o(\mathbb{E}|W|\log K)$.

We prove four main results: (1) an exact continuous-time Poisson De Bruijn ODE
identity expressing total correlation as an integral over vertex-percolation
probability $u \in [0, 1]$ (identifying Wu's Poisson MLSI as its crude $u = 1$
endpoint), together with exact finite-pool-blowup invariance and an exact
two-sided $O(\mathbb{E}|W|)$ equivalence making the percolation integral immune
to Wu MLSI blowups; (2) exact sublinear entropy saturation across five
structured families (linear spread hypergraphs, zero-doping heavy-pool
hypergraphs, Steiner $t$-designs and Binomial-Mask $K$-boxes, $[K, K-1]$
parity-check codes over arbitrary alphabets $q \ge 2$ and multiplicities
$r \ge 1$, and universal sub-$K m$ general spread hypergraphs); (3) an explicit
strictly regular polynomial-$q$ cyclically symmetrized Cauchy hypergraph family
refuting every unordered, vertex-adaptive, and arbitrary vertex-ordered
block-chain-rule Wu Poisson MLSI bound across all $\rho \in [0, 1/2)$; and
(4) a sharp phase transition at $\rho = 1/2$ via Multinomial-Fourier-MDS
factorization and rate-1 Poisson-thinning closure on asymmetric Cauchy
hypergraphs.

## Summary of Main Theorems

1. **Theorem 1 (Exact Poisson Vertex-Percolation De Bruijn ODE Identity and Obstruction-Free Two-Sided Equivalence, Section 2).**
   For every finite hypergraph law $W$, every $s > 0$, and every monomer doping
   vector $\boldsymbol{\delta} \in [0, \infty)^{\mathcal{A}}$ (including zero
   doping $\boldsymbol{\delta} = \mathbf{0}$),
   $$\frac{1}{s}\,\mathrm{TC}\big(\widetilde{H}_1^{(s)}(\boldsymbol{\delta})\big) = \int_0^1 g_{\boldsymbol{\delta}}(u)\, du, \qquad g_{\boldsymbol{\delta}}(u) := \sum_{v \in \mathcal{A}} \pi_v (1 + \delta_v)\, D_{\mathrm{KL}}\!\big(M_{v, u} \,\|\, \mu_u\big),$$
   where $u \mapsto g_{\boldsymbol{\delta}}(u)$ is non-decreasing on $(0, 1]$,
   with $g_{\boldsymbol{\delta}}(1) = \mathrm{Wu\text{-}RHS}(\boldsymbol{\delta}) - \sum_{v \in \mathcal{A}} \pi_v\log(1 + \delta_v)$
   recovering Wu's Poisson MLSI as the $u = 1$ endpoint. Under any finite
   single-multiplicity pool blowup $(D_i)_{i \in \mathcal{P}}$ with
   pool-constant doping, every $g_{\boldsymbol{\delta}}(u)$ is identically
   invariant under $(D_i)$ at every $u \in (0, 1]$ (Proposition 2.1 further
   proves $O(1/D_0)$ Riemann-sum collapse of slice-ordered Wu bounds), and for
   every $\boldsymbol{\delta} \in (0, \infty)^{\mathcal{A}}$, we have both
   $0 \le \mathrm{Wu\text{-}Endpt}(\boldsymbol{\delta}) - \mathrm{Wu\text{-}RHS}(\boldsymbol{\delta}) \le \mathbb{E}|W|$
   and
   $$\sum_{v \in \mathcal{A}} \pi_v \log(1 + \delta_v) + \frac{1}{s}\mathrm{TC}\big(\widetilde{H}_1^{(s)}(\boldsymbol{\delta})\big) \le \mathrm{Perc\text{-}Wu\text{-}Endpt}(\boldsymbol{\delta}) \le \sum_{v \in \mathcal{A}} \pi_v \log(1 + \delta_v) + \frac{1}{s}\mathrm{TC}\big(\widetilde{H}_1^{(s)}(\boldsymbol{\delta})\big) + \mathbb{E}|W|.$$
2. **Theorem 2 (Exact Sublinear Hypergraph Entropy Saturation Across Structured Families, Section 3).**
   - **(a) Linear spread hypergraphs ($\rho = 0$):**
     If $W$ is a linear hypergraph obeying $r_w^{\mathrm{exact},(m)} \le e$ for
     all $w \in \operatorname{supp}(W)$, $s \ge m$, and
     $s \max_{v \in \mathcal{A}} \pi_v \le 1 - \eta$ ($\eta \in (0, 1)$), then
     $P_s - H(H_1^{(s)})/s \le \log(1 + e + 1/\eta)\,\mathbb{E}|W|$; in
     particular, whenever $s \max_{v \in \mathcal{A}} \pi_v \le 1/2$,
     $P_s - H(H_1^{(s)})/s \le \log(3 + e)\,\mathbb{E}|W| < 1.7437\,\mathbb{E}|W|$.
   - **(b) Heavy-pool hypergraphs (zero doping, zero spread needed):**
     Whenever $\min_{i \in \mathcal{P}} \mu_i \ge 1$,
     $P_s - H(H_1^{(s)})/s \le s^{-1}\mathrm{TC}(H_1^{(s)}) - \mathbb{E}|W| \le (2\log 2 - 1)\,\mathbb{E}|W| < 0.3863\,\mathbb{E}|W|$.
   - **(c) Steiner $t$-designs and Binomial-Mask $K$-boxes:**
     Every Steiner $t$-design $S(t, K, P)$ with $K \ge 15$,
     $2 \le t \le K / (4\sqrt{\log K})$, and $P > K$, normalized tightly to
     strict constant-1 spread ($\mathrm{S}_1$) at $m = P\mu/K$, satisfies for
     every $s \ge m$: $P_s - H(H_1^{(s)})/s \le (\sqrt{\log K} + \log 2)\, K$
     if $\mu \ge e^{-\sqrt{\log K}}$, and
     $P_s - H(H_1^{(s)})/s \le (\log 4.5)\, K < 1.51\, K$ if
     $\mu < e^{-\sqrt{\log K}}$. Every Binomial-Mask $K$-box ($m \ge 1$,
     $q_0 \in (0, 1]$, arbitrary finite blowup $D \ge 1$, $s = r m$ with
     $r \ge 1$) satisfies exact $\Gamma = 1$ and
     $P_s - H(H_1^{(s)})/s \le (2\log 2 - 1)\, K < 0.3863\, K$; moreover, for
     every $q_0 \in (0, 1/2]$, $r \ge 1$, and $\delta > 0$,
     $\limsup_{m \to \infty} \mathrm{Wu\text{-}Endpt}(\delta) \le K\log(1 + \delta) + \frac{2\sqrt{q_0}}{\delta(1 - q_0)} K$.
   - **(d) $[K, K-1]$ parity-check codes over arbitrary alphabets $q \ge 2$ and multiplicities $r \ge 1$:**
     For every $K \ge 64$, $q \ge 2$, and $r \ge 1$, exact multi-draw
     Fourier-Parseval $\chi^2$ analysis and a uniform-reference KL sandwich give
     $P_s - H(H_1^{(s)})/s \le \mathrm{Wu\text{-}Endpt}(96\log K) \le K\log(96\log K) + 5 K = o(K\log K)$.
   - **(e) Universal sub-$K m$ general spread saturation:**
     For every spread hypergraph obeying Condition (S) at scale $m$, at
     $s = K m$ ($\delta = 1$),
     $P_{K m} - H(H_1^{(K m)})/(K m) \le (\log(1 + e) + 1)\,\mathbb{E}|W| < 2.3133\,\mathbb{E}|W|$;
     and for every $\psi(K) \ge 1$ with $\psi(K) = K^{o(1)}$, setting
     $s = K\psi(K)^{-1} m$ and $\delta = \psi(K)$ yields
     $P_s - H(H_1^{(s)})/s \le (\log(\psi(K) + e) + 1)\,\mathbb{E}|W| = o(\mathbb{E}|W|\log K)$.
3. **Theorem 3 (Sharp Impossibility of All Unordered, Vertex-Adaptive, and Vertex-Ordered Wu Inequalities on $\rho \in [0, 1/2)$, Section 4).**
   For every integer $K \ge 16$, $a := \lfloor K^{1/2} \rfloor$, and prime power
   $q \in [K^4, 2 K^4]$, the strictly regular cyclically symmetrized Cauchy
   hypergraph $\mathcal{F}_{\mathrm{cyc}}^{\ast}(K, a, q)$ (on
   $|\mathcal{A}| = K q^2 D_0$ vertices, $m = q$, $s = r q$, $r = K^\rho$,
   optional uniform blowup $D_0 \ge 1$) satisfies:
   - exact constant-1 spread ($\mathrm{S}_1$):
     $\max_{\emptyset \neq I \subset \mathcal{A}} r_I^{(m)} = 1$;
   - for every $D_0 \ge 1$ and $1 \le r \le K$, linear true saturation gap and
     total correlation,
     $P_s - H(H_1^{(s)})/s \le \log r + K/r + 1 \le 2 K$ and
     $s^{-1}\mathrm{TC}(\widetilde{H}_1^{(s)}(\boldsymbol{\delta})) \le 3 K + 1$
     for all $\boldsymbol{\delta} \in [0, \infty)^{\mathcal{A}}$, plus direct
     six-line fixed-$\delta = 2$ percolation closure across every $D_0 \ge 1$,
     $D_0 \to \infty$, and $r \ge 1$:
     $\mathrm{Perc\text{-}Wu\text{-}Endpt}(2) \le K\log 2 + 2 K + 6 K^{1/2}\log K = O(K)$;
   - yet for every fixed $\rho \in [0, 1/2)$ ($r = K^\rho$), at $D_0 = 1$,
     minimizing over all $|\mathcal{A}|!$ vertex orderings
     $\pi \in S_{\mathcal{A}}$ (hence all ordered block partitions
     $\mathcal{B}$, all unordered $\mathrm{Wu\text{-}RHS}$, and all
     $\mathrm{Wu\text{-}Endpt}$) and all vertex-adaptive
     $\boldsymbol{\delta} \in (0, \infty)^{\mathcal{A}}$ yields
     $$\inf_{\pi \in S_{\mathcal{A}}} \inf_{\boldsymbol{\delta} \in (0, \infty)^{\mathcal{A}}} \mathrm{Ordered\text{-}Wu}(\pi, \boldsymbol{\delta}) \ge \left(\frac{1}{2} - \rho - o_K(1)\right) K\log K,$$
     and at every finite blowup $D_0 \ge 1$ and in the collision-free
     $D_0 \to \infty$ limit, the same lower bound holds over all pool-respecting
     ordered partitions $\mathcal{B}$ and all pool-constant
     $\boldsymbol{\delta} \in (0, \infty)^{\mathcal{P}}$.
4. **Theorem 4 (Sharp $\rho = 1/2$ Phase Transition and Zero-Gap Rate-1 Thinning Closure on Asymmetric Cauchy Hypergraphs, Section 5).**
   On the asymmetric Cauchy hypergraph $\mathcal{F}_{\mathrm{asym}}(K, a, q)$
   ($1 \le a \le K - 1$, prime power $q \ge K + 1$, $m = q$, $s = r q$,
   arbitrary finite blowups $D_L, D_R \ge 1$, obeying strict constant-1 spread
   ($\mathrm{S}_1$), $P_s - H(H_1^{(s)})/s < K$, and $s^{-1}\mathrm{TC} \le 2 K$
   for all $q \ge K + 1$ and $r \ge 1$):
   - **(a) Balanced and linear-fraction parameters (all $r \ge 1$ including $\rho = 0$):**
     Whenever $(a \ge K/2, K \ge 64)$, $(a \ge K/4, K \ge 256)$, or
     $(a \ge K/8, K \ge 1024)$, for every prime power $q \ge K + 1$ and every
     $r \ge 1$,
     $P_s - H(H_1^{(s)})/s \le \mathrm{Wu\text{-}Endpt}(384\log K) \le K\log(384\log K) + 6 K + o_K(K) = o(K\log K)$.
   - **(b) All $1 \le a \le K - 1$ down to $r \ge \max(1, K^{1/2}/\log K)$ via rate-1 Poisson thinning:**
     For every $K \ge 64$, $1 \le a \le K - 1$, prime power $q \ge K + 1$, and
     $r \ge \max(1, K^{1/2}/\log K)$,
     $P_s - H(H_1^{(s)})/s \le \mathrm{Wu\text{-}Endpt}(384\log K) \le K\log(384\log K) + 5 K + o_K(K) = o(K\log K)$,
     matching Theorem 3's $\rho < 1/2$ barrier sharply at $\rho = 1/2$.

## Files

| File | Description |
|---|---|
| `poisson-hypergraph-saturation.pdf` | Compiled 33-page manuscript (zero warnings, zero overfull hboxes) |
| `poisson-hypergraph-saturation.tex` | Pure 7-bit ASCII LaTeX source with embedded bibliography |
| `verify.py` | Standalone Python verification suite (Theorems 1 to 4 + 7 negative controls) |
| `lean/PoissonHypergraphSaturation.lean` | Standalone Mathlib-free Lean 4.33.1 formal checks (17 public theorems, zero `sorry`, zero `Classical.choice`) |
| `lean/lean-toolchain` | Pinned Lean toolchain (`leanprover/lean4:v4.33.1`) |
| `LICENSE` | MIT License (2026 Zachary J. Lewis) |
| `SHA256SUMS` | Exact SHA-256 checksums for all tracked files |

## Reproduction

### Run the Python verification suite

Requires Python 3.9+ and NumPy (zero external solvers, zero warnings):

```sh
python3 -I -B -W error verify.py
```

This checks the exact `I_{f_delta}` vs. Skewed-KL identity (1,200 instances),
exact `Fraction` Kolmogorov ODE and finite-pool-blowup invariance (128 colliding
states), 3D Poisson De Bruijn numerical quadrature (both positive and zero
doping) and two-sided `O(E|W|)` equivalence, exact `O(1/D_0)` Riemann-sum
collapse, exact reciprocal monomer-link and Binomial-Mask identities, all
saturation constants and Steiner `t`-design regimes, exact `Fraction`
Fourier-Parseval parity-check checks and zero-gap closure, exhaustive Cauchy
nonsingularity (534 submatrices), exact spread (S), exhaustive 72,956-word
overlap cap, `Ordered-Wu` blowup vs. fixed-`delta = 2` percolation closure,
exact `Fraction` Multinomial-Fourier-MDS and Charlier identities, rate-1
thinning Campbell-Mecke checks, and verifies that all 7/7 adversarial negative
controls are rejected.

### Run the Lean 4.33.1 checks

Requires Lean 4.33.1 (no Mathlib checkout required):

```sh
lean lean/PoissonHypergraphSaturation.lean
```

Compiles cleanly with zero warnings, zero `sorry`, zero `axiom`, and zero
`Classical.choice` across all 17 public theorems (printing `#print axioms` for
every public theorem: 4 zero-axiom theorems and 13 `[propext, Quot.sound]`
theorems).

### Rebuild the PDF

Compile with Tectonic (or twice with `pdflatex -no-shell-escape`):

```sh
tectonic poisson-hypergraph-saturation.tex
```

### Verify file integrity

```sh
shasum -a 256 -c SHA256SUMS
```

## Status and Disclosure

Zachary J. Lewis (`zachthinksmedia@gmail.com`) is the sole human author of this
manuscript, developed with AI research assistance from **Gemini 4 Neon**. This
manuscript is an unrefereed preprint and has NOT undergone traditional human
peer review.

Scope of verification:

- `verify.py` verifies the exact finite-state identities, numerical constants,
  quadrature checks, exhaustive Cauchy submatrix and word-overlap checks,
  asymptotic regimes, and 7/7 adversarial negative controls.
- `lean/PoissonHypergraphSaturation.lean` machine-checks 17 public Lean 4.33.1
  theorems covering exact rational enclosures for $\ln 2$ and $e$, all
  certified saturation constants, exact binomial De Bruijn, finite-pool-blowup
  multinomial, and monomer-link algebraic cancellations, the two-sided
  `Perc-Wu-Endpt` sandwich and monotone Riemann-sum inequalities, the Cauchy
  pole budget and MDS Singleton bound, and the exact spread/margin and
  decoupling inequalities.
- The written proofs in `poisson-hypergraph-saturation.tex` /
  `poisson-hypergraph-saturation.pdf` establish the full analytic,
  probabilistic, information-theoretic, and Fourier-analytic arguments and are
  not formalized end-to-end in Lean 4 here.
