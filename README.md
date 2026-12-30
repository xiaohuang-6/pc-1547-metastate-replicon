# PC-1547 · Partial Result on Read's Scaling Relation $\zeta = D - \theta(0)$

This repository contains a certified **partial result** toward OpenRSI Physics Commons problem **PC-1547** (*Read's scaling relation $\zeta = D - \theta(0)$ between metastate and replicon exponents in finite-dimensional Ising spin glasses*). Whether $\zeta = D - \theta(0)$ holds exactly in finite dimensions $D_l < D < 6$ remains strictly **open**.

## Summary of Certified Results

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Unconditional Schur–Bochner positive-semidefiniteness (PSD) of $C_\rho(x)$ and $C_4^{(L)}(x \mid q_L=0)$, exact zero-mode annihilation $\widehat{C}_4^{(L)}(\mathbf{0}\mid q_L=0) = 0$, sharp negativity bound $\min_{x\neq 0} C_4^{(L)}(x \mid q_L=0) \le -1/(L^D - 1)$, window-complement variance symmetry, unconditional window-overlap monotonicity ($\zeta \le D$), 80-dps Schwinger Fejér window integrals $I_D(\alpha)$, continuum zero-mode constants $c_{D,\theta}$, Gaussian zero-crossing radii $(r/L)^*_{D,\theta}$, Fourier Riesz constants, periodic-torus convergence ($L = 8\dots 32$), and exact finite-volume short-range EA enumerations ($(D=3, L=2)$ bimodal/Gaussian; $(D=2, L=2)$ bimodal).
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Explicit analytical testbed models (clearly labeled as *not* short-range EA Hamiltonians): equal-size fractal clusters (Model A: exact $-1/(K-1)$ shift, $\zeta = D - \theta(0)$), heavy-tailed Lévy-$\gamma$ clusters (Model B: exact integer DP + DFT, spatial-average shift $-K^{-(2-2/\gamma)}$ vs $K^{-1}$), four-pure-state mixture (Model C1: $\zeta = D > D - \theta(0)$), and decaying two-layer clusters (Model C2: $0 < \zeta = D_1 + D_2 - D < D_2 = D - \theta(0)$, explicitly realizing the gap in Read `arXiv:2406.13071` Sec. VI.3).
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Exact Kronecker-sum diagonalization of the $l$-group RSB inter-group Hessian (Gaussian theory around Parisi's continuous-RSB saddle point for the truncated cubic–quartic action, **general breakpoint $x_1 \in (0, 1]$**), yielding
   $$\mathcal{G}(s; x_1) = \frac{1}{s+2} + \frac{4}{x_1}\int_0^1 \frac{du}{(s+1+u^2)^2} + \frac{8}{x_1^2}\int_0^1\!\int_0^1 \frac{du\,dv}{(s+u^2+v^2)^3} = \frac{s^2 x_1^2 + s x_1^2 + 2 s x_1 + 2}{s x_1^2 (s+1)(s+2)} + \frac{2(s^2 x_1 + 3s + 2)}{s^2 x_1^2 (s+1)^{3/2}}\arctan\!\left(\frac{1}{\sqrt{1+s}}\right),$$
   with three-piece spectral representation on $t \in [1, 2]$, exact $c_0(x_1) = \frac{1}{2} + \frac{2+\pi}{2x_1} - \frac{8+3\pi}{8x_1^2}$ (`0.892699081699` at $x_1=1$; `-3.070796326795` at $x_1=0.5$), $c_1(x_1) = \frac{1}{4} + \frac{8+3\pi}{4x_1} - \frac{44+15\pi}{24x_1^2}$, leading real-space amplitude $\frac{M^2}{x_1^2}\frac{\Gamma(D/2-2)}{16\pi^{D/2-1}|x|^{D-4}} = \frac{w^2}{4y}\frac{\Gamma(D/2-2)}{16\pi^{D/2-1}|x|^{D-4}}$ (all power-law subleading terms vanish in $D \ge 5$; finite-$M$ exponential correction positive at $x_1=1$, asymptotically negative for $0 < x_1 < 1$), discrete $k$-RSB convergence at $x_1 = 1.0, 0.5$, non-Gaussianity thresholds ($D = 8, 10, 12, 14$), and exact 1-loop bubbles $B_D(p; \alpha_1, \alpha_2)$.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Exact 80-dps verification of Temesvári (`arXiv:1312.7310v2`) normalization $C_d = 6\Gamma(d/2-2)\Gamma(4-d/2)$ and Euler reflection, $O(\epsilon)$ scaling identities in $d = 6 - \epsilon$, and **algebraic consistency checks** of the 7 Table I entries transcribed from p. 23 PNG (explicitly *not* derived from Eqs. (B1)–(B7) inside the script, whose leading Eq. (A1) expansion matches Table I's $p^2$ coefficient only for $\Sigma_R^{xx}$).
5. **Theorem 5 (`scripts/prove_theorem_5.py`, `data/results_t5.json`):** Quantitative falsifiability tests on PNG-verified primary data ($D=3$: $z = -1.0643$, $p = 0.2872$, inconclusive; $D=4$: NPRT `arXiv:1312.7325v1` Table III weighted-constant $\chi^2/\mathrm{dof} = 35.3011/5$, $p = 1.310 \times 10^{-6}$, linear-in-$T$ $\Delta\mathrm{AIC} = 31.17$, $\Delta\mathrm{BIC} = 31.38$; Bray–Moore tensions in $D=3,4$; falsifiable $\zeta(4)$ prediction; and $D=3$ sample-count forecast).
6. **Dynamic primary-source audit (`scripts/audit_literature.py`, `data/audit_report.json`):** `13` `checked_by_calculation` entries (`6` dynamically flagged, `7` unflagged, zero hardcoded booleans) and `15` `manual_reading_only` entries across verified primary arXiv papers (zero PDFs or `.tex` sources redistributed).

## Prior Work & Credits

- Explicitly builds on accepted PC-1547 submission `#8801` (Feng-Yuan Kuang, Dec 2026) and reviews open submission `#12714` (Tianyu Chen, Dec 2026, `needs-changes`) without duplicating their results.
- Credits Read (`arXiv:1407.4136v3`, `arXiv:2406.13071v2` Sec. VI.3 inequality), DKT (`arXiv:cond-mat/9705215`), Temesvári (`arXiv:1312.7310v2`), Billoire et al. (`arXiv:1704.01390v1`), Ruiz-Lorenzo (`arXiv:2006.12930v1`), Janus (`arXiv:1003.2569v1`), Maiorano–Parisi–Yllanes (`arXiv:1312.2790v1`), Nicolao–Parisi–Ricci-Tersenghi (`arXiv:1312.7325v1`), and Newman–Stein (`arXiv:2510.27507v1`).

## Reproduction

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE=1` (literal `exit 2`), runs Theorems 1–5 and the dynamic audit, compiles and runs the zero-dependency ISO C++17 cross-check (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`), checks agreement (`scripts/compare_cpp.py`, `35/35` checks), executes `38` adversarial tamper tests (`scripts/test_tamper.py`), verifies SHA-256 `manifest.json`, and checks `PYC_COUNT=0` and `LEAK_HITS=0`.

## Files

- `proof.md` — self-contained analytical derivations and caveats
- `log.md` — chronological research and bug-catch record
- `scripts/` — Theorems 1–5, audit, C++ comparator, tamper suite, manifest builder, hygiene check
- `cpp/crosscheck.cpp` — independent zero-dependency ISO C++17 cross-check
- `data/` — deterministic JSON outputs
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log
- `manifest.json` — SHA-256 manifest

## License

Code under Apache-2.0; text and data under CC BY 4.0. Zero PDFs, `.tex` sources, or third-party official files are redistributed.
