# Analytical & Computational Proof Record — PC-1547

**Problem:** Read's scaling relation $\zeta = D - \theta(0)$ between metastate and replicon exponents in finite-dimensional short-range Edwards–Anderson (EA) Ising spin glasses ($D_l < D < 6$, $h = 0$, $T < T_c$).

**Claim:** Strictly a **partial result**. Whether $\zeta = D - \theta(0)$ holds exactly in finite dimensions $D_l < D < 6$ remains **open**.

**Prior work credited explicitly:**
- **Read (`arXiv:1407.4136v3`)**: metastate-averaged state (MAS) correlator $C_\rho(x) \sim |x|^{-(D-\zeta)}$, fractal-cluster heuristic models (Sec. III.4), $l$-group replica ansatz and Gaussian $\zeta = 4$ result (Sec. III.5, Eqs. 3.20–3.43).
- **Read (`arXiv:2406.13071v2`)**: indecomposable metastates, Proposition 6, local cluster MASs (Eq. 7.6), and the inequality $0 \le \sup q_{[X]}(\Gamma_1,\Gamma_2) \le \inf q_{[X]}(\Gamma,\Gamma)$ (Sec. VI.3 / pp. 58–59).
- **De Dominicis, Kondor, and Temesvári (`arXiv:cond-mat/9705215`)** and **Temesvári (`arXiv:1312.7310v2`)**: replica field theory, replicon/longitudinal/anomalous sectors, far-IR classes $k \in \{-1,0,1,2\}$, Table I, and $d = 6 - \epsilon$ structure.
- **Accepted PC-1547 submission `#8801`** (Feng-Yuan Kuang, Dec 2026): window refill KL bound, conditional shell likelihood-ratio moment comparison, and scope of the zero-discrepancy diagnostic ($V_*=0 \implies \zeta=D, \theta(0)=0$).
- **Open PC-1547 submission `#12714`** (Tianyu Chen, Dec 2026, `needs-changes`): variance-defect decomposition relative to Read's inequality, bulk $l$-group propagator decoupling, and $D=4$ self-energy anomaly; none of those arguments are duplicated here.

---

## Theorem 1 — Schur–Bochner PSD Spectral Theory, Global-$q_L=0$ Zero-Mode Annihilation, Window Monotonicity, and Exact Schwinger Constants

**Scope:** Unconditional for any finite-volume periodic short-range EA Ising spin glass on $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^D$ (with $N = L^D$ even) and its translation-invariant disorder-averaged $L \to \infty$ limit on $\mathbb{Z}^D$ (zero RSB, ultrametricity, or mixed $p$-spin assumptions). Applies identically to both the quenched-$q_L=0$ convention (condition on $q_L = 0$ per sample $J$, then average over $J$) and the pooled-$q_L=0$ convention (condition the joint law of $(J, \sigma, \tau)$ on $q_L = 0$).

### Statement & Proof

1. **Positive semidefiniteness (Schur–Bochner).**
   For fixed disorder $J$ and metastate $\kappa_J$ with MAS $\rho_J = \int \Gamma\,\kappa_J(d\Gamma)$, the spin covariance matrix $M_{xy}(J) = \langle s_x s_y \rangle_{\rho_J}$ is positive semidefinite (PSD): for any $c \in \mathbb{R}^N$,
   $$\sum_{x,y} c_x c_y M_{xy}(J) = \left\langle \left(\sum_x c_x s_x\right)^2 \right\rangle_{\rho_J} \ge 0.$$
   By the Schur product theorem, the entrywise square $M_{xy}(J)^2 = \langle s_x s_y \rangle_{\rho_J}^2$ is PSD. Averaging over $J$ preserves the PSD cone, so $C_\rho(x - y) = \mathbb{E}_J[\langle s_x s_y \rangle_{\rho_J}^2]$ is a real, symmetric, entrywise non-negative PSD kernel on $\mathbb{Z}^D$ with $C_\rho(0) = 1$ and $0 \le C_\rho(x) \le 1$. By Bochner's theorem, its Fourier transform satisfies $\widehat{C}_\rho(\mathbf{p}) \ge 0$ for all $\mathbf{p} \in [-\pi, \pi]^D$.

   Similarly, for any realization of two replicas $(\sigma, \tau)$ with site overlap $q_x = \sigma_x \tau_x \in \{-1, +1\}$, the matrix $q_x q_y$ is rank-1 PSD. Taking conditional expectation given $q_L = L^{-D}\sum_{x\in\Lambda_L} q_x = 0$ (quenched or pooled) yields a translation-invariant PSD kernel $C_4^{(L)}(x - y \mid q_L = 0)$ on $\Lambda_L$ with $C_4^{(L)}(0 \mid q_L = 0) = 1$ and $\widehat{C}_4^{(L)}(\mathbf{p} \mid q_L = 0) \ge 0$ on $\frac{2\pi}{L}\mathbb{Z}_L^D$.

2. **Exact zero-mode annihilation and sharp negativity bound.**
   Since $\sum_{x\in\Lambda_L} q_x = 0$ almost surely under conditioning on $q_L = 0$,
   $$\widehat{C}_4^{(L)}(\mathbf{0} \mid q_L = 0) = \sum_{x \in \Lambda_L} C_4^{(L)}(x \mid q_L = 0) = L^D\,\mathbb{E}[q_L^2 \mid q_L = 0] = 0.$$
   Because $C_4^{(L)}(0 \mid q_L = 0) = 1$, the remaining $N - 1$ entries sum to $-1$, forcing
   $$\min_{x \in \Lambda_L \setminus \{0\}} C_4^{(L)}(x \mid q_L = 0) \;\le\; -\frac{1}{L^D - 1} \;<\; 0.$$
   This bound is sharp: it is saturated by $C(x - y) = \frac{N}{N-1}\delta_{xy} - \frac{1}{N-1}$, which is PSD with eigenvalues $0$ (multiplicity $1$) and $\frac{N}{N-1}$ (multiplicity $N - 1$). Thus $C_4^{(L)}(x \mid q_L = 0)$ cannot agree globally with the entrywise non-negative $C_\rho(x)$ on any finite torus; equality can hold only after taking $L \to \infty$ prior to $|x| \to \infty$.

3. **Exact window-complement variance symmetry.**
   For any non-empty proper subset $S \subset \Lambda_L$, writing $Q_S = \sum_{x\in S} q_x$ and $Q_{S^c} = \sum_{y \in \Lambda_L \setminus S} q_y$, the constraint $Q_S + Q_{S^c} = 0$ implies $Q_S^2 = Q_{S^c}^2 = -Q_S Q_{S^c} \ge 0$, hence
   $$|S|\,\chi_4(S \mid q_L = 0) = |\Lambda_L \setminus S|\,\chi_4(\Lambda_L \setminus S \mid q_L = 0) = -\sum_{x \in S,\, y \notin S} C_4^{(L)}(x - y \mid q_L = 0) \ge 0.$$

4. **Exact window-overlap monotonicity ($\zeta \le D$ without assuming power laws).**
   For any integer $m \ge 1$ and cube $\Lambda_{mW}$ partitioned into $m^D$ disjoint translates $\Lambda_{W,k}$, Cauchy–Schwarz gives
   $$q_{mW}^2 = \left(m^{-D} \sum_{k=1}^{m^D} q_{W,k}\right)^2 \le m^{-D} \sum_{k=1}^{m^D} q_{W,k}^2.$$
   Taking the disorder-and-metastate expectation yields $\mathbb{E}[q_{mW}^2] \le \mathbb{E}[q_W^2]$ and therefore $\chi_\rho(mW) \le m^D \chi_\rho(W)$ for all $m, W \ge 1$, giving $\limsup_{W\to\infty} \frac{\ln \chi_\rho(W)}{\ln W} \le D$ unconditionally.

5. **Exact 80-dps Schwinger window, zero-mode, and Fourier Riesz constants.**
   For a power-law kernel $C(x) \sim A |x|^{-\alpha}$ with $0 < \alpha < D$:
   - **Cubic window susceptibility:** $\chi(W) = W^{-D}\sum_{x,y\in\Lambda_W} C(x-y) \sim A\,I_D(\alpha)\,W^{D-\alpha}$, where the Schwinger representation converts the $D$-dimensional Fejér integral into a rapidly convergent 1D integral:
     $$I_D(\alpha) = \int_{[-1,1]^D} \prod_{\mu=1}^D (1 - |u_\mu|)\,|u|^{-\alpha}\,d^D u = \frac{1}{\Gamma(\alpha/2)} \int_0^\infty t^{\alpha/2 - 1} \left[\sqrt{\frac{\pi}{t}}\operatorname{erf}(\sqrt{t}) - \frac{1 - e^{-t}}{t}\right]^D dt.$$
   - **Gaussian zero-mode-subtracted finite-size scaling:** For a Gaussian field with covariance $A |x|^{-\theta}$ conditioned on global zero mode $\sum_{x\in\Lambda_L} \phi_x = 0$, $C^{(L)}(r) = A L^{-\theta}[(r/L)^{-\theta} - c_{D,\theta}]$ with zero crossing at $(r/L)^*_{D,\theta} = c_{D,\theta}^{-1/\theta}$, where
     $$c_{D,\theta} = \int_{[-1/2,1/2]^D} |u|^{-\theta}\,d^D u = \frac{1}{\Gamma(\theta/2)} \int_0^\infty t^{\theta/2 - 1} \left[\sqrt{\frac{\pi}{t}}\operatorname{erf}\!\left(\frac{\sqrt{t}}{2}\right)\right]^D dt.$$
     Validated against the exact unit-square and unit-cube center potentials $c_{2,1} = 4\ln(1+\sqrt{2})$ and $c_{3,1} = 3\ln(2+\sqrt{3}) - \pi/2$ to $< 10^{-65}$.
   - **Riesz Fourier constant:** $\widehat{C}(\mathbf{p}) \sim A\,c_{D,\alpha}^{\mathrm{FT}}\,|\mathbf{p}|^{-(D-\alpha)}$ with $c_{D,\alpha}^{\mathrm{FT}} = \pi^{D/2} 2^{D-\alpha}\Gamma((D-\alpha)/2)/\Gamma(\alpha/2)$.
   - Exact numerical values and periodic torus convergence ($L=8,12,16,24,32$) are stored in `data/results_t1.json` and cross-checked by ISO C++17.

6. **Exact finite-volume short-range EA checks.**
   Exact enumeration over all $2^N$ spin configurations on $(D=3, L=2)$ (bimodal $J_{ij}=\pm 1$, Gaussian $J_{ij}\sim\mathcal{N}(0,1)$) and $(D=2, L=2)$ (bimodal), averaged over 400 disorder realizations each, verifies PSD eigenvalues, zero-mode annihilation, minimum off-diagonal negativity $\le -1/(N-1)$, and window-complement variance symmetry to machine epsilon ($< 10^{-12}$). These are strictly finite-volume algebraic checks, not thermodynamic-limit exponent estimates.

---

## Theorem 2 — Solvable Testbed Models Classifying $\operatorname{sgn}(\zeta - (D - \theta(0)))$ and Heavy-Tailed $q_W = 0$ Conditioning

**Scope disclaimer:** Models A, B, C1, and C2 are explicit analytical probability distributions constructed to isolate mathematical mechanisms and kinematic dependencies. They are **not** claimed to be realizations of the short-range Edwards–Anderson Hamiltonian on $\mathbb{Z}^D$.

1. **Model A — Equal-size fractal-cluster metastate (exact finite-$K$ formula).**
   Partition $\Lambda_W$ into $K$ (even) equal-size clusters ($K \sim W^{D - D_f}$) carrying independent Rademacher signs $\eta_c \in \{\pm 1\}$. Conditioning on $Q = \sum_{c=1}^K \eta_c = 0$ forces $0 = Q^2 = K + K(K-1)\mathbb{E}[\eta_a\eta_b \mid Q=0]$, so
   $$\mathbb{E}[\eta_a\eta_b \mid Q = 0] = -\frac{1}{K - 1} \quad (a \neq b), \qquad C_4^{(K)}(x \mid q_W = 0) = C_\rho(x) - \frac{1 - C_\rho(x)}{K - 1}.$$
   As $W \to \infty$ at fixed $x$, $C_4^{(K)}(x \mid q_W = 0) \to C_\rho(x) \sim |x|^{-(D-D_f)}$, giving exact equality $\zeta = D - \theta(0) = D_f$ with a negative finite-size shift of order $W^{-(D-D_f)}$.

2. **Model B — Heterogeneous & Lévy-$\gamma$ heavy-tailed cluster sizes ($1 < \gamma < 2$).**
   For positive integer cluster sizes $s_1, \dots, s_K$ with even sum $S = \sum_{k=1}^K s_k$, conditioning $\eta_k \sim \mathrm{Unif}(\{\pm 1\})$ on $Q = \sum_{k=1}^K s_k \eta_k = 0$ yields exact characteristic-function representation
   $$\mathbb{P}(Q = 0) = \frac{1}{\pi}\int_0^\pi \prod_{k=1}^K \cos(s_k t)\,dt = \frac{1}{S+1}\sum_{m=0}^{S} \prod_{k=1}^K \cos\!\left(\frac{2\pi m s_k}{S+1}\right),$$
   and exact row sum rule $\sum_{b\neq a} s_b\,\mathbb{E}[\eta_a\eta_b \mid Q=0] = -s_a$. Dividing the variance sum rule by $S^2 - \sum_k s_k^2$ yields the exact spatial-average off-diagonal correlation $-\frac{\sum s_k^2}{S^2 - \sum s_k^2}$.
   - For finite-variance sizes ($\mathbb{E}[s^2] < \infty$), $\mathbb{E}[\eta_a\eta_b \mid Q=0] \approx -s_a s_b / \sum s_k^2$ and the spatial-average shift decays as $K^{-1}$.
   - For heavy-tailed Pareto/Lévy-$\gamma$ sizes ($1 < \gamma < 2$), $\sum s_k^2 \sim K^{2/\gamma}$ dominates $S \sim K$: the spatial-average off-diagonal correlation decays strictly slower as $-K^{-(2 - 2/\gamma)}$ (e.g., $K^{-2/3}$ at $\gamma = 1.5$, $K^{-2/5}$ at $\gamma = 1.25$), verified via exact integer dynamic programming, exact DFT, and scaling up to $K = 16384$ in `data/results_t2.json`.

3. **Models C1 & C2 — Sharp kinematic independence of $\operatorname{sgn}(\zeta - (D - \theta(0)))$.**
   - **Model C1 ($\zeta > D - \theta(0)$):** Take an ergodic $\mathbb{Z}_2$ field $\xi_i$ (representing quenched sign) and an independent ergodic mean-zero $\mathbb{Z}_2$ field $\chi_i$ with $\mathbb{E}[\chi_0\chi_x] = r(x) \sim |x|^{-\theta}$ ($\theta \in (0, D)$). Define four pure states $\Psi_1 = +\xi$, $\Psi_2 = -\xi$, $\Psi_3 = +\chi\xi$, $\Psi_4 = -\chi\xi$ with equal weight $1/4$ inside $\Gamma$ ($\kappa = \delta_\Gamma$). Then $q_{\mathrm{EA}} = 1$, $P(q) = \frac{1}{2}\delta(q) + \frac{1}{4}\delta(q-1) + \frac{1}{4}\delta(q+1)$, $C_4(x \mid q=0) = r(x) \sim |x|^{-\theta}$ ($\theta(0) = \theta$), and $C_\rho(x) = \frac{1}{2} + \frac{1}{2}r(x) \to \frac{1}{2}$ ($\zeta = D > D - \theta(0)$). Because $w_\Gamma$ has finite atoms, this violates Read (`arXiv:2406.13071`) Proposition 6 / atomlessness.
   - **Model C2 ($0 < \zeta < D - \theta(0)$):** Take two independent random fractal partitions $c$ (dim $D_1 < D$, probability $p_1(x) \sim |x|^{-(D-D_1)}$) and $c'$ (dim $D_2 < D$, probability $p_2(x) \sim |x|^{-(D-D_2)}$) with $D_1 + D_2 > D$, and set $m_i^\alpha = \tau_{c(i)}\zeta_{c'(i),\alpha}$, where $\tau_c \in \{\pm 1\}$ varies independently across $\Gamma \sim \kappa_J$ and $\zeta_{c',\alpha} \in \{\pm 1\}$ varies independently across $\alpha \sim w_\Gamma$. Then $q_{\mathrm{EA}} = 1$, $C_\rho(x) = p_1(x)p_2(x) \sim |x|^{-(2D - D_1 - D_2)}$ so $\zeta = D_1 + D_2 - D \in (0, D)$, while $\tau_{c(0)}^2 \tau_{c(x)}^2 = 1$ cancels in $C_4(x \mid q=0) = p_2(x) \sim |x|^{-(D - D_2)}$ so $D - \theta(0) = D_2 > \zeta$. This directly exhibits the strict gap $q_x(\Gamma_1,\Gamma_2) = p_1 p_2 < p_2 = q_x(\Gamma,\Gamma)$ allowed when Read's (`arXiv:2406.13071`, Sec. VI.3) Proposition 6 does not hold.

Together, Models A, C1, and C2 show that translation covariance, $q_{\mathrm{EA}} = 1$, pure-state clustering, PSD, and nontrivial $P(q)$ with $q = 0$ support do not alone fix the sign of $\zeta - (D - \theta(0))$.

---

## Theorem 3 — Exact $l$-Group Continuous-RSB Inter-Group Propagator $G_{\mathrm{inter}}(p; x_1)$, Three-Piece Spectral Representation, Non-Gaussianity Thresholds, and 1-Loop Bubbles

**Scope:** Quadratic (Gaussian) fluctuation theory around Parisi's continuous-RSB saddle point for the truncated cubic–quartic replica action (Read `arXiv:1407.4136v3`, Eq. 3.20; DKT `arXiv:cond-mat/9705215`, Eq. 2 with $r = -\tau$, $y = u$):
$$S[Q] = \int d^D x \left[\frac{1}{4}\sum_{a,b}(\nabla Q_{ab})^2 + \frac{r}{2}\sum_{a,b} Q_{ab}^2 - \frac{w}{6}\operatorname{Tr}(Q^3) - \frac{y}{12}\sum_{a,b} Q_{ab}^4\right],$$
where the inner-region matrix $Q_{\mathrm{in}}$ is block-diagonal across the $l$ outer-disorder groups $G_1, \dots, G_l$ ($Q_{ab} = 0$ for $a \in G_1, b \in G_2$). This omits boundary inhomogeneities at $\partial\Lambda_R$ and loop corrections.

### 3.1. Exact Kronecker-Sum Hessian & Continuous-RSB Eigenvalues
For inter-group pairs $(a, b) \in G_1 \times G_2$, the quadratic-action Hessian is decoupled from intra-group fluctuations and takes the exact Kronecker-sum form
$$(M_{\mathrm{inter}} A)_{ab} = (p^2 + 2r) A_{ab} - w\,(Q_{\mathrm{in}} A + A Q_{\mathrm{in}})_{ab}.$$
Its eigenvalues are therefore $\lambda_{j,j'}(p) = p^2 + 2r - w(\mu_j + \mu_{j'})$, where $\{\mu_j\}$ are the eigenvalues of a single-group Parisi matrix $Q_{\mathrm{in}}$ with normalized multiplicities $w_j$ ($\sum w_j = 1$).
- **1-RSB benchmark check:** At the 1-RSB saddle point $r = \frac{1}{2}m_1 w q_1 + \frac{1}{3}y q_1^2 - w q_1$, $m_1 = y q_1/w$, SymPy verifies $\lambda_R^{\mathrm{intra}} = \lambda_L^{\mathrm{inter}} = p^2 - \frac{1}{3}y q_1^2$ (confirming 1-RSB instability for $y > 0$ in the truncated model), and verifies exact decoupling and eigenvalues against brute-force inversion of the $28 \times 28$ pair Hessian for $(l=2, n_0=4, m_1=2)$.
- **2-RSB & continuous-RSB spectral operator:** For $0 < m_1 < \dots < m_k = x_1 < 1$ with linear Parisi profile $q(x) = \frac{w x}{2y}$ ($0 \le x \le x_1$) and $q(x) = q_1 = \frac{w x_1}{2y}$ ($x_1 \le x \le 1$), the stationarity equation $\delta S / \delta q(x) = 0$ yields $r = \frac{w^2 x_1(x_1 - 2)}{4y} = -w q_1 + y q_1^2$ and $\mu(x) = -q_1 + \frac{w}{4y}(x_1^2 - x^2)$. The $x_1$-dependent terms cancel identically in the eigenvalue:
  $$2r - w(\mu(x) + \mu(t)) = y(q(x)^2 + q(t)^2) = M^2(u^2 + v^2), \qquad u = x/x_1,\ v = t/x_1 \in [0, 1],\ M^2 = y q_1^2 = \frac{w^2 x_1^2}{4y}.$$
  The continuum spectral trace operator $T[f] = f(x_1) - \int_0^{x_1} \frac{f'(x)}{x}\,dx$ is verified symbolically to reproduce $\frac{1}{n}\operatorname{Tr}(Q) = 0$, $\frac{1}{n}\operatorname{Tr}(Q^2) = -\int_0^1 q(x)^2\,dx$, and the exact Parisi $\frac{1}{n}\operatorname{Tr}(Q^3) = \int_0^1 [x q(x)^3 + 3q(x)^2 \int_x^1 q(t)\,dt]\,dx$ with residual $0$.

### 3.2. Exact General-Breakpoint Closed-Form Inter-Group Propagator & Analyticity Theorem
Applying $T_x T_t$ (with $T_x[f] = f(x_1) - \int_0^{x_1} \frac{f'(x)}{x}\,dx$) to $[p^2 + M^2(u^2 + v^2)]^{-1}$ where $u = x/x_1$, $v = t/x_1 \in [0, 1]$, $M^2 = y q_1^2 = w^2 x_1^2/(4y)$, and $s = p^2/M^2$ yields factors of $1/x_1$ on each single integral and $1/x_1^2$ on the double integral (verified symbolically for arbitrary $x_1 > 0$ in `scripts/prove_theorem_3.py`):
$$G_{\mathrm{inter}}(p; x_1) = M^{-2}\,\mathcal{G}(s; x_1), \qquad \mathcal{G}(s; x_1) = \frac{1}{s + 2} + \frac{4}{x_1}\int_0^1 \frac{du}{(s + 1 + u^2)^2} + \frac{8}{x_1^2}\int_0^1\!\int_0^1 \frac{du\,dv}{(s + u^2 + v^2)^3}.$$
Evaluating $\mathcal{G}(s; x_1) = A(s) + \frac{1}{x_1}B(s) + \frac{1}{x_1^2}C(s)$ using the $x_1 = 1$ identity $A + B + C = \frac{1}{s} + \frac{2(s+2)}{s^2\sqrt{1+s}}\arctan\!\left(\frac{1}{\sqrt{1+s}}\right) = \frac{\pi}{s^2} + \int_0^1 \frac{2(1-u^2)}{(1+u^2)^2}\frac{du}{s+1+u^2}$ yields the **exact elementary closed form** and **exact three-piece spectral representation** for general breakpoint $x_1 \in (0, 1]$:
$$\mathcal{G}(s; x_1) = \frac{s^2 x_1^2 + s x_1^2 + 2 s x_1 + 2}{s x_1^2 (s + 1)(s + 2)} + \frac{2(s^2 x_1 + 3s + 2)}{s^2 x_1^2 (s + 1)^{3/2}}\arctan\!\left(\frac{1}{\sqrt{1 + s}}\right),$$
$$\mathcal{G}(s; x_1) = \frac{\pi}{x_1^2 s^2} + \left(1 - \frac{1}{x_1^2}\right)\frac{1}{s + 2} + 4\left(\frac{1}{x_1} - \frac{1}{x_1^2}\right)\int_0^1 \frac{du}{(s + 1 + u^2)^2} + \frac{1}{x_1^2}\int_0^1 \frac{2(1 - u^2)}{(1 + u^2)^2}\,\frac{du}{s + 1 + u^2}.$$
At $x_1 = 1$, this reduces identically to $\mathcal{G}(s; 1) = \frac{1}{s} + \frac{2(s+2)}{s^2\sqrt{1+s}}\arctan(1/\sqrt{1+s}) = \frac{\pi}{s^2} + \int_0^1 \frac{2(1-u^2)}{(1+u^2)^2}\frac{du}{s+1+u^2}$. Consequences verified symbolically, to $\le 1.382 \times 10^{-76}$ across $x_1 \in \{1.0, 0.5, 0.3\}$ and $s \in \{0.01, 0.1, 0.3, 1.0, 5.0, 10.0\}$ in 80-dps `mpmath`/Arb, and cross-checked by ISO C++17:
1. **Exact small-$s$ expansion & vanishing of all power-law subleading terms:**
   $\mathcal{G}(s; x_1) - \frac{\pi}{x_1^2 s^2}$ is holomorphic on $\operatorname{Re}(s) > -1$ with exact Taylor series $\sum_{n=0}^\infty (-1)^n c_n(x_1) s^n$, where
   $$c_0(x_1) = \frac{1}{2} + \frac{2+\pi}{2x_1} - \frac{8+3\pi}{8x_1^2}, \qquad c_1(x_1) = \frac{1}{4} + \frac{8+3\pi}{4x_1} - \frac{44+15\pi}{24x_1^2}$$
   (at $x_1 = 1$: $c_0 = \frac{1}{2}+\frac{\pi}{8} = 0.892699081698724$, $c_1 = \frac{5}{12}+\frac{\pi}{8}$; at $x_1 = 0.5$: $c_0 = -\frac{3+\pi}{2} = -3.070796326794897$, $c_1 = -\frac{37}{12}-\pi = -6.224925986923127$), and **all** $s^{-3/2}, s^{-1}, s^{-1/2}, s^{1/2}, s\ln s$ terms vanish identically for every $x_1 \in (0, 1]$. Consequently, in the Gaussian continuous-RSB theory for all $D \ge 5$, all power-law subleading corrections $|x|^{-(D-4+k)}$ ($k \ge 1$) vanish, and the leading real-space amplitude is larger by $1/x_1^2$ (canceling $x_1^2$ in $M^2 = w^2 x_1^2/(4y)$):
   $$C_\rho^{\mathrm{G},(\mathrm{lead})}(x; x_1) = \frac{M^2}{x_1^2}\,\frac{\Gamma(D/2 - 2)}{16\pi^{D/2 - 1}|x|^{D-4}} = \frac{w^2}{4y}\,\frac{\Gamma(D/2 - 2)}{16\pi^{D/2 - 1}|x|^{D-4}}.$$
2. **Large-$s$ expansion, branch singularity at $s = -1$, and $D = 5$ real-space tail:**
   The UV expansion is $\mathcal{G}(s; x_1) = \frac{1}{s} + \left(-2 + \frac{4}{x_1}\right)\frac{1}{s^2} + \left(4 - \frac{32}{3x_1} + \frac{8}{x_1^2}\right)\frac{1}{s^3} + \left(-8 + \frac{112}{5x_1} - \frac{16}{x_1^2}\right)\frac{1}{s^4} + O(s^{-5})$, recovering bare $1/p^2$ as $T \to T_c^-$ for all $x_1$. As $s = -1 + \delta$ ($\delta \to 0^+$),
   $$\mathcal{G}(-1+\delta;\,x_1) = \frac{\pi(x_1 - 1)}{x_1^2\,\delta^{3/2}} + \frac{\pi}{x_1^2\,\delta^{1/2}} + \left(1 - \frac{4}{3x_1} - \frac{8}{3x_1^2}\right) + \frac{3\pi}{x_1^2}\sqrt{\delta} + O(\delta):$$
   at $x_1 = 1$, the $\delta^{-3/2}$ singularity cancels giving $\sqrt{\delta}\,\mathcal{G} \to \pi$ (`3.138602` at $\delta=10^{-6}$), while for $0 < x_1 < 1$, $\delta^{3/2}\mathcal{G} \to \pi(x_1 - 1)/x_1^2 < 0$ (at $x_1 = 0.5$: `-6.283173` vs $-2\pi = -6.283185$ at $\delta=10^{-6}$). The continuum simple-pole piece has positive unit-mass density $\rho_+(t) = \frac{2-t}{t^2\sqrt{t-1}}\mathbf{1}_{(1,2)}(t)$ ($\int_1^2 \rho_+(t)\,dt = 1$). In $D = 5$ ($M = 1$), inverting all three pieces using $G_5(r; m) = \frac{e^{-mr}(1+mr)}{8\pi^2 r^3}$ and $G_5^{(2)}(r; m) = \frac{e^{-mr}}{16\pi^2 r}$ yields
   $$C_5^{\mathrm{G}}(r; x_1) = \frac{1}{16\pi x_1^2 r} + \left(1 - \frac{1}{x_1^2}\right) G_5(r; \sqrt{2}) + 4\left(\frac{1}{x_1} - \frac{1}{x_1^2}\right)\int_0^1 G_5(r; \sqrt{1+u^2})^{(2)}\,du + \frac{1}{x_1^2}\int_0^1 \frac{2(1-u^2)}{(1+u^2)^2} G_5(r; \sqrt{1+u^2})\,du.$$
   Thus the finite-$M$ exponential correction is **strictly positive at $x_1 = 1$** (`ratio` `+2.291` at $r=0.5$ to `+2.081e-6` at $r=10$), whereas for **$0 < x_1 < 1$ it turns asymptotically negative** at large $r$ due to the $4(1/x_1 - 1/x_1^2) G_5^{(2)}$ dipole term (at $x_1 = 0.5$: `+0.324` at $r=0.5$, `-0.0307` at $r=1.0$, `-9.782e-6` at $r=10$; at $x_1 = 0.3$: `-0.163` at $r=0.5$, `-1.452e-5` at $r=10$).
3. **Discrete $k$-RSB convergence ($x_1 = 1.0$ and $x_1 = 0.5$):** Uniform $k$-RSB sums ($m_j = q_j = x_1 j/k$) with exact gapless shift $r_2 = 4e_1$ converge at $O(1/k)$ to $\mathcal{G}(0.1; x_1)$: at $x_1 = 1.0$, `117.7920` ($k=5$, `-62.60%`) to `305.7802` ($k=160$, `-2.920%`) vs `314.9778`; at $x_1 = 0.5$, `467.0068` ($k=5$, `-62.76%`) to `1217.3856` ($k=160$, `-2.928%`) vs `1254.1106`.

### 3.3. Non-Gaussianity Thresholds ($D = 8, 10, 12, 14$) and 1-Loop Bubble Integrals
Addressing Read (`arXiv:1407.4136v3`, pp. 20–21, after Eq. 3.43), for the rescaled MAS window overlap $\tilde{q}_W = q_W W^{(D-4)/2}$ with bare inter-group propagator $\sim |x|^{-(D-4)}$:
- Quartic vertex $y Q^4$: $\kappa_4^{(y)}(\tilde{q}_W) \sim y W^{8 - D}$ (IR-irrelevant only for $D > 8$).
- Cubic $w^2$ tree-level diagram with 4 external $k=1$ legs and 1 internal line of Temesvári far-IR class $k_i \in \{-1, 0, 1, 2\}$ ($G_{k_i}(p) \sim p^{-2(1+k_i)}$): $\kappa_4^{(w^2,k_i)}(\tilde{q}_W) \sim w^2 W^{8 + 2(1+k_i) - D}$, giving IR-irrelevance thresholds **$D > 8$** ($k_i=-1$), **$D > 10$** ($k_i=0$), **$D > 12$** ($k_i=1$), and **$D > 14$** ($k_i=2$).

For all pairs $(k_1, k_2) \in \{-1, 0, 1, 2\}^2$, the exact $D$-dimensional massless 1-loop bubble integral
$$B_D(p; \alpha_1, \alpha_2) = \frac{|p|^{D-2(\alpha_1+\alpha_2)}}{(4\pi)^{D/2}}\frac{\Gamma(\alpha_1+\alpha_2-D/2)\Gamma(D/2-\alpha_1)\Gamma(D/2-\alpha_2)}{\Gamma(\alpha_1)\Gamma(\alpha_2)\Gamma(D-\alpha_1-\alpha_2)}$$
($\alpha_i = 1 + k_i$) converges in $\max(2\alpha_1, 2\alpha_2) < D < 2(\alpha_1+\alpha_2)$ and is evaluated in 80-dps Arb (checked against $B_3(1;1,1) = 1/8$ and $B_5(1;2,1) = 1/(64\pi)$ to $< 10^{-75}$).

---

## Theorem 4 — Temesvári (`arXiv:1312.7310v2`) Normalization $C_d$, Transcribed Table I Consistency Check, and $d = 6 - \epsilon$ Scaling

1. **Normalization $C_d$:** From Eq. (19b), $12\int_0^\infty p^{d-5}(p^2+1)^{-2}\,dp = 6\Gamma(d/2-2)\Gamma(4-d/2) \equiv C_d$, verified to $< 10^{-70}$ at $d = 6.5, 7.0, 7.5$ in 80-dps Arb/mpmath and via Euler reflection $C_{6-\epsilon} = 3\pi\epsilon/\sin(\pi\epsilon/2)$ to $< 10^{-75}$.
2. **Transcribed Table I algebraic consistency check (not derived from Eqs. (B1)–(B7)):** For the 7 rows of Table I transcribed from the visually inspected page-23 PNG of `arXiv:1312.7310v2`, `scripts/prove_theorem_4.py` checks that $\lim_{p^2\to\infty}[f(p^2) + \sigma^{(a)}(p^2)]|_{d=6} = 0$ on all 7 rows and $f(p^2) + \sigma^{(a)}(p^2) + f^{(l)}(p^2) = 0$ on the 3 singular rows ($\Sigma_L^{xx}, \Sigma_x^{x_1x_1}, \Sigma_1^{xx_1}$). **Scope caveat:** the script does *not* derive $f$, $\sigma^{(a)}$, or $f^{(l)}$ from printed Eqs. (B1)–(B7) (whose `B4` and `B5` expressions are transcribed verbatim from the page-22 PNG as a diagnostic); because Table I lives at $O(x_1)$ in Eq. (B8), the raw large-$q$ $t_1,t_2$ expansion at leading large-mass Eq. (A1) order matches Table I's $p^2$ coefficient only for $\Sigma_R^{xx}$.
3. **Critical exponents at $\hat{g} = \epsilon/2$:** $\eta = -\epsilon/3$, $\nu = \frac{1}{2}(1 + 5\epsilon/6)$, $\beta = 1 + \epsilon/2$, $\gamma = 1 + \epsilon$ satisfy Fisher's law $\gamma = \nu(2-\eta)$, $4\nu/\beta = 2 + 2\epsilon/3$, and hyperscaling $(6-\epsilon)\nu = 2\beta + \gamma$ to $O(\epsilon)$ with residual $0$.

---

## Theorem 5 — Quantitative Statistical Falsifiability, $D = 4$ $T$-Dependence Audit, and Precision Forecast

Every input is read verbatim from PNG-inspected primary PDFs (`data/results_t5.json`, `data/audit_report.json`):
- **$D = 3$:** Billoire et al. (`arXiv:1704.01390v1`, p. 4) report $\zeta = 2.3 \pm 0.3$ ($W/R < 0.75$, $T = 0.698$, $T/T_c = 0.6334$ vs rounded `0.64`, $L \le 24$, $N_I = 10$, $N_O = 1280$, $N_J = 12800$). Comparing with $3 - \theta(0) = 2.62 \pm 0.02$ (`1312.2790v1`, `1003.2569v1`) and $2.623 \pm 0.014$ (`2006.12930v1`, ref. 81) yields $z = -1.0643$ ($p = 0.2872$, $\mathrm{BF}_{10}(\tau=0.5) = 0.781$, $\mathrm{BF}_{10}(\tau=1.0) = 0.484$) and $z = -1.0755$ ($p = 0.2822$): **statistically inconclusive**. Meanwhile the droplet value $\zeta = 3$ sits at $z = -2.3333$ ($p = 0.0196$), and the heuristic Bray–Moore formula $(3-2+\eta)/2 = 0.3050 \pm 0.0018$ (using $\eta = -0.3900(36)$ from ref. 27 of `1312.2790v1`) shows $3.73\sigma$ tension with $\theta(0) = 0.38(2)$ ($p = 1.88 \times 10^{-4}$) and $5.10\sigma$ tension with $\theta(0) = 0.377(14)$ ($p = 3.38 \times 10^{-7}$).
- **$D = 4$:** Weighted-constant fit across all 6 temperatures in NPRT (`arXiv:1312.7325v1`, Table III, visually verified from page 4 PNG: $\alpha = 1.055(19), 1.020(10), 0.996(19), 0.909(31), 0.900(36), 0.896(39)$) yields $\bar{\alpha} = 1.0056 \pm 0.0075$ with $\chi^2/\mathrm{dof} = 35.3011/5$ (exact $p = 1.310 \times 10^{-6}$), quantitatively corroborating NPRT's remark restricting their headline $\alpha = 1.025(9)$ to $T \in [1, 1.5]$. Specifically, high-$3T$ (`1.100, 1.263, 1.400`) yields $1.0220 \pm 0.0080$ ($\chi^2/\mathrm{dof} = 4.929/2$, $p = 0.0850$) while low-$3T$ (`0.540, 0.700, 0.900`) yields $0.9027 \pm 0.0201$ ($\chi^2/\mathrm{dof} = 0.0764/2$, $p = 0.9625$), a $5.50\sigma$ shift ($+0.1192 \pm 0.0217$, $p = 3.71 \times 10^{-8}$). A linear-in-$T$ fit $\alpha(T) = 0.7556 + 0.2105\,T$ (slope $z = 5.760$) reduces $\chi^2/\mathrm{dof}$ to $2.128/4$ ($p = 0.712$; $\Delta\mathrm{AIC} = 31.17$, $\Delta\mathrm{BIC} = 31.38$). Sensitivity check on the tighter-$\xi_{\min}$ Table III rows still rejects constancy ($\chi^2 = 13.43/5$, $p = 0.0197$; linear slope $0.1835$, $z = 3.351$). Because low-$T$ preasymptotic finite-time bias can correlate errors across temperatures, this $\chi^2$ test is an inconsistency diagnostic rather than proof of asymptotic $T$-dependence of $\theta(0)$. Under Read's relation, a future direct AW-metastate measurement in $D = 4$ predicts $\zeta(4) \in [2.966, 2.984]$ ($1\sigma$ from NPRT $1.025(9)$), or $[2.926, 3.143]$ across the full Table III $1\sigma$ union, versus mean-field/droplet $\zeta = 4$.
- **Precision forecast ($D = 3$):** Resolving a gap $|\zeta - (3 - \theta(0))| = 0.32$ at $5\sigma$ (holding $\sigma_\theta = 0.02$ fixed) requires $\sigma_\zeta \le 0.06079$, a $4.935\times$ error reduction (optimistically $\sim 24.35\times$ more inner-disorder samples $N_I \approx 244$, ignoring finite-$W/R$ systematics); resolving $0.10$ at $5\sigma$ or $0.05$ at $3\sigma/5\sigma$ is mathematically impossible without also shrinking $\sigma_\theta < 0.02$.
