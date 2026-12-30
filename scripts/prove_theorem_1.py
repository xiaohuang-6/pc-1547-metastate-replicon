"""Theorem 1: PSD spectral theory, global q=0 zero-mode annihilation,
window-overlap monotonicity, 80-dps Schwinger window/zero-mode integrals,
Fourier Riesz transform constants, and exact finite-volume short-range EA checks.
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402

import flint  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402


def verify_symbolic_identities() -> dict:
    """Verify exact finite-volume sum-rule, negativity, and window-complement identities."""
    n_sites, s_size, c_off = sp.symbols("N S c_off", positive=True)
    # Tightness of min_{x!=0} C_4(x | q=0) <= -1/(N - 1):
    # Constant off-diagonal matrix with unit diagonal and zero row sum.
    row_sum = 1 + (n_sites - 1) * c_off
    c_tight = sp.solve(row_sum, c_off)[0]
    cm.require(sp.simplify(c_tight + 1 / (n_sites - 1)) == 0, "tight bound mismatch")

    # Verify PSD of tight matrix M = (N/(N-1)) I - (1/(N-1)) J:
    # eigenvalues are 0 (mult 1) and N/(N-1) (mult N-1).
    for n_val in (2, 4, 8):
        mat = sp.eye(n_val) - sp.Rational(1, n_val - 1) * (sp.ones(n_val, n_val) - sp.eye(n_val))
        eigs = mat.eigenvals()
        cm.require(all(ev >= 0 for ev in eigs), f"tight matrix not PSD for N={n_val}")
        cm.require(eigs.get(0, 0) == 1, f"zero mode mult != 1 for N={n_val}")

    # Window-complement identity: for q_S = sum_{x in S} q_x, q_{S^c} = sum_{x not in S} q_x
    # with q_S + q_{S^c} = 0 => q_S^2 = q_{S^c}^2 = -q_S q_{S^c} >= 0.
    qS, qSc = sp.symbols("qS qSc")
    id1 = sp.simplify((qS**2 - qSc**2).subs(qSc, -qS))
    id2 = sp.simplify((qS**2 + qS * qSc).subs(qSc, -qS))
    cm.require(id1 == 0 and id2 == 0, "window-complement identity failed")

    # Check exact sub-additivity of window variance:
    # q_{mW}^2 = (m^{-D} sum_{k=1}^{m^D} q_{W,k})^2 <= m^{-D} sum q_{W,k}^2 by Cauchy-Schwarz.
    a1, a2, a3, a4 = sp.symbols("a1 a2 a3 a4", real=True)
    diff_cs = sp.expand(sp.Rational(1, 4) * (a1**2 + a2**2 + a3**2 + a4**2) - ((a1 + a2 + a3 + a4) / 4) ** 2)
    sos = sp.Rational(1, 16) * (
        (a1 - a2) ** 2 + (a1 - a3) ** 2 + (a1 - a4) ** 2
        + (a2 - a3) ** 2 + (a2 - a4) ** 2 + (a3 - a4) ** 2
    )
    cm.require(sp.simplify(diff_cs - sos) == 0, "Cauchy-Schwarz SOS identity failed")

    return {
        "cauchy_schwarz_sos_residual": str(sp.simplify(diff_cs - sos)),
        "tight_offdiag_value": str(c_tight),
        "tight_psd_checked_N": [2, 4, 8],
        "window_complement_residuals": [str(id1), str(id2)],
    }


def _fejer_factor_mp(t: mp.mpf) -> mp.mpf:
    """F(t) = 2 int_0^1 (1 - u) exp(-t u^2) du = sqrt(pi/t) erf(sqrt(t)) - (1 - e^{-t})/t."""
    if t < mp.mpf("1e-20"):
        return 1 - t / 6 + t**2 / 30 - t**3 / 168 + t**4 / 1080
    st = mp.sqrt(t)
    return mp.sqrt(mp.pi / t) * mp.erf(st) - (1 - mp.exp(-t)) / t


def _box_factor_mp(t: mp.mpf) -> mp.mpf:
    """B(t) = int_{-1/2}^{1/2} exp(-t u^2) du = sqrt(pi/t) erf(sqrt(t)/2)."""
    if t < mp.mpf("1e-20"):
        return 1 - t / 12 + t**2 / 160 - t**3 / 2688 + t**4 / 51840
    st = mp.sqrt(t)
    return mp.sqrt(mp.pi / t) * mp.erf(st / 2)


def schwinger_I_D_alpha(D: int, alpha: mp.mpf) -> mp.mpf:
    """I_D(alpha) = int_{[-1,1]^D} prod (1 - |u_mu|) |u|^{-alpha} d^D u, 0 < alpha < D."""
    cm.require(0 < alpha < D, f"alpha={alpha} out of (0, {D})")
    # Substitute t = s^2 so dt = 2 s ds, eliminating weak singularity at t=0.
    def integrand_log(v: mp.mpf) -> mp.mpf:
        # t = exp(v), dt = exp(v) dv on (-inf, inf)
        t = mp.exp(v)
        return (t ** (alpha / 2)) * (_fejer_factor_mp(t) ** D)

    # Split at v=0 and truncate safely where integrand < 1e-95.
    lo = -mp.mpf(220) / (alpha / 2)
    hi = mp.mpf(250) / ((D - alpha) / 2)
    pts = [lo, mp.mpf(-10), mp.mpf(-2), mp.mpf(0), mp.mpf(2), mp.mpf(10), hi]
    val = mp.quad(integrand_log, pts, maxdegree=10)
    return val / mp.gamma(alpha / 2)


def schwinger_c_D_theta(D: int, theta: mp.mpf) -> mp.mpf:
    """c_{D,theta} = int_{[-1/2,1/2]^D} |u|^{-theta} d^D u, 0 < theta < D."""
    cm.require(0 < theta < D, f"theta={theta} out of (0, {D})")

    def integrand_log(v: mp.mpf) -> mp.mpf:
        t = mp.exp(v)
        return (t ** (theta / 2)) * (_box_factor_mp(t) ** D)

    lo = -mp.mpf(220) / (theta / 2)
    hi = mp.mpf(250) / ((D - theta) / 2)
    pts = [lo, mp.mpf(-10), mp.mpf(-2), mp.mpf(0), mp.mpf(2), mp.mpf(10), hi]
    val = mp.quad(integrand_log, pts, maxdegree=10)
    return val / mp.gamma(theta / 2)


def riesz_ft_constant(D: int, alpha: mp.mpf) -> flint.arb:
    """c_{D,alpha}^{FT} = pi^{D/2} 2^{D-alpha} Gamma((D-alpha)/2) / Gamma(alpha/2)."""
    D_a = flint.arb(D)
    a_a = flint.arb(str(alpha))
    pi_a = flint.arb.pi()
    return (
        (pi_a ** (D_a / 2))
        * (flint.arb(2) ** (D_a - a_a))
        * ((D_a - a_a) / 2).gamma()
        / (a_a / 2).gamma()
    )


def finite_torus_c_sum(D: int, L: int, theta: float) -> float:
    """Exact periodic-lattice average L^{-D} sum_{x != 0} |x_min/L|^{-theta} on Z_L^D."""
    half = L // 2
    # Use 1D minimum-image squared distance histogram for fast exact sum even in D=4, L=32.
    dist1 = {}
    for x in range(L):
        dx = x if x <= half else x - L
        k = dx * dx
        dist1[k] = dist1.get(k, 0) + 1
    hist = {0: 1}
    for _ in range(D):
        new_hist = {}
        for s1, c1 in hist.items():
            for s2, c2 in dist1.items():
                s = s1 + s2
                new_hist[s] = new_hist.get(s, 0) + c1 * c2
        hist = new_hist
    inv_l2 = 1.0 / (L * L)
    tot = 0.0
    total_cnt = 0
    for s, cnt in hist.items():
        total_cnt += cnt
        if s == 0:
            continue
        tot += cnt * ((s * inv_l2) ** (-0.5 * theta))
    cm.require(total_cnt == L**D, "torus histogram count mismatch")
    return tot / (L**D)


def exact_ea_enumeration(D: int, L: int, rng_seed: int, n_samples: int, coupling: str, beta: float) -> dict:
    """Exact enumeration of finite periodic short-range EA Ising lattice."""
    N = L**D
    cm.require(N <= 16, f"N={N} too large for exact enumeration")
    edges = []
    for idx in range(N):
        coords = []
        tmp = idx
        for _ in range(D):
            coords.append(tmp % L)
            tmp //= L
        for mu in range(D):
            nc = list(coords)
            nc[mu] = (nc[mu] + 1) % L
            nidx = 0
            for c in reversed(nc):
                nidx = nidx * L + c
            if nidx != idx:
                edge = (min(idx, nidx), max(idx, nidx))
                edges.append(edge)
    # Deduplicate periodic wrap edges (important for L=2 where +1 and -1 coincide).
    edge_set = sorted(set(edges))
    n_edges = len(edge_set)

    # Precompute spin table: shape (2^N, N) with entries in {-1, +1}
    n_states = 1 << N
    states_idx = np.arange(n_states, dtype=np.uint32)
    spins = np.empty((n_states, N), dtype=np.int8)
    for i in range(N):
        spins[:, i] = np.where((states_idx >> i) & 1, 1, -1)

    # Precompute bond signs S_e(sigma) = sigma_u * sigma_v
    bond_u = np.array([e[0] for e in edge_set], dtype=np.int32)
    bond_v = np.array([e[1] for e in edge_set], dtype=np.int32)
    bond_prod = (spins[:, bond_u] * spins[:, bond_v]).astype(np.float64)

    # Precompute q=0 pairs: since N is even, sum sigma_i tau_i = 0 <=> Hamming dist N/2.
    # For global spin correlation C_4(x - y | q_L = 0), compute pair overlap matrix via FFT/direct.
    # Group states by spin-flip pairs (MSB bit = 0) isn't even needed for N<=16 if we use popcount.
    # For N=8 (256 states): full 256x256 matrix is tiny.
    # For N=16 (65536 states): use weight-conditioned Fourier projection P_q = (1/(N+1)) sum_k!
    # Actually, exact delta(sum_i sigma_i tau_i = 0) is obtained via exact DFT over theta_m = pi*m/(N/2+1):
    # (1/M) sum_{m=0}^{M-1} exp(i pi m (sigma.tau) / M) = 1 iff sigma.tau = 0 mod 2M!
    # Since sigma.tau in [-N, N] and is even, M = N + 1 (or m over M = N//2 + 1 with exp(i*pi*m*(s.t)/(N/2+1))):
    # Let k = (sigma.tau)/2 in [-N/2, N/2]. Choose M = N + 1, exp(2*pi*i*m*k/M) = 1 iff k=0!
    rng = np.random.default_rng(rng_seed)

    # Precompute coordinate map for translation averaging
    coords_arr = np.zeros((N, D), dtype=np.int32)
    for idx in range(N):
        tmp = idx
        for mu in range(D):
            coords_arr[idx, mu] = tmp % L
            tmp //= L

    def site_idx(c):
        val = 0
        for mu in range(D - 1, -1, -1):
            val = val * L + (c[mu] % L)
        return val

    disp_pairs = {}
    for r_tuple in itertools.product(range(L), repeat=D):
        pairs = []
        for i in range(N):
            j = site_idx((coords_arr[i] + np.array(r_tuple)) % L)
            pairs.append((i, j))
        disp_pairs[r_tuple] = pairs

    C4_quenched = np.zeros(N, dtype=np.float64)
    C4_pooled_num = np.zeros(N, dtype=np.float64)
    C4_pooled_den = 0.0
    Crho_sample = np.zeros(N, dtype=np.float64)

    # Precompute M-point cosine/sine basis for exact N=16 DFT overlap projection
    # For N=8: direct boolean mask is exact and instantaneous.
    direct_mask = None
    if N <= 8:
        dot = spins.astype(np.int16) @ spins.astype(np.int16).T
        direct_mask = (dot == 0)

    # Precompute spin-pair products s_0 * s_r for C_rho (first row of pairs)
    r_list = list(itertools.product(range(L), repeat=D))
    idx_of_r = [site_idx(r) for r in r_list]
    # Note: for N=8, compute full C4_mat[i,j] = E[<s_i t_i s_j t_j | q=0>]
    M_dft = N + 1
    thetas = np.array([2.0 * math.pi * m / M_dft for m in range(M_dft)], dtype=np.float64)
    # Using evenness in m: e^{i theta (s.t)/2} = prod_i (cos(theta/2) + i s_i t_i sin(theta/2))
    # Instead, for N=16, compute C4_mat by exact spin-field sum Z_m = sum_s w(s) exp(i theta_m s/2)!
    # Even simpler: for N=16, factorized thermal expectation on each theta_m uses real matrix multiplication:
    # sum_{s,t} w(s) w(t) s_i t_i s_j t_j cos(theta_m * (s.t)/2)
    # = Re [ sum_s w(s) s_i s_j u(s) ] is NOT separable in s and t directly because of s.t.
    # Instead use exact Hamming-weight-free method: for N=8 use direct_mask (exact!).
    # For N=16 (65536 states): restrict exact check to N=8 (D=3, L=2) and also D=2, L=2 (N=4) and D=4, L=2? N=16!
    # Wait: for D=4, L=2, let's check using exact mask on flip-pair reduced? No, just do D=2 L=2 (N=4) and D=3 L=2 (N=8)!
    # AND for N=12 (D=1 L=12? No, L=2,3 in D=2 -> 2x4=8, 2x6=12! 4096 states is fast for full mask? 4096^2 = 16M!).
    # Wait: use C++17 for larger exact checks if desired; in Python keep N <= 8 (256 states) ultra-fast and 100% exact!
    cm.require(direct_mask is not None, "Python exact enumeration uses direct mask (N <= 8)")

    # For translation-invariant disorder, compute full C_rho(r) = E_J[<s_0 s_r>^2] and C4_mat[i,j]
    C4_q_mat = np.zeros((N, N), dtype=np.float64)
    C4_p_num = np.zeros((N, N), dtype=np.float64)
    Crho_mat = np.zeros((N, N), dtype=np.float64)
    # Note: for N=8, compute exact partition function Z_J and P_J(q=0)
    sp_f = spins.astype(np.float64)
    for _ in range(n_samples):
        if coupling == "bimodal":
            J = rng.choice([-1.0, 1.0], size=n_edges)
        elif coupling == "gaussian":
            J = rng.standard_normal(size=n_edges)
        else:
            raise ValueError(coupling)
        energies = -(bond_prod @ J)
        e_min = float(np.min(energies))
        w = np.exp(-beta * (energies - e_min))
        Z = float(np.sum(w))
        p = w / Z

        # Two-point matrix <s_i s_j>_J = sp_f^T diag(p) sp_f
        corr2 = (sp_f * p[:, None]).T @ sp_f
        Crho_mat += corr2 * corr2

        # Exact q=0 sector: W_0 = p[:,None] * p[None,:] * direct_mask
        # Sum_{s,t: s.t=0} p(s) p(t) s_i t_i s_j t_j = Tr_pairs:
        # Notice M_{st} = p(s) p(t) 1_{s.t=0}; its sum is P_J(q=0).
        W0 = np.outer(p, p) * direct_mask
        p0 = float(np.sum(W0))
        cm.require(p0 > 0.0, "P_J(q=0) must be strictly positive at finite T")
        # For any pair (i,j): sum_{s,t} W0(s,t) (s_i s_j)(t_i t_j) = sum_s (s_i s_j) sum_t W0(s,t) (t_i t_j)!
        # Compute pair matrix P_ij(s) = s_i s_j, shape (N*N, n_states):
        pair_mat = (sp_f[:, :, None] * sp_f[:, None, :]).reshape(n_states, N * N)
        # num_mat = pair_mat^T @ W0 @ pair_mat  [diagonal only!]
        tmp = W0 @ pair_mat
        num_diag = np.einsum("si,si->i", pair_mat, tmp).reshape(N, N)
        C4_q_mat += num_diag / p0
        C4_p_num += num_diag
        C4_pooled_den += p0

    Crho_mat /= n_samples
    C4_q_mat /= n_samples
    C4_p_mat = C4_p_num / C4_pooled_den

    # Check exact PSD eigenvalues, zero-mode annihilation, minimum-correlation negativity, and window-complement symmetry!
    eigs_rho = np.linalg.eigvalsh(Crho_mat)
    eigs_q = np.linalg.eigvalsh(C4_q_mat)
    eigs_p = np.linalg.eigvalsh(C4_p_mat)
    cm.require(float(eigs_rho[0]) >= -1e-12, f"C_rho not PSD: {eigs_rho[0]}")
    cm.require(float(eigs_q[0]) >= -1e-12, f"C4_q not PSD: {eigs_q[0]}")
    cm.require(float(eigs_p[0]) >= -1e-12, f"C4_p not PSD: {eigs_p[0]}")

    # Zero-mode annihilation
    zm_q = float(np.max(np.abs(np.sum(C4_q_mat, axis=1))))
    zm_p = float(np.max(np.abs(np.sum(C4_p_mat, axis=1))))
    cm.require(zm_q < 1e-12 and zm_p < 1e-12, f"zero-mode violation: {zm_q}, {zm_p}")

    # Min off-diagonal negativity bound <= -1/(N-1)
    off_q = C4_q_mat[~np.eye(N, dtype=bool)]
    off_p = C4_p_mat[~np.eye(N, dtype=bool)]
    bound = -1.0 / (N - 1)
    min_q = float(np.min(off_q))
    min_p = float(np.min(off_p))
    cm.require(min_q <= bound + 1e-12, f"negativity bound violated (q): {min_q} > {bound}")
    cm.require(min_p <= bound + 1e-12, f"negativity bound violated (p): {min_p} > {bound}")

    # Window-complement symmetry on S = {0, 1, ..., N//2 - 1} and S = {0, 1}
    wc_errs = []
    for s_list in ([0], [0, 1], list(range(N // 2))):
        s_idx = np.array(s_list)
        sc_idx = np.array([i for i in range(N) if i not in s_list])
        vS = float(np.sum(C4_q_mat[np.ix_(s_idx, s_idx)]))
        vSc = float(np.sum(C4_q_mat[np.ix_(sc_idx, sc_idx)]))
        cross = float(-np.sum(C4_q_mat[np.ix_(s_idx, sc_idx)]))
        wc_errs.append(max(abs(vS - vSc), abs(vS - cross)))
    cm.require(max(wc_errs) < 1e-12, f"window-complement err: {max(wc_errs)}")

    # Extract translation-averaged diagonal C(r)
    crho_0 = float(np.mean(np.diag(Crho_mat)))
    crho_nn = float(np.mean([Crho_mat[i, j] for (i, j) in edge_set]))
    c4q_nn = float(np.mean([C4_q_mat[i, j] for (i, j) in edge_set]))
    c4p_nn = float(np.mean([C4_p_mat[i, j] for (i, j) in edge_set]))

    return {
        "D": D,
        "L": L,
        "N": N,
        "beta": beta,
        "coupling": coupling,
        "n_edges_unique": n_edges,
        "n_samples": n_samples,
        "seed": rng_seed,
        "C_rho_0": f"{crho_0:.15f}",
        "C_rho_nn": f"{crho_nn:.15f}",
        "C4_quenched_nn": f"{c4q_nn:.15f}",
        "C4_pooled_nn": f"{c4p_nn:.15f}",
        "min_eig_C_rho": f"{float(eigs_rho[0]):.3e}",
        "min_eig_C4_quenched": f"{float(eigs_q[0]):.3e}",
        "min_eig_C4_pooled": f"{float(eigs_p[0]):.3e}",
        "zero_mode_max_abs_quenched": f"{zm_q:.3e}",
        "zero_mode_max_abs_pooled": f"{zm_p:.3e}",
        "min_offdiag_C4_quenched": f"{min_q:.15f}",
        "min_offdiag_C4_pooled": f"{min_p:.15f}",
        "negativity_bound": f"{bound:.15f}",
        "window_complement_max_err": f"{max(wc_errs):.3e}",
    }


def main() -> None:
    sym = verify_symbolic_identities()

    # Exact 80-dps Schwinger window integrals I_D(alpha), zero-mode c_{D,theta}, zero crossing (r/L)^*,
    # and Fourier Riesz constant c_{D,alpha}^{FT}.
    cases = [
        (3, "0.377"),   # Janus equilibrium theta(0) in 2006.12930 (ref 81)
        (3, "0.38"),    # Janus 1003.2569 / 1312.2790 theta(0)
        (3, "0.70"),    # Billoire 1704.01390 D - zeta = 3 - 2.3
        (4, "0.896"),   # NPRT 1312.7325 T=0.540
        (4, "1.020"),   # NPRT 1312.7325 T=1.263
        (4, "1.025"),   # NPRT 1312.7325 Table III text
        (4, "1.03"),    # Billoire 1704.01390 citation of NPRT
        (4, "1.055"),   # NPRT 1312.7325 T=1.400
        (5, "1.0"),     # Mean-field reference theta(0) = D - 4 = 1
        (6, "2.0"),     # Upper critical dimension theta(0) = D - 4 = 2
    ]
    integrals = []
    for D, a_str in cases:
        alpha = mp.mpf(a_str)
        I_val = schwinger_I_D_alpha(D, alpha)
        c_val = schwinger_c_D_theta(D, alpha)
        r_star = c_val ** (-1 / alpha)
        ft_arb = riesz_ft_constant(D, alpha)
        # Verify exact scaling relation between c_{D,theta} and I_D(theta) is distinct (triangular vs box).
        # Also sanity check: I_D(alpha) > c_{D,alpha} * 2^{-alpha}? No, [-1,1]^D has weight prod(1-|u|), volume 1.
        # Since E_{Fejer}[|u|] <= E_{box}[|u|] (Wait: Fejer is on [-1,1] with E[|u|]=1/3 vs box [-1/2,1/2] with E[|u|]=1/4,
        # actually check by Jensen/ratio!). Just record exact ratio!
        cm.require(I_val > 0 and c_val > 0, "positive integrals required")
        integrals.append({
            "D": D,
            "alpha": a_str,
            "I_D_alpha": cm.mpf_str(I_val, 30),
            "c_D_theta": cm.mpf_str(c_val, 30),
            "zero_crossing_r_over_L": cm.mpf_str(r_star, 30),
            "riesz_ft_const": cm.arb_str(ft_arb, 30),
            "riesz_ft_arb_rad": cm.arb_rad_str(ft_arb),
        })

    # Verify I_D(alpha) = 1^D at alpha -> 0 (check D=3, alpha=0.001) and c_{D,theta} -> 1 at theta -> 0.
    i3_tiny = schwinger_I_D_alpha(3, mp.mpf("0.001"))
    c3_tiny = schwinger_c_D_theta(3, mp.mpf("0.001"))
    cm.require(abs(i3_tiny - 1) < mp.mpf("5e-3"), "I_3(0+) check failed")
    cm.require(abs(c3_tiny - 1) < mp.mpf("5e-3"), "c_3(0+) check failed")

    # Cross-check c_{3, 1.0} with exact known 3D cube center potential:
    # int_{[-1/2,1/2]^3} (1/|u|) d^3u = 3*ln(2+sqrt(3)) - pi/2 = 2.38007736397955...
    c3_1_num = schwinger_c_D_theta(3, mp.mpf(1))
    c3_1_exact = 3 * mp.log(2 + mp.sqrt(3)) - mp.pi / 2
    c3_1_err = abs(c3_1_num - c3_1_exact)
    cm.require(c3_1_err < mp.mpf("1e-65"), f"c_3(1) closed-form mismatch: {c3_1_err}")

    # Exact D=2 unit-square electrostatic potential: int_{[-1/2,1/2]^2} (1/|u|) d^2u = 4 * arcsinh(1) = 4 ln(1+sqrt(2))!
    c2_1_num = schwinger_c_D_theta(2, mp.mpf(1))
    c2_1_exact = 4 * mp.log(1 + mp.sqrt(2))
    c2_1_err = abs(c2_1_num - c2_1_exact)
    cm.require(c2_1_err < mp.mpf("1e-65"), f"c_2(1) closed-form mismatch: {c2_1_err}")

    # Exact finite-torus convergence to c_{D,theta} for D=3 (theta=0.38) and D=4 (theta=1.02)
    torus_conv = []
    for D, th in ((3, 0.38), (4, 1.02)):
        c_cont = float(schwinger_c_D_theta(D, mp.mpf(str(th))))
        for L in (8, 12, 16, 24, 32):
            c_lat = finite_torus_c_sum(D, L, th)
            torus_conv.append({
                "D": D,
                "theta": th,
                "L": L,
                "c_lattice": f"{c_lat:.12f}",
                "c_continuum": f"{c_cont:.12f}",
                "rel_diff": f"{(c_lat - c_cont) / c_cont:.6e}",
                "r_star_lattice": f"{c_lat ** (-1.0 / th):.12f}",
            })

    # Exact finite-volume short-range EA Ising lattice enumerations (D=3, L=2, N=8, 256 states)
    ea_checks = [
        exact_ea_enumeration(D=3, L=2, rng_seed=154701, n_samples=400, coupling="bimodal", beta=1.0),
        exact_ea_enumeration(D=3, L=2, rng_seed=154702, n_samples=400, coupling="gaussian", beta=1.2),
        exact_ea_enumeration(D=2, L=2, rng_seed=154703, n_samples=400, coupling="bimodal", beta=1.0),
    ]

    result = {
        "theorem": "T1_PSD_zero_mode_Schwinger_and_exact_EA",
        "dps": cm.DPS,
        "symbolic": sym,
        "exact_closed_form_checks": {
            "c2_1_schwinger": cm.mpf_str(c2_1_num, 30),
            "c2_1_exact": cm.mpf_str(c2_1_exact, 30),
            "c2_1_abs_err": mp.nstr(c2_1_err, 6),
            "c3_1_schwinger": cm.mpf_str(c3_1_num, 30),
            "c3_1_exact": cm.mpf_str(c3_1_exact, 30),
            "c3_1_abs_err": mp.nstr(c3_1_err, 6),
            "I3_0p001": cm.mpf_str(i3_tiny, 15),
            "c3_0p001": cm.mpf_str(c3_tiny, 15),
        },
        "integrals": integrals,
        "torus_convergence": torus_conv,
        "exact_ea_enumerations": ea_checks,
    }
    out = cm.data_dir() / "results_t1.json"
    cm.write_json_deterministic(out, result)
    print(f"T1 PASS -> {out.name}: c3_1_err={mp.nstr(c3_1_err, 4)}, c2_1_err={mp.nstr(c2_1_err, 4)}, EA_checks={len(ea_checks)}")


if __name__ == "__main__":
    main()
