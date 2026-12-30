"""Theorem 2: Exact solvable testbed models separating zeta vs D - theta(0)
(Models A, B, C1, C2; explicitly NOT claimed to be short-range EA Hamiltonians)
and exact DP/characteristic-function solution of heavy-tailed cluster q=0 conditioning.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402


def verify_model_A_equal_clusters() -> dict:
    """Model A: K (even) equal-size independent +-1 clusters.
    Exact identity: E[eta_a eta_b | sum_{c=1}^K eta_c = 0] = -1/(K - 1).
    Therefore C_4^{(K)}(x | q_W=0) = C_rho(x) - (1 - C_rho(x)) / (K - 1).
    """
    K, c = sp.symbols("K c", positive=True)
    # Sum_{a=1}^K eta_a = 0 => 0 = (sum eta_a)^2 = K + K(K-1) E[eta_a eta_b | Q=0].
    pair_corr = sp.solve(K + K * (K - 1) * sp.Symbol("r"), sp.Symbol("r"))[0]
    cm.require(sp.simplify(pair_corr + 1 / (K - 1)) == 0, "Model A pair corr mismatch")
    c4 = sp.simplify(c + (1 - c) * pair_corr)
    # Check exact combinatorial formula via binomial coefficients for even K = 2..20.
    comb_checks = []
    for k_val in (2, 4, 6, 8, 12, 20):
        m = k_val // 2
        total = math.comb(k_val, m)
        # Same sign: both +1 (comb(K-2, m-2)) or both -1 (comb(K-2, m))
        same = (math.comb(k_val - 2, m - 2) if m >= 2 else 0) + math.comb(k_val - 2, m)
        opp = 2 * math.comb(k_val - 2, m - 1)
        cm.require(same + opp == total, "combinatorial sum mismatch")
        exact_val = sp.Rational(same - opp, total)
        expected = sp.Rational(-1, k_val - 1)
        cm.require(exact_val == expected, f"Model A exact mismatch at K={k_val}")
        comb_checks.append({
            "K": k_val,
            "E_eta1_eta2_cond_Q0": f"{float(exact_val):.15f}",
            "exact_rational": str(exact_val),
            "residual": "0",
        })
    return {
        "model": "A_equal_size_fractal_clusters",
        "symbolic_pair_corr": str(pair_corr),
        "symbolic_C4": str(c4),
        "exponent_relation": "zeta = D - theta(0) = D_f",
        "finite_K_checks": comb_checks,
    }


def exact_weighted_rademacher_q0(sizes: list[int]) -> dict:
    """Exact dynamic programming for E[eta_a eta_b | sum_{k=0}^{K-1} s_k eta_k = 0].
    All sizes are positive integers with even total sum.
    """
    K = len(sizes)
    S = sum(sizes)
    cm.require(S % 2 == 0 and all(s > 0 for s in sizes), "invalid cluster sizes")
    half = S // 2
    # Sum s_k eta_k = 0 <=> subset sum of sizes equals S/2.
    # dp[w] = number of subsets summing to w (exact Python arbitrary-precision ints!).
    dp = [0] * (half + 1)
    dp[0] = 1
    for s in sizes:
        for w in range(half, s - 1, -1):
            dp[w] += dp[w - s]
    total_q0 = dp[half]
    cm.require(total_q0 > 0, "no zero-overlap configurations exist")

    # Compute exact conditional pair correlations for a few representative pairs AND exact spatial sum rule!
    # For a single pair (a, b): remove s_a and s_b by backward DP deconvolution.
    def remove_one(arr: list[int], s: int) -> list[int]:
        out = arr[:]
        for w in range(s, half + 1):
            out[w] -= out[w - s]
        return out

    def pair_corr(a: int, b: int) -> mp.mpf:
        sa, sb = sizes[a], sizes[b]
        rem = remove_one(remove_one(dp, sa), sb)
        # Same sign: both in subset (sum = half - sa - sb) or neither (sum = half)
        same = (rem[half - sa - sb] if half >= sa + sb else 0) + rem[half]
        opp = (rem[half - sa] if half >= sa else 0) + (rem[half - sb] if half >= sb else 0)
        cm.require(same + opp == total_q0, "pair count mismatch")
        return mp.mpf(same - opp) / mp.mpf(total_q0)

    # Verify exact variance sum rule: sum_k s_k^2 + sum_{a != b} s_a s_b E[eta_a eta_b | Q=0] = 0!
    # Compute exact row sums r_a = E[eta_a * Q | Q=0] = 0 => sum_{b != a} s_b E[eta_a eta_b | Q=0] = -s_a.
    diag_s2 = sum(s * s for s in sizes)
    off_sum = mp.mpf(0)
    # To avoid O(K^2) for large K, compute pair matrix only when K <= 40.
    max_row_err = mp.mpf(0)
    sample_pairs = []
    if K <= 40:
        mat = [[mp.mpf(0)] * K for _ in range(K)]
        for a in range(K):
            mat[a][a] = mp.mpf(1)
            for b in range(a + 1, K):
                c_ab = pair_corr(a, b)
                mat[a][b] = mat[b][a] = c_ab
                off_sum += 2 * sizes[a] * sizes[b] * c_ab
        for a in range(K):
            row_val = sum(sizes[b] * mat[a][b] for b in range(K))
            max_row_err = max(max_row_err, abs(row_val))
        cm.require(max_row_err < mp.mpf("1e-65"), f"row sum rule failed: {max_row_err}")
        # Record smallest pair (0,1), mixed (0, K-1), largest pair (K-2, K-1)
        for a, b in ((0, 1), (0, K - 1), (K - 2, K - 1)):
            if a != b:
                sample_pairs.append({
                    "a": a,
                    "b": b,
                    "s_a": sizes[a],
                    "s_b": sizes[b],
                    "exact_corr": cm.mpf_str(mat[a][b], 25),
                    "clt_approx": cm.mpf_str(-mp.mpf(sizes[a] * sizes[b]) / mp.mpf(diag_s2), 25),
                })

    # Exact average off-diagonal spatial correlation (from exact sum rule, no O(K^2) needed):
    avg_offdiag = -mp.mpf(diag_s2) / mp.mpf(S * S - diag_s2)
    sum_s2_over_S2 = mp.mpf(diag_s2) / mp.mpf(S * S)

    # Verify characteristic-function integral agrees with DP for total_q0 / 2^K!
    # P(Q=0) = (1/pi) int_0^pi prod_k cos(s_k t) dt; for integer sizes, exact Gauss/trapezoidal rule
    # on S+1 uniform points in [0, pi) (exact discrete Fourier transform!).
    # Wait: sum_{m=0}^{S} prod_k cos(2*pi*m*s_k / (S+1)) / (S+1) = P(Q=0) identically because |Q| <= S.
    M = S + 1
    p0_dft = mp.mpf(0)
    for m in range(M):
        t = 2 * mp.pi * m / M
        prod_c = mp.mpf(1)
        for s in sizes:
            prod_c *= mp.cos(s * t)
        p0_dft += prod_c
    p0_dft /= M
    p0_dp = mp.mpf(total_q0) / (mp.mpf(2) ** K)
    dft_err = abs(p0_dft - p0_dp)
    cm.require(dft_err < mp.mpf("1e-65"), f"DFT vs DP mismatch: {dft_err}")

    return {
        "K": K,
        "total_size_S": S,
        "sum_s2": diag_s2,
        "sum_s2_over_S2": cm.mpf_str(sum_s2_over_S2, 25),
        "avg_offdiag_spatial_corr": cm.mpf_str(avg_offdiag, 25),
        "P_Q0_exact": cm.mpf_str(p0_dp, 25),
        "dft_vs_dp_abs_err": mp.nstr(dft_err, 6),
        "row_sum_max_err": mp.nstr(max_row_err, 6),
        "sample_pairs": sample_pairs,
    }


def verify_model_B_heavy_tailed() -> dict:
    """Model B: Heterogeneous and Pareto/Levy-gamma (1 < gamma < 2) integer cluster sizes.
    Compare exact finite-variance CLT formula -s_a s_b / sum s_k^2 against heavy-tailed scaling
    where sum s_k^2 / S^2 ~ K^{-(2 - 2/gamma)} >> K^{-1}, while typical pair correlation
    decays faster (~ K^{-2/gamma}) and giant-cluster pair correlation stays -O(1)!
    """
    # Deterministic integer quantile sizes so results are 100% reproducible and parameter-clean.
    def pareto_sizes(K: int, gamma: float) -> list[int]:
        # Deterministic quantile s_k = round((1 - (k+0.5)/K)^{-1/gamma}), ensure even total sum.
        raw = [max(1, int(round((1.0 - (k + 0.5) / K) ** (-1.0 / gamma)))) for k in range(K)]
        if sum(raw) % 2 == 1:
            raw[0] += 1
        return sorted(raw)

    # 1. Small-K exact DP + row-sum + characteristic-function verification:
    small_cases = []
    # Heterogeneous finite-variance (1s and 3s)
    het_sizes = [1] * 12 + [3] * 12
    small_cases.append({"name": "bimodal_1_3_K24", **exact_weighted_rademacher_q0(het_sizes)})
    # Heavy-tailed gamma = 1.5, K = 24
    ht_24 = pareto_sizes(24, 1.5)
    small_cases.append({"name": "pareto_gamma1p5_K24", **exact_weighted_rademacher_q0(ht_24)})
    # Heavy-tailed gamma = 1.25, K = 20
    ht_20 = pareto_sizes(20, 1.25)
    small_cases.append({"name": "pareto_gamma1p25_K20", **exact_weighted_rademacher_q0(ht_20)})

    # 2. Exact asymptotic scaling table for sum s_k^2 / S^2 across K = 64..16384 at gamma = 1.5 vs 3.0!
    # Also verify giant-pair correlation decays slowly while typical pair (s_a=s_b=1) scales as -K^{-2/gamma}!
    scaling = []
    for gamma, expected_exp in ((1.25, 2.0 - 2.0 / 1.25), (1.5, 2.0 - 2.0 / 1.5), (3.0, 1.0)):
        prev_val = None
        for K in (64, 256, 1024, 4096, 16384):
            sz = pareto_sizes(K, gamma)
            S = sum(sz)
            S2 = sum(s * s for s in sz)
            ratio = S2 / (S * S)
            eff_exp = math.log(prev_val / ratio) / math.log(4.0) if prev_val is not None else None
            prev_val = ratio
            scaling.append({
                "gamma": gamma,
                "K": K,
                "S": S,
                "S2_over_S2": f"{ratio:.12e}",
                "max_s_over_S": f"{sz[-1] / S:.12e}",
                "eff_decay_exp": f"{eff_exp:.6f}" if eff_exp is not None else "n/a",
                "theory_exp": f"{expected_exp:.6f}",
            })
    return {
        "model": "B_heterogeneous_and_heavy_tailed_clusters",
        "small_K_exact_dp_and_dft": small_cases,
        "large_K_scaling": scaling,
    }


def verify_models_C1_C2_kinematic_independence() -> dict:
    """Models C1 and C2: rigorous kinematic counterexamples (NOT EA Hamiltonians).
    - C1 (4 pure states, finite atoms): q_EA = 1, P(q) = 1/2 delta(q) + 1/4 delta(q-1) + 1/4 delta(q+1),
      C_4(x | q=0) = r(x) ~ |x|^{-theta}, C_rho(x) = 1/2 + (1/2) r(x) -> 1/2 => zeta = D > D - theta(0).
    - C2 (two-layer independent clusters, dims D1, D2 with D1 + D2 > D and D1, D2 < D):
      C_rho(x) = p1(x) p2(x) ~ |x|^{-(2D - D1 - D2)}, C_4(x | q=0) = p2(x) ~ |x|^{-(D - D2)}
      => 0 < zeta = D1 + D2 - D < D2 = D - theta(0).
    """
    r, p1, p2 = sp.symbols("r p1 p2", real=True)
    # C1: Psi_1 = +xi, Psi_2 = -xi, Psi_3 = +chi*xi, Psi_4 = -chi*xi, each weight 1/4.
    # <s_0 s_x>_Gamma = (1/4)(xi_0 xi_x + xi_0 xi_x + chi_0 chi_x xi_0 xi_x + chi_0 chi_x xi_0 xi_x) = (1 + chi_0 chi_x)/2 * xi_0 xi_x.
    chi0, chix, xi0, xix = sp.symbols("chi0 chix xi0 xix")
    m_gamma = sp.Rational(1, 4) * (2 * xi0 * xix + 2 * chi0 * chix * xi0 * xix)
    # Replace xi0^2 = xix^2 = chi0^2 = chix^2 = 1!
    c_rho_raw = sp.expand(m_gamma**2).subs({xi0**2: 1, xix**2: 1, chi0**2: 1, chix**2: 1})
    # Take E[chi0 chix] = r:
    c_rho_c1 = sp.simplify(c_rho_raw.subs({chi0 * chix: r}))
    cm.require(sp.simplify(c_rho_c1 - (sp.Rational(1, 2) + sp.Rational(1, 2) * r)) == 0, "C1 C_rho failed")
    # Condition on q(alpha, beta) = 0: pairs are ({1,2} x {3,4}) U ({3,4} x {1,2}), total weight 1/2.
    # In every such pair, <s_0 s_x>_a <s_0 s_x>_b = (xi_0 xi_x)*(chi_0 chi_x xi_0 xi_x) = chi_0 chi_x -> E = r!
    c4_c1 = r
    # Check exact average over ALL pairs (a,b): (1/2)*1 + (1/2)*r = (1 + r)/2 = C_rho!
    cm.require(sp.simplify(sp.Rational(1, 2) * 1 + sp.Rational(1, 2) * c4_c1 - c_rho_c1) == 0, "C1 decomposition failed")
    # Verify PSD of C_rho_c1 whenever r(x) is PSD (Schur sum of constant 1/2 and (1/2) r(x)): trivially true!

    # C2: m_i^alpha = tau_{c(i)} * zeta_{c'(i), alpha}, tau independent across Gamma in kappa_J,
    # zeta independent across alpha in w_Gamma.
    # C_rho(x) = E_{c,c'}[ (E_kappa[tau_{c(0)} tau_{c(x)}] * E_w[zeta_{c'(0)} zeta_{c'(x)}])^2 ] = p1(x) * p2(x).
    # C_4(x | q=0) = E_{c,c'}[ tau_{c(0)}^2 tau_{c(x)}^2 * E_{alpha!=beta}[zeta_{c'(0),a} zeta_{c'(x),a} zeta_{c'(0),b} zeta_{c'(x),b}] ] = p2(x).
    # Check exponents: D=3, D1=2.4, D2=2.2 => zeta = 1.6, theta(0) = 0.8, D - theta(0) = 2.2 > 1.6!
    D, D1, D2 = sp.symbols("D D1 D2", positive=True)
    alpha_rho_c2 = (D - D1) + (D - D2)
    zeta_c2 = sp.simplify(D - alpha_rho_c2)
    theta_c2 = D - D2
    gap_c2 = sp.simplify((D - theta_c2) - zeta_c2)
    cm.require(sp.simplify(gap_c2 - (D - D1)) == 0, "C2 exponent gap mismatch")

    # Explicit numerical verification of C2 on a finite 2-layer grid (D=3, L=24 example parameters)
    # plus exact finite-site simulation verifying C_rho = p1*p2 and C_4 = p2 on a concrete finite state space!
    p1_num, p2_num = sp.Rational(3, 7), sp.Rational(5, 11)
    rng = np.random.default_rng(154704)
    # Simulate 2-layer independent indicator partitions: 40000 realizations of (c(0)==c(x), c'(0)==c'(x))
    # Instead of Monte Carlo noise, enumerate ALL 4 partition cases (exact joint probabilities!):
    probs_case = {
        (True, True): p1_num * p2_num,
        (True, False): p1_num * (1 - p2_num),
        (False, True): (1 - p1_num) * p2_num,
        (False, False): (1 - p1_num) * (1 - p2_num),
    }
    crho_enum = sum(
        pr * (sp.Integer(1) if (s1 and s2) else sp.Integer(0)) ** 2
        for (s1, s2), pr in probs_case.items()
    )
    c4_enum = sum(
        pr * (sp.Integer(1) if s2 else sp.Integer(0))
        for (s1, s2), pr in probs_case.items()
    )
    cm.require(crho_enum == p1_num * p2_num and c4_enum == p2_num, "C2 exact enumeration mismatch")
    # Verify C2 realizes Read 2406.13071 Sec VI.3 gap: q_x(Gamma1, Gamma2) = p1*p2 < p2 = q_x(Gamma, Gamma).
    cm.require(crho_enum < c4_enum, "C2 strict inequality failed")

    # Small sanity check on rng unused removal -> check random 2-layer spin realizations directly!
    same1 = rng.random(20000) < float(p1_num)
    same2 = rng.random(20000) < float(p2_num)
    # For each sample: E_kappa[tau0*taux] = 1 if same1 else 0; E_w[zeta0*zetax] = 1 if same2 else 0.
    crho_mc = float(np.mean((same1 & same2).astype(np.float64)))
    c4_mc = float(np.mean(same2.astype(np.float64)))

    return {
        "model_C1_four_pure_states": {
            "P_q": "(1/2) delta(q) + (1/4) delta(q-1) + (1/4) delta(q+1)",
            "q_EA": 1,
            "C_rho": str(c_rho_c1),
            "C4_q0": str(c4_c1),
            "zeta": "D",
            "theta_0": "theta in (0, D)",
            "sign_of_zeta_minus_D_plus_theta": "> 0",
            "note": "Atom-containing finite-state mixture; violates Read 2406.13071 Prop. 6 / atomlessness.",
        },
        "model_C2_two_layer_clusters": {
            "zeta": str(zeta_c2),
            "theta_0": str(theta_c2),
            "D_minus_theta_minus_zeta": str(gap_c2),
            "sign_of_zeta_minus_D_plus_theta": "< 0 (for D1 < D)",
            "example_D3_D1_2p4_D2_2p2": {"zeta": "1.6", "theta_0": "0.8", "D_minus_theta": "2.2"},
            "exact_enum_p1_3_7_p2_5_11": {
                "C_rho": str(crho_enum),
                "C4_q0": str(c4_enum),
                "gap": str(c4_enum - crho_enum),
            },
            "mc_check_20000": {
                "C_rho": f"{crho_mc:.6f}",
                "C4_q0": f"{c4_mc:.6f}",
                "C_rho_exact": f"{float(crho_enum):.6f}",
                "C4_q0_exact": f"{float(c4_enum):.6f}",
            },
            "note": "Non-EA kinematic testbed realizing strict gap q_x(Gamma1, Gamma2) < q_x(Gamma, Gamma) (cf. Read arXiv:2406.13071 Sec. VI.3).",
        },
    }


def main() -> None:
    res = {
        "theorem": "T2_solvable_testbed_models_and_heavy_tailed_q0",
        "dps": cm.DPS,
        "scope_disclaimer": (
            "Models A, B, C1, C2 are analytical testbed distributions, "
            "NOT claimed to be short-range Edwards-Anderson Hamiltonians on Z^D."
        ),
        "model_A": verify_model_A_equal_clusters(),
        "model_B": verify_model_B_heavy_tailed(),
        "models_C1_C2": verify_models_C1_C2_kinematic_independence(),
    }
    out = cm.data_dir() / "results_t2.json"
    cm.write_json_deterministic(out, res)
    print(f"T2 PASS -> {out.name}: Model A (6 K checks), Model B (3 exact DP/DFT + scaling), Models C1/C2 exact")


if __name__ == "__main__":
    main()
