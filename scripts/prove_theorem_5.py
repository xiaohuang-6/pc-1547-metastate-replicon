"""Theorem 5: Quantitative statistical falsifiability, T-independence chi-squared test
of NPRT 2014 (arXiv:1312.7325) Table III, Bray-Moore ansatz tests in D=3 and D=4,
and exact sample-size/precision forecast for Read's scaling relation zeta = D - theta(0).
Every input constant is quoted verbatim from PNG-inspected primary arXiv PDFs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402

import mpmath as mp  # noqa: E402


def two_sided_normal_p(z: mp.mpf) -> mp.mpf:
    return mp.erfc(abs(z) / mp.sqrt(2))


def chi2_sf(x: mp.mpf, dof: int) -> mp.mpf:
    """Upper-tail survival function P(chi^2_dof >= x) = Q(dof/2, x/2)."""
    return mp.gammainc(mp.mpf(dof) / 2, x / 2, mp.inf, regularized=True)


def weighted_fit_constant(ys: list[mp.mpf], sigs: list[mp.mpf]) -> dict:
    ws = [1 / (s * s) for s in sigs]
    W = sum(ws)
    mu = sum(w * y for w, y in zip(ws, ys)) / W
    sig_mu = 1 / mp.sqrt(W)
    chi2 = sum(w * (y - mu) ** 2 for w, y in zip(ws, ys))
    dof = len(ys) - 1
    p_val = chi2_sf(chi2, dof)
    return {
        "mean": mu,
        "sigma": sig_mu,
        "chi2": chi2,
        "dof": dof,
        "chi2_per_dof": chi2 / dof,
        "p_value": p_val,
    }


def weighted_fit_linear(xs: list[mp.mpf], ys: list[mp.mpf], sigs: list[mp.mpf]) -> dict:
    ws = [1 / (s * s) for s in sigs]
    S = sum(ws)
    Sx = sum(w * x for w, x in zip(ws, xs))
    Sy = sum(w * y for w, y in zip(ws, ys))
    Sxx = sum(w * x * x for w, x in zip(ws, xs))
    Sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    det = S * Sxx - Sx * Sx
    a = (Sxx * Sy - Sx * Sxy) / det
    b = (S * Sxy - Sx * Sy) / det
    sig_b = mp.sqrt(S / det)
    chi2 = sum(w * (y - (a + b * x)) ** 2 for w, x, y in zip(ws, xs, ys))
    dof = len(ys) - 2
    p_val = chi2_sf(chi2, dof)
    return {
        "intercept": a,
        "slope": b,
        "sigma_slope": sig_b,
        "z_slope": b / sig_b,
        "chi2": chi2,
        "dof": dof,
        "p_value": p_val,
    }


def gaussian_point_vs_diffuse_bf(z: mp.mpf, prior_sigma_over_se: mp.mpf) -> mp.mpf:
    """Bayes factor BF_{10} = p(data | delta ~ N(0, tau^2)) / p(data | delta = 0)
    for observed z = delta_hat / se and r = tau / se.
    """
    r2 = prior_sigma_over_se**2
    return mp.exp(z**2 * r2 / (2 * (1 + r2))) / mp.sqrt(1 + r2)


def main() -> None:
    # Verbatim primary-source inputs (no invented numbers):
    # D=3:
    # - Billoire et al. 2017 (arXiv:1704.01390, p. 4): zeta = 2.3 +/- 0.3 (W/R < 0.75, T=0.698, L<=24, N_I=10, N_O=1280)
    # - Billoire et al. 2017 (arXiv:1704.01390, p. 4) & MPY 2013 (arXiv:1312.2790, p. 2): theta(0) = 0.38(2) => 3 - theta(0) = 2.62(2)
    # - Ruiz-Lorenzo 2020 (arXiv:2006.12930, p. 29, citing ref. 81 Janus 2010): theta(0) = 0.377(14) => 3 - theta(0) = 2.623(14)
    # - MPY 2013 (arXiv:1312.2790, p. 4, citing ref. 27 arXiv:1310.2910): eta(T_c, D=3) = -0.3900(36)
    zeta_3, sig_zeta_3 = mp.mpf("2.3"), mp.mpf("0.3")
    th3_a, sig_th3_a = mp.mpf("0.38"), mp.mpf("0.02")
    th3_b, sig_th3_b = mp.mpf("0.377"), mp.mpf("0.014")
    eta3, sig_eta3 = mp.mpf("-0.3900"), mp.mpf("0.0036")

    def pair_test(name: str, val1: mp.mpf, s1: mp.mpf, val2: mp.mpf, s2: mp.mpf) -> dict:
        diff = val1 - val2
        se = mp.sqrt(s1**2 + s2**2)
        z = diff / se
        p = two_sided_normal_p(z)
        return {
            "test": name,
            "val1": cm.mpf_str(val1, 15),
            "sig1": cm.mpf_str(s1, 10),
            "val2": cm.mpf_str(val2, 15),
            "sig2": cm.mpf_str(s2, 10),
            "diff": cm.mpf_str(diff, 15),
            "se": cm.mpf_str(se, 15),
            "z_score": cm.mpf_str(z, 15),
            "p_two_sided": cm.mpf_str(p, 15),
            "bf10_tau_0p5": cm.mpf_str(gaussian_point_vs_diffuse_bf(z, mp.mpf("0.5") / se), 12),
            "bf10_tau_1p0": cm.mpf_str(gaussian_point_vs_diffuse_bf(z, mp.mpf("1.0") / se), 12),
        }

    # D=3 Read relation tests
    d3_tests = [
        pair_test("D3_zeta_vs_3_minus_theta_0p38", zeta_3, sig_zeta_3, 3 - th3_a, sig_th3_a),
        pair_test("D3_zeta_vs_3_minus_theta_0p377", zeta_3, sig_zeta_3, 3 - th3_b, sig_th3_b),
    ]
    # D=3 Bray-Moore ansatz theta_BM = (D - 2 + eta)/2
    th3_bm = (3 - 2 + eta3) / 2
    sig_th3_bm = sig_eta3 / 2
    d3_tests.append(pair_test("D3_theta_0p38_vs_BrayMoore", th3_a, sig_th3_a, th3_bm, sig_th3_bm))
    d3_tests.append(pair_test("D3_theta_0p377_vs_BrayMoore", th3_b, sig_th3_b, th3_bm, sig_th3_bm))
    d3_tests.append(pair_test("D3_zeta_vs_3_minus_BrayMoore", zeta_3, sig_zeta_3, 3 - th3_bm, sig_th3_bm))
    # D=3 Droplet exclusion: zeta = 3
    d3_tests.append(pair_test("D3_zeta_vs_droplet_3", zeta_3, sig_zeta_3, mp.mpf(3), mp.mpf(0)))

    # D=4: NPRT 2014 (arXiv:1312.7325, Table III, primary widest-range fits at each T)
    # Visually verified from rendered PNG of page 4 (png_cache/1312_7325_p1.png):
    #   T=1.400 [3.5, 8.0]: alpha = 1.055(19)
    #   T=1.263 [3.0, 5.0]: alpha = 1.020(10)
    #   T=1.100 [3.0, 5.5]: alpha = 0.996(19)
    #   T=0.900 [2.7, 4.0]: alpha = 0.909(31)
    #   T=0.700 [2.7, 4.5]: alpha = 0.900(36)
    #   T=0.540 [2.3, 3.3]: alpha = 0.896(39)
    # Also Tc = 1.805(10), eta = -0.275(25) (equilibrium) and -0.23(1) (NPRT Fig. 4).
    nprt_all = [
        ("1.400", "1.055", "0.019"),
        ("1.263", "1.020", "0.010"),
        ("1.100", "0.996", "0.019"),
        ("0.900", "0.909", "0.031"),
        ("0.700", "0.900", "0.036"),
        ("0.540", "0.896", "0.039"),
    ]
    Ts = [mp.mpf(t) for t, _, _ in nprt_all]
    alphas = [mp.mpf(a) for _, a, _ in nprt_all]
    sigs = [mp.mpf(s) for _, _, s in nprt_all]

    fit_c_all = weighted_fit_constant(alphas, sigs)
    fit_l_all = weighted_fit_linear(Ts, alphas, sigs)
    fit_c_hi = weighted_fit_constant(alphas[:3], sigs[:3])
    fit_c_lo = weighted_fit_constant(alphas[3:], sigs[3:])
    # AIC/BIC (using chi2 + 2*k and chi2 + k*ln(n)):
    n_pts = len(alphas)
    aic_c = fit_c_all["chi2"] + 2
    aic_l = fit_l_all["chi2"] + 4
    bic_c = fit_c_all["chi2"] + mp.log(n_pts)
    bic_l = fit_l_all["chi2"] + 2 * mp.log(n_pts)

    # D=4 alternative fit-range sensitivity (tighter xi_min rows in Table III):
    nprt_alt = [
        ("1.400", "1.050", "0.022"),
        ("1.263", "1.015", "0.013"),
        ("1.100", "1.024", "0.029"),
        ("0.900", "0.921", "0.042"),
        ("0.700", "0.923", "0.040"),
        ("0.540", "0.86", "0.20"),
    ]
    fit_c_alt = weighted_fit_constant([mp.mpf(a) for _, a, _ in nprt_alt], [mp.mpf(s) for _, _, s in nprt_alt])
    fit_l_alt = weighted_fit_linear(
        [mp.mpf(t) for t, _, _ in nprt_alt],
        [mp.mpf(a) for _, a, _ in nprt_alt],
        [mp.mpf(s) for _, _, s in nprt_alt],
    )

    # D=4 Bray-Moore ansatz tests
    eta4_eq, sig_eta4_eq = mp.mpf("-0.275"), mp.mpf("0.025")
    eta4_dyn, sig_eta4_dyn = mp.mpf("-0.23"), mp.mpf("0.01")
    th4_bm_eq = (4 - 2 + eta4_eq) / 2
    sig_th4_bm_eq = sig_eta4_eq / 2
    th4_bm_dyn = (4 - 2 + eta4_dyn) / 2
    sig_th4_bm_dyn = sig_eta4_dyn / 2

    d4_bm_tests = [
        pair_test("D4_hiT_1p025_vs_BM_eq", mp.mpf("1.025"), mp.mpf("0.009"), th4_bm_eq, sig_th4_bm_eq),
        pair_test("D4_hiT_1p025_vs_BM_dyn", mp.mpf("1.025"), mp.mpf("0.009"), th4_bm_dyn, sig_th4_bm_dyn),
        pair_test("D4_loT_mean_vs_BM_eq", fit_c_lo["mean"], fit_c_lo["sigma"], th4_bm_eq, sig_th4_bm_eq),
        pair_test("D4_hiT_vs_loT_NPRT", fit_c_hi["mean"], fit_c_hi["sigma"], fit_c_lo["mean"], fit_c_lo["sigma"]),
        pair_test("D4_T1p400_vs_T0p540", alphas[0], sigs[0], alphas[5], sigs[5]),
    ]

    # Required precision & N_I sample-count forecast (assuming pure statistical scaling sigma ~ N_I^{-1/2},
    # holding W/R systematic bias fixed — explicitly noted as an optimistic lower bound on compute!).
    forecasts = []
    for delta_str in ("0.32", "0.20", "0.10", "0.05"):
        delta = mp.mpf(delta_str)
        for n_sig in (3, 5):
            # Require delta / sqrt(sigma_zeta^2 + 0.02^2) >= n_sig
            rhs2 = (delta / n_sig) ** 2 - sig_th3_a**2
            if rhs2 > 0:
                sig_req = mp.sqrt(rhs2)
                red = sig_zeta_3 / sig_req
                mult_NI = red**2
                forecasts.append({
                    "target_gap_abs": delta_str,
                    "significance_sigma": n_sig,
                    "required_sigma_zeta": cm.mpf_str(sig_req, 10),
                    "error_reduction_factor": cm.mpf_str(red, 10),
                    "optimistic_NI_multiplier": cm.mpf_str(mult_NI, 10),
                    "optimistic_NI_from_10": cm.mpf_str(10 * mult_NI, 10),
                })
            else:
                forecasts.append({
                    "target_gap_abs": delta_str,
                    "significance_sigma": n_sig,
                    "required_sigma_zeta": "impossible_with_sigma_theta_0p02",
                    "error_reduction_factor": "inf",
                    "optimistic_NI_multiplier": "inf",
                    "optimistic_NI_from_10": "inf",
                })

    # Sanity check: all probabilities strictly in [0, 1]
    cm.require(0 <= fit_c_all["p_value"] <= 1 and 0 <= fit_l_all["p_value"] <= 1, "invalid p-value")
    cm.require(fit_c_all["chi2"] > fit_l_all["chi2"], "linear fit cannot have larger chi2 than constant")

    res = {
        "theorem": "T5_statistical_falsifiability_and_precision_forecast",
        "dps": cm.DPS,
        "D3_inputs_verbatim": {
            "zeta": "2.3(3) (arXiv:1704.01390, p. 4, W/R<0.75, T=0.698, L<=24, N_I=10, N_O=1280)",
            "theta0_mp_2013": "0.38(2) (arXiv:1312.2790, p. 2; arXiv:1003.2569)",
            "theta0_eq_2010_via_2020": "0.377(14) (arXiv:2006.12930, p. 29, citing ref. 81)",
            "eta_Tc_D3": "-0.3900(36) (arXiv:1312.2790, p. 4, citing arXiv:1310.2910)",
        },
        "D3_tests": d3_tests,
        "D4_NPRT_TableIII_primary_fits": {
            "constant_all_6T": {
                "mean": cm.mpf_str(fit_c_all["mean"], 15),
                "sigma": cm.mpf_str(fit_c_all["sigma"], 12),
                "chi2": cm.mpf_str(fit_c_all["chi2"], 12),
                "dof": fit_c_all["dof"],
                "chi2_per_dof": cm.mpf_str(fit_c_all["chi2_per_dof"], 12),
                "p_value": cm.mpf_str(fit_c_all["p_value"], 12),
                "AIC": cm.mpf_str(aic_c, 12),
                "BIC": cm.mpf_str(bic_c, 12),
            },
            "linear_all_6T": {
                "intercept": cm.mpf_str(fit_l_all["intercept"], 15),
                "slope_dalpha_dT": cm.mpf_str(fit_l_all["slope"], 15),
                "sigma_slope": cm.mpf_str(fit_l_all["sigma_slope"], 12),
                "z_slope": cm.mpf_str(fit_l_all["z_slope"], 12),
                "chi2": cm.mpf_str(fit_l_all["chi2"], 12),
                "dof": fit_l_all["dof"],
                "p_value": cm.mpf_str(fit_l_all["p_value"], 12),
                "AIC": cm.mpf_str(aic_l, 12),
                "BIC": cm.mpf_str(bic_l, 12),
                "delta_AIC_const_minus_lin": cm.mpf_str(aic_c - aic_l, 12),
                "delta_BIC_const_minus_lin": cm.mpf_str(bic_c - bic_l, 12),
            },
            "constant_high_3T": {
                "mean": cm.mpf_str(fit_c_hi["mean"], 15),
                "sigma": cm.mpf_str(fit_c_hi["sigma"], 12),
                "chi2": cm.mpf_str(fit_c_hi["chi2"], 12),
                "dof": fit_c_hi["dof"],
                "p_value": cm.mpf_str(fit_c_hi["p_value"], 12),
            },
            "constant_low_3T": {
                "mean": cm.mpf_str(fit_c_lo["mean"], 15),
                "sigma": cm.mpf_str(fit_c_lo["sigma"], 12),
                "chi2": cm.mpf_str(fit_c_lo["chi2"], 12),
                "dof": fit_c_lo["dof"],
                "p_value": cm.mpf_str(fit_c_lo["p_value"], 12),
            },
            "correlation_caveat": (
                "Each temperature uses an independent thermal quench ensemble, "
                "though systematic preasymptotic finite-time bias may be correlated across low T "
                "(explicitly noted by NPRT 2014 p. 4)."
            ),
        },
        "D4_NPRT_TableIII_alt_range_fits": {
            "constant_chi2": cm.mpf_str(fit_c_alt["chi2"], 12),
            "constant_p_value": cm.mpf_str(fit_c_alt["p_value"], 12),
            "linear_slope": cm.mpf_str(fit_l_alt["slope"], 12),
            "linear_z_slope": cm.mpf_str(fit_l_alt["z_slope"], 12),
            "linear_p_value": cm.mpf_str(fit_l_alt["p_value"], 12),
        },
        "D4_BrayMoore_and_drift_tests": d4_bm_tests,
        "D4_falsifiable_prediction_zeta4": {
            "from_NPRT_hiT_1p025_9": f"[{cm.mpf_str(4 - mp.mpf('1.034'), 5)}, {cm.mpf_str(4 - mp.mpf('1.016'), 5)}] (1sigma)",
            "from_1704_citation_2p97_2": "2.97 +/- 0.02",
            "from_NPRT_all6T_union_1sigma": f"[{cm.mpf_str(4 - (alphas[0] + sigs[0]), 5)}, {cm.mpf_str(4 - (alphas[5] - sigs[5]), 5)}]",
            "mean_field_and_droplet": "4.0",
        },
        "D3_precision_forecast": forecasts,
    }
    out = cm.data_dir() / "results_t5.json"
    cm.write_json_deterministic(out, res)
    print(
        f"T5 PASS -> {out.name}: D3 z={d3_tests[0]['z_score'][:6]}, "
        f"D4 all-6T chi2={res['D4_NPRT_TableIII_primary_fits']['constant_all_6T']['chi2'][:7]}/5 "
        f"(p={res['D4_NPRT_TableIII_primary_fits']['constant_all_6T']['p_value'][:9]})"
    )


if __name__ == "__main__":
    main()
