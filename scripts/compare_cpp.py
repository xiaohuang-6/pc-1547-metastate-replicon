"""Compare zero-dependency ISO C++17 crosscheck output against Python 80-dps JSONs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402


def load_json(name: str) -> dict:
    return json.loads((cm.data_dir() / name).read_text(encoding="utf-8"))


def main() -> None:
    t1 = load_json("results_t1.json")
    t2 = load_json("results_t2.json")
    t3 = load_json("results_t3.json")
    t4 = load_json("results_t4.json")
    t5 = load_json("results_t5.json")
    cpp = load_json("cpp_crosscheck.json")

    def find_t1(D: int, alpha: str) -> dict:
        for row in t1["integrals"]:
            if row["D"] == D and row["alpha"] == alpha:
                return row
        raise RuntimeError(f"missing T1 row D={D}, alpha={alpha}")

    def find_torus(D: int, L: int) -> dict:
        for row in t1["torus_convergence"]:
            if row["D"] == D and row["L"] == L:
                return row
        raise RuntimeError(f"missing torus D={D}, L={L}")

    def find_t2(name: str) -> dict:
        for row in t2["model_B"]["small_K_exact_dp_and_dft"]:
            if row["name"] == name:
                return row
        raise RuntimeError(f"missing T2 case {name}")

    def find_t3_s(x1_str: str, s_str: str) -> dict:
        for row in t3["G_inter"]["s_point_checks_by_x1"][x1_str]:
            if row["s"] == s_str:
                return row
        raise RuntimeError(f"missing T3 x1={x1_str}, s={s_str}")

    def find_t3_kl(x1_str: str, r_str: str) -> dict:
        for row in t3["G_inter"]["d5_kallen_lehmann_by_x1"][x1_str]:
            if row["r"] == r_str:
                return row
        raise RuntimeError(f"missing T3 KL x1={x1_str}, r={r_str}")

    t1_3 = find_t1(3, "0.38")
    t1_4 = find_t1(4, "1.020")
    comparisons = [
        ("T1", "I3(0.38)", float(cpp["t1_I3_0p38"]), float(t1_3["I_D_alpha"]), 1e-12),
        ("T1", "c3(0.38)", float(cpp["t1_c3_0p38"]), float(t1_3["c_D_theta"]), 1e-12),
        ("T1", "r*(3,0.38)", float(cpp["t1_rstar_3_0p38"]), float(t1_3["zero_crossing_r_over_L"]), 1e-12),
        ("T1", "FT(3,0.38)", float(cpp["t1_ft_3_0p38"]), float(t1_3["riesz_ft_const"]), 1e-12),
        ("T1", "c3(1)_err", float(cpp["t1_c3_1_err"]), 0.0, 1e-12),
        ("T1", "I4(1.02)", float(cpp["t1_I4_1p02"]), float(t1_4["I_D_alpha"]), 1e-12),
        ("T1", "c4(1.02)", float(cpp["t1_c4_1p02"]), float(t1_4["c_D_theta"]), 1e-12),
        ("T1", "torus(3,32)", float(cpp["t1_torus_3_32"]), float(find_torus(3, 32)["c_lattice"]), 1e-11),
        ("T1", "torus(4,32)", float(cpp["t1_torus_4_32"]), float(find_torus(4, 32)["c_lattice"]), 1e-11),
        ("T2", "modelA_K12", float(cpp["t2_modelA_K12"]), float([r for r in t2["model_A"]["finite_K_checks"] if r["K"] == 12][0]["E_eta1_eta2_cond_Q0"]), 1e-14),
        ("T2", "P0_het24_DFT", float(cpp["t2_p0_het24_dft"]), float(find_t2("bimodal_1_3_K24")["P_Q0_exact"]), 1e-13),
        ("T2", "P0_ht24_DFT", float(cpp["t2_p0_ht24_dft"]), float(find_t2("pareto_gamma1p5_K24")["P_Q0_exact"]), 1e-13),
        ("T3", "G_inter(0.1,x1=1)", float(cpp["t3_G_0p1_closed"]), float(find_t3_s("1.0", "0.1")["G_closed"]), 1e-12),
        ("T3", "G_0p1_x1_spec_err", float(cpp["t3_G_0p1_stieltjes_err"]), 0.0, 1e-12),
        ("T3", "G_1p0_x1_spec_err", float(cpp["t3_G_1p0_stieltjes_err"]), 0.0, 1e-13),
        ("T3", "G_0p1_k160_x1", float(cpp["t3_G_0p1_k160"]), float([r for r in t3["G_inter"]["discrete_krsb_s0p1_x1_1"] if r["k"] == 160][0]["G_k"]), 1e-11),
        ("T3", "c0_x1_1", float(cpp["t3_c0_exact"]), float(t3["G_inter"]["taylor_coeffs_x1_1"][0]["value_80dps"]), 1e-14),
        ("T3", "D5_KL(r=3,x1=1)", float(cpp["t3_d5_kl_r3"]), float(find_t3_kl("1.0", "3.0")["finite_M_corr"]), 1e-14),
        ("T3", "D5_KL(r=10,x1=1)", float(cpp["t3_d5_kl_r10"]), float(find_t3_kl("1.0", "10.0")["finite_M_corr"]), 1e-14),
        ("T3", "G_inter(0.1,x1=0.5)", float(cpp["t3_G_0p1_x05_closed"]), float(find_t3_s("0.5", "0.1")["G_closed"]), 1e-11),
        ("T3", "G_0p1_x05_spec_err", float(cpp["t3_G_0p1_x05_spectral_err"]), 0.0, 1e-11),
        ("T3", "G_0p1_k160_x05", float(cpp["t3_G_0p1_x05_k160"]), float([r for r in t3["G_inter"]["discrete_krsb_s0p1_x1_0p5"] if r["k"] == 160][0]["G_k"]), 1e-10),
        ("T3", "c0_x1_0p5", float(cpp["t3_c0_x05_exact"]), float(t3["G_inter"]["taylor_coeffs_x1_0p5"][0]["value_80dps"]), 1e-13),
        ("T3", "c1_x1_0p5", float(cpp["t3_c1_x05_exact"]), float(t3["G_inter"]["taylor_coeffs_x1_0p5"][1]["value_80dps"]), 1e-13),
        ("T3", "D5_KL(r=3,x1=0.5)", float(cpp["t3_d5_kl_x05_r3"]), float(find_t3_kl("0.5", "3.0")["finite_M_corr"]), 1e-14),
        ("T3", "D5_KL(r=10,x1=0.5)", float(cpp["t3_d5_kl_x05_r10"]), float(find_t3_kl("0.5", "10.0")["finite_M_corr"]), 1e-14),
        ("T3", "B3(1,1)_err", float(cpp["t3_B3_11_err"]), 0.0, 1e-14),
        ("T3", "B5(2,1)_err", float(cpp["t3_B5_21_err"]), 0.0, 1e-14),
        ("T4", "C_{6.5}_quad", float(cpp["t4_C6p5_quad"]), float(t4["temesvari_algebra"]["C_d_checks"][0]["C_d_gamma"]), 1e-11),
        ("T4", "C_{6.5}_err", float(cpp["t4_C6p5_gamma_err"]), 0.0, 1e-11),
        ("T5", "D3_z", float(cpp["t5_D3_z"]), float(t5["D3_tests"][0]["z_score"]), 1e-13),
        ("T5", "D3_p", float(cpp["t5_D3_p"]), float(t5["D3_tests"][0]["p_two_sided"]), 1e-13),
        ("T5", "D4_mu", float(cpp["t5_D4_mu"]), float(t5["D4_NPRT_TableIII_primary_fits"]["constant_all_6T"]["mean"]), 1e-13),
        ("T5", "D4_chi2", float(cpp["t5_D4_chi2"]), float(t5["D4_NPRT_TableIII_primary_fits"]["constant_all_6T"]["chi2"]), 1e-10),
        ("T5", "D4_p_all6", float(cpp["t5_D4_p_all6"]), float(t5["D4_NPRT_TableIII_primary_fits"]["constant_all_6T"]["p_value"]), 1e-13),
    ]

    max_by_thm: dict[str, float] = {}
    rows = []
    for thm, label, c_val, p_val, tol in comparisons:
        abs_d = abs(c_val - p_val)
        rel_d = abs_d / abs(p_val) if p_val != 0.0 else abs_d
        cm.require(abs_d <= tol, f"C++ mismatch {thm}/{label}: cpp={c_val} py={p_val} abs={abs_d} > {tol}")
        max_by_thm[thm] = max(max_by_thm.get(thm, 0.0), rel_d)
        rows.append({
            "theorem": thm,
            "quantity": label,
            "cpp": f"{c_val:.15g}",
            "python": f"{p_val:.15g}",
            "abs_diff": f"{abs_d:.3e}",
            "rel_diff": f"{rel_d:.3e}",
            "tolerance": f"{tol:.1e}",
        })

    out_data = {
        "n_checks": len(rows),
        "max_rel_diff_by_theorem": {k: f"{v:.3e}" for k, v in sorted(max_by_thm.items())},
        "checks": rows,
    }
    cm.write_json_deterministic(cm.data_dir() / "cpp_compare.json", out_data)
    summary = ", ".join(f"{k}={v:.2e}" for k, v in sorted(max_by_thm.items()))
    print(f"CPP COMPARE PASS ({len(rows)}/{len(rows)}): {summary}")


if __name__ == "__main__":
    main()
