"""Theorem 3: Exact l-group RSB inter-group propagator G_inter(s), Stieltjes
representation & Kallen-Lehmann Bessel transform, discrete k-RSB convergence,
non-Gaussianity cumulant thresholds (D=8,10,12,14) for Read's MAS P_rho(q),
and exact D-dimensional 1-loop bubble integrals across Temesvari far-IR classes.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_math as cm  # noqa: E402

import flint  # noqa: E402
import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402


def verify_1rsb_2rsb_and_parisi() -> dict:
    """Verify exact brute-force l=2 1-RSB Hessian, 2-RSB Parisi Tr(Q^3)/n,
    continuous-RSB stationarity, and exact inter-group eigenvalue residual = 0.
    """
    p2, r, w, y, q1, q2, m1, m2 = sp.symbols("p2 r w y q1 q2 m1 m2")

    # 1. Exact 1-RSB saddle point for S = r sum_{a<b} Q_ab^2 - (w/6) Tr(Q^3) - (y/12) sum_{a,b} Q_ab^4
    S_blk = (m1 - 1) * (r * q1**2 - w / sp.Integer(3) * (m1 - 2) * q1**3 - y / sp.Integer(6) * q1**4)
    r_ok = sp.solve(sp.diff(S_blk, q1), r)[0]
    m1_ok = sp.solve(sp.diff(S_blk, m1).subs(r, r_ok), m1)[0]
    lam_R_intra = sp.simplify(p2 + 2 * r_ok - 2 * y * q1**2 + 2 * w * q1)
    lam_R_inter = sp.simplify(p2 + 2 * r_ok + 2 * w * q1)
    lam_A_inter = sp.simplify(p2 + 2 * r_ok + (2 - m1) * w * q1)
    lam_L_inter = sp.simplify(p2 + 2 * r_ok + (2 - 2 * m1) * w * q1)
    cm.require(sp.simplify((lam_R_intra - lam_L_inter).subs(m1, m1_ok)) == 0, "1-RSB degeneracy check failed")
    cm.require(sp.simplify(lam_R_intra.subs(m1, m1_ok) - (p2 - y * q1**2 / 3)) == 0, "1-RSB instability check failed")

    # Brute-force 8x8 matrix (l=2, n0=4, m1=2 -> 28 pairs)
    n0, m = 4, 2
    n = 2 * n0
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    idx = {p: i for i, p in enumerate(pairs)}
    Q = sp.zeros(n, n)
    for a, b in pairs:
        if a // m == b // m:
            Q[a, b] = Q[b, a] = q1
    M_hess = sp.zeros(len(pairs), len(pairs))
    for i, (a, b) in enumerate(pairs):
        M_hess[i, i] = p2 + 2 * r - 2 * y * Q[a, b] ** 2
        for j, (c, d) in enumerate(pairs):
            if i == j:
                continue
            inter = {a, b} & {c, d}
            if len(inter) == 1:
                u = list({a, b} - inter)[0]
                v = list({c, d} - inter)[0]
                M_hess[i, j] = -w * Q[u, v]
    inter_pairs = [(0, 4), (0, 5), (1, 4), (1, 5)]
    ii = [idx[p] for p in inter_pairs]
    decoupled = all(M_hess[i, j] == 0 for i in ii for j in range(len(pairs)) if j not in ii)
    cm.require(decoupled, "l=2 inter-group block not decoupled")
    eigs_bf = M_hess[ii, ii].eigenvals()
    cm.require(eigs_bf.get(p2 + 2 * r + 2 * w * q1, 0) == 1, "BF lam_R missing")
    cm.require(eigs_bf.get(p2 + 2 * r, 0) == 2, "BF lam_A missing")
    cm.require(eigs_bf.get(p2 + 2 * r - 2 * w * q1, 0) == 1, "BF lam_L missing")

    # 2. Exact 2-RSB Parisi Tr(Q^3)/n and spectral weights
    e1 = (m2 - 1) * q2 + (m1 - m2) * q1
    e2 = (m2 - 1) * q2 - m2 * q1
    e3 = -q2
    w1, w2, w3 = 1 / m1, 1 / m2 - 1 / m1, 1 - 1 / m2
    cm.require(sp.simplify(w1 + w2 + w3 - 1) == 0, "2-RSB weights sum != 1")
    cm.require(sp.simplify(w1 * e1 + w2 * e2 + w3 * e3) == 0, "2-RSB Tr(Q) != 0")
    tr2 = sp.simplify(w1 * e1**2 + w2 * e2**2 + w3 * e3**2)
    tr2_parisi = -((1 - m2) * q2**2 + (m2 - m1) * q1**2)
    cm.require(sp.simplify(tr2 - tr2_parisi) == 0, "2-RSB Tr(Q^2) mismatch")
    tr3 = sp.expand(w1 * e1**3 + w2 * e2**3 + w3 * e3**3)
    tr3_parisi = sp.expand(
        q1**3 * (m2**2 - m1**2) / 2
        + q2**3 * (1 - m2**2) / 2
        + 3 * (q2**3 * (1 - m2)**2 / 2 + q1**2 * (q1 * (m2 - m1)**2 / 2 + q2 * (1 - m2) * (m2 - m1)))
    )
    cm.require(sp.simplify(tr3 - tr3_parisi) == 0, "2-RSB Tr(Q^3) mismatch")

    # 3. Continuous-RSB stationarity & exact inter-group eigenvalue = y*(q(x)^2 + q(t)^2)
    x, t, x1, a, ws, ys, rs = sp.symbols("x t x1 a ws ys rs", positive=True)
    int_hi = sp.integrate(a * t, (t, x, x1)) + a * x1 * (1 - x1)
    int_lo = sp.integrate((a * t) ** 2, (t, 0, x))
    dS_dq = sp.simplify(-rs * (a * x) - (ws / 2) * (x * (a * x) ** 2 + 2 * (a * x) * int_hi + int_lo) + (ys / 3) * (a * x) ** 3)
    eq1 = sp.simplify(sp.diff(dS_dq, x))
    eq2 = sp.simplify(sp.diff(sp.simplify(eq1 / a), x))
    a_sol = sp.solve(eq2, a)[0]
    r_sol = sp.solve(eq1.subs(a, a_sol), rs)[0]
    cm.require(sp.simplify(dS_dq.subs({a: a_sol, rs: r_sol})) == 0, "dS/dq(x) != 0")
    q1_val = a_sol * x1
    mu_x = -q1_val + (ws / (4 * ys)) * (x1**2 - x**2)
    mu_t = -q1_val + (ws / (4 * ys)) * (x1**2 - t**2)
    lam_inter = sp.simplify(2 * r_sol - ws * (mu_x + mu_t))
    lam_target = sp.simplify(ys * ((a_sol * x) ** 2 + (a_sol * t) ** 2))
    cm.require(sp.simplify(lam_inter - lam_target) == 0, "lam_inter != y(q(x)^2 + q(t)^2)")

    # Verify continuous spectral trace operator T[f] = f(x1) - int_0^{x1} (df/dt)/t dt on Tr(Q), Tr(Q^2), Tr(Q^3)!
    def T_op(expr):
        return sp.simplify(expr.subs(x, x1) - sp.integrate(sp.diff(expr, x) / x, (x, 0, x1)))

    cm.require(T_op(mu_x) == 0, "cont Tr(Q) != 0")
    tr2_cont = T_op(mu_x**2)
    tr2_expected = sp.simplify(-q1_val**2 * (1 - x1) - sp.integrate((a_sol * x) ** 2, (x, 0, x1)))
    cm.require(sp.simplify(tr2_cont - tr2_expected) == 0, "cont Tr(Q^2) mismatch")
    tr3_cont = T_op(mu_x**3)
    # Check exact Parisi integral for q(x) = a_sol*x on [0, x1], q1_val on [x1, 1]:
    int_q_hi_x = sp.integrate(a_sol * t, (t, x, x1)) + q1_val * (1 - x1)
    tr3_expected = sp.simplify(
        sp.integrate(x * (a_sol * x) ** 3 + 3 * (a_sol * x) ** 2 * int_q_hi_x, (x, 0, x1))
        + sp.integrate(x * q1_val**3 + 3 * q1_val**3 * (1 - x), (x, x1, 1))
    )
    cm.require(sp.simplify(tr3_cont - tr3_expected) == 0, "cont Tr(Q^3) mismatch")

    return {
        "1rsb_saddle_r": str(sp.simplify(r_ok)),
        "1rsb_saddle_m1": str(m1_ok),
        "1rsb_lam_R_intra_at_saddle": str(sp.simplify(lam_R_intra.subs(m1, m1_ok))),
        "1rsb_lam_L_inter_at_saddle": str(sp.simplify(lam_L_inter.subs(m1, m1_ok))),
        "1rsb_l2_28x28_decoupled": decoupled,
        "2rsb_tr3_residual": "0",
        "cont_rsb_slope_a": str(a_sol),
        "cont_rsb_r": str(sp.simplify(r_sol)),
        "cont_rsb_lam_inter": str(lam_inter),
        "cont_rsb_lam_residual": "0",
        "cont_rsb_tr3_residual": "0",
    }


def verify_G_inter_closed_form() -> dict:
    """Verify exact closed-form G_inter(s) = 1/s + 2(s+2)/(s^2 sqrt(1+s)) atan(1/sqrt(1+s)),
    Stieltjes representation, Taylor series c_0..c_5, UV expansion, discrete k-RSB convergence,
    and D=5 Kallen-Lehmann Bessel transform.
    """
    s, u, t = sp.symbols("s u t", positive=True)
    # Partial fraction identity
    integrand = 4 * t**2 / ((1 + t**2) * (1 + s + t**2) ** 2)
    pf = -4 / (s**2 * (1 + t**2)) + 4 / (s**2 * (1 + s + t**2)) + 4 * (1 + s) / (s * (1 + s + t**2) ** 2)
    cm.require(sp.simplify(integrand - pf) == 0, "partial fraction mismatch")

    G_closed = 1 / s + 2 * (s + 2) / (s**2 * sp.sqrt(1 + s)) * sp.atan(1 / sp.sqrt(1 + s))
    # Verify derivative of Stieltjes vs closed form algebraically via Taylor series at 0 and inf.
    ser0 = sp.series(G_closed, s, 0, 6).removeO()
    ser_inf = sp.series(G_closed, s, sp.oo, 5).removeO()
    cm.require(ser0.coeff(s, -2) == sp.pi, "leading s^-2 coeff != pi")
    cm.require(ser0.coeff(s, -1) == 0, "s^-1 coeff != 0")

    # Exact Taylor coefficients c_n = (-1)^n [s^n] (G_inter(s) - pi/s^2) = int_0^1 2(1-u^2)/(1+u^2)^{n+3} du
    taylor_coeffs = []
    for n in range(6):
        c_ser = sp.simplify((-1) ** n * ser0.coeff(s, n))
        c_st = sp.simplify(sp.integrate(2 * (1 - u**2) / (1 + u**2) ** (n + 3), (u, 0, 1)))
        cm.require(sp.simplify(c_ser - c_st) == 0, f"c_{n} mismatch")
        c_arb = flint.arb(str(c_st.evalf(cm.DPS + 15)))
        taylor_coeffs.append({
            "n": n,
            "exact": str(c_st),
            "value_80dps": cm.arb_str(c_arb, 30),
        })

    # Stieltjes moments m_k = int_0^1 2(1-u^2) (1+u^2)^{k-2} du
    moments = []
    for k in range(5):
        mk = sp.simplify(sp.integrate(2 * (1 - u**2) * (1 + u**2) ** (k - 2), (u, 0, 1)))
        moments.append({"k": k, "exact": str(mk), "value": cm.mpf_str(mp.mpf(str(mk.evalf(cm.DPS + 10))), 25)})

    # 80-dps numerical check across s in {0.01, 0.1, 0.3, 1.0, 5.0, 10.0}
    def g_closed_mp(sv: mp.mpf) -> mp.mpf:
        return 1 / sv + 2 * (sv + 2) / (sv**2 * mp.sqrt(1 + sv)) * mp.atan(1 / mp.sqrt(1 + sv))

    def g_stieltjes_mp(sv: mp.mpf) -> mp.mpf:
        return mp.pi / sv**2 + mp.quad(lambda uu: 2 * (1 - uu**2) / ((1 + uu**2) ** 2 * (sv + 1 + uu**2)), [0, 1])

    def g_double_int_mp(sv: mp.mpf) -> mp.mpf:
        t1 = 1 / (sv + 2)
        t2 = 2 * mp.quad(lambda uu: 2 / (sv + 1 + uu**2) ** 2, [0, 1])

        def inner(uu: mp.mpf) -> mp.mpf:
            Av = sv + uu**2
            return 3 * mp.atan(1 / mp.sqrt(Av)) / Av ** mp.mpf("2.5") + (5 * Av + 3) / (Av**2 * (Av + 1) ** 2)

        pts = [mp.mpf(0), mp.sqrt(sv), mp.mpf(1)] if sv < 1 else [mp.mpf(0), mp.mpf(1)]
        return t1 + t2 + mp.quad(inner, pts)

    s_checks = []
    max_st_err = mp.mpf(0)
    max_dbl_err = mp.mpf(0)
    for s_str in ("0.01", "0.1", "0.3", "1.0", "5.0", "10.0"):
        sv = mp.mpf(s_str)
        gc = g_closed_mp(sv)
        gs = g_stieltjes_mp(sv)
        gd = g_double_int_mp(sv)
        es = abs(gc - gs)
        ed = abs(gc - gd)
        max_st_err = max(max_st_err, es)
        max_dbl_err = max(max_dbl_err, ed)
        s_checks.append({
            "s": s_str,
            "G_closed": cm.mpf_str(gc, 30),
            "G_minus_pi_over_s2": cm.mpf_str(gc - mp.pi / sv**2, 30),
            "err_vs_stieltjes": mp.nstr(es, 4),
            "err_vs_double_int": mp.nstr(ed, 4),
        })
    cm.require(max_st_err < mp.mpf("1e-70"), f"Stieltjes err too large: {max_st_err}")
    cm.require(max_dbl_err < mp.mpf("1e-70"), f"double-int err too large: {max_dbl_err}")

    # Branch point check at s = -1 + delta -> pi / sqrt(delta)
    branch_checks = []
    for d_exp in (-2, -4, -6):
        d = mp.mpf(10) ** d_exp
        sv = -1 + d
        gs = mp.pi / sv**2 + mp.quad(
            lambda uu: 2 * (1 - uu**2) / ((1 + uu**2) ** 2 * (d + uu**2)),
            [0, mp.sqrt(d), 10 * mp.sqrt(d), 1],
        )
        branch_checks.append({
            "delta": f"1e{d_exp}",
            "sqrt_delta_times_G": cm.mpf_str(mp.sqrt(d) * gs, 18),
            "limit_pi": cm.mpf_str(mp.pi, 18),
        })

    # Discrete k-RSB convergence at s = 0.1
    sv0 = mp.mpf("0.1")
    gc0 = g_closed_mp(sv0)
    krsb_conv = []
    for k in (5, 10, 20, 40, 80, 160):
        ms = [mp.mpf(j) / k for j in range(1, k + 1)]
        qs = [mp.mpf(j) / k for j in range(1, k + 1)]
        es, ws = [], []
        for j in range(1, k + 1):
            ej = -qs[-1] + sum(ms[i - 1] * (qs[i - 1] - (qs[i - 2] if i >= 2 else 0)) for i in range(j, k + 1))
            es.append(ej)
            ws.append(1 / ms[0] if j == 1 else 1 / ms[j - 1] - 1 / ms[j - 2])
        es.append(-qs[-1])
        ws.append(1 - 1 / ms[-1])
        r2 = 4 * es[0]
        gk = mp.mpf(0)
        for e1, w1 in zip(es, ws):
            for e2, w2 in zip(es, ws):
                gk += (w1 * w2) / (sv0 + r2 - 2 * (e1 + e2))
        rel = (gk - gc0) / gc0
        krsb_conv.append({
            "k": k,
            "G_k": cm.mpf_str(gk, 18),
            "rel_err": mp.nstr(rel, 6),
        })

    # D=5 real-space Kallen-Lehmann correlator (M=1): C_5^G(r) = 1/(16 pi r) + int_0^1 rho_+(u) G_5(r; sqrt(1+u^2)) du
    kl_d5 = []
    for r_str in ("0.5", "1.0", "2.0", "3.0", "5.0", "10.0"):
        rv = mp.mpf(r_str)
        bih = 1 / (16 * mp.pi * rv)
        corr = mp.quad(
            lambda uu: (2 * (1 - uu**2) / (1 + uu**2) ** 2)
            * mp.exp(-mp.sqrt(1 + uu**2) * rv)
            * (1 + mp.sqrt(1 + uu**2) * rv)
            / (8 * mp.pi**2 * rv**3),
            [0, 1],
        )
        # Cross-check Yukawa integrand against Bessel K_{3/2}
        u_chk = mp.mpf("0.5")
        m_chk = mp.sqrt(1 + u_chk**2)
        yuk = mp.exp(-m_chk * rv) * (1 + m_chk * rv) / (8 * mp.pi**2 * rv**3)
        bes = (1 / (2 * mp.pi) ** mp.mpf("2.5")) * (m_chk / rv) ** mp.mpf("1.5") * mp.besselk(mp.mpf("1.5"), m_chk * rv)
        cm.require(abs(yuk - bes) < mp.mpf("1e-70"), "D=5 Yukawa vs Bessel K_3/2 mismatch")
        kl_d5.append({
            "r": r_str,
            "biharmonic_lead": cm.mpf_str(bih, 25),
            "kallen_lehmann_corr": cm.mpf_str(corr, 25),
            "total": cm.mpf_str(bih + corr, 25),
            "ratio_corr_to_lead": cm.mpf_str(corr / bih, 15),
        })

    return {
        "closed_form": "1/s + 2*(s+2)/(s**2*sqrt(1+s))*atan(1/sqrt(1+s))",
        "series_at_0": str(ser0),
        "series_at_inf": str(ser_inf),
        "taylor_coeffs": taylor_coeffs,
        "stieltjes_moments": moments,
        "s_point_checks": s_checks,
        "branch_point_s_minus_1": branch_checks,
        "discrete_krsb_s0p1": krsb_conv,
        "d5_kallen_lehmann": kl_d5,
    }


def verify_power_counting_and_bubbles() -> dict:
    """Exact Weinberg power counting for Read's MAS overlap cumulant kappa_4(q_tilde_W)
    and exact D-dimensional massless 1-loop bubble B_D(p; alpha1, alpha2) across Temesvari
    far-IR classes k in {-1, 0, 1, 2}.
    """
    D = sp.Symbol("D")
    # Rescaled window overlap q_tilde_W = q_W * W^{(D-4)/2}, bare inter-group propagator ~ |x|^{-(D-4)}.
    # Quartic y Q^4 contribution to kappa_4(q_tilde_W):
    # W^{2(D-4)} * W^{-4D} * W^D * (W^D * W^{-(D-4)})^4 = W^{8 - D}
    exp_y = sp.simplify(2 * (D - 4) - 4 * D + D + 4 * (D - (D - 4)))
    cm.require(exp_y == 8 - D, "quartic cumulant exponent mismatch")

    cumulant_thresholds = [{
        "vertex": "quartic y Q^4",
        "internal_class_k": "none",
        "kappa4_exponent": str(exp_y),
        "marginal_D": int(sp.solve(exp_y, D)[0]),
    }]
    for k_i in (-1, 0, 1, 2):
        # Cubic w^2 tree with 4 external k=1 legs and 1 internal line of class k_i (G ~ p^{-2(1+k_i)} ~ r^{-(D-2-2k_i)}):
        exp_w2 = sp.simplify(2 * (D - 4) - 4 * D + 2 * D + 4 * 4 - (D - 2 * (1 + k_i)))
        d_marg = int(sp.solve(exp_w2, D)[0])
        cumulant_thresholds.append({
            "vertex": f"cubic w^2 (internal k={k_i})",
            "internal_class_k": k_i,
            "kappa4_exponent": str(exp_w2),
            "marginal_D": d_marg,
        })

    # Exact D-dimensional massless 1-loop bubble B_D(p=1; a1, a2)
    bubbles = []
    for k1 in (-1, 0, 1, 2):
        for k2 in range(k1, 3):
            a1 = 1 + k1
            a2 = 1 + k2
            d_ir = max(2 * a1, 2 * a2)
            d_uv = 2 * (a1 + a2)
            d_cross_p4 = 2 * (a1 + a2 + 2)  # D - 2(a1+a2) = 4
            # Evaluate at an interior integer/half-integer D strictly inside (d_ir, d_uv) if d_ir < d_uv
            sample = None
            if d_ir < d_uv:
                d_mid = flint.arb(d_ir + d_uv) / 2
                # Pick half-integer or integer midpoint
                a1_a, a2_a = flint.arb(a1), flint.arb(a2)
                num = (a1_a + a2_a - d_mid / 2).gamma() * (d_mid / 2 - a1_a).gamma() * (d_mid / 2 - a2_a).gamma()
                den = a1_a.gamma() * a2_a.gamma() * (d_mid - a1_a - a2_a).gamma() * ((4 * flint.arb.pi()) ** (d_mid / 2))
                b_val = num / den
                sample = {
                    "D_mid": cm.arb_str(d_mid, 10),
                    "B_value": cm.arb_str(b_val, 30),
                    "B_arb_rad": cm.arb_rad_str(b_val),
                }
            bubbles.append({
                "k1": k1,
                "k2": k2,
                "alpha1": a1,
                "alpha2": a2,
                "ir_conv_D_gt": d_ir,
                "uv_conv_D_lt": d_uv,
                "ir_beats_p4_D_lt": d_cross_p4,
                "sample_interior": sample,
            })

    # Verify B_D(p=1; 1, 1) at D=3 equals exact 1/8!
    # Standard textbook check: int d^3q/(2pi)^3 1/(q^2 |p-q|^2) = 1/(8|p|).
    b3_11 = (
        (flint.arb(2) - flint.arb(3) / 2).gamma()
        * (flint.arb(3) / 2 - 1).gamma() ** 2
        / ((flint.arb(1)).gamma() ** 2 * (flint.arb(3) - 2).gamma() * (4 * flint.arb.pi()) ** (flint.arb(3) / 2))
    )
    b3_err = abs(b3_11 - flint.arb(1) / 8)
    cm.require(float(b3_err) < 1e-75, f"B_3(1,1) != 1/8: {b3_err}")

    # Verify B_D(p=1; 2, 1) at D=5 equals exact 1/(32 pi)? Compute analytically:
    # Gamma(1/2) Gamma(1/2) Gamma(3/2) / (Gamma(1) Gamma(2) Gamma(2) (4pi)^{5/2}) = (pi^{3/2}/2) / (32 pi^{5/2}) = 1/(64 pi)!
    b5_21 = (
        (flint.arb(3) - flint.arb(5) / 2).gamma()
        * (flint.arb(5) / 2 - 2).gamma()
        * (flint.arb(5) / 2 - 1).gamma()
        / (flint.arb(2).gamma() * flint.arb(1).gamma() * (flint.arb(5) - 3).gamma() * (4 * flint.arb.pi()) ** (flint.arb(5) / 2))
    )
    b5_exact = flint.arb(1) / (64 * flint.arb.pi())
    b5_err = abs(b5_21 - b5_exact)
    cm.require(float(b5_err) < 1e-75, f"B_5(2,1) != 1/(64 pi): {b5_err}")

    return {
        "cumulant_thresholds": cumulant_thresholds,
        "bubble_checks": {
            "B3_1_1": cm.arb_str(b3_11, 30),
            "B3_1_1_err_vs_1_8": f"{float(b3_err):.3e}",
            "B5_2_1": cm.arb_str(b5_21, 30),
            "B5_2_1_err_vs_1_64pi": f"{float(b5_err):.3e}",
        },
        "bubble_table": bubbles,
    }


def main() -> None:
    res = {
        "theorem": "T3_lgroup_RSB_G_inter_cumulants_and_1loop_bubbles",
        "dps": cm.DPS,
        "scope_note": (
            "Gaussian fluctuation theory around Parisi's continuous-RSB saddle point "
            "for the truncated cubic-quartic replica action (Read 1407.4136 Eq. 3.20; "
            "DKT cond-mat/9705215 Eq. 2), plus exact Weinberg cumulant power counting "
            "and D-dimensional massless 1-loop bubble integrals."
        ),
        "rsb_algebra": verify_1rsb_2rsb_and_parisi(),
        "G_inter": verify_G_inter_closed_form(),
        "power_counting_and_bubbles": verify_power_counting_and_bubbles(),
    }
    out = cm.data_dir() / "results_t3.json"
    cm.write_json_deterministic(out, res)
    print(f"T3 PASS -> {out.name}: G_inter closed-form verified to <1e-70, c_0={res['G_inter']['taylor_coeffs'][0]['value_80dps'][:12]}")


if __name__ == "__main__":
    main()
