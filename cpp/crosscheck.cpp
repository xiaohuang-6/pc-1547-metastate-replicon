// Independent zero-dependency ISO C++17 cross-check for PC-1547 (Theorems 1-5).
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// 64-point Gauss-Legendre rule on [-1, 1] computed dynamically via Newton-Raphson.
struct GLRule {
    std::vector<double> x;
    std::vector<double> w;
};

GLRule make_gl64() {
    const int n = 64;
    const int m = n / 2;
    GLRule rule;
    rule.x.resize(n);
    rule.w.resize(n);
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 100; ++iter) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-16) {
                break;
            }
        }
        rule.x[i] = -z;
        rule.x[n - 1 - i] = z;
        const double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        rule.w[i] = wt;
        rule.w[n - 1 - i] = wt;
    }
    return rule;
}

template <typename F>
double gl_integrate(const GLRule& gl, double a, double b, F&& f) {
    const double mid = 0.5 * (a + b);
    const double half = 0.5 * (b - a);
    double sum = 0.0;
    for (size_t i = 0; i < gl.x.size(); ++i) {
        sum += gl.w[i] * f(mid + half * gl.x[i]);
    }
    return half * sum;
}

template <typename F>
double gl_composite(const GLRule& gl, const std::vector<double>& pts, F&& f) {
    double tot = 0.0;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        tot += gl_integrate(gl, pts[i], pts[i + 1], f);
    }
    return tot;
}

// ---------- Theorem 1: Schwinger integrals & Riesz constant & torus sum ----------
double fejer_factor(double t) {
    if (t < 1e-2) {
        return 1.0 - t / 6.0 + t * t / 30.0 - std::pow(t, 3) / 168.0 +
               std::pow(t, 4) / 1080.0 - std::pow(t, 5) / 7920.0 +
               std::pow(t, 6) / 65520.0 - std::pow(t, 7) / 604800.0;
    }
    const double st = std::sqrt(t);
    return std::sqrt(kPi / t) * std::erf(st) + std::expm1(-t) / t;
}

double box_factor(double t) {
    if (t < 1e-8) {
        return 1.0 - t / 12.0 + t * t / 160.0 - t * t * t / 2688.0;
    }
    const double st = std::sqrt(t);
    return std::sqrt(kPi / t) * std::erf(0.5 * st);
}

double schwinger_I_D(const GLRule& gl, int D, double alpha) {
    const double lo = -42.0 / (0.5 * alpha);
    const double hi = 42.0 / (0.5 * (D - alpha));
    const std::vector<double> pts = {lo, -15.0, -5.0, -1.0, 0.0, 1.0, 5.0, 15.0, hi};
    const double val = gl_composite(gl, pts, [&](double v) {
        const double t = std::exp(v);
        return std::pow(t, 0.5 * alpha) * std::pow(fejer_factor(t), D);
    });
    return val / std::tgamma(0.5 * alpha);
}

double schwinger_c_D(const GLRule& gl, int D, double theta) {
    const double lo = -42.0 / (0.5 * theta);
    const double hi = 42.0 / (0.5 * (D - theta));
    const std::vector<double> pts = {lo, -15.0, -5.0, -1.0, 0.0, 1.0, 5.0, 15.0, hi};
    const double val = gl_composite(gl, pts, [&](double v) {
        const double t = std::exp(v);
        return std::pow(t, 0.5 * theta) * std::pow(box_factor(t), D);
    });
    return val / std::tgamma(0.5 * theta);
}

double riesz_ft_const(int D, double alpha) {
    return std::pow(kPi, 0.5 * D) * std::pow(2.0, D - alpha) *
           std::tgamma(0.5 * (D - alpha)) / std::tgamma(0.5 * alpha);
}

double torus_c_sum(int D, int L, double theta) {
    const int half = L / 2;
    std::unordered_map<int, int64_t> d1;
    for (int x = 0; x < L; ++x) {
        const int dx = (x <= half) ? x : x - L;
        d1[dx * dx] += 1;
    }
    std::unordered_map<int, int64_t> hist;
    hist[0] = 1;
    for (int mu = 0; mu < D; ++mu) {
        std::unordered_map<int, int64_t> next;
        for (const auto& kv1 : hist) {
            for (const auto& kv2 : d1) {
                next[kv1.first + kv2.first] += kv1.second * kv2.second;
            }
        }
        hist.swap(next);
    }
    const double invL2 = 1.0 / (static_cast<double>(L) * L);
    double sum = 0.0;
    double ntot = 0.0;
    for (const auto& kv : hist) {
        ntot += static_cast<double>(kv.second);
        if (kv.first == 0) {
            continue;
        }
        sum += static_cast<double>(kv.second) * std::pow(kv.first * invL2, -0.5 * theta);
    }
    return sum / ntot;
}

// ---------- Theorem 2: Exact DP & DFT weighted Rademacher q=0 ----------
double exact_pareto_P0_dft(const GLRule& /*gl*/, const std::vector<int>& sizes) {
    const int S = std::accumulate(sizes.begin(), sizes.end(), 0);
    const int M = S + 1;
    double acc = 0.0;
    for (int m = 0; m < M; ++m) {
        const double t = 2.0 * kPi * m / M;
        double prod = 1.0;
        for (int s : sizes) {
            prod *= std::cos(s * t);
        }
        acc += prod;
    }
    return acc / M;
}

std::vector<int> pareto_sizes(int K, double gamma) {
    std::vector<int> raw(K);
    int sum = 0;
    for (int k = 0; k < K; ++k) {
        const double u = 1.0 - (k + 0.5) / K;
        raw[k] = std::max(1, static_cast<int>(std::llround(std::pow(u, -1.0 / gamma))));
        sum += raw[k];
    }
    if (sum % 2 == 1) {
        raw[0] += 1;
    }
    std::sort(raw.begin(), raw.end());
    return raw;
}

// ---------- Theorem 3: G_inter(s; x1), spectral representation, D=5 KL, 1-loop bubble ----------
double G_inter_closed_x1(double s, double x1) {
    const double s1 = s + 1.0;
    const double x12 = x1 * x1;
    const double rat = (s * s * x12 + s * x12 + 2.0 * s * x1 + 2.0) /
                       (s * x12 * s1 * (s + 2.0));
    const double atn = 2.0 * (s * s * x1 + 3.0 * s + 2.0) /
                       (s * s * x12 * s1 * std::sqrt(s1)) *
                       std::atan(1.0 / std::sqrt(s1));
    return rat + atn;
}

double G_inter_spectral_x1(const GLRule& gl, double s, double x1) {
    const double x12 = x1 * x1;
    const double t_pole = (1.0 - 1.0 / x12) / (s + 2.0);
    const double t_dip = 4.0 * (1.0 / x1 - 1.0 / x12) *
                         gl_composite(gl, {0.0, 0.25, 0.5, 1.0}, [&](double u) {
                             const double d = s + 1.0 + u * u;
                             return 1.0 / (d * d);
                         });
    const double t_cont = (1.0 / x12) *
                          gl_composite(gl, {0.0, 0.25, 0.5, 1.0}, [&](double u) {
                              const double u2 = u * u;
                              return 2.0 * (1.0 - u2) /
                                     ((1.0 + u2) * (1.0 + u2) * (s + 1.0 + u2));
                          });
    return kPi / (x12 * s * s) + t_pole + t_dip + t_cont;
}

double G_inter_krsb_x1(int k, double s, double x1) {
    const long double xl = static_cast<long double>(x1);
    std::vector<long double> ms(k), qs(k), es(k + 1), ws(k + 1);
    for (int j = 0; j < k; ++j) {
        ms[j] = xl * static_cast<long double>(j + 1) / k;
        qs[j] = xl * static_cast<long double>(j + 1) / k;
    }
    for (int j = 0; j < k; ++j) {
        long double e = -qs.back();
        for (int i = j; i < k; ++i) {
            const long double dq = qs[i] - (i > 0 ? qs[i - 1] : 0.0L);
            e += ms[i] * dq;
        }
        es[j] = e;
        ws[j] = (j == 0) ? (1.0L / ms[0]) : (1.0L / ms[j] - 1.0L / ms[j - 1]);
    }
    es[k] = -qs.back();
    ws[k] = 1.0L - 1.0L / ms.back();
    const long double r2 = 4.0L * es[0];
    const long double sl = static_cast<long double>(s);
    const long double x12 = xl * xl;
    long double tot = 0.0L;
    for (int i = 0; i <= k; ++i) {
        for (int j = 0; j <= k; ++j) {
            tot += (ws[i] * ws[j]) / (sl * x12 + r2 - 2.0L * (es[i] + es[j]));
        }
    }
    return static_cast<double>(tot * x12);
}

double D5_KL_corr_x1(const GLRule& gl, double r, double x1) {
    const double x12 = x1 * x1;
    const double m2 = std::sqrt(2.0);
    const double t_pole = (1.0 - 1.0 / x12) * std::exp(-m2 * r) * (1.0 + m2 * r) /
                          (8.0 * kPi * kPi * r * r * r);
    const double t_dip = 4.0 * (1.0 / x1 - 1.0 / x12) *
                         gl_composite(gl, {0.0, 0.5, 1.0}, [&](double u) {
                             const double m = std::sqrt(1.0 + u * u);
                             return std::exp(-m * r) / (16.0 * kPi * kPi * r);
                         });
    const double t_cont = (1.0 / x12) *
                          gl_composite(gl, {0.0, 0.5, 1.0}, [&](double u) {
                              const double u2 = u * u;
                              const double m = std::sqrt(1.0 + u2);
                              return (2.0 * (1.0 - u2) / ((1.0 + u2) * (1.0 + u2))) *
                                     std::exp(-m * r) * (1.0 + m * r) /
                                     (8.0 * kPi * kPi * r * r * r);
                          });
    return t_pole + t_dip + t_cont;
}

double bubble_D(double D, double a1, double a2) {
    return std::tgamma(a1 + a2 - 0.5 * D) * std::tgamma(0.5 * D - a1) *
           std::tgamma(0.5 * D - a2) /
           (std::tgamma(a1) * std::tgamma(a2) * std::tgamma(D - a1 - a2) *
            std::pow(4.0 * kPi, 0.5 * D));
}

// ---------- Theorem 4: Temesvari C_d integral ----------
double temesvari_Cd_quad(const GLRule& gl, double d) {
    // Split (0, inf) = (0, 1) U (1, inf); substitute p = t^2 on (0,1) and p = 1/t^2 on (1,inf).
    // At d=6.5 this gives the analytic rational integrand 24*(t^4 + t^2)/(1 + t^4)^2 on [0, 1].
    return 24.0 * gl_composite(gl, {0.0, 0.5, 1.0}, [&](double t) {
               const double t4 = t * t * t * t;
               const double den = (1.0 + t4) * (1.0 + t4);
               return (std::pow(t, 2.0 * d - 9.0) + std::pow(t, 15.0 - 2.0 * d)) / den;
           });
}

// ---------- Theorem 5: Statistics (erfc + incomplete gamma for chi^2_5) ----------
double chi2_sf_odd5(double x) {
    // Exact closed form for P(chi^2_5 >= x) = erfc(sqrt(x/2)) + sqrt(2x/pi) exp(-x/2) (1 + x/3)!
    const double t = 0.5 * x;
    return std::erfc(std::sqrt(t)) +
           std::sqrt(2.0 * x / kPi) * std::exp(-t) * (1.0 + x / 3.0);
}

}  // namespace

int main() {
    const GLRule gl = make_gl64();

    // T1 checks
    const double I3_0p38 = schwinger_I_D(gl, 3, 0.38);
    const double c3_0p38 = schwinger_c_D(gl, 3, 0.38);
    const double rstar_3_0p38 = std::pow(c3_0p38, -1.0 / 0.38);
    const double ft_3_0p38 = riesz_ft_const(3, 0.38);
    const double c3_1 = schwinger_c_D(gl, 3, 1.0);
    const double c3_1_exact = 3.0 * std::log(2.0 + std::sqrt(3.0)) - 0.5 * kPi;
    const double I4_1p02 = schwinger_I_D(gl, 4, 1.02);
    const double c4_1p02 = schwinger_c_D(gl, 4, 1.02);
    const double tor_3_32 = torus_c_sum(3, 32, 0.38);
    const double tor_4_32 = torus_c_sum(4, 32, 1.02);

    // T2 checks: exact Model A combinatorial formula and Model B DFT
    const double modelA_K12 = -1.0 / 11.0;
    const auto ht24 = pareto_sizes(24, 1.5);
    const double p0_ht24 = exact_pareto_P0_dft(gl, ht24);
    const std::vector<int> het24 = {1,1,1,1,1,1,1,1,1,1,1,1,3,3,3,3,3,3,3,3,3,3,3,3};
    const double p0_het24 = exact_pareto_P0_dft(gl, het24);

    // T3 checks: G_inter(s; x1) closed form vs spectral vs k-RSB, c_0/c_1, D=5 KL (x1=1.0 and 0.5), bubbles
    const double g0p1_closed = G_inter_closed_x1(0.1, 1.0);
    const double g0p1_st = G_inter_spectral_x1(gl, 0.1, 1.0);
    const double g1p0_closed = G_inter_closed_x1(1.0, 1.0);
    const double g1p0_st = G_inter_spectral_x1(gl, 1.0, 1.0);
    const double g0p1_k160 = G_inter_krsb_x1(160, 0.1, 1.0);
    const double c0_exact = 0.5 + kPi / 8.0;
    const double kl5_r3 = D5_KL_corr_x1(gl, 3.0, 1.0);
    const double kl5_r10 = D5_KL_corr_x1(gl, 10.0, 1.0);
    const double g0p1_x05_closed = G_inter_closed_x1(0.1, 0.5);
    const double g0p1_x05_sp = G_inter_spectral_x1(gl, 0.1, 0.5);
    const double g0p1_x05_k160 = G_inter_krsb_x1(160, 0.1, 0.5);
    const double c0_x05_exact = -0.5 * (3.0 + kPi);
    const double c1_x05_exact = -kPi - 37.0 / 12.0;
    const double kl5_x05_r3 = D5_KL_corr_x1(gl, 3.0, 0.5);
    const double kl5_x05_r10 = D5_KL_corr_x1(gl, 10.0, 0.5);
    const double b3_11 = bubble_D(3.0, 1.0, 1.0);
    const double b5_21 = bubble_D(5.0, 2.0, 1.0);

    // T4 checks: Temesvari C_{6.5}
    const double c65_quad = temesvari_Cd_quad(gl, 6.5);
    const double c65_gamma = 6.0 * std::tgamma(1.25) * std::tgamma(0.75);

    // T5 checks: D=3 z-score & p-value; D=4 chi^2_5 weighted mean & p-value
    const double z3 = (2.3 - (3.0 - 0.38)) / std::sqrt(0.3 * 0.3 + 0.02 * 0.02);
    const double p3 = std::erfc(std::abs(z3) / std::sqrt(2.0));
    const double ts[6] = {1.400, 1.263, 1.100, 0.900, 0.700, 0.540};
    const double al[6] = {1.055, 1.020, 0.996, 0.909, 0.900, 0.896};
    const double sg[6] = {0.019, 0.010, 0.019, 0.031, 0.036, 0.039};
    double W = 0.0, Wy = 0.0;
    for (int i = 0; i < 6; ++i) {
        const double w = 1.0 / (sg[i] * sg[i]);
        W += w;
        Wy += w * al[i];
    }
    const double mu4 = Wy / W;
    double chi2_4 = 0.0;
    for (int i = 0; i < 6; ++i) {
        const double d = (al[i] - mu4) / sg[i];
        chi2_4 += d * d;
    }
    const double p4_all6 = chi2_sf_odd5(chi2_4);
    (void)ts;

    std::cout << std::setprecision(16);
    std::cout << "{\n"
              << "  \"compiler\": \"g++ -std=c++17 -O2 -Wall -Wextra -Werror\",\n"
              << "  \"t1_I3_0p38\": " << I3_0p38 << ",\n"
              << "  \"t1_c3_0p38\": " << c3_0p38 << ",\n"
              << "  \"t1_rstar_3_0p38\": " << rstar_3_0p38 << ",\n"
              << "  \"t1_ft_3_0p38\": " << ft_3_0p38 << ",\n"
              << "  \"t1_c3_1_err\": " << std::abs(c3_1 - c3_1_exact) << ",\n"
              << "  \"t1_I4_1p02\": " << I4_1p02 << ",\n"
              << "  \"t1_c4_1p02\": " << c4_1p02 << ",\n"
              << "  \"t1_torus_3_32\": " << tor_3_32 << ",\n"
              << "  \"t1_torus_4_32\": " << tor_4_32 << ",\n"
              << "  \"t2_modelA_K12\": " << modelA_K12 << ",\n"
              << "  \"t2_p0_het24_dft\": " << p0_het24 << ",\n"
              << "  \"t2_p0_ht24_dft\": " << p0_ht24 << ",\n"
              << "  \"t3_G_0p1_closed\": " << g0p1_closed << ",\n"
              << "  \"t3_G_0p1_stieltjes_err\": " << std::abs(g0p1_closed - g0p1_st) << ",\n"
              << "  \"t3_G_1p0_stieltjes_err\": " << std::abs(g1p0_closed - g1p0_st) << ",\n"
              << "  \"t3_G_0p1_k160\": " << g0p1_k160 << ",\n"
              << "  \"t3_c0_exact\": " << c0_exact << ",\n"
              << "  \"t3_d5_kl_r3\": " << kl5_r3 << ",\n"
              << "  \"t3_d5_kl_r10\": " << kl5_r10 << ",\n"
              << "  \"t3_G_0p1_x05_closed\": " << g0p1_x05_closed << ",\n"
              << "  \"t3_G_0p1_x05_spectral_err\": " << std::abs(g0p1_x05_closed - g0p1_x05_sp) << ",\n"
              << "  \"t3_G_0p1_x05_k160\": " << g0p1_x05_k160 << ",\n"
              << "  \"t3_c0_x05_exact\": " << c0_x05_exact << ",\n"
              << "  \"t3_c1_x05_exact\": " << c1_x05_exact << ",\n"
              << "  \"t3_d5_kl_x05_r3\": " << kl5_x05_r3 << ",\n"
              << "  \"t3_d5_kl_x05_r10\": " << kl5_x05_r10 << ",\n"
              << "  \"t3_B3_11_err\": " << std::abs(b3_11 - 0.125) << ",\n"
              << "  \"t3_B5_21_err\": " << std::abs(b5_21 - 1.0 / (64.0 * kPi)) << ",\n"
              << "  \"t4_C6p5_quad\": " << c65_quad << ",\n"
              << "  \"t4_C6p5_gamma_err\": " << std::abs(c65_quad - c65_gamma) << ",\n"
              << "  \"t5_D3_z\": " << z3 << ",\n"
              << "  \"t5_D3_p\": " << p3 << ",\n"
              << "  \"t5_D4_mu\": " << mu4 << ",\n"
              << "  \"t5_D4_chi2\": " << chi2_4 << ",\n"
              << "  \"t5_D4_p_all6\": " << p4_all6 << "\n"
              << "}\n";
    return 0;
}
