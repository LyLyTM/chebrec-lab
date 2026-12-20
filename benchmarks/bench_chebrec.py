"""Benchmarks for chebrec-lab: 15 tables probing arXiv:2612.28326.

Run: python3 benchmarks/bench_chebrec.py
"""

import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chebrec_lab.core import (  # noqa: E402
    BEAM_SENSORS, beam_mode, gram, h_radius, interior_tail_norm, interior_tau,
    min_eigenvalue_symmetric, mu, m_of_q, null_vector, odd_double_factorial,
    prescribed_moment_norm, psi_rows, rate_exponent, remainder_mode_values,
    tail_norm, tail_norm_limit_ratio, w_j, worst_case_error,
    zero_moment_witness,
)


def table(title):
    print(f"\n=== {title} ===")


def main():
    table("1. m = floor((q-1)/2) and Theorem 2.2 rates e_ell(N) ~ N^exp")
    for q in range(1, 11):
        m = m_of_q(q)
        exps = ", ".join(f"ell={ell}: {rate_exponent(q, ell)}" for ell in range(m + 1))
        print(f"q={q:2d} m={m}  {exps}")

    table("2. Endpoint decay: k^(2j) |mu_j(k)| -> (2j-1)!!  (Lemma 3.1)")
    for j in (1, 2, 3, 4):
        vals = [abs(float(mu(j, k))) * k ** (2 * j) for k in (20, 50, 100, 400)]
        print(f"j={j} (2j-1)!!={odd_double_factorial(j):4d}  " +
              " ".join(f"{v:.4f}" for v in vals))

    table("3. Tail norm (sum_{k>=N} b_jk^2)^1/2 / w_j -> c(2j-1)!!/sqrt(4j-1)")
    for j in (1, 2, 3):
        vals = [tail_norm(j, N) / w_j(j, N) for N in (32, 128, 512, 2048)]
        print(f"j={j} limit={tail_norm_limit_ratio(j):.4f}  " +
              " ".join(f"{v:.4f}" for v in vals))

    table("4. Remainder mode: k^q ||E_k||_inf bounded (Lemma 3.1)")
    thetas = [math.pi * i / 400 for i in range(401)]
    for q in (2, 3, 4, 5, 6, 8):
        vals = []
        for k in (40, 80, 160, 320):
            norm = max(abs(v) for v in remainder_mode_values(q, k, thetas))
            vals.append(norm * k ** q)
        print(f"q={q}  " + " ".join(f"{v:.3f}" for v in vals))

    table("5. q=6 worst-case error vs paper Table 1 (prefix / M1 / M1+M2)")
    paper = {
        0: [2.055e-3, 6.983e-4, 2.431e-4, 8.535e-5, 3.008e-5, 1.062e-5],
        1: [4.305e-5, 3.475e-6, 2.964e-7, 2.579e-8, 2.263e-9, 1.993e-10],
        2: [1.477e-6, 2.815e-8, 5.874e-10, 1.266e-11, 2.765e-13, 6.076e-15],
    }
    Ns = [16, 32, 64, 128, 256, 512]
    for ell in range(3):
        vals = [worst_case_error(6, N, ell) for N in Ns]
        ratios = [v / p for v, p in zip(vals, paper[ell])]
        slope = math.log2(vals[-2] / vals[-1])
        print(f"ell={ell} slope={slope:.2f} ratio-to-paper " +
              " ".join(f"{r:.4f}" for r in ratios))

    table("6. q=4: N coefficients vs (N-1) coefficients + exact M_1 (gain ~ N^2)")
    for N in (32, 64, 128, 256):
        base = worst_case_error(4, N, 0)
        swapped = worst_case_error(4, N - 1, 1)
        print(f"N={N:4d} base={base:.3e} swapped={swapped:.3e} "
              f"gain={base / swapped:.1f} gain/N^2={base / swapped / N ** 2:.4f}")

    table("7. q=6 sensor pairs (1,0)+(1,t), eps=N^-6: near-dependent rows lose 2 orders")
    for N in (32, 64, 128, 256):
        s = [w_j(1, N), w_j(2, N)]
        eps = N ** -6.0
        h_bad = h_radius(s, [[1.0, 0.0], [1.0, N ** -3.0]], [eps, eps])
        h_good = h_radius(s, [[1.0, 0.0], [1.0, 1.0]], [eps, eps])
        h_one = h_radius(s, [[1.0, 0.0]], [0.0])
        print(f"N={N:4d} h(t=N^-3)={h_bad:.3e} h(t=1)={h_good:.3e} "
              f"h(M1 only)={h_one:.3e} ratio bad/good={h_bad / h_good:.3e} "
              f"(N^2={N * N})")

    table("8. Direct sensors: h = max_j min(s_j, eps_j); error sum form (2.2)")
    N, q = 128, 8
    s = [w_j(j, N) for j in range(1, m_of_q(q) + 1)]
    for scale in (0.0, 0.01, 0.1, 1.0, 10.0):
        eps = [scale * sj for sj in s]
        G = [[1.0 if i == j else 0.0 for j in range(len(s))] for i in range(len(s))]
        h = h_radius(s, G, eps) if scale > 0 else 0.0
        print(f"eps={scale:5.2f}*s  h={h:.3e}  sum min(eps_j,w_j)="
              f"{sum(min(e, sj) for e, sj in zip(eps, s)):.3e}  r={N ** (0.5 - q):.3e}")

    table("9. Beam sensors (Corollary 6.3): exact rows, hidden shear direction")
    t = Fraction(1)
    u = [t, 0, 0, 0, -t, 0, 0, 0]
    for name, row in BEAM_SENSORS.items():
        print(f"{name:16s} row={[str(v) for v in row]}  reading on (t,0,0,0,-t,0,0,0)="
              f"{sum(a * b for a, b in zip(row, u))}")
    ok = all(sum(a * b for a, b in zip(row, beam_mode(k)["moments"]))
             == beam_mode(k)[name]
             for k in range(25) for name, row in BEAM_SENSORS.items())
    print(f"rows verified exactly on modes k=0..24: {ok}")

    table("10. Lemma 3.3(a): Gram min eigenvalue gamma_q on block [N, 2N)")
    for q in (3, 5, 7, 9, 11):
        vals = [min_eigenvalue_symmetric(gram(psi_rows(q, N)))
                for N in (64, 256, 1024)]
        print(f"q={q:2d} m={m_of_q(q)}  " + " ".join(f"{v:.3e}" for v in vals))

    table("11. Lemma 3.3(d): zero-moment witness |U(Sz)| / rho, rho=N^(1/2-q)")
    for q in (3, 4, 6, 8):
        vals = []
        for N in (64, 128, 256, 512):
            val, rho = zero_moment_witness(q, N)
            vals.append(val / rho)
        print(f"q={q}  " + " ".join(f"{v:.4f}" for v in vals))

    table("12. Lemma 3.3(b): prescribed moments, ||a|| / max_j |u_j|/w_j")
    for q in (5, 6, 7, 8, 9):
        N = 256
        u = [w_j(j, N) * (1 if j % 2 else -1) for j in range(1, m_of_q(q) + 1)]
        norm, scale = prescribed_moment_norm(q, N, u)
        print(f"q={q} m={m_of_q(q)} ratio={norm / scale:.3f}")

    table("13. Interior vs endpoint decay (Sec. 7): |tau| k^j bounded, |mu| k^(2j) const")
    theta = math.pi / 3
    for j in (1, 2, 3):
        rows = []
        for k in (100, 200, 400, 800):
            rows.append((abs(interior_tau(j, k, theta)) * k ** j,
                         abs(float(mu(j, k))) * k ** (2 * j)))
        print(f"j={j} interior k^j|tau|: " + " ".join(f"{a:.3f}" for a, _ in rows) +
              "   endpoint k^(2j)|mu|: " + " ".join(f"{b:.3f}" for _, b in rows))

    table("14. Interior tail norm / ((sin theta)^j N^(1/2-j))  (Proposition 7.1)")
    for j in (1, 2):
        for theta in (math.pi / 6, math.pi / 3, math.pi / 2):
            vals = [interior_tail_norm(j, N, theta) /
                    (math.sin(theta) ** j * N ** (0.5 - j)) for N in (128, 512)]
            print(f"j={j} theta={theta:.3f}  " + " ".join(f"{v:.4f}" for v in vals))

    table("15. Adaptive lower bound: ell<m readings leave a kernel direction; delta floor")
    for q in (5, 7, 9):
        m = m_of_q(q)
        # generic (ell x m) measurement matrix with ell = m-1
        G = [[Fraction((i + 1) ** (j + 1) + i * j) for j in range(m)]
             for i in range(m - 1)]
        x = null_vector(G)
        print(f"q={q} m={m} ell={m - 1} kernel vector={[str(v) for v in x]} "
              f"check={[str(sum(a * b for a, b in zip(row, x))) for row in G]}")
    N, q = 256, 6
    for delta in (0.0, 1e-9, 1e-7, 1e-5, 1e-3):
        r = N ** (0.5 - q) + delta
        s = [w_j(j, N) + delta for j in (1, 2)]
        h = h_radius(s, [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0])
        print(f"delta={delta:.0e} r+h (exact M1,M2) = {r + h:.3e} "
              f"(delta floor dominates: {delta > N ** (0.5 - q)})")


if __name__ == "__main__":
    main()
