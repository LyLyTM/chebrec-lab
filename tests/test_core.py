import math
import unittest
from fractions import Fraction

import chebrec_lab.core as core
from chebrec_lab.core import (
    BEAM_SENSORS, C, L_phi, a_step_cheb, aq_cheb_coeffs, b_over_c,
    bplus_over_c, beam_mode, beta, cheb_T, decomposition, eval_cheb_coeffs,
    gram, h_direct, h_radius, interior_tail_norm, interior_tau, iterated,
    mean_L, min_eigenvalue_symmetric, moments_from_means, mu, m_of_q,
    null_vector, odd_double_factorial, phi, poly_A, poly_J, poly_add,
    poly_deriv, poly_eval, poly_scale, prescribed_moment_norm, psi_rows,
    rate_exponent, remainder_mode_values, tail_norm, tail_norm_limit_ratio,
    w_j, worst_case_error, zero_moment_witness,
)


class TestExactObjects(unittest.TestCase):
    def test_odd_double_factorial(self):
        self.assertEqual([odd_double_factorial(j) for j in range(6)],
                         [1, 1, 3, 15, 105, 945])

    def test_mu_recurrence(self):
        # mu_{i+1}(k) = mu_i(k+1)/(2(k+1)) - mu_i(k-1)/(2(k-1))  (proof of Lemma 3.1)
        for i in range(0, 6):
            for k in range(i + 2, 30):
                lhs = mu(i + 1, k)
                rhs = mu(i, k + 1) / (2 * (k + 1)) - mu(i, k - 1) / (2 * (k - 1))
                self.assertEqual(lhs, rhs)

    def test_mu_matches_A_power(self):
        for i in range(0, 7):
            for k in [0, 1, 2, 3, 7, 12]:
                Ai = iterated(cheb_T(k), poly_A, i)
                self.assertEqual(poly_eval(Ai, Fraction(-1)),
                                 mu(i, k) if k > i else poly_eval(Ai, Fraction(-1)))
                if k > i:
                    self.assertEqual(poly_eval(Ai, Fraction(-1)), mu(i, k))
                    # reflection: (A^i T_k)(1) = (-1)^{i+k} mu_i(k)
                    self.assertEqual(poly_eval(Ai, Fraction(1)),
                                     Fraction((-1) ** (i + k)) * mu(i, k))

    def test_b_and_bplus(self):
        for j in range(1, 6):
            for k in range(j + 1, 25):
                self.assertEqual(b_over_c(j, k), -Fraction((-1) ** k) * beta(j, k))
                self.assertEqual(bplus_over_c(j, k), Fraction((-1) ** j) * beta(j, k))
                self.assertEqual(abs(b_over_c(j, k)), abs(bplus_over_c(j, k)))

    def test_decomposition_1_1(self):
        for q in range(1, 9):
            for k in [0, 1, 2, 3, 5, 9, 17]:
                f, Aq, M = decomposition(q, k)
                rec = Aq
                for j in range(1, q + 1):
                    rec = poly_add(rec, poly_scale(phi(q - j), M[j - 1]))
                self.assertEqual(core._trim(rec), core._trim(f))
                # A^q T_k has zero mean; f and its derivatives vanish at -1
                self.assertEqual(mean_L(Aq), 0)
                d = f
                for _ in range(q):
                    self.assertEqual(poly_eval(d, Fraction(-1)), 0)
                    d = poly_deriv(d)
                self.assertEqual(core._trim(d), core._trim(cheb_T(k)))
                if k > q:
                    for j in range(1, q + 1):
                        self.assertEqual(M[j - 1], b_over_c(j, k))

    def test_L_phi(self):
        self.assertEqual([L_phi(d) for d in range(6)],
                         [Fraction(1), Fraction(1), Fraction(3, 4),
                          Fraction(5, 12), Fraction(35, 192), Fraction(21, 320)])

    def test_moments_from_means(self):
        # eq. (1.2); q = 6 example: M_1 = L(f^{(5)}), M_2 = L(f^{(4)} - f^{(5)})
        for q in range(3, 10):
            for k in [q + 1, q + 4, 20]:
                f, _Aq, M = decomposition(q, k)
                means = [mean_L(iterated(f, poly_deriv, q - j))
                         for j in range(1, m_of_q(q) + 1)]
                self.assertEqual(moments_from_means(q, means), M[:m_of_q(q)])
        f, _Aq, M = decomposition(6, 11)
        self.assertEqual(M[0], mean_L(iterated(f, poly_deriv, 5)))
        self.assertEqual(M[1], mean_L(iterated(f, poly_deriv, 4)) - M[0])

    def test_a_step_cheb(self):
        # AT_k formula and agreement with power-basis A evaluated on a grid
        for k in range(0, 15):
            coeffs = a_step_cheb({k: 1.0})
            Ap = poly_A(cheb_T(k))
            for i in range(9):
                theta = math.pi * i / 8
                self.assertAlmostEqual(
                    eval_cheb_coeffs(coeffs, theta),
                    float(poly_eval(Ap, Fraction(math.cos(theta)).limit_denominator(10 ** 12))),
                    places=9)

    def test_aq_modes_stay_local(self):
        # A^q T_k contains only modes k-q..k+q (Section 2)
        for q in range(1, 8):
            coeffs = aq_cheb_coeffs(q, 30)
            self.assertTrue(all(30 - q <= n <= 30 + q for n in coeffs))
            self.assertTrue(all((n - 30 - q) % 2 == 0 for n in coeffs))


class TestRatesAndLP(unittest.TestCase):
    def test_m_and_rates(self):
        self.assertEqual([m_of_q(q) for q in range(1, 11)],
                         [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        # table in Section 2 of the paper
        self.assertEqual(rate_exponent(4, 0), Fraction(-3, 2))
        self.assertEqual(rate_exponent(4, 1), Fraction(-7, 2))
        self.assertEqual(rate_exponent(6, 0), Fraction(-3, 2))
        self.assertEqual(rate_exponent(6, 1), Fraction(-7, 2))
        self.assertEqual(rate_exponent(6, 2), Fraction(-11, 2))
        self.assertEqual(rate_exponent(2, 0), Fraction(-3, 2))
        self.assertEqual(rate_exponent(1, 0), Fraction(-1, 2))
        # m is the largest integer strictly below q/2
        for q in range(1, 30):
            self.assertLess(m_of_q(q), Fraction(q, 2))
            self.assertGreaterEqual(m_of_q(q) + 1, Fraction(q, 2))

    def test_h_no_sensors(self):
        s = [Fraction(1, 10), Fraction(1, 1000), Fraction(1, 5)]
        self.assertEqual(h_radius(s, [], []), Fraction(1, 5))

    def test_h_direct_sensors(self):
        s = [Fraction(1, 10), Fraction(1, 1000)]
        eps = [Fraction(1, 100), Fraction(1, 10)]
        G = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
        self.assertEqual(h_radius(s, G, eps), h_direct(s, eps))
        self.assertEqual(h_direct(s, eps), Fraction(1, 100))
        # exact readings of all moments kill h
        self.assertEqual(h_radius(s, G, [Fraction(0), Fraction(0)]), 0)

    def test_h_q6_example_rows(self):
        # Section 2.1: rows (1,0), (1,t), tolerance eps each:
        # h = max(min(s1, eps), min(s2, eps/|t|)) up to the exact vertex value
        s = [Fraction(1, 100), Fraction(1, 10 ** 7)]
        t = Fraction(1, 1000)
        eps = Fraction(1, 10 ** 6)
        G = [[Fraction(1), Fraction(0)], [Fraction(1), t]]
        h = h_radius(s, G, [eps, eps])
        self.assertEqual(h, eps)  # u_1 capped by eps, u_2 by the box s_2 < eps
        # t = 0: second sensor useless even when exact
        G0 = [[Fraction(1), Fraction(0)], [Fraction(1), Fraction(0)]]
        self.assertEqual(h_radius(s, G0, [Fraction(0), Fraction(0)]), s[1])
        # well-conditioned pair (1,0), (1,1) with eps = N^-6, t = N^-3 scales
        N = 64
        sN = [Fraction(1, N) ** 3 * Fraction(1, 8), Fraction(1, N) ** 7 * Fraction(1, 8)]
        # use float scales w_j for the order comparison instead
        sf = [w_j(1, N), w_j(2, N)]
        h_bad = h_radius(sf, [[1.0, 0.0], [1.0, N ** -3.0]], [N ** -6.0, N ** -6.0])
        h_good = h_radius(sf, [[1.0, 0.0], [1.0, 1.0]], [N ** -6.0, N ** -6.0])
        self.assertGreater(h_bad / h_good, 100.0)  # two orders lost (paper Sec. 9.1)

    def test_null_vector_adaptive(self):
        # ell < m readings leave a hidden direction: kernel nontrivial
        G = [[Fraction(1), Fraction(2), Fraction(3)],
             [Fraction(0), Fraction(1), Fraction(-1)]]
        x = null_vector(G)
        self.assertIsNotNone(x)
        for row in G:
            self.assertEqual(sum(a * b for a, b in zip(row, x)), 0)
        self.assertIsNone(null_vector([[Fraction(1), 0], [0, Fraction(1)]]))

    def test_h_shear_direction(self):
        # u1 = -u1^+ annihilates the shear row M_1 + M_1^+ (Sec. 6, Cor. 6.3)
        s = [Fraction(1, 100), Fraction(1, 100)]
        G = [[Fraction(1), Fraction(1)]]
        self.assertEqual(h_radius(s, G, [Fraction(0)]), Fraction(1, 100))


class TestNumerics(unittest.TestCase):
    def test_tail_norm_ratio(self):
        for j in (1, 2, 3):
            ratios = [tail_norm(j, N) / w_j(j, N) for N in (64, 256, 1024)]
            limit = tail_norm_limit_ratio(j)
            self.assertLess(abs(ratios[-1] - limit), abs(ratios[0] - limit))
            self.assertAlmostEqual(ratios[-1], limit, delta=0.02 * limit)

    def test_remainder_mode_decay(self):
        thetas = [math.pi * i / 200 for i in range(201)]
        for q in (3, 4, 6):
            vals = []
            for k in (40, 80, 160):
                norm = max(abs(v) for v in remainder_mode_values(q, k, thetas))
                vals.append(norm * k ** q)
            # k^q ||E_k||_inf stays bounded (Lemma 3.1) and does not grow
            self.assertLess(max(vals), 20.0)
            self.assertLess(vals[-1], 2.0 * vals[0])

    def test_worst_case_q6_table1(self):
        # Table 1 of the paper (linear method, q = 6, delta = 0):
        # prefix only / exact M_1 / exact M_1, M_2 at N = 16..256.
        table = {
            0: [2.055e-3, 6.983e-4, 2.431e-4, 8.535e-5, 3.008e-5],
            1: [4.305e-5, 3.475e-6, 2.964e-7, 2.579e-8, 2.263e-9],
            2: [1.477e-6, 2.815e-8, 5.874e-10, 1.266e-11, 2.765e-13],
        }
        Ns = [16, 32, 64, 128, 256]
        for ell in range(3):
            vals = [worst_case_error(6, N, ell) for N in Ns]
            for v, ref in zip(vals, table[ell]):
                self.assertAlmostEqual(v / ref, 1.0, delta=0.01)
            slope = math.log2(vals[-2] / vals[-1])
            self.assertAlmostEqual(slope, [1.5, 3.5, 5.5][ell], delta=0.05)

    def test_q4_replacement_gain(self):
        # Replacing the last exact coefficient by M_1 gains a factor ~ N^2.
        for N in (64, 128):
            base = worst_case_error(4, N, 0)
            swapped = worst_case_error(4, N - 1, 1)
            ratio = base / swapped
            self.assertGreater(ratio, 0.05 * N * N)
            self.assertLess(ratio, 20.0 * N * N)

    def test_gram_lower_bound(self):
        # Lemma 3.3(a): Gram of psi_j on [N, 2N) bounded below, N-independent
        for q in (5, 6, 7, 8):
            mins = [min_eigenvalue_symmetric(gram(psi_rows(q, N)))
                    for N in (64, 256)]
            self.assertGreater(min(mins), 0.0005)
            self.assertAlmostEqual(mins[0], mins[1], delta=0.005)

    def test_prescribed_moments(self):
        # Lemma 3.3(b): ||a|| <= C_q max_j |u_j| / w_j with modest C_q
        for q in (6, 8):
            N = 128
            u = [w_j(j, N) for j in range(1, m_of_q(q) + 1)]
            norm, scale = prescribed_moment_norm(q, N, u)
            self.assertAlmostEqual(scale, 1.0)
            self.assertLess(norm, 5.0)

    def test_zero_moment_witness(self):
        # Lemma 3.3(d): |U(Sz)| >= theta_q rho with M(Sz) = 0
        for q in (4, 6, 8):
            ratios = []
            for N in (64, 256):
                val, rho = zero_moment_witness(q, N)
                ratios.append(val / rho)
            self.assertGreater(min(ratios), 0.01)
            self.assertAlmostEqual(ratios[0], ratios[1], delta=0.2 * ratios[1])

    def test_interior_vs_endpoint_decay(self):
        # endpoint contribution k^{-2j} vs interior k^{-j} (Sec. 2 and 7)
        j, theta = 2, math.pi / 3
        for k in (200, 400):
            endpoint = abs(float(mu(j, k))) * k ** (2 * j)
            self.assertAlmostEqual(endpoint, odd_double_factorial(j), delta=0.05)
            interior = abs(interior_tau(j, k, theta)) * k ** j
            self.assertLess(interior, 2.0)
            self.assertGreater(abs(interior_tau(j, k, theta)) * k ** (2 * j), 10.0)

    def test_interior_tail_norm(self):
        j, theta = 1, math.pi / 3
        ratios = [interior_tail_norm(j, N, theta) / (math.sin(theta) ** j * N ** (0.5 - j))
                  for N in (128, 512)]
        self.assertGreater(min(ratios), 0.1)
        self.assertLess(max(ratios), 2.0)
        self.assertAlmostEqual(ratios[0], ratios[1], delta=0.1)


class TestBeam(unittest.TestCase):
    def test_sensor_rows_exact(self):
        for k in range(0, 20):
            bm = beam_mode(k)
            for name, row in BEAM_SENSORS.items():
                self.assertEqual(sum(a * b for a, b in zip(row, bm["moments"])),
                                 bm[name], (k, name))

    def test_beam_boundary_conditions(self):
        for k in range(0, 12):
            w = beam_mode(k)["w"]
            w1, w2 = poly_deriv(w), poly_deriv(poly_deriv(w))
            w3 = poly_deriv(w2)
            self.assertEqual(poly_eval(w, Fraction(-1)), 0)
            self.assertEqual(poly_eval(w1, Fraction(-1)), 0)
            self.assertEqual(poly_eval(w2, Fraction(1)), 0)
            self.assertEqual(poly_eval(w3, Fraction(1)), 0)
            # w^{(4)} = T_k
            self.assertEqual(core._trim(iterated(w, poly_deriv, 4)),
                             core._trim(cheb_T(k)))

    def test_shear_row_has_no_M1plus_separation(self):
        # Corollary 6.3 mechanism: shear row is -(M_1 + M_1^+); the hidden
        # direction u_1 = -u_1^+ = t is annihilated, other sensors see 2t/8t/3.
        t = Fraction(3, 7)
        u = [t, 0, 0, 0, -t, 0, 0, 0]
        vals = {name: sum(a * b for a, b in zip(row, u))
                for name, row in BEAM_SENSORS.items()}
        self.assertEqual(vals["shear_root"], 0)
        self.assertEqual(vals["moment_root"], -2 * t)
        self.assertEqual(vals["tip_deflection"], Fraction(-8, 3) * t)
        self.assertEqual(vals["tip_rotation"], -2 * t)


if __name__ == "__main__":
    unittest.main()
