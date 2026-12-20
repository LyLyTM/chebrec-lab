"""Exact simulation of recovery of iterated antiderivatives from noisy
Chebyshev coefficients and boundary moments (arXiv:2612.28326).

Setup of the paper: p_0 = pi^{-1/2}, p_k = c T_k (c = sqrt(2/pi), k >= 1)
orthonormal for the weight (1-x^2)^{-1/2} on [-1, 1]; Jg(x) = int_{-1}^x g,
f = S a = sum_k a_k J^q p_k with ||a||_2 <= 1.  With Lg the weighted mean,
phi_d(x) = (1+x)^d / d! and the zero-mean antiderivative Ag = Jg - L(Jg),

    f = A^q f^{(q)} + sum_{j=1}^q M_j(f) phi_{q-j},   M_j(f) = -(A^j f^{(q)})(-1)

(eq. (1.1)).  Only the m = floor((q-1)/2) boundary moments M_1..M_m limit
recovery from the first N Chebyshev coefficients: the k-th mode contributes
b_{jk} = M_j(J^q p_k) = -c (-1)^k (2j-1)!! / prod_{v<=j} (k^2 - v^2)
(Lemma 3.1), of order k^{-2j}, so the unknown tail moves M_j by order
N^{1/2-2j} while the remainder after subtracting all m moments is of order
N^{1/2-q}.  Theorem 2.1: with extra readings z = G M + eta, |eta_i| <= eps_i,
and prefix noise ||xi||_2 <= delta, the minimax error is Theta(r + h) with
r = N^{1/2-q} + delta and h the max-norm radius (2.1) of the box/slab
intersection.  Theorem 2.2: with exact prefix, ell extra exact measurements
give rate N^{1/2-2(ell+1)} for ell < m and N^{1/2-q} for ell = m; m is the
largest integer strictly below q/2.  Corollary 6.3 (cantilever beam, q = 4):
tip deflection, tip rotation and root bending moment each improve the rate,
an exact root shear-force reading does not.

Everything rational is computed with fractions.Fraction: Chebyshev
polynomials in the power basis, J and A, the decomposition (1.1), the
triangular moment/mean relation (1.2), modal coefficients b_{jk} / c and
b^+_{jk} / c, the LP radius h by exact vertex enumeration, null vectors of
measurement matrices, and the beam sensor rows.  Floats are used only where
the paper itself is asymptotic: tail norms, worst-case errors of the linear
method (exact Cauchy-Schwarz at each x, maximised on a grid), Gram matrices
of Lemma 3.3 and interior-sensor tails.
"""

from fractions import Fraction
from itertools import combinations
import math

C = math.sqrt(2.0 / math.pi)  # normalisation of p_k = c T_k, k >= 1


# --------------------------------------------------------------------------
# Basic exact objects
# --------------------------------------------------------------------------

def odd_double_factorial(j):
    """(2j-1)!! with (-1)!! = 1 (j = 0)."""
    out = 1
    for v in range(1, j + 1):
        out *= 2 * v - 1
    return out


def beta(j, k):
    """beta_j(k) = (2j-1)!! / prod_{v=1}^j (k^2 - v^2), exact Fraction (k > j)."""
    if k <= j:
        raise ValueError("beta_j(k) formula needs k > j")
    den = 1
    for v in range(1, j + 1):
        den *= k * k - v * v
    return Fraction(odd_double_factorial(j), den)


def mu(i, k):
    """mu_i(k) = (A^i T_k)(-1) = (-1)^k (2i-1)!! / prod_{v<=i} (k^2-v^2) (3.3).

    Valid for k > i; mu_0(k) = (-1)^k.
    """
    if i == 0:
        return Fraction((-1) ** k)
    return Fraction((-1) ** k) * beta(i, k)


def b_over_c(j, k):
    """b_{jk} / c = M_j(J^q T_k) = -mu_j(k)  (Lemma 3.1, eq. (3.1)/(6.3))."""
    return -mu(j, k)


def bplus_over_c(j, k):
    """b^+_{jk} / c = M_j^+(J^q T_k) = (-1)^j beta_j(k)  (eq. (6.3))."""
    return Fraction((-1) ** j) * beta(j, k)


def m_of_q(q):
    """Number of boundary moments that matter: m = floor((q-1)/2)."""
    return (q - 1) // 2


def rate_exponent(q, ell):
    """Theorem 2.2: exponent of N in e_ell(N) for exact prefix data.

    ell < m: N^{1/2-2(ell+1)}; ell = m: N^{1/2-q}.  Returned as Fraction.
    """
    m = m_of_q(q)
    if not 0 <= ell <= m:
        raise ValueError("ell must satisfy 0 <= ell <= m")
    if ell < m:
        return Fraction(1, 2) - 2 * (ell + 1)
    return Fraction(1, 2) - q


def w_j(j, N):
    """Tail uncertainty scale of M_j: w_j = N^{1/2-2j} (float)."""
    return N ** (0.5 - 2 * j)


# --------------------------------------------------------------------------
# Polynomials in the power basis, exact Fraction coefficients (low to high)
# --------------------------------------------------------------------------

def _trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_add(p, q):
    n = max(len(p), len(q))
    return _trim([(p[i] if i < len(p) else Fraction(0)) +
                  (q[i] if i < len(q) else Fraction(0)) for i in range(n)])


def poly_scale(p, s):
    return _trim([s * a for a in p])


def poly_eval(p, x):
    out = Fraction(0)
    for a in reversed(p):
        out = out * x + a
    return out


def poly_deriv(p):
    if len(p) <= 1:
        return [Fraction(0)]
    return _trim([Fraction(i) * p[i] for i in range(1, len(p))])


def poly_J(p):
    """Jp(x) = int_{-1}^x p(t) dt, exact."""
    # antiderivative F with F' = p, then subtract F(-1)
    F = [Fraction(0)] + [p[i] / Fraction(i + 1) for i in range(len(p))]
    F[0] = -poly_eval(F, Fraction(-1))
    return _trim(F)


def mean_L(p):
    """Lg = pi^{-1} int_{-1}^1 g(x) (1-x^2)^{-1/2} dx for a polynomial g.

    L(x^{2r}) = C(2r, r) / 4^r, L(x^{odd}) = 0 (x = cos theta substitution).
    """
    out = Fraction(0)
    for i, a in enumerate(p):
        if i % 2 == 0:
            r = i // 2
            out += a * Fraction(math.comb(2 * r, r), 4 ** r)
    return out


def poly_A(p):
    """Zero-mean antiderivative Ag = Jg - L(Jg)."""
    Jp = poly_J(p)
    Jp[0] -= mean_L(Jp)
    return _trim(Jp)


def cheb_T(k):
    """T_k in the power basis, exact Fraction coefficients."""
    if k == 0:
        return [Fraction(1)]
    if k == 1:
        return [Fraction(0), Fraction(1)]
    t0, t1 = [Fraction(1)], [Fraction(0), Fraction(1)]
    for _ in range(2, k + 1):
        # T_{n} = 2x T_{n-1} - T_{n-2}
        two_x_t1 = [Fraction(0)] + [2 * a for a in t1]
        t0, t1 = t1, poly_add(two_x_t1, poly_scale(t0, Fraction(-1)))
    return t1


def phi(d):
    """phi_d(x) = (1+x)^d / d! in the power basis."""
    return [Fraction(math.comb(d, i), math.factorial(d)) for i in range(d + 1)]


def L_phi(d):
    """L(phi_d), exact.  L(phi_0) = 1, L(phi_1) = 1 (used for q = 6 example)."""
    return mean_L(phi(d))


def iterated(p, op, q):
    for _ in range(q):
        p = op(p)
    return p


def decomposition(q, k):
    """Exact decomposition (1.1) for one mode g = T_k (the factor c omitted).

    Returns (f, Aq_g, moments) with f = J^q T_k, Aq_g = A^q T_k and
    moments[j-1] = M_j = -(A^j T_k)(-1) for j = 1..q, so that
    f = Aq_g + sum_j M_j phi_{q-j} exactly.
    """
    g = cheb_T(k)
    f = iterated(g, poly_J, q)
    Aq = iterated(g, poly_A, q)
    moments = []
    Aj = g
    for _j in range(1, q + 1):
        Aj = poly_A(Aj)
        moments.append(-poly_eval(Aj, Fraction(-1)))
    return f, Aq, moments


def moments_from_means(q, means):
    """Solve the triangular system (1.2) for M_1..M_m from L(f^{(q-j)}).

    L(f^{(q-j)}) = M_j + sum_{i<j} (L phi_{j-i}) M_i.  `means[j-1]` is
    L(f^{(q-j)}); returns [M_1, ..., M_m] exactly.
    """
    m = m_of_q(q)
    M = []
    for j in range(1, m + 1):
        val = means[j - 1] - sum(L_phi(j - i) * M[i - 1] for i in range(1, j))
        M.append(val)
    return M


# --------------------------------------------------------------------------
# Chebyshev-coefficient form of A (float, for numerics)
# --------------------------------------------------------------------------

def a_step_cheb(coeffs):
    """One application of A to sum coeffs[n] T_n (dict n -> float).

    AT_0 = T_1, AT_1 = T_2 / 4, AT_k = T_{k+1}/(2(k+1)) - T_{k-1}/(2(k-1))
    for k >= 2 (Section 2 of the paper).
    """
    out = {}
    for n, a in coeffs.items():
        if a == 0.0:
            continue
        if n == 0:
            out[1] = out.get(1, 0.0) + a
        elif n == 1:
            out[2] = out.get(2, 0.0) + a / 4.0
        else:
            out[n + 1] = out.get(n + 1, 0.0) + a / (2.0 * (n + 1))
            out[n - 1] = out.get(n - 1, 0.0) - a / (2.0 * (n - 1))
    return out


def aq_cheb_coeffs(q, k):
    """Chebyshev coefficients of A^q T_k as dict mode -> float."""
    coeffs = {k: 1.0}
    for _ in range(q):
        coeffs = a_step_cheb(coeffs)
    return coeffs


def eval_cheb_coeffs(coeffs, theta):
    """sum a_n cos(n theta) = value at x = cos(theta)."""
    return sum(a * math.cos(n * theta) for n, a in coeffs.items())


# --------------------------------------------------------------------------
# Linear algebra helpers (exact Fraction and float share the code path)
# --------------------------------------------------------------------------

def solve_linear(A, b):
    """Solve A x = b by Gauss-Jordan; A is a list of rows.  Returns None if
    singular.  Works for Fraction (exact) and float (pivot threshold)."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    exact = any(isinstance(v, Fraction) for row in M for v in row)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if exact:
                if M[r][col] != 0:
                    piv = r
                    break
            elif abs(M[r][col]) > 1e-300:
                if piv is None or abs(M[r][col]) > abs(M[piv][col]):
                    piv = r
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [v / pv for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [v - factor * w for v, w in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def null_vector(G):
    """Exact nonzero vector in the kernel of G (list of Fraction rows), or
    None if the kernel is trivial.  Used for the adaptive lower bound:
    ell < m readings always leave a hidden direction in moment space."""
    if not G:
        return None
    rows = [list(r) for r in G]
    ncols = len(rows[0])
    pivots = []
    r = 0
    for col in range(ncols):
        piv = next((i for i in range(r, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][col]
        rows[r] = [v / pv for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [v - factor * w for v, w in zip(rows[i], rows[r])]
        pivots.append(col)
        r += 1
        if r == len(rows):
            break
    free = [c for c in range(ncols) if c not in pivots]
    if not free:
        return None
    x = [Fraction(0)] * ncols
    x[free[0]] = Fraction(1)
    for i, col in enumerate(pivots):
        x[col] = -rows[i][free[0]]
    return x


# --------------------------------------------------------------------------
# The LP radius h of Theorem 2.1, eq. (2.1), by vertex enumeration
# --------------------------------------------------------------------------

def _constraints(s, G, eps):
    """All constraints a.u <= bound: box |u_j| <= s_j and slabs |(Gu)_i| <= eps_i."""
    m = len(s)
    cons = []
    for j in range(m):
        e = [Fraction(0)] * m if isinstance(s[j], Fraction) else [0.0] * m
        e[j] = Fraction(1) if isinstance(s[j], Fraction) else 1.0
        cons.append((e, s[j]))
        cons.append(([-v for v in e], s[j]))
    for row, e_i in zip(G, eps):
        cons.append((list(row), e_i))
        cons.append(([-v for v in row], e_i))
    return cons


def lp_max(c, s, G, eps):
    """max c.u subject to |u_j| <= s_j, |(Gu)_i| <= eps_i, by enumerating
    vertices (intersections of m active constraints).  Exact for Fraction
    input, float otherwise.  Returns (value, argmax)."""
    m = len(s)
    if m == 0:
        zero = Fraction(0) if not c or isinstance(c[0], Fraction) else 0.0
        return zero, []
    cons = _constraints(s, G, eps)
    exact = isinstance(s[0], Fraction)
    tol = Fraction(0) if exact else 1e-12
    best_val = None
    best_u = None
    candidates = [[Fraction(0)] * m] if exact else [[0.0] * m]
    for active in combinations(range(len(cons)), m):
        A = [cons[i][0] for i in active]
        b = [cons[i][1] for i in active]
        u = solve_linear(A, b)
        if u is not None:
            candidates.append(u)
    for u in candidates:
        if all(sum(a * x for a, x in zip(row, u)) <= bound + tol
               for row, bound in cons):
            val = sum(a * x for a, x in zip(c, u))
            if best_val is None or val > best_val:
                best_val, best_u = val, u
    return best_val, best_u


def h_radius(s, G, eps):
    """h = max{||u||_inf : |u_j| <= s_j, |(Gu)_i| <= eps_i}  (eq. (2.1))."""
    m = len(s)
    if m == 0:
        return Fraction(0) if not s else 0.0
    exact = isinstance(s[0], Fraction)
    best = Fraction(0) if exact else 0.0
    for j in range(m):
        for sign in (1, -1):
            c = [Fraction(0)] * m if exact else [0.0] * m
            c[j] = Fraction(sign) if exact else float(sign)
            val, _ = lp_max(c, s, G, eps)
            if val > best:
                best = val
    return best


def h_direct(s, eps):
    """h for direct moment sensors G = I: max_j min(s_j, eps_j) (eq. (2.2)
    is the corresponding sum form for the error itself)."""
    return max(min(sj, ej) for sj, ej in zip(s, eps))


# --------------------------------------------------------------------------
# Tail norms, remainder modes, worst-case error of the linear method
# --------------------------------------------------------------------------

def tail_norm(j, N, K=None):
    """(sum_{k>=N} b_{jk}^2)^{1/2} truncated at K (default max(64N, N+4096)).

    Order N^{1/2-2j} by Lemma 3.1; the ratio to w_j tends to
    c (2j-1)!! / sqrt(4j-1).
    """
    if K is None:
        K = max(64 * N, N + 4096)
    total = 0.0
    for k in range(max(N, j + 1), K + 1):
        b = -C * float(mu(j, k))
        total += b * b
    return math.sqrt(total)


def tail_norm_limit_ratio(j):
    """Limit of tail_norm(j, N) / w_j(N) as N -> infinity."""
    return C * odd_double_factorial(j) / math.sqrt(4 * j - 1)


def remainder_mode_values(q, k, thetas):
    """E_k(x) = c A^q T_k(x) + sum_{j>m} b_{jk} phi_{q-j}(x) at x = cos(theta).

    This is J^q p_k minus its first m boundary-moment terms; Lemma 3.1 gives
    ||E_k||_inf <= C_q k^{-q} for k > 2q.
    """
    m = m_of_q(q)
    coeffs = aq_cheb_coeffs(q, k)
    out = []
    for theta in thetas:
        x = math.cos(theta)
        val = C * eval_cheb_coeffs(coeffs, theta)
        for j in range(m + 1, q + 1):
            if k > j:
                val += -C * float(mu(j, k)) * (1.0 + x) ** (q - j) / math.factorial(q - j)
        out.append(val)
    return out


def worst_case_error(q, N, ell, kmax_factor=8, grid=241):
    """Exact worst-case uniform error (grid-maximised) of the linear method
    that uses the exact prefix of length N and exact readings of the first
    ell boundary moments, estimating the remaining moments from the prefix.

    The error is sum_{k>=N} a_k phi_k(x) with
    phi_k = c A^q T_k + sum_{j>ell} b_{jk} phi_{q-j}; worst case over
    ||a_tail||_2 <= 1 at x is sqrt(sum phi_k(x)^2) (Cauchy-Schwarz, sharp).
    Truncation at kmax_factor * N changes the value by a relative factor
    below (1/kmax_factor)^{2*rate} in the dominant term.
    """
    K = kmax_factor * N
    thetas = [math.pi * i / (grid - 1) for i in range(grid)]
    xs = [math.cos(t) for t in thetas]
    # cos_table[n][i] = cos(n * theta_i), n up to K + q
    cos_table = [[math.cos(n * t) for t in thetas] for n in range(K + q + 1)]
    sums = [0.0] * grid
    for k in range(N, K + 1):
        coeffs = aq_cheb_coeffs(q, k)
        # boundary-polynomial part: scalar coefficients of phi_{q-j}(x)
        poly_part = [0.0] * grid
        for j in range(ell + 1, q + 1):
            if k > j:
                bj = -C * float(mu(j, k)) / math.factorial(q - j)
                d = q - j
                for i, x in enumerate(xs):
                    poly_part[i] += bj * (1.0 + x) ** d
        for i in range(grid):
            val = poly_part[i]
            for n, a in coeffs.items():
                val += C * a * cos_table[n][i]
            sums[i] += val * val
    return math.sqrt(max(sums))


# --------------------------------------------------------------------------
# Lemma 3.3: Gram matrix, prescribed moments, zero-moment witness
# --------------------------------------------------------------------------

def psi_rows(q, N):
    """psi_j on the block B = [N, 2N): psi_j(k) = w_j^{-1} b_{jk}, j = 1..m."""
    m = m_of_q(q)
    rows = []
    for j in range(1, m + 1):
        wj = w_j(j, N)
        rows.append([-C * float(mu(j, k)) / wj for k in range(N, 2 * N)])
    return rows


def gram(rows):
    return [[sum(a * b for a, b in zip(r1, r2)) for r2 in rows] for r1 in rows]


def min_eigenvalue_symmetric(A, sweeps=200):
    """Smallest eigenvalue of a small symmetric matrix by cyclic Jacobi."""
    n = len(A)
    if n == 0:
        return float("inf")
    M = [list(row) for row in A]
    for _ in range(sweeps):
        off = math.sqrt(sum(M[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-13:
            break
        for p in range(n):
            for qq in range(p + 1, n):
                apq = M[p][qq]
                if abs(apq) < 1e-300:
                    continue
                tau = (M[qq][qq] - M[p][p]) / (2.0 * apq)
                t = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau)) \
                    if tau != 0 else 1.0
                c_ = 1.0 / math.sqrt(1.0 + t * t)
                s_ = t * c_
                # similarity transform with J_pp = J_qq = c, J_pq = s, J_qp = -s
                for i in range(n):
                    mip, miq = M[i][p], M[i][qq]
                    M[i][p] = c_ * mip - s_ * miq
                    M[i][qq] = s_ * mip + c_ * miq
                for i in range(n):
                    mpi, mqi = M[p][i], M[qq][i]
                    M[p][i] = c_ * mpi - s_ * mqi
                    M[qq][i] = s_ * mpi + c_ * mqi
    return min(M[i][i] for i in range(n))


def prescribed_moment_norm(q, N, u):
    """Lemma 3.3(b): smallest ||a||_2 with a in span(psi_j) on B and
    M(Sa) = u.  Returns (norm, max_j |u_j| / w_j) for the ratio bound."""
    rows = psi_rows(q, N)
    G = gram(rows)
    rhs = [u[j] / w_j(j + 1, N) for j in range(len(u))]
    coeff = solve_linear(G, rhs)
    norm = math.sqrt(sum(coeff[i] * rhs[i] for i in range(len(u))))
    scale = max(abs(u[j]) / w_j(j + 1, N) for j in range(len(u)))
    return norm, scale


def u_functional_coeffs(q, N):
    """Coefficients c (A^q T_k)(0) for k in B = [N, 2N) (Lemma 3.2, eq. (3.5))."""
    out = []
    for k in range(N, 2 * N):
        coeffs = aq_cheb_coeffs(q, k)
        out.append(C * eval_cheb_coeffs(coeffs, math.pi / 2))
    return out


def zero_moment_witness(q, N):
    """Lemma 3.3(d): unit z supported on B with M(Sz) = 0 maximising |U(Sz)|.

    z is the normalised projection of the U-coefficient vector onto the
    orthogonal complement of span(psi_j); returns (|U(Sz)|, rho) with
    rho = N^{1/2-q}.
    """
    rows = psi_rows(q, N)
    uvec = u_functional_coeffs(q, N)
    if rows:
        G = gram(rows)
        rhs = [sum(a * b for a, b in zip(row, uvec)) for row in rows]
        coeff = solve_linear(G, rhs)
        proj = [uvec[i] - sum(coeff[j] * rows[j][i] for j in range(len(rows)))
                for i in range(len(uvec))]
    else:
        proj = list(uvec)
    norm = math.sqrt(sum(v * v for v in proj))
    return norm, N ** (0.5 - q)


# --------------------------------------------------------------------------
# Interior sensors (Section 7): endpoint k^{-2j} vs interior k^{-j} decay
# --------------------------------------------------------------------------

def interior_tau(j, k, theta):
    """tau_{lk} / c = (A^j T_k)(cos theta); order (sin theta)^j k^{-j}."""
    return eval_cheb_coeffs(aq_cheb_coeffs(j, k), theta)


def interior_tail_norm(j, N, theta, K=None):
    """(sum_{k>=N} tau_{lk}^2)^{1/2} with tau including the factor c;
    order (sin theta)^j N^{1/2-j} (Proposition 7.1)."""
    if K is None:
        K = max(32 * N, N + 2048)
    total = 0.0
    for k in range(N, K + 1):
        t = C * interior_tau(j, k, theta)
        total += t * t
    return math.sqrt(total)


# --------------------------------------------------------------------------
# Cantilever beam (Corollary 6.3, q = 4): exact sensor rows
# --------------------------------------------------------------------------

# Coordinates: (M_1, M_2, M_3, M_4, M_1^+, M_2^+, M_3^+, M_4^+).
BEAM_SENSORS = {
    # w'''(-1), shear force at the root: -(M_1 + M_1^+)
    "shear_root": [Fraction(-1), 0, 0, 0, Fraction(-1), 0, 0, 0],
    # w''(-1), bending moment at the root: 2 M_1^+ - M_2 - M_2^+
    "moment_root": [0, Fraction(-1), 0, 0, Fraction(2), Fraction(-1), 0, 0],
    # w(1), tip deflection: 8/3 M_1^+ - 2 M_2^+ + 2 M_3 + M_4 + M_4^+
    "tip_deflection": [0, 0, Fraction(2), Fraction(1),
                       Fraction(8, 3), Fraction(-2), 0, Fraction(1)],
    # w'(1), tip rotation: 2 M_1^+ - 2 M_2^+ + M_3 + M_3^+
    "tip_rotation": [0, 0, Fraction(1), 0,
                     Fraction(2), Fraction(-2), Fraction(1), 0],
}
BEAM_SENSORS = {name: [Fraction(v) for v in row]
                for name, row in BEAM_SENSORS.items()}


def beam_mode(k):
    """Exact beam quantities for one load mode g = T_k (factor c omitted).

    f = J^4 T_k, w = f + alpha phi_2 + beta phi_3 with w''(1) = w'''(1) = 0.
    Returns dict with the four sensor readings and the moment vector
    (M_1..M_4, M_1^+..M_4^+) where M_j = -(A^j T_k)(-1),
    M_j^+ = (A^j T_k)(1) = (-1)^j beta_j(k) for k > j.
    """
    g = cheb_T(k)
    f = iterated(g, poly_J, 4)
    f2 = poly_deriv(poly_deriv(f))
    f3 = poly_deriv(f2)
    # w''' = f''' + beta (phi_3''' = 1); w'' = f'' + alpha + beta (1+x)
    beta_c = -poly_eval(f3, Fraction(1))
    alpha_c = -poly_eval(f2, Fraction(1)) - 2 * beta_c
    w = poly_add(f, poly_add(poly_scale(phi(2), alpha_c),
                             poly_scale(phi(3), beta_c)))
    w1 = poly_deriv(w)
    w2 = poly_deriv(w1)
    w3 = poly_deriv(w2)
    moments = []
    Aj = g
    left, right = [], []
    for _j in range(1, 5):
        Aj = poly_A(Aj)
        left.append(-poly_eval(Aj, Fraction(-1)))
        right.append(poly_eval(Aj, Fraction(1)))
    return {
        "shear_root": poly_eval(w3, Fraction(-1)),
        "moment_root": poly_eval(w2, Fraction(-1)),
        "tip_deflection": poly_eval(w, Fraction(1)),
        "tip_rotation": poly_eval(w1, Fraction(1)),
        "moments": left + right,
        "w": w,
    }
