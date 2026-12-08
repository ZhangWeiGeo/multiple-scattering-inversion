"""
implicit_fd.py -- coefficients of explicit and implicit (compact) FD stencils.

Notation follows fwi_wz.tex (section "Implicit (compact) spatial FD stencils"
and Appendix "Determination of the coefficients of an implicit FD operator").

Second derivative, central grid (eq. fd:central_implicit):
    D_j + sum_{m=1}^{M} b_m (D_{j+m} + D_{j-m})
        = 1/dx^2 sum_{l=1}^{N} a_l/l^2 (p_{j+l} - 2 p_j + p_{j-l})
    normalized symbol  k'(k) = Nsym(k) / Dsym(k)  ~  k^2
        Nsym = sum_l 2 a_l/l^2 (1 - cos l k),  Dsym = 1 + 2 sum_m b_m cos m k

First derivative, staggered grid (eq. fd:stag_implicit):
    D_j + sum_{m=1}^{M} b_m (D_{j+m} + D_{j-m})
        = 1/dx sum_{l=1}^{N} a_l/(2l-1) (p_{j+(2l-1)/2} - p_{j-(2l-1)/2})
    normalized symbol  k'(k) = Nsym(k) / Dsym(k)  ~  k
        Nsym = sum_l 2 a_l/(2l-1) sin((2l-1) k/2)

k is the normalized wavenumber k*dx in [0, pi].
With M = 0 the implicit stencils reduce to the explicit ones:
    second derivative  c_l = a_l / l^2,   first derivative  c_l = a_l / (2l-1).

Functions
---------
implicit_second_taylor(M, N)                         Taylor (maximum-order) coefficients
implicit_second_optimize(M, N, k_min, k_max, ...)    optimized coefficients
implicit_first_stagger_taylor(M, N)
implicit_first_stagger_optimize(M, N, k_min, k_max, ...)
symbol_second_implicit(a, b, k), symbol_first_stagger_implicit(a, b, k)
symbol_second_explicit(coeff_arr, k), symbol_first_stagger_explicit(coeff_arr, k)
recursion_roots(b)                                   roots r_m (|r_m|<1) and constant C
FD_second_derivative_coeff, FD_first_derivative_coeff_stagger   explicit coefficients
                                                      (copied from Acoustic-3D/src/common.py)

References
----------
Chu, C., and P. L. Stoffa, 2012, Determination of finite-difference weights using scaled binomial
    windows: Geophysics, 77, no. 3, W17-W26, doi: 10.1190/geo2011-0336.1.
Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
    Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
Zhou, H., and G. Zhang, 2011, Prefactored optimized compact finite-difference schemes for second
    spatial derivatives: Geophysics, 76, no. 5, WB87-WB95, doi: 10.1190/geo2011-0048.1.
Gao, Z., H. Liu, Z. Zhang, and Y. Liu, 2025, An optimized high-order hybrid implicit and explicit
    spatiotemporal finite-difference scheme for acoustic wavefield extrapolation: Geophysics, 90,
    no. 6, T167-T180, doi: 10.1190/geo2024-0862.1.
Liu, Y., 2013, Globally optimal finite-difference schemes based on least squares: Geophysics, 78,
    no. 4, T113-T132, doi: 10.1190/geo2012-0480.1.
Liu, Y., 2014, Optimal staggered-grid finite-difference schemes based on least-squares for wave
    equation modelling: Geophysical Journal International, 197, no. 2, 1033-1047,
    doi: 10.1093/gji/ggu032.
Zhang, J., and Z. Yao, 2013, Optimized explicit finite-difference schemes for spatial derivatives
    using maximum norm: Journal of Computational Physics, 250, 511-526.
He, Z., J. Zhang, and Z. Yao, 2019, Determining the optimal coefficients of the explicit
    finite-difference scheme using the Remez exchange algorithm: Geophysics, 84, no. 3, S137-S147,
    doi: 10.1190/geo2018-0446.1.
"""

import sys
from math import comb
from fractions import Fraction

import numpy as np


# =============================================================================
# explicit coefficients (copied from Acoustic-3D/src/common.py, method=0 only,
# computed in dtype instead of float32 so that high orders keep their accuracy)
# =============================================================================
def FD_second_derivative_coeff(method=0, order=10, dtype=np.float64):
    '''
    method=0:   taylor expansion, Chu and Stoffa (2012), scaled binomial windows
    coeff_arr[0] is the central coefficient, coeff_arr[n] = c_n multiplies (p_{j+n} + p_{j-n})

    References
    ----------
    Chu, C., and P. L. Stoffa, 2012, Determination of finite-difference weights using scaled
        binomial windows: Geophysics, 77, no. 3, W17-W26, doi: 10.1190/geo2011-0336.1.
    '''
    if order % 2 != 0:
        print("Error: The order is not even.")
        sys.exit(1)

    coeff_arr = np.zeros(order//2+1, dtype=dtype)

    if method == 0:
        for n in range(1, order//2+1):
            coe1         = comb(order, order//2+n)
            coe2         = comb(order, order//2)
            W_n_N        = coe1/coe2
            coeff_arr[n] = -2/n/n * np.cos(n*np.pi) * W_n_N
        coeff_arr[0] = 0 - 2*np.sum(coeff_arr)
    else:
        print("Error: only method=0 is copied here.")
        sys.exit(1)

    return coeff_arr


def FD_first_derivative_coeff_stagger(method=0, order=10, dtype=np.float64):
    '''
    method=0:   taylor expansion, Chu and Stoffa (2012), scaled binomial windows
    coeff_arr[n] = c_n multiplies (p_{j+n-1/2} - p_{j-n+1/2})

    References
    ----------
    Chu, C., and P. L. Stoffa, 2012, Determination of finite-difference weights using scaled
        binomial windows: Geophysics, 77, no. 3, W17-W26, doi: 10.1190/geo2011-0336.1.
    '''
    if order % 2 != 0:
        print("Error: The order is not even.")
        sys.exit(1)

    coeff_arr = np.zeros(order//2+1, dtype=dtype)

    if method == 0:
        if   order == 2:
            coeff_arr[1] = 1
        elif order == 4:
            coeff_arr[1] = +1.0*9/8
            coeff_arr[2] = -1.0/24
        else:
            for n in range(1, order//2+1):
                coe1         = (order - 1) / np.power(2.0, 2*order-3)
                coe2         = comb(order-3, (order-2)//2)
                coe3         = comb(order-1, order//2-1+n)
                W_n_N        = coe1*coe2*coe3
                s1           = -1.0 * np.sin((1/2 - n) * np.pi)
                s2           = np.power(0.5-n, 2)
                coeff_arr[n] = s1/s2*W_n_N
    else:
        print("Error: only method=0 is copied here.")
        sys.exit(1)

    return coeff_arr


# =============================================================================
# symbols
# =============================================================================
def symbol_second_explicit(coeff_arr, k):
    """k'(k) of the explicit central stencil, coeff_arr from FD_second_derivative_coeff."""
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros_like(k)
    for n in range(1, len(coeff_arr)):
        out += 2.0*coeff_arr[n]*(1.0 - np.cos(n*k))
    return out


def symbol_first_stagger_explicit(coeff_arr, k):
    """k'(k) of the explicit staggered stencil, coeff_arr from FD_first_derivative_coeff_stagger."""
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros_like(k)
    for n in range(1, len(coeff_arr)):
        out += 2.0*coeff_arr[n]*np.sin((2*n-1)*k/2.0)
    return out


def _denominator(b, k):
    """Dsym(k) = 1 + 2 sum_m b_m cos(m k), the symbol of the left-hand side B."""
    D = np.ones_like(k)
    for m, bm in enumerate(b, start=1):
        D += 2.0*bm*np.cos(m*k)
    return D


def symbol_second_implicit(a, b, k):
    """k'(k) = Nsym/Dsym of the implicit central stencil (approximates k^2)."""
    k = np.asarray(k, dtype=np.float64)
    num = np.zeros_like(k)
    for l, al in enumerate(a, start=1):
        num += 2.0*al/l**2*(1.0 - np.cos(l*k))
    return num/_denominator(b, k)


def symbol_first_stagger_implicit(a, b, k):
    """k'(k) = Nsym/Dsym of the implicit staggered stencil (approximates k)."""
    k = np.asarray(k, dtype=np.float64)
    num = np.zeros_like(k)
    for l, al in enumerate(a, start=1):
        num += 2.0*al/(2*l-1)*np.sin((2*l-1)*k/2.0)
    return num/_denominator(b, k)


# =============================================================================
# order conditions  C c = d,  c = [a_1..a_N, b_1..b_M]
# =============================================================================
def _conditions_second(M, N, n_cond, exact=False):
    """
    k^2   : sum a_l          - 2 sum b_m                       = 1
    k^(2q): sum a_l l^(2q-2) - 2q(2q-1) sum b_m m^(2q-2)        = 0,  q >= 2
    (eq. ic:conditions_246 and ic:conditions)
    """
    num = Fraction if exact else float
    C, d = [], []
    for q in range(1, n_cond+1):
        row = [num(l**(2*q-2)) for l in range(1, N+1)]
        row += [num(-2*q*(2*q-1)*m**(2*q-2)) if q >= 2 else num(-2) for m in range(1, M+1)]
        C.append(row)
        d.append(num(1) if q == 1 else num(0))
    return C, d


def _conditions_first_stagger(M, N, n_cond, exact=False):
    """
    k^1       : sum a_l                - 2 sum b_m                          = 1
    k^(2q+1)  : sum a_l (2l-1)^(2q)    - 2^(2q+1)(2q+1) sum b_m m^(2q)      = 0,  q >= 1
    (eq. fd:system_stag_implicit)
    """
    num = Fraction if exact else float
    C, d = [], []
    for q in range(0, n_cond):
        row = [num((2*l-1)**(2*q)) for l in range(1, N+1)]
        row += [num(-2) if q == 0 else num(-2**(2*q+1)*(2*q+1)*m**(2*q)) for m in range(1, M+1)]
        C.append(row)
        d.append(num(1) if q == 0 else num(0))
    return C, d


def _solve_fraction(A, y):
    """exact Gauss elimination with fractions.Fraction."""
    n = len(A)
    Ab = [list(A[i]) + [y[i]] for i in range(n)]
    for i in range(n):
        piv = next(r for r in range(i, n) if Ab[r][i] != 0)
        Ab[i], Ab[piv] = Ab[piv], Ab[i]
        for r in range(n):
            if r != i and Ab[r][i] != 0:
                f = Ab[r][i]/Ab[i][i]
                Ab[r] = [x - f*z for x, z in zip(Ab[r], Ab[i])]
    return [Ab[i][n]/Ab[i][i] for i in range(n)]


def _split(c, N):
    """(a_1..a_N, b_1..b_M) of the stacked unknowns c = [a, b]."""
    c = np.asarray(c, dtype=np.float64)
    return c[:N], c[N:]


# =============================================================================
# Taylor (maximum-order) coefficients
# =============================================================================
def implicit_second_taylor(M, N, exact=False):
    """
    Implicit central stencil for the second derivative with all N+M order
    conditions imposed, i.e. order 2(N+M).
    Returns (a, b) as float arrays, or lists of Fraction if exact=True.
    Example: M=1, N=1 -> a=[6/5], b=[1/10] (fourth order, Numerov)
             M=1, N=2 -> a=[12/11, 3/11], b=[2/11] (sixth order, Lele)

    References
    ----------
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    """
    C, d = _conditions_second(M, N, N+M, exact=True)
    c = _solve_fraction(C, d)
    if exact:
        return c[:N], c[N:]
    return _split([float(x) for x in c], N)


def implicit_first_stagger_taylor(M, N, exact=False):
    """
    Implicit staggered stencil for the first derivative with all N+M order
    conditions imposed, i.e. order 2(N+M).
    Example: M=1, N=1 -> a=[12/11], b=[1/22]            (fourth order, Lele)
             M=1, N=2 -> a=[63/62, 17/62], b=[9/62]     (sixth order, Lele)

    References
    ----------
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    """
    C, d = _conditions_first_stagger(M, N, N+M, exact=True)
    c = _solve_fraction(C, d)
    if exact:
        return c[:N], c[N:]
    return _split([float(x) for x in c], N)


# =============================================================================
# optimized coefficients
# =============================================================================
def _constrained_lsq(A, y, w, C, d):
    """min sum w (A c - y)^2  subject to  C c = d  (KKT system)."""
    Aw = A*w[:, None]
    H = A.T @ Aw
    g = Aw.T @ y
    C = np.asarray(C, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    n, p = H.shape[0], C.shape[0]
    K = np.zeros((n+p, n+p))
    K[:n, :n] = H
    K[:n, n:] = C.T
    K[n:, :n] = C
    rhs = np.concatenate([g, d])
    return np.linalg.solve(K, rhs)[:n]


def _optimize(A, y, w, C, d, M, N, k_check, eps, positive):
    """weighted least squares with the equality constraints C c = d; if positive, re-solved (SLSQP) with
    Dsym(k) >= eps on k_check.  Returns (a, b)."""
    c = _constrained_lsq(A, y, w, C, d)
    a, b = _split(c, N)
    Dmin = _denominator(b, k_check).min()
    if positive and M > 0 and Dmin < eps:
        # enforce D(k) >= eps on [0, pi]: small quadratic program (eq. ic:design)
        from scipy.optimize import minimize
        Aw = A*w[:, None]
        H = A.T @ Aw
        g = Aw.T @ y
        cosm = np.array([2.0*np.cos(m*k_check) for m in range(1, M+1)]).T
        cons = [{'type': 'eq',   'fun': lambda c: np.asarray(C) @ c - np.asarray(d)},
                {'type': 'ineq', 'fun': lambda c: 1.0 + cosm @ c[N:] - eps}]
        res = minimize(lambda c: c @ H @ c - 2*g @ c, c,
                       jac=lambda c: 2*(H @ c - g), constraints=cons, method='SLSQP',
                       options={'maxiter': 500, 'ftol': 1e-15})
        a, b = _split(res.x, N)
    return a, b


def implicit_second_optimize(M, N, k_min=0.0, k_max=0.9*np.pi, n_cond=2,
                             n_k=4001, eps=1e-3, positive=True):
    """
    Optimized implicit central stencil for the second derivative (eq. ic:design).

    Minimizes  J = int_{k_min}^{k_max} [Nsym(k) - k^2 Dsym(k)]^2 dk
    (least squares with the weight Dsym^2, Zhou and Zhang 2011, Liu and Luo 2022),
    subject to the first n_cond order conditions (n_cond=2: fourth order)
    and, if positive=True, Dsym(k) >= eps on [0, pi].

    Parameters
    ----------
    M, N         : numbers of left-hand (b_m) and right-hand (a_l) coefficients
    k_min, k_max : optimization band of the normalized wavenumber k*dx (radians)
    n_cond       : number of order conditions kept as equality constraints
    n_k          : number of quadrature points in [k_min, k_max]

    Returns
    -------
    a (N,), b (M,)

    References
    ----------
    Zhou, H., and G. Zhang, 2011, Prefactored optimized compact finite-difference schemes for second
        spatial derivatives: Geophysics, 76, no. 5, WB87-WB95, doi: 10.1190/geo2011-0048.1.
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    """
    assert n_cond <= N+M, "n_cond must not exceed N+M"
    k = np.linspace(k_min, k_max, n_k)
    w = np.full(n_k, k[1]-k[0]); w[0] *= 0.5; w[-1] *= 0.5        # trapezoid
    cols = [2.0*(1.0-np.cos(l*k))/l**2 for l in range(1, N+1)]
    cols += [-2.0*k**2*np.cos(m*k) for m in range(1, M+1)]
    A = np.array(cols).T
    y = k**2
    C, d = _conditions_second(M, N, n_cond)
    return _optimize(A, y, w, C, d, M, N, np.linspace(0, np.pi, 2001), eps, positive)


def implicit_first_stagger_optimize(M, N, k_min=0.0, k_max=0.9*np.pi, n_cond=2,
                                    n_k=4001, eps=1e-3, positive=True):
    """
    Optimized implicit staggered stencil for the first derivative.

    Minimizes  J = int_{k_min}^{k_max} [Nsym(k) - k Dsym(k)]^2 dk
    subject to the first n_cond order conditions (n_cond=2: fourth order)
    and, if positive=True, Dsym(k) >= eps on [0, pi].
    Parameters and returns as in implicit_second_optimize.

    References
    ----------
    Zhou, H., and G. Zhang, 2011, Prefactored optimized compact finite-difference schemes for second
        spatial derivatives: Geophysics, 76, no. 5, WB87-WB95, doi: 10.1190/geo2011-0048.1.
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    """
    assert n_cond <= N+M, "n_cond must not exceed N+M"
    k = np.linspace(k_min, k_max, n_k)
    w = np.full(n_k, k[1]-k[0]); w[0] *= 0.5; w[-1] *= 0.5
    cols = [2.0*np.sin((2*l-1)*k/2.0)/(2*l-1) for l in range(1, N+1)]
    cols += [-2.0*k*np.cos(m*k) for m in range(1, M+1)]
    A = np.array(cols).T
    y = k.copy()
    C, d = _conditions_first_stagger(M, N, n_cond)
    return _optimize(A, y, w, C, d, M, N, np.linspace(0, np.pi, 2001), eps, positive)


# =============================================================================
# minimax (Remez exchange) coefficients, Gao et al. (2025), eqs. 11-14
# =============================================================================
def _remez(basis, target, n, k_min, k_max, n_k, max_iter, tol):
    """
    Linear minimax fit: find c and the equal-ripple error lam such that the weighted error
        E(k) = basis(k) @ c - target(k)
    has equal magnitude |lam| and alternating sign at n+1 reference points in [k_min, k_max].
    Starts from n+1 equally spaced points including the endpoints and exchanges them for the
    alternating extrema of E until the reference points do not move any more.
    Returns c, lam, max|E| on [k_min, k_max], number of iterations.
    """
    k_dense = np.linspace(k_min, k_max, n_k)
    ref = np.linspace(k_min, k_max, n+1)
    sign = (-1.0)**np.arange(1, n+2)
    for it in range(1, max_iter+1):
        K = np.hstack([basis(ref), -sign[:, None]])        # basis(ref) c - sign lam = target(ref)
        sol = np.linalg.solve(K, target(ref))
        c, lam = sol[:n], sol[n]
        E = basis(k_dense) @ c - target(k_dense)
        # candidate points: endpoints and local extrema of E
        idx = [0] + [i for i in range(1, n_k-1) if (E[i]-E[i-1])*(E[i+1]-E[i]) <= 0] + [n_k-1]
        # one point per sign run, the one with the largest |E|
        pts = []
        for i in idx:
            if pts and np.sign(E[i]) == np.sign(E[pts[-1]]):
                if abs(E[i]) > abs(E[pts[-1]]):
                    pts[-1] = i
            else:
                pts.append(i)
        # keep n+1 alternating points, dropping the smaller end
        while len(pts) > n+1:
            if abs(E[pts[0]]) < abs(E[pts[-1]]):
                pts.pop(0)
            else:
                pts.pop()
        if len(pts) < n+1:
            break
        new_ref = k_dense[pts]
        if np.max(np.abs(new_ref - ref)) < tol:
            break
        ref = new_ref
    return c, lam, np.max(np.abs(E)), it


def implicit_second_remez(M, N, k_min=0.0, k_max=0.9*np.pi, n_k=20001, max_iter=100,
                          tol=1e-12, return_info=False):
    """
    Minimax coefficients of the implicit central stencil for the second derivative
    (Gao et al., 2025, eqs. 11-14): minimize over [k_min, k_max]
        max | Nsym(k) - k^2 Dsym(k) |,
    that is, the error k'(k) - k^2 weighted by Dsym, which is linear in a_l and b_m.
    No order condition is imposed; the N+M coefficients and the equal-ripple error follow
    from N+M+1 reference points.
    Reproduces Table 3 of Gao et al. (2025) for M=2, N=4 and k_max = 0.6 pi ... 0.9 pi.

    Returns (a, b), or (a, b, info) with info = dict(lam, E_max, iterations, D_min).

    References
    ----------
    Gao, Z., H. Liu, Z. Zhang, and Y. Liu, 2025, An optimized high-order hybrid implicit and
        explicit spatiotemporal finite-difference scheme for acoustic wavefield extrapolation:
        Geophysics, 90, no. 6, T167-T180, doi: 10.1190/geo2024-0862.1.
    """
    def basis(k):
        """columns of E(k) = k^2 - basis(k) @ [a, b]: 2(1 - cos l k)/l^2 and -2 k^2 cos(m k)."""
        cols = [2.0*(1.0-np.cos(l*k))/l**2 for l in range(1, N+1)]
        cols += [-2.0*k**2*np.cos(m*k) for m in range(1, M+1)]
        return np.array(cols).T
    c, lam, Emax, it = _remez(basis, lambda k: k**2, N+M, k_min, k_max, n_k, max_iter, tol)
    a, b = _split(c, N)
    if return_info:
        info = dict(lam=lam, E_max=Emax, iterations=it,
                    D_min=_denominator(b, np.linspace(0, np.pi, 2001)).min())
        return a, b, info
    return a, b


def implicit_first_stagger_remez(M, N, k_min=0.0, k_max=0.9*np.pi, n_k=20001, max_iter=100,
                                 tol=1e-12, return_info=False):
    """
    Minimax coefficients of the implicit staggered stencil for the first derivative,
    the staggered counterpart of implicit_second_remez: minimize over [k_min, k_max]
        max | Nsym(k) - k Dsym(k) |.
    Returns (a, b), or (a, b, info).

    References
    ----------
    Gao, Z., H. Liu, Z. Zhang, and Y. Liu, 2025, An optimized high-order hybrid implicit and
        explicit spatiotemporal finite-difference scheme for acoustic wavefield extrapolation:
        Geophysics, 90, no. 6, T167-T180, doi: 10.1190/geo2024-0862.1.
    """
    def basis(k):
        """columns of E(k) = k - basis(k) @ [a, b]: 2 sin((2l-1)k/2)/(2l-1) and -2 k cos(m k)."""
        cols = [2.0*np.sin((2*l-1)*k/2.0)/(2*l-1) for l in range(1, N+1)]
        cols += [-2.0*k*np.cos(m*k) for m in range(1, M+1)]
        return np.array(cols).T
    c, lam, Emax, it = _remez(basis, lambda k: k.copy(), N+M, k_min, k_max, n_k, max_iter, tol)
    a, b = _split(c, N)
    if return_info:
        info = dict(lam=lam, E_max=Emax, iterations=it,
                    D_min=_denominator(b, np.linspace(0, np.pi, 2001)).min())
        return a, b, info
    return a, b


def remez_for_tolerance(remez_func, M, N, tol=1e-4, k_min=0.0, k_lo=0.3*np.pi, k_hi=0.99*np.pi,
                        n_bisect=40):
    """
    Procedure of Gao et al. (2025): adjust k_max until the equal-ripple error equals the
    tolerance tol, which gives the widest band [k_min, k_max] with max|E| <= tol.
    remez_func is implicit_second_remez or implicit_first_stagger_remez.
    Returns (a, b, k_max).

    References
    ----------
    Gao, Z., H. Liu, Z. Zhang, and Y. Liu, 2025, An optimized high-order hybrid implicit and
        explicit spatiotemporal finite-difference scheme for acoustic wavefield extrapolation:
        Geophysics, 90, no. 6, T167-T180, doi: 10.1190/geo2024-0862.1.
    """
    for _ in range(n_bisect):
        k_mid = 0.5*(k_lo + k_hi)
        _, _, info = remez_func(M, N, k_min=k_min, k_max=k_mid, return_info=True)
        if abs(info['lam']) > tol:
            k_hi = k_mid
        else:
            k_lo = k_mid
    a, b = remez_func(M, N, k_min=k_min, k_max=k_lo)
    return a, b, k_lo


# =============================================================================
# recursion (eq. fd:factor_general and fd:recursion_general)
# =============================================================================
def recursion_roots(b):
    """
    Roots r_m (|r_m| < 1) and constant C of
        B(z) = 1 + sum_m b_m (z^m + z^-m) = C prod_m (1 - r_m z)(1 - r_m z^-1).
    The derivative is D = B(z)^{-1} E, evaluated by M forward and M backward
    recursions starting from y = E / C.

    References
    ----------
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    """
    b = np.asarray(b, dtype=np.float64)
    M = len(b)
    # z^M B(z) = b_M z^{2M} + ... + b_1 z^{M+1} + z^M + b_1 z^{M-1} + ... + b_M
    poly = np.concatenate([b[::-1], [1.0], b])
    roots = np.roots(poly)
    r = roots[np.abs(roots) < 1.0]
    r = r[np.argsort(np.abs(r))]
    if len(r) != M:
        raise ValueError("B(z) has roots on the unit circle: Dsym(k) is not positive on [0, pi].")
    Cst = (-1)**M*b[-1]/np.prod(r)
    if np.all(np.abs(r.imag) < 1e-12):
        r, Cst = r.real, float(np.real(Cst))
    return r, Cst


# =============================================================================
# all parameters of an implicit stencil, for the forward-modeling kernels
# =============================================================================
def implicit_fd_params(M, N, grid='central', method='taylor', k_min=0.0, k_max=0.9*np.pi, tol=1e-4):
    """
    Coefficients and recursion parameters of an implicit N-M stencil.

    grid   : 'central'  second derivative   D_xx (eq. fd:central_implicit)
             'stagger'  first derivative    D_x  (eq. fd:stag_implicit)
    method : 'taylor'   all N+M order conditions, order 2(N+M)
             'ls'       least squares, weight Dsym^2, two fourth-order conditions, band [k_min, k_max]
             'remez'    minimax of Gao et al. (2025), k_max adjusted until the equal-ripple error = tol

    Returns a dict with
      a, b     : a_1..a_N and b_1..b_M
      w        : right-hand weights of the explicit stencil E_j,
                   central : E_j = 1/dx^2 sum_l w_l (p_{j+l} - 2 p_j + p_{j-l}),       w_l = a_l / l^2
                   stagger : E_j = 1/dx   sum_l w_l (p_{j+(2l-1)/2} - p_{j-(2l-1)/2}), w_l = a_l / (2l-1)
      r        : the M roots |r_m| < 1 of z^M B(z) (eq. fd:factor_general), real or complex
      C, inv_C : constant of B(z) = C prod_m (1 - r_m z)(1 - r_m z^-1) and the scale 1/C of E
      k_max    : band used by 'ls' and 'remez'
    The derivative is obtained by apply_implicit_recursion(E, r, inv_C) (eq. fd:recursion_general).

    References
    ----------
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    Zhou, H., and G. Zhang, 2011, Prefactored optimized compact finite-difference schemes for second
        spatial derivatives: Geophysics, 76, no. 5, WB87-WB95, doi: 10.1190/geo2011-0048.1.
    Gao, Z., H. Liu, Z. Zhang, and Y. Liu, 2025, An optimized high-order hybrid implicit and
        explicit spatiotemporal finite-difference scheme for acoustic wavefield extrapolation:
        Geophysics, 90, no. 6, T167-T180, doi: 10.1190/geo2024-0862.1.
    """
    stag = (grid == 'stagger')
    if method == 'taylor':
        a, b = (implicit_first_stagger_taylor if stag else implicit_second_taylor)(M, N)
        k_max = None
    elif method == 'ls':
        a, b = (implicit_first_stagger_optimize if stag else implicit_second_optimize)(M, N, k_min=k_min, k_max=k_max)
    elif method == 'remez':
        a, b, k_max = remez_for_tolerance(implicit_first_stagger_remez if stag else implicit_second_remez,
                                          M, N, tol=tol, k_min=k_min)
    else:
        raise ValueError("method must be 'taylor', 'ls' or 'remez'")
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    l = np.arange(1, N+1)
    w = a/(2*l-1) if stag else a/l**2
    r, C = recursion_roots(b)
    return dict(M=M, N=N, grid=grid, method=method, a=a, b=b, w=w, r=r, C=C, inv_C=1.0/C, k_max=k_max)


def apply_implicit_recursion(E, r, inv_C, axis=-1):
    """
    D = B(z)^{-1} E along one axis by M forward and M backward recursions (eq. fd:recursion_general):
        y^(0) = inv_C E,
        forward : y^(2m-1)_j = y^(2m-2)_j + r_m y^(2m-1)_{j-1},   j = 1, ..., N_x
        backward: y^(2m)_j   = y^(2m-1)_j + r_m y^(2m)_{j+1},     j = N_x, ..., 1
    starting from zero at the edges. Reference implementation (NumPy, loops over the axis).

    References
    ----------
    Liu, H., and Y. Luo, 2022, An explicit method to calculate implicit spatial finite differences:
        Geophysics, 87, no. 2, T157-T168, doi: 10.1190/geo2021-0001.1.
    """
    y = np.moveaxis(np.asarray(E), axis, -1) * inv_C
    y = y.astype(np.result_type(y, np.asarray(r)), copy=True)
    n = y.shape[-1]
    for rm in np.atleast_1d(r):
        for j in range(1, n):
            y[..., j] += rm*y[..., j-1]
        for j in range(n-2, -1, -1):
            y[..., j] += rm*y[..., j+1]
    if np.all(np.abs(np.imag(y)) < 1e-12*max(1.0, np.max(np.abs(y)))):
        y = np.real(y)
    return np.moveaxis(y, -1, axis)


# =============================================================================
# optimized explicit coefficients (M = 0)
# =============================================================================
def explicit_coeff_from_a(a, grid='central'):
    """
    Convert a_l of the M = 0 implicit stencil to coeff_arr in the format of
    FD_second_derivative_coeff (grid='central': coeff_arr[0] = -2 sum c_l, c_l = a_l/l^2)
    or FD_first_derivative_coeff_stagger (grid='stagger': coeff_arr[0] = 0, c_l = a_l/(2l-1)).
    """
    a = np.asarray(a, dtype=np.float64)
    l = np.arange(1, len(a)+1)
    c = a/l**2 if grid == 'central' else a/(2*l-1)
    c0 = -2.0*np.sum(c) if grid == 'central' else 0.0
    return np.concatenate([[c0], c])


def _ls_for_tolerance(opt_func, N, tol, n_cond, k_lo=0.05*np.pi, k_hi=0.99*np.pi, n_bisect=40):
    """widest band [0, k_max] whose least-squares coefficients keep max|k' - k^p| <= tol on [0, k_max]."""
    central = opt_func is implicit_second_optimize
    sym = symbol_second_implicit if central else symbol_first_stagger_implicit
    for _ in range(n_bisect):
        k_mid = 0.5*(k_lo + k_hi)
        a, b = opt_func(0, N, k_min=0.0, k_max=k_mid, n_cond=n_cond)
        kk = np.linspace(0.0, k_mid, 4001)
        err = np.max(np.abs(sym(a, b, kk) - (kk**2 if central else kk)))
        if err > tol:
            k_hi = k_mid
        else:
            k_lo = k_mid
    a, _ = opt_func(0, N, k_min=0.0, k_max=k_lo, n_cond=n_cond)
    return a, k_lo


def explicit_optimize(N, grid='central', method='remez', k_max=None, tol=1e-4, n_cond=1):
    """
    Optimized explicit stencil of length N (order 2N for the Taylor coefficients).

    grid   : 'central' (second derivative, approximates k^2) or 'stagger' (first derivative, approximates k)
    method : 'ls'    least squares on [0, k_max] with the first n_cond order conditions
                     (Liu 2013, 2014; n_cond=1 keeps only the consistency condition)
             'remez' maximum norm (minimax, equal ripple) on [0, k_max], no order condition;
                     same solution as the simulated annealing of Zhang and Yao (2013)
                     for this linear problem (He et al. 2019)
    k_max  : upper end of the band (normalized wavenumber, radians); if None, k_max is
             the widest band with max|k' - k^p| <= tol (the criterion of Zhang and Yao 2013)
    Returns coeff_arr (same format as FD_second_derivative_coeff / FD_first_derivative_coeff_stagger)
    and k_max.

    References
    ----------
    Liu, Y., 2013, Globally optimal finite-difference schemes based on least squares: Geophysics,
        78, no. 4, T113-T132, doi: 10.1190/geo2012-0480.1.
    Liu, Y., 2014, Optimal staggered-grid finite-difference schemes based on least-squares for wave
        equation modelling: Geophysical Journal International, 197, no. 2, 1033-1047,
        doi: 10.1093/gji/ggu032.
    Zhang, J., and Z. Yao, 2013, Optimized explicit finite-difference schemes for spatial
        derivatives using maximum norm: Journal of Computational Physics, 250, 511-526.
    He, Z., J. Zhang, and Z. Yao, 2019, Determining the optimal coefficients of the explicit
        finite-difference scheme using the Remez exchange algorithm: Geophysics, 84, no. 3,
        S137-S147, doi: 10.1190/geo2018-0446.1.
    """
    central = grid == 'central'
    if method == 'remez':
        func = implicit_second_remez if central else implicit_first_stagger_remez
        if k_max is None:
            a, _, k_max = remez_for_tolerance(func, 0, N, tol=tol, k_lo=0.05*np.pi)
        else:
            a, _ = func(0, N, k_min=0.0, k_max=k_max)
    elif method == 'ls':
        func = implicit_second_optimize if central else implicit_first_stagger_optimize
        if k_max is None:
            a, k_max = _ls_for_tolerance(func, N, tol, n_cond)
        else:
            a, _ = func(0, N, k_min=0.0, k_max=k_max, n_cond=n_cond)
    else:
        raise ValueError("method must be 'ls' or 'remez'")
    return explicit_coeff_from_a(a, grid), k_max
