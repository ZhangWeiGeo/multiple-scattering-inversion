"""
explicit_fd_opt.py -- optimized coefficients of explicit FD stencils, following

  Koene and Robertsson (2020), Optimal finite-difference operators for arbitrarily sampled data:
      Complex-valued Remez exchange algorithm for FD weights at arbitrary sample offsets and
      arbitrary derivative order n, with three cost functions (eqs. 10, 12, 15):
          total           E_n(k)  = (ik)^n - sum_l alpha_l exp(ik Delta_l)
          relative        Er_n(k) = 1 - sum_l alpha_l exp(ik Delta_l) / (ik)^n
          group velocity  Eg_n(k) = 1 - sum_l alpha_l ((1-n) + ik Delta_l) exp(ik Delta_l) / (ik)^n
      on [0, Kc], with the L-infinity (equiripple, Remez) or the L2 (least-squares) norm.

  Miao and Zhang (2022), Optimizing finite-difference scheme in multidirections on rectangular grids
      based on the minimum norm:
      L1-2D  multidirection L1 optimization of the second-derivative coefficients c_m (x) and d_n (z) of
             the 2D Laplacian over the wavenumber-azimuth domain [0, kc] x [0, pi/2] (eqs. 8, 14-17),
             solved with the ADMM of their Algorithm 1; the orders follow from their Algorithm 2.
      and the three single-direction methods they compare with:
      L1-1D  Miao and Zhang (2020), eq. 12:  min int_0^kc |2 sum c_m (1 - cos m k dx) - (k dx)^2| dk
      L2-1D  Liu (2013), least squares of the same error
      Linf-1D He et al. (2019), minimax of the same error (Remez)

Coefficient format of the regular-grid functions (same as implicit_fd.FD_second_derivative_coeff and
FD_first_derivative_coeff_stagger):
  central second derivative   coeff_arr[0] = c_0 = -2 sum c_l,  coeff_arr[l] = c_l multiplies (p_{j+l} + p_{j-l})
  staggered first derivative  coeff_arr[0] = 0,                 coeff_arr[l] = c_l multiplies (p_{j+l-1/2} - p_{j-l+1/2})
k is the normalized wavenumber k*dx (radians) unless a grid spacing is given.

Validation (run this file):  Koene and Robertsson (2020) Table 1 and Miao and Zhang (2022) Tables 1 and 3.

References
----------
Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for arbitrarily
    sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on rectangular
    grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54, doi: 10.1190/geo2021-0283.1.
Miao, Z., and J. Zhang, 2020, Reducing error accumulation of optimized finite-difference scheme
    using the minimum norm: Geophysics, 85, no. 5, T275-T291, doi: 10.1190/geo2019-0758.1.
Liu, Y., 2013, Globally optimal finite-difference schemes based on least squares: Geophysics, 78,
    no. 4, T113-T132, doi: 10.1190/geo2012-0480.1.
He, Z., J. Zhang, and Z. Yao, 2019, Determining the optimal coefficients of the explicit
    finite-difference scheme using the Remez exchange algorithm: Geophysics, 84, no. 3, S137-S147,
    doi: 10.1190/geo2018-0446.1.
Boyd, S., N. Parikh, E. Chu, B. Peleato, and J. Eckstein, 2010, Distributed optimization and
    statistical learning via the alternating direction method of multipliers: Foundations and Trends
    in Machine Learning, 3, 1-122, doi: 10.1561/2200000016.
"""

import os
import sys

import numpy as np

try:                                   # package import (Acoustic-2D/src/fd_stencils)
    from . import implicit_fd as fd
except ImportError:                    # script import (Check_func/FD_stencils)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import implicit_fd as fd   # noqa: E402


# =============================================================================
# Koene and Robertsson (2020): complex-valued Remez exchange for arbitrary samples
# =============================================================================
def _koene_basis(offsets, n, cost, k):
    """B[k, l] and target T[k] with E(k) = T(k) - B(k) @ alpha for the three cost functions."""
    k = np.asarray(k, dtype=np.float64)[:, None]
    D = np.asarray(offsets, dtype=np.float64)[None, :]
    e = np.exp(1j*k*D)
    ikn = (1j*k)**n
    if cost == 'total':
        return e, ikn[:, 0]
    if cost == 'relative':
        return e/ikn, np.ones(k.shape[0], dtype=complex)
    if cost == 'group':
        return ((1-n) + 1j*k*D)*e/ikn, np.ones(k.shape[0], dtype=complex)
    raise ValueError("cost must be 'total', 'relative' or 'group'")


def _koene_constraints(offsets, n, cost):
    """sum alpha_l Delta_l^p = 0 for 0 <= p < n (eq. 14), which keeps Er and Eg finite at k = 0."""
    if cost == 'total' or n == 0:
        return None, None
    D = np.asarray(offsets, dtype=np.float64)
    return np.array([D**p for p in range(n)]), np.zeros(n)


def _solve_real(Bc, Tc, C, d):
    """
    least-squares solution of the complex system Bc h = Tc for a real h, with C h[:L] = d.
    The constraints are imposed exactly with a null-space parametrization h = h_p + Z beta,
    because the rows of Er and Eg grow as 1/k^n near k = 0 and would swamp a penalty or KKT form.
    """
    A = np.vstack([Bc.real, Bc.imag])
    y = np.concatenate([Tc.real, Tc.imag])
    if C is None:
        return np.linalg.lstsq(A, y, rcond=None)[0]
    n_h = A.shape[1]
    Cf = np.hstack([C, np.zeros((C.shape[0], n_h - C.shape[1]))])
    h_p = np.linalg.lstsq(Cf, d, rcond=None)[0]
    _, s, Vt = np.linalg.svd(Cf)
    Z = Vt[np.sum(s > 1e-12*s[0]):].T
    beta = np.linalg.lstsq(A @ Z, y - A @ h_p, rcond=None)[0]
    return h_p + Z @ beta


def _k_start(Kc, n, cost):
    """first wavenumber of the fit: 1e-3 Kc for the relative and group errors (singular at k = 0), else 0."""
    return 1e-3*Kc if (cost != 'total' and n > 0) else 0.0


def koene_weights_l2(offsets, n, Kc, cost='relative', extra=1000):
    """
    L2-optimal weights of Koene and Robertsson (2020): steps 0 and 1 of the Remez exchange with
    m + extra linearly spaced wavenumbers (their FD_*(offsets, n, Kc, 1e3)), which makes eq. 19
    overdetermined.  Returns alpha (L,).

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    L = len(offsets)
    n_c = 0 if (cost == 'total' or n == 0) else n
    m = int(np.ceil((L + 1 - n_c)/2)) + extra
    k = np.linspace(_k_start(Kc, n, cost), Kc, m)
    B, T = _koene_basis(offsets, n, cost, k)
    theta = np.arange(m)*np.pi
    Bc = np.hstack([B, np.exp(1j*theta)[:, None]])
    C, d = _koene_constraints(offsets, n, cost)
    return _solve_real(Bc, T, C, d)[:L]


def _maxima(a, m):
    """indices of the m largest local maxima of a (endpoints included when they are maxima; the last point always)."""
    n_k = len(a)
    idx = [i for i in range(1, n_k-1) if a[i] >= a[i-1] and a[i] >= a[i+1]]
    if a[0] >= a[1]:
        idx = [0] + idx
    idx = sorted(set(idx + [n_k-1]))
    if len(idx) > m:
        keep = sorted(idx[:-1], key=lambda i: -a[i])[:m-1]
        idx = sorted(keep + [n_k-1])
    return idx


def koene_weights_linf(offsets, n, Kc, cost='relative', extra=0, n_k=20001, max_iter=200, tol=1e-10,
                       return_info=False):
    """
    Equiripple (L-infinity) weights of Koene and Robertsson (2020), complex-valued Remez exchange:
      step 0  m maxima (eq. 22, plus extra), initialized with the maxima of the L2-optimal error
              (as they recommend; linearly spaced k_j and theta_j = (j-1) pi if too few maxima)
      step 1  solve |E| exp(i theta_j) + sum_l alpha_l B_l(k_j) = T(k_j) for the real alpha_l and |E| (eq. 19)
      step 2  exchange: the m largest local maxima of |E(k)| on a dense grid (always including Kc),
              with their phases theta_j = arg E(k_j)
      step 3  stop when | ||E|| - ||E||_previous | / ||E|| <= tol (eq. 24)
    offsets : sample positions Delta_l relative to the evaluation point (in grid spacings)
    n       : derivative order (0 = interpolation)
    Returns alpha (L,), or (alpha, info) with info = dict(E_max, E_ref, iterations);
    the solution is equiripple when E_ref (the level of eq. 19) equals E_max.

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    L = len(offsets)
    n_c = 0 if (cost == 'total' or n == 0) else n
    m = int(np.ceil((L + 1 - n_c)/2)) + extra
    k0 = _k_start(Kc, n, cost)
    kd = np.linspace(k0, Kc, n_k)
    Bd, Td = _koene_basis(offsets, n, cost, kd)
    C, d = _koene_constraints(offsets, n, cost)
    E = Td - Bd @ koene_weights_l2(offsets, n, Kc, cost)
    idx = _maxima(np.abs(E), m)
    if len(idx) == m:
        kj, th = kd[idx], np.angle(E[idx])
    else:
        kj, th = np.linspace(k0, Kc, m), np.arange(m)*np.pi
    E_prev = np.inf
    for it in range(1, max_iter+1):
        B, T = _koene_basis(offsets, n, cost, kj)
        h = _solve_real(np.hstack([B, np.exp(1j*th)[:, None]]), T, C, d)
        alpha, E_ref = h[:L], h[L]
        E = Td - Bd @ alpha
        a = np.abs(E)
        E_max = a.max()
        idx = _maxima(a, m)
        if len(idx) < m or abs(E_max - E_prev) <= tol*E_max:
            break
        kj, th, E_prev = kd[idx], np.angle(E[idx]), E_max
    if return_info:
        return alpha, dict(E_max=E_max, E_ref=abs(E_ref), iterations=it)
    return alpha


def koene_weights(offsets, n, Kc, cost='relative', norm='inf', extras=(0, 1, 2)):
    """
    Optimal FD weights of Koene and Robertsson (2020) for arbitrary sample offsets.
    norm='inf' runs the exchange with m + extra maxima (their Appendix A: symmetric operators need
    one more maximum than eq. 22) and keeps the equiripple solution (E_ref = E_max) with the
    smallest maximum error.

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    if norm == '2':
        return koene_weights_l2(offsets, n, Kc, cost)
    best = None
    for extra in extras:
        try:
            alpha, info = koene_weights_linf(offsets, n, Kc, cost, extra=extra, return_info=True)
        except np.linalg.LinAlgError:
            continue
        ok = abs(info['E_max'] - info['E_ref']) <= 1e-3*info['E_max']       # equiripple
        if best is None or (ok, -info['E_max']) > (best[2], -best[1]['E_max']):
            best = (alpha, info, ok)
    return best[0]


def koene_error(offsets, n, alpha, cost, k):
    """error E(k) = T(k) - B(k) @ alpha of the weights alpha for the cost function `cost`."""
    B, T = _koene_basis(offsets, n, cost, k)
    return T - B @ alpha


def _koene_regular_basis(N, grid, cost):
    """
    Real form of the three cost functions on a symmetric regular grid (Koene and Robertsson 2020:
    with symmetric samples the error is real for even and imaginary for odd derivatives), with the
    symbol S(k) = sum_l 2 c_l (1 - cos l k) ~ k^2 (central) or S(k) = sum_l 2 c_l sin((l-1/2) k) ~ k (staggered):
      central   total  k^2 - S - c_off          relative  1 - S/k^2      group  1 - S'/k + S/k^2
      staggered total  k - S                    relative  1 - S/k        group  1 - S'
    The total error of the central grid keeps the free central weight of Koene's formulation as
    the extra unknown c_off (the constant term); the relative and group-velocity errors impose
    sum alpha_l = 0 (eq. 14), that is, c_0 = -2 sum c_l.
    Returns basis(k) -> (n_k, n_unknown) and target(k) with E = target - basis @ x.
    """
    l = np.arange(1, N+1, dtype=np.float64)

    def safe(f, lim):
        """f(k) with its limit `lim` at k -> 0 (|k| < 1e-6), to avoid the division by k."""
        def g(k):
            k = np.asarray(k, dtype=np.float64)[:, None]
            small = np.abs(k) < 1e-6
            kk = np.where(small, 1.0, k)
            return np.where(small, lim, f(kk))
        return g

    if grid == 'central':
        if cost == 'total':
            return (lambda k: np.hstack([2.0*(1.0 - np.cos(np.asarray(k)[:, None]*l)), np.ones((len(k), 1))]),
                    lambda k: np.asarray(k)**2)
        if cost == 'relative':
            return safe(lambda k: 2.0*(1.0 - np.cos(k*l))/k**2, l**2), lambda k: np.ones(len(k))
        return (safe(lambda k: 2.0*l*np.sin(k*l)/k - 2.0*(1.0 - np.cos(k*l))/k**2, l**2),
                lambda k: np.ones(len(k)))
    h = l - 0.5
    if cost == 'total':
        return lambda k: 2.0*np.sin(np.asarray(k)[:, None]*h), lambda k: np.asarray(k, dtype=np.float64)
    if cost == 'relative':
        return safe(lambda k: 2.0*np.sin(k*h)/k, 2.0*h), lambda k: np.ones(len(k))
    return lambda k: 2.0*h*np.cos(np.asarray(k)[:, None]*h), lambda k: np.ones(len(k))


def _koene_regular(N, grid, Kc, cost, norm, n_k=20001):
    """Koene weights on a regular central or staggered grid from the real basis of _koene_regular_basis:
    norm = 'inf' Remez exchange (equiripple), else least squares on [0, Kc]."""
    basis, target = _koene_regular_basis(N, grid, cost)
    n = N + (1 if (grid == 'central' and cost == 'total') else 0)
    if norm == 'inf':
        x, _, _, _ = fd._remez(basis, target, n, 0.0, Kc, n_k, 200, 1e-12)
    else:
        k = np.linspace(0.0, Kc, 1001)
        x = np.linalg.lstsq(basis(k), target(k), rcond=None)[0]
    c = x[:N]
    if grid == 'central':
        c0 = -2.0*np.sum(c) - (x[N] if cost == 'total' else 0.0)
        return np.concatenate([[c0], c])
    return np.concatenate([[0.0], c])


def koene_central_second(N, Kc, cost='relative', norm='inf'):
    """
    second derivative on a central grid, offsets -N..N (Koene and Robertsson 2020); the symmetric
    problem is real, so the exchange is the real Remez exchange. Returns coeff_arr (c_0, c_1..c_N);
    for cost='total', c_0 differs from -2 sum c_l (error at k = 0 allowed, as in Koene's total error).

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    return _koene_regular(N, 'central', Kc, cost, norm)


def koene_stagger_first(N, Kc, cost='relative', norm='inf'):
    """first derivative on a staggered grid, offsets +-(l-1/2); returns coeff_arr (0, c_1..c_N).

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    return _koene_regular(N, 'stagger', Kc, cost, norm)


def koene_for_tolerance(func, N, tol=1e-4, cost='relative', norm='inf', k_lo=0.05*np.pi, k_hi=0.99*np.pi,
                        n_bisect=30):
    """widest Kc for which max |cost function| <= tol on [0, Kc]; func is koene_central_second or koene_stagger_first.

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    central = func is koene_central_second
    for _ in range(n_bisect):
        Kc = 0.5*(k_lo + k_hi)
        c = func(N, Kc, cost, norm)
        e = regular_grid_error(c, 'central' if central else 'stagger', cost, np.linspace(1e-4*Kc, Kc, 4001))
        if np.max(np.abs(e)) > tol:
            k_hi = Kc
        else:
            k_lo = Kc
    return func(N, k_lo, cost, norm), k_lo


def regular_grid_error(coeff_arr, grid, cost, k):
    """the three cost functions of Koene and Robertsson (2020) for a regular-grid coeff_arr (real).

    References
    ----------
    Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for
        arbitrarily sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
    """
    k = np.asarray(k, dtype=np.float64)
    if grid == 'central':        # S(k) ~ k^2
        S = fd.symbol_second_explicit(coeff_arr, k)
        dS = sum(2.0*coeff_arr[l]*l*np.sin(l*k) for l in range(1, len(coeff_arr)))
        if cost == 'total':
            return k**2 - S + (coeff_arr[0] + 2.0*np.sum(coeff_arr[1:]))
        if cost == 'relative':
            return 1.0 - S/k**2
        return 1.0 - dS/k + S/k**2
    S = fd.symbol_first_stagger_explicit(coeff_arr, k)      # S(k) ~ k
    dS = sum(2.0*coeff_arr[l]*(l-0.5)*np.cos((l-0.5)*k) for l in range(1, len(coeff_arr)))
    if cost == 'total':
        return k - S
    if cost == 'relative':
        return 1.0 - S/k
    return 1.0 - dS


# =============================================================================
# Miao and Zhang (2022): L1-2D, and the single-direction L1-1D, L2-1D, Linf-1D
# =============================================================================
def admm_l1(A, b, c0, rho=100000.0001, n_iter=200000, tol=1e-11, n_check=500):
    """
    Algorithm 1 of Miao and Zhang (2022):  min ||d||_1  subject to  A c + b = d.
      c <- (A^T A)^{-1} A^T (d - b - u),  d <- soft(A c + b + u, 1/rho),  u <- u + A c + b - d
    Stops after n_iter iterations, or when the coefficients change by less than tol over n_check
    iterations (long operators need tens of thousands of iterations from the Taylor start).

    References
    ----------
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    Boyd, S., N. Parikh, E. Chu, B. Peleato, and J. Eckstein, 2010, Distributed optimization and
        statistical learning via the alternating direction method of multipliers: Foundations and
        Trends in Machine Learning, 3, 1-122, doi: 10.1561/2200000016.
    """
    P = np.linalg.solve(A.T @ A, A.T)
    c = np.array(c0, dtype=np.float64)
    c_old = c.copy()
    u = np.zeros(A.shape[0])
    d = A @ c + b
    for it in range(1, n_iter+1):
        c = P @ (d - b - u)
        v = A @ c + b + u
        d = np.sign(v)*np.maximum(np.abs(v) - 1.0/rho, 0.0)
        u = v - d
        if it % n_check == 0:
            if np.max(np.abs(c - c_old)) < tol:
                break
            c_old = c.copy()
    return c


def irls_l1(A, b, c0, n_iter=200, delta=1e-12, tol=1e-13):
    """
    min ||A c + b||_1 by iteratively reweighted least squares, weights 1/max(|r_i|, delta_it) with
    delta_it decreasing to delta; much faster than admm_l1 for the large 2D problem, same optimum.
    """
    c = np.array(c0, dtype=np.float64)
    r = A @ c + b
    dl = max(np.max(np.abs(r))*1e-2, delta)
    for _ in range(n_iter):
        w = 1.0/np.maximum(np.abs(r), dl)
        Aw = A*w[:, None]
        c_new = np.linalg.solve(A.T @ Aw, -(Aw.T @ b))
        r = A @ c_new + b
        done = np.max(np.abs(c_new - c)) < tol
        c = c_new
        if done and dl <= delta:
            break
        dl = max(dl*0.5, delta)
    return c


def _l1(A, b, c0, solver, n_iter=None):
    """min ||A c - b||_1 from the start c0, by ADMM (solver='admm') or IRLS."""
    if solver == 'admm':
        return admm_l1(A, b, c0) if n_iter is None else admm_l1(A, b, c0, n_iter=n_iter)
    return irls_l1(A, b, c0)


def _basis_1d(N, kc, h, I):
    """matrix A and target b of the 1-D L1 fit A c ~ b on I wavenumbers in (0, kc] (Miao and Zhang 2020)."""
    k = np.arange(1, I+1)*kc/I
    A = np.array([2.0*(1.0 - np.cos(m*k*h)) for m in range(1, N+1)]).T
    return A, -(k*h)**2


def miao_l1_1d(order, kc, h, I=1000, solver='admm'):
    """
    L1-1D (Miao and Zhang 2020; eq. 12 of Miao and Zhang 2022). Returns coeff_arr (c_0..c_N).
    solver: 'admm' (their Algorithm 1) or 'irls'.

    References
    ----------
    Miao, Z., and J. Zhang, 2020, Reducing error accumulation of optimized finite-difference scheme
        using the minimum norm: Geophysics, 85, no. 5, T275-T291, doi: 10.1190/geo2019-0758.1.
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    """
    N = order//2
    A, b = _basis_1d(N, kc, h, I)
    c = _l1(A, b, fd.FD_second_derivative_coeff(order=order)[1:], solver)
    return np.concatenate([[-2.0*np.sum(c)], c])


def miao_l2_1d(order, kc, h, I=1000):
    """L2-1D (Liu 2013): least squares of the error of eq. 12. Returns coeff_arr.

    References
    ----------
    Liu, Y., 2013, Globally optimal finite-difference schemes based on least squares: Geophysics,
        78, no. 4, T113-T132, doi: 10.1190/geo2012-0480.1.
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    """
    A, b = _basis_1d(order//2, kc, h, I)
    c = np.linalg.lstsq(A, -b, rcond=None)[0]
    return np.concatenate([[-2.0*np.sum(c)], c])


def miao_linf_1d(order, kc, h):
    """Linf-1D (He et al. 2019): minimax of the error of eq. 12 on [0, kc h]. Returns coeff_arr.

    References
    ----------
    He, Z., J. Zhang, and Z. Yao, 2019, Determining the optimal coefficients of the explicit
        finite-difference scheme using the Remez exchange algorithm: Geophysics, 84, no. 3,
        S137-S147, doi: 10.1190/geo2018-0446.1.
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    """
    N = order//2
    a, _ = fd.implicit_second_remez(0, N, k_min=0.0, k_max=kc*h)
    return fd.explicit_coeff_from_a(a, 'central')


def l1_explicit(N, grid, K, I=1000, solver='irls'):
    """
    L1 (minimum-norm) coefficients of an explicit stencil of length N on [0, K] (Miao and Zhang 2020),
    for the central second derivative (error 2 sum c_l (1 - cos l k) - k^2) or the staggered first
    derivative (error 2 sum c_l sin((l - 1/2) k) - k), with k_i = i K/I, i = 1..I.
    Returns coeff_arr.

    References
    ----------
    Miao, Z., and J. Zhang, 2020, Reducing error accumulation of optimized finite-difference scheme
        using the minimum norm: Geophysics, 85, no. 5, T275-T291, doi: 10.1190/geo2019-0758.1.
    """
    k = np.arange(1, I+1)*K/I
    if grid == 'central':
        A = np.array([2.0*(1.0 - np.cos(l*k)) for l in range(1, N+1)]).T
        b, c0 = -k**2, fd.FD_second_derivative_coeff(order=2*N)[1:]
    else:
        A = np.array([2.0*np.sin((l - 0.5)*k) for l in range(1, N+1)]).T
        b, c0 = -k, fd.FD_first_derivative_coeff_stagger(order=2*N)[1:]
    c = _l1(A, b, c0, solver)
    return np.concatenate([[-2.0*np.sum(c) if grid == 'central' else 0.0], c])


def l1_for_tolerance(N, grid, tol=1e-4, k_lo=0.05*np.pi, k_hi=0.99*np.pi, n_bisect=30):
    """widest K for which the L1 coefficients keep max |k' - k^p| <= tol on [0, K].

    References
    ----------
    Miao, Z., and J. Zhang, 2020, Reducing error accumulation of optimized finite-difference scheme
        using the minimum norm: Geophysics, 85, no. 5, T275-T291, doi: 10.1190/geo2019-0758.1.
    """
    for _ in range(n_bisect):
        K = 0.5*(k_lo + k_hi)
        e = regular_grid_error(l1_explicit(N, grid, K), grid, 'total', np.linspace(1e-4*K, K, 4001))
        if np.max(np.abs(e)) > tol:
            k_hi = K
        else:
            k_lo = K
    return l1_explicit(N, grid, k_lo), k_lo


def miao_optimal_order(kc, h, eta=1e-3, method=miao_l1_1d, order_max=200):
    """
    Smallest even order whose single-direction coefficients satisfy
    max_{k in [0, kc]} |2 sum c_m (1 - cos m k h) - (k h)^2| <= eta  (eqs. 10-11, Algorithm 2).

    References
    ----------
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    """
    kk = np.linspace(0.0, kc*h, 4001)
    for order in range(4, order_max+1, 2):
        c = method(order, kc, h)
        if np.max(np.abs(fd.symbol_second_explicit(c, kk) - kk**2)) <= eta:
            return order, c
    raise RuntimeError("no order found below order_max")


def miao_l1_2d(order_x, order_z, kc, dx, dz, I=1000, J=200, c0=None, solver='irls'):
    """
    L1-2D coefficients (eqs. 8 and 14-17 of Miao and Zhang 2022) of the 2D Laplacian
        (1/dx^2)(c_0 p_0 + sum c_m (p_m + p_-m)) + (1/dz^2)(d_0 p_0 + sum d_n (p_n + p_-n)),
    k_i = i kc/I (i = 1..I), theta_j = j pi/(2J) (j = 0..J), solved with admm_l1 from c0
    (default: the Taylor coefficients, as in their Algorithm 1).
    solver: 'irls' (default, seconds) or 'admm' (their Algorithm 1, tens of minutes for 2e5 samples).
    Returns coeff_arr_x (c_0..c_{M/2}), coeff_arr_z (d_0..d_{N/2}).

    References
    ----------
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    Boyd, S., N. Parikh, E. Chu, B. Peleato, and J. Eckstein, 2010, Distributed optimization and
        statistical learning via the alternating direction method of multipliers: Foundations and
        Trends in Machine Learning, 3, 1-122, doi: 10.1561/2200000016.
    """
    M, N = order_x//2, order_z//2
    k = np.arange(1, I+1)*kc/I
    th = np.arange(0, J+1)*np.pi/(2*J)
    K, TH = np.meshgrid(k, th, indexing='ij')
    K, TH = K.ravel(), TH.ravel()
    A = np.array([2.0/dx**2*(1.0 - np.cos(m*K*dx*np.cos(TH))) for m in range(1, M+1)]
                 + [2.0/dz**2*(1.0 - np.cos(n*K*dz*np.sin(TH))) for n in range(1, N+1)]).T
    if c0 is None:
        c0 = np.concatenate([fd.FD_second_derivative_coeff(order=order_x)[1:],
                             fd.FD_second_derivative_coeff(order=order_z)[1:]])
    c = _l1(A, -K**2, c0, solver)
    cx, cz = c[:M], c[M:]
    return np.concatenate([[-2.0*np.sum(cx)], cx]), np.concatenate([[-2.0*np.sum(cz)], cz])


def miao_l1_2d_design(kc, dx, dz, eta=1e-3, **kw):
    """
    Algorithm 2 of Miao and Zhang (2022): orders from miao_optimal_order, then miao_l1_2d, started
    from the L1-1D coefficients of the two directions (same optimum as the Taylor start, fewer iterations).

    References
    ----------
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    """
    order_x, c1x = miao_optimal_order(kc, dx, eta)
    order_z, c1z = miao_optimal_order(kc, dz, eta)
    cx, cz = miao_l1_2d(order_x, order_z, kc, dx, dz, c0=np.concatenate([c1x[1:], c1z[1:]]), **kw)
    return dict(order_x=order_x, order_z=order_z, cx=cx, cz=cz)


def miao_error_2d(cx, cz, dx, dz, k, theta):
    """eps(k, theta) of eq. 7 (with -k^2): numerical minus exact Laplacian symbol.

    References
    ----------
    Miao, Z., and J. Zhang, 2022, Optimizing finite-difference scheme in multidirections on
        rectangular grids based on the minimum norm: Geophysics, 87, no. 4, F41-F54,
        doi: 10.1190/geo2021-0283.1.
    """
    k, theta = np.meshgrid(k, theta, indexing='ij')
    s = sum(2.0*cx[m]*(1.0 - np.cos(m*k*dx*np.cos(theta))) for m in range(1, len(cx)))/dx**2
    s += sum(2.0*cz[n]*(1.0 - np.cos(n*k*dz*np.sin(theta))) for n in range(1, len(cz)))/dz**2
    return s - k**2


# =============================================================================
# validation against the tables of the two papers
# =============================================================================
if __name__ == "__main__":
    np.set_printoptions(precision=8, suppress=True, linewidth=150)

    print("Koene and Robertsson (2020), Table 1: interpolation (n = 0) at offsets -2.3:1.7")
    off = np.arange(-2.3, 1.71, 1.0)
    table1 = {(1, 'relative', '2'):   [0.0242, -0.1443, 0.8859, 0.2665, -0.0324],
              (1, 'group', '2'):      [0.0268, -0.1463, 0.8832, 0.2727, -0.0364],
              (1, 'relative', 'inf'): [0.0250, -0.1455, 0.8857, 0.2680, -0.0333],
              (1, 'group', 'inf'):    [0.0282, -0.1476, 0.8829, 0.2745, -0.0381],
              (2, 'relative', '2'):   [0.0473, -0.1668, 0.8759, 0.3042, -0.0614],
              (2, 'group', '2'):      [0.0704, -0.1524, 0.8694, 0.2955, -0.0970],
              (2, 'relative', 'inf'): [0.0576, -0.1715, 0.8750, 0.3105, -0.0723],
              (2, 'group', 'inf'):    [0.0996, -0.1321, 0.8735, 0.2674, -0.1331]}
    for (Kc, cost, norm), ref in table1.items():
        a = koene_weights(off, 0, Kc, cost, norm)
        print(f"  Kc={Kc} {cost:8s} L{norm:3s} {np.round(a, 4)}  max|diff| = {np.max(np.abs(np.round(a, 4) - ref)):.1e}")

    print("\nKoene on regular grids: real Remez (koene_central_second / koene_stagger_first) against the")
    print("complex-valued exchange (koene_weights) on the same symmetric offsets, relative error, N = 4, Kc = 0.6 pi:")
    Kc = 0.6*np.pi
    for grid, func, off, n_d in (('central', koene_central_second, np.arange(-4.0, 5.0), 2),
                                 ('stagger', koene_stagger_first, np.r_[-(np.arange(4, 0, -1) - 0.5), np.arange(1, 5) - 0.5], 1)):
        c = func(4, Kc, 'relative', 'inf')
        alpha = koene_weights(off, n_d, Kc, 'relative', 'inf')
        c_cplx = 0.5*(alpha[4+(grid == 'central'):] + (1 if grid == 'central' else -1)*alpha[3::-1])
        e = regular_grid_error(c, grid, 'relative', np.linspace(1e-4*Kc, Kc, 20001))
        print(f"  {grid}: max|coef diff| = {np.max(np.abs(c[1:] - c_cplx)):.1e},  max|Er| = {np.abs(e).max():.3e}")

    print("\nMiao and Zhang (2022), Table 1 (square grid, kc = 0.372, dx = dz = 5 m, eta = 1e-3)")
    kc, eta = 0.372, 1e-3
    T1 = {'L1-1D':   [1.78195660, -0.31177758, 0.07338095, -0.01513107, 0.00190406],
          'L2-1D':   [1.78789329, -0.31607189, 0.07578864, -0.01610169, 0.00212340],
          'Linf-1D': [1.79408436, -0.32061100, 0.07839354, -0.01719747, 0.00238938],
          'L1-2D':   [1.77191160, -0.30464055, 0.06950383, -0.01364795, 0.00159312]}
    for h in (5.0, 6.0, 7.0):
        print(f"  optimal order for h = {h}: {miao_optimal_order(kc, h, eta)[0]}   (paper: 10, 16, 24)")
    for name, f in (('L1-1D', miao_l1_1d), ('L2-1D', miao_l2_1d), ('Linf-1D', miao_linf_1d)):
        c = f(10, kc, 5.0)
        print(f"  {name:8s} {c[1:]}  max|diff| = {np.max(np.abs(c[1:] - T1[name])):.1e}")
    cx, cz = miao_l1_2d(10, 10, kc, 5.0, 5.0)
    print(f"  L1-2D c  {cx[1:]}  max|diff| = {np.max(np.abs(cx[1:] - T1['L1-2D'])):.1e}")
    print(f"  L1-2D d  {cz[1:]}  max|diff| = {np.max(np.abs(cz[1:] - T1['L1-2D'])):.1e}")

    print("\nMiao and Zhang (2022), Table 3 (r = 1.2: dx = 5 m, dz = 6 m), L1-2D")
    T3c = [1.77033105, -0.30352092, 0.06890054, -0.01342080, 0.00155008]
    T3d = [1.88932472, -0.39728277, 0.13128461, -0.04787385, 0.01690496, -0.00527944, 0.00130185, -0.00019629]
    D = miao_l1_2d_design(kc, 5.0, 6.0, eta)
    print(f"  our orders {D['order_x']}, {D['order_z']} (paper: 10, 16); coefficients below with the paper's orders")
    cx, cz = miao_l1_2d(10, 16, kc, 5.0, 6.0)
    D = dict(cx=cx, cz=cz)
    print(f"  c  {D['cx'][1:]}  max|diff| = {np.max(np.abs(D['cx'][1:] - T3c)):.1e}")
    if len(D['cz']) - 1 == len(T3d):
        print(f"  d  {D['cz'][1:]}  max|diff| = {np.max(np.abs(D['cz'][1:] - T3d)):.1e}")
    else:
        print(f"  d  {D['cz'][1:]}  (order differs from the paper)")
