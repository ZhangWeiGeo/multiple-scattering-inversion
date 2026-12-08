"""
FD_coefficients_stagger.py -- coefficients of the explicit staggered first-derivative stencil used by
the elastic solvers (Wave_elastic_2D, Wave_elastic_3D), their dispersion and the stability limit.
The same file is used in Elastic-2D/src and Elastic-3D/src (keep the two copies identical).

Stencil (fwi_wz.tex, eq. fd:stag_explicit), FD_order = 2N, coefficients c_l:
    d_x p |_j = 1/dx sum_{l=1}^{N} c_l (p_{j+(2l-1)/2} - p_{j-(2l-1)/2})
stored by the CUDA kernels as coeff_arr = [0, c_1, .., c_N] (eq. fd:stag_code: forward stencil
p[j+l-1] - p[j-l] for the derivative at an integer point, backward p[j+l] - p[j-l+1] at a half point).
Normalized symbol (eq. st:sigma_stag_EFD), kbar = k dx:
    eta(kbar) = 2 sum_l c_l sin((2l-1) kbar / 2)  ~  kbar
Stability (section sec:fd:stability, eqs. st:beta and st:combined), leapfrog C = 2:
    beta = max_{0 <= kbar <= pi} eta(kbar)^2,     dt <= C / (sqrt(beta) d v_max),
    d = sqrt(sum 1/dx_i^2) over the 2 or 3 grid directions.
eta^2 is largest at kbar = pi for the Taylor coefficients (sqrt(beta) = 2 sum |c_l|) and, checked for
orders 8, 12, 16, for all optimized designs here, so beta = [2 sum (-1)^(l+1) c_l]^2 (eq. st:beta_stag_EFD);
it is computed as the maximum over [0, pi] (eq. st:beta), which also covers a design peaking below pi.

Methods (fd_coeff_method, case-insensitive; the design runs once, cached):
    'taylor'   Taylor, scaled binomial window (eq. fd:coef_stag)        [Fornberg 1988; Chu and Stoffa 2012]
    'ls'       least squares of eta - kbar on [0, k_max]                [Liu 2014]
    'remez'    equiripple relative error 1 - eta/kbar on [0, k_max]     [Koene and Robertsson 2020]
    'maxnorm'  maximum norm of the absolute error eta - kbar, widest band within epsilon
               (eq. fd:maxnorm), solved by Remez exchange               [Zhang and Yao 2013; He et al. 2019]
    'l1b'      minimum (L1) norm of eta - kbar on [0, k_max]            [Miao and Zhang 2020]
k_max: the band; None -> the widest band in which max |eta - kbar| <= epsilon = fd_tol (default 1e-4,
Zhang and Yao 2013); 'remez' uses the relative error for this test.  'l1a' (Miao and Zhang 2022) is a
multidirection design of the second-derivative Laplacian and has no staggered first-derivative form.

The designs are done by fd_stencils/implicit_fd.py and fd_stencils/explicit_fd_opt.py (copies of
Check_func/FD_stencils, identical to Acoustic-2D/src/fd_stencils).

References
----------
Fornberg, B., 1988, Generation of finite difference formulas on arbitrarily spaced grids: Mathematics
    of Computation, 51, 699-706, doi: 10.1090/S0025-5718-1988-0935077-0.
Chu, C., and P. L. Stoffa, 2012, Determination of finite-difference weights using scaled binomial
    windows: Geophysics, 77, no. 3, W17-W26, doi: 10.1190/geo2011-0336.1.
Liu, Y., 2014, Optimal staggered-grid finite-difference schemes based on least-squares for wave
    equation modelling: Geophysical Journal International, 197, no. 2, 1033-1047,
    doi: 10.1093/gji/ggu032.
Koene, E. F. M., and J. O. A. Robertsson, 2020, Optimal finite-difference operators for arbitrarily
    sampled data: Geophysics, 85, no. 3, F39-F51, doi: 10.1190/geo2019-0081.1.
Zhang, J., and Z. Yao, 2013, Optimized explicit finite-difference schemes for spatial derivatives
    using maximum norm: Journal of Computational Physics, 250, 511-526.
He, Z., J. Zhang, and Z. Yao, 2019, Determining the optimal coefficients of the explicit
    finite-difference scheme using the Remez exchange algorithm: Geophysics, 84, no. 3, S137-S147,
    doi: 10.1190/geo2018-0446.1.
Miao, Z., and J. Zhang, 2020, Reducing error accumulation of optimized finite-difference scheme using
    the minimum norm: Geophysics, 85, no. 5, T275-T291, doi: 10.1190/geo2019-0758.1.
"""

import os
import sys
from functools import lru_cache

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from fd_stencils import implicit_fd as implicit_fd_design        # noqa: E402  Taylor, LS, maxnorm (Remez)
from fd_stencils import explicit_fd_opt as explicit_fd_design    # noqa: E402  Koene (2020), Miao and Zhang (2020)


# global plotting switch (python-plotting-rules): dpi of plot_stagger_fit when dpi=None
PLOT_DPI = 150

STAGGER_METHODS = ('taylor', 'ls', 'remez', 'maxnorm', 'l1b')
_ALIASES = {'max_norm': 'maxnorm', 'max-norm': 'maxnorm', 'linf': 'maxnorm',
            'l1': 'l1b', 'l1_b': 'l1b', 'l1-b': 'l1b'}
LABELS = {'taylor': 'Taylor', 'ls': 'LS', 'remez': 'REMEZ', 'maxnorm': 'maxnorm', 'l1b': 'L1b'}


def normalize_method(method):
    """case-insensitive method name; default 'taylor'."""
    m = 'taylor' if method is None else str(method).strip().lower()
    m = _ALIASES.get(m, m)
    if m == 'l1a':
        raise ValueError("fd_coeff_method='L1a' (Miao and Zhang 2022) designs the second-derivative Laplacian over "
                         "all angles and has no staggered first-derivative form; use 'L1b'")
    if m not in STAGGER_METHODS:
        raise ValueError(f"fd_coeff_method={method!r}: choose one of {STAGGER_METHODS} (case-insensitive)")
    return m


def stencil_name(order, method):
    """legend name, e.g. 'SE-FD-12 (L1b)' (staggered explicit)."""
    return f"SE-FD-{order} ({LABELS[method]})"


_DISK_CACHE = os.path.join(_HERE, 'fd_stencils', 'stagger_design_cache.json')


@lru_cache(maxsize=64)
def _design(order, method, tol, k_max):
    """design with an in-memory and an on-disk cache: the Remez / maxnorm band searches take 5-20 s,
    a cached design is read in milliseconds.  The JSON file is rewritten atomically (temporary file +
    os.replace), so concurrent cluster jobs cannot corrupt it; delete it to force a redesign."""
    import json
    key = f"{order}|{method}|{tol!r}|{k_max!r}"
    try:
        with open(_DISK_CACHE) as f:
            entry = json.load(f).get(key)
        if entry is not None:
            return np.asarray(entry['c'], dtype=np.float64), entry['k_max']
    except (OSError, ValueError):
        pass
    c, kc = _design_compute(order, method, tol, k_max)
    try:
        try:
            with open(_DISK_CACHE) as f:
                table = json.load(f)
        except (OSError, ValueError):
            table = {}
        table[key] = dict(c=c.tolist(), k_max=kc)
        tmp = f"{_DISK_CACHE}.{os.getpid()}.tmp"
        with open(tmp, 'w') as f:
            json.dump(table, f, indent=1)
        os.replace(tmp, _DISK_CACHE)
    except OSError:
        pass                                   # read-only location: keep the in-memory cache only
    return c, kc


def _design_compute(order, method, tol, k_max):
    N = order // 2
    if method == 'taylor':
        c, kc = implicit_fd_design.FD_first_derivative_coeff_stagger(order=order), None
    elif method == 'ls':
        c, kc = implicit_fd_design.explicit_optimize(N, 'stagger', 'ls', k_max=k_max, tol=tol)
    elif method == 'remez':
        if k_max is None:
            c, kc = explicit_fd_design.koene_for_tolerance(explicit_fd_design.koene_stagger_first, N, tol=tol,
                                                           cost='relative')
        else:
            c, kc = explicit_fd_design.koene_stagger_first(N, k_max, 'relative', 'inf'), k_max
    elif method == 'maxnorm':
        c, kc = implicit_fd_design.explicit_optimize(N, 'stagger', 'remez', k_max=k_max, tol=tol)
    else:   # 'l1b'
        if k_max is None:
            c, kc = explicit_fd_design.l1_for_tolerance(N, 'stagger', tol=tol)
        else:
            c, kc = explicit_fd_design.l1_explicit(N, 'stagger', k_max), k_max
    c = np.asarray(c, dtype=np.float64).copy()
    c[0] = 0.0
    return c, (None if kc is None else float(kc))


def design_stagger_coefficients(FD_order, method='taylor', tol=1e-4, k_max=None):
    """
    Coefficients of the explicit staggered first-derivative stencil (eq. fd:stag_explicit).

    FD_order : even order 2N
    method   : see the module docstring ('taylor', 'ls', 'remez', 'maxnorm', 'l1b')
    tol      : error limitation epsilon used when k_max is None (default 1e-4)
    k_max    : band [0, k_max] (normalized wavenumber kbar, rad, < pi) instead of epsilon

    Returns dict
      order, N, method, name,
      c_l        : c_1..c_N
      coeff_arr  : [0, c_1..c_N], the layout of the staggered CUDA kernels
      k_max      : band of the optimized designs (None for Taylor)
      epsilon    : error limitation
      beta       : max eta^2 on [0, pi] (eq. st:beta)
      max_err    : max |eta - kbar| on [0, k_max] (on [0, pi/2] for Taylor)
    """
    order = int(FD_order)
    if order < 2 or order % 2:
        raise ValueError(f"FD_order={FD_order}: the staggered stencil needs an even order >= 2")
    m = normalize_method(method)
    if k_max is not None and not (0.0 < float(k_max) < np.pi):
        raise ValueError(f"fd_k_max={k_max}: needs 0 < k_max < pi")
    c, kc = _design(order, m, float(tol), None if k_max is None else float(k_max))
    design = dict(order=order, N=order // 2, method=m, name=stencil_name(order, m),
                  c_l=c[1:].copy(), coeff_arr=c.copy(), k_max=kc, epsilon=float(tol))
    design['beta'] = stagger_beta(design)
    kk = np.linspace(1e-6, kc if kc is not None else 0.5*np.pi, 4001)
    design['max_err'] = float(np.max(np.abs(eta(design, kk) - kk)))
    return design


def eta(design, k):
    """normalized symbol eta(kbar) = 2 sum c_l sin((2l-1) kbar/2) (eq. st:sigma_stag_EFD)."""
    return implicit_fd_design.symbol_first_stagger_explicit(design['coeff_arr'], np.asarray(k, dtype=np.float64))


def stagger_beta(design, n_k=8001):
    """beta = max_{0 <= kbar <= pi} eta(kbar)^2 (eq. st:beta)."""
    return float(np.max(eta(design, np.linspace(0.0, np.pi, n_k))**2))


def dt_cfl_stagger(design, v_max, d_list, C=2.0):
    """
    largest stable time step dt = C / (sqrt(beta) d v_max) (eq. st:combined), d = sqrt(sum 1/dx_i^2);
    C = 2 for the second-order leapfrog of the displacement-stress elastic solvers.
    """
    d = float(np.sqrt(sum(1.0/float(h)**2 for h in d_list)))
    return float(C/(np.sqrt(design['beta'])*d*float(v_max)))


def points_per_wavelength(kbar):
    """grid points per wavelength of the normalized wavenumber kbar."""
    return 2.0*np.pi/np.asarray(kbar, dtype=np.float64)


def k_max_from_model(v_min, f_max, h):
    """normalized wavenumber of the shortest wavelength of a run: 2 pi f_max h / v_min."""
    return float(2.0*np.pi*f_max*h/v_min)


def design_summary(design):
    """one-line description for the logs."""
    band = '' if design['k_max'] is None else (f"  k_max={design['k_max']/np.pi:.4f} pi "
                                              f"({points_per_wavelength(design['k_max']):.2f} points/wavelength)")
    return (f"{design['name']}{band}  epsilon={design['epsilon']:g}  max|eta-k|={design['max_err']:.2e}  "
            f"beta={design['beta']:.5f}  c={np.array2string(design['c_l'], precision=8, separator=', ')}")


# -----------------------------------------------------------------------------
# fit figures
# -----------------------------------------------------------------------------
def plot_stagger_fit(design_list, out_dir, tag='stagger', marks=None, dpi=None):
    """
    Single-panel figures of staggered designs against the exact kbar:
      (a) dispersion curves eta(kbar), (b) magnification at high kbar, (c) absolute error |eta - kbar|,
      (d) relative error |eta/kbar - 1| (%), (e) phase-velocity error eta/kbar - 1 (%) against points per
      wavelength.  design_list: designs from design_stagger_coefficients.  marks: optional
      {label: kbar} drawn as vertical lines (e.g. the slowest S and P waves of a run).
    Files fd_stagger_{tag}_{a..e}_*.png in out_dir; returns the list of paths.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    k = np.linspace(1e-3, np.pi, 8001)
    colors = ['k', 'tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple']
    styles = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1))]
    rc = {'font.size': 14, 'axes.labelsize': 16, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 12}
    ticks = ([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi], ['0', r'$\pi/4$', r'$\pi/2$', r'$3\pi/4$', r'$\pi$'])
    zoom = (0.6*np.pi, np.pi)
    zm = (k >= zoom[0]) & (k <= zoom[1])
    paths = []
    with plt.rc_context(rc):
        for panel in ('a_dispersion', 'b_dispersion_zoom', 'c_abs_error', 'd_rel_error', 'e_phase_ppw'):
            fig, ax = plt.subplots(figsize=(8.5, 6.0))
            sel = zm if panel[0] == 'b' else slice(None)
            if panel[0] in 'ab':
                ax.plot(k[sel], k[sel], color='tab:gray', lw=4.0, alpha=0.6, label=r'exact $\bar{k}$')
            for i, des in enumerate(design_list):
                st = dict(color=colors[i % len(colors)], ls=styles[i % len(styles)], lw=2.2)
                e = eta(des, k)
                label = des['name'] + ('' if des['k_max'] is None else rf", $\bar{{k}}_{{\max}}={des['k_max']/np.pi:.3f}\pi$")
                if panel[0] in 'ab':
                    ax.plot(k[sel], e[sel], label=label, **st)
                elif panel[0] == 'c':
                    ax.semilogy(k, np.abs(e - k) + 1e-18, label=label, **st)
                elif panel[0] == 'd':
                    ax.semilogy(k, np.abs(e/k - 1.0)*100 + 1e-16, label=label, **st)
                else:
                    ppw = points_per_wavelength(k)
                    ax.plot(ppw, (e/k - 1.0)*100, label=label, **st)
            if panel[0] == 'e':
                ax.set_xlim(2.0, 12.0); ax.set_ylim(-8.0, 2.0); ax.axhline(0.0, color='tab:gray', lw=1.0)
                ax.set_xlabel('grid points per wavelength'); ax.set_ylabel('phase-velocity error (%)')
                for j, (lab, kb) in enumerate((marks or {}).items()):
                    ax.axvline(points_per_wavelength(kb), color='tab:gray', ls=(0, (1, 2)), lw=1.8)
                    ax.text(points_per_wavelength(kb), 1.5 - 0.8*j, f' {lab}', fontsize=12, va='top')
            else:
                if panel[0] == 'b':
                    ax.set_xlim(*zoom)
                    t = np.linspace(zoom[0], zoom[1], 3)
                    ax.set_xticks(t); ax.set_xticklabels([rf'${x/np.pi:.1f}\pi$' if x < np.pi else r'$\pi$' for x in t])
                else:
                    ax.set_xlim(0, np.pi); ax.set_xticks(ticks[0]); ax.set_xticklabels(ticks[1])
                ax.set_xlabel(r'normalized wavenumber $\bar{k}$ (rad)')
                if panel[0] == 'c':
                    ax.set_ylim(1e-10, 10); ax.set_ylabel(r'absolute error $|\eta-\bar{k}|$')
                    eps = [d['epsilon'] for d in design_list if d['k_max'] is not None]
                    if eps:
                        ax.axhline(eps[0], color='k', lw=1.0, ls=(0, (1, 3)))
                elif panel[0] == 'd':
                    ax.set_ylim(1e-8, 100); ax.set_ylabel('relative error (%)')
                else:
                    ax.set_ylabel(r'$\eta(\bar{k})$')
                for lab, kb in (marks or {}).items():
                    ax.axvline(kb, color='tab:gray', ls=(0, (1, 2)), lw=1.8)
            ax.grid(alpha=0.3)
            ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))
            path = os.path.join(out_dir, f"fd_stagger_{tag}_{panel}.png")
            fig.savefig(path, dpi=PLOT_DPI if dpi is None else dpi, bbox_inches='tight'); plt.close(fig)
            paths.append(path)
    return paths
