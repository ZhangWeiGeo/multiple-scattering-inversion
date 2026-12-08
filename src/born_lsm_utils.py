"""
born_lsm_utils.py (Elastic-2D/src) -- shared helpers of the truncated-Born tests in Elastic-2D/t_lsm (JCP R1, 2026-11-19).

Contents
--------
  plotting   : global switches PLOT_INTERPOLATE / PLOT_DPI (python-plotting-rules), colour bar with the
               power of ten and the unit above it, image panels (<= 3, top x axis, km above 3000 m),
               curve plots; every figure is saved as png and pdf.
  run helpers: write_log, zip_code (code.zip of every text file used by the run), ricker wavelet.
  parameters : model parameterization of the paper (JCP manuscript, section "Model parameterization"),
               kept OUT of Wave_elastic_2D on purpose:
                   r_p = dvp/vp0,  r_s = dvs/vs0,  r_rho = drho/rho0          (inversion variables)
                   dlambda = 2 rho0 vp0^2 r_p - 4 rho0 vs0^2 r_s + rho0 (vp0^2 - 2 vs0^2) r_rho
                   dmu     = 2 rho0 vs0^2 r_s + rho0 vs0^2 r_rho
                   drho    = rho0 r_rho
               (first-order relation between perturbations, background index 0), and the transpose
               of this map for the gradient.
"""

import os, sys, zipfile, time
import numpy as np
import cupy as cp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# -- global plotting switches (python-plotting-rules) --
PLOT_INTERPOLATE = True    # True: 2-D images with interpolation='bicubic'
PLOT_DPI         = 150     # dpi of the saved figures

PANEL_W, PANEL_H = 5.0, 4.4
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 15,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 13,
                     'figure.titlesize': 15, 'lines.linewidth': 2.0})

CURVE_COLORS = ['#000000', '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
CURVE_LINES  = ['-', (0, (6, 3)), (0, (1.5, 1.5)), (0, (8, 3, 2, 3)), (0, (3, 1, 1, 1)), '-.']


# =============================================================================
# run helpers
# =============================================================================
def write_log(log_file, msg: str):
    print(msg, flush=True)
    with open(log_file, 'a') as f:
        f.write(msg + '\n')


def run_dir(here: str, name: str, args: dict, defaults: dict, flags: list = ()):
    """short output folder: <here>/<name>/<run>, run = the arguments that differ from their defaults
    ('<key><value>' joined by '_', plus the given flags) or 'default'; the full model tag goes into log.txt, not the path."""
    def differs(k, v):
        try:
            return float(args[k]) != float(v)
        except ValueError:
            return str(args[k]) != str(v)
    parts = [f'{k}{args[k]}' for k, v in defaults.items() if k in args and differs(k, v)] + [f for f in flags if f]
    run = '_'.join(parts) or 'default'
    return os.path.join(here, name, run), run


def zip_code(out_dir: str, paths: list, name: str = 'code.zip'):
    """code.zip in out_dir with every text file (.py .sh .cu .c .h .txt .md) of the given files / folders."""
    ext = ('.py', '.sh', '.cu', '.c', '.h', '.txt', '.md', '.json')
    zpath = os.path.join(out_dir, name)
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            if os.path.isfile(p):
                z.write(p, os.path.basename(p))
            elif os.path.isdir(p):
                for root, dirs, files in os.walk(p):
                    dirs[:] = [d for d in dirs if d not in ('__pycache__', 'old_version')]
                    for f in files:
                        if f.endswith(ext):
                            full = os.path.join(root, f)
                            z.write(full, os.path.join(os.path.basename(p), os.path.relpath(full, p)))
    return zpath


def ricker(peak_freq: float, dt: float, lt: int, delay_samples: int, amp: float = 1.0) -> np.ndarray:
    t = (np.arange(lt, dtype=np.float64) - delay_samples) * dt
    a = (np.pi * peak_freq * t) ** 2
    return (amp * (1.0 - 2.0 * a) * np.exp(-a)).astype(np.float32)


# =============================================================================
# model parameterization (paper): relative velocity-density perturbations <-> Lame perturbations
# =============================================================================
def relative_to_lame(r_p, r_s, r_rho, vp0, vs0, rho0):
    """(r_p, r_s, r_rho) -> (dlambda, dmu, drho), first-order relation about (vp0, vs0, rho0)."""
    dlam = 2.0 * rho0 * vp0 ** 2 * r_p - 4.0 * rho0 * vs0 ** 2 * r_s + rho0 * (vp0 ** 2 - 2.0 * vs0 ** 2) * r_rho
    dmu  = 2.0 * rho0 * vs0 ** 2 * r_s + rho0 * vs0 ** 2 * r_rho
    drho = rho0 * r_rho
    return dlam.astype('float32'), dmu.astype('float32'), drho.astype('float32')


def lame_grad_to_relative(g_lam, g_mu, g_rho, vp0, vs0, rho0):
    """transpose of relative_to_lame: (dE/dlambda, dE/dmu, dE/drho) -> (dE/dr_p, dE/dr_s, dE/dr_rho)."""
    g_p   = 2.0 * rho0 * vp0 ** 2 * g_lam
    g_s   = -4.0 * rho0 * vs0 ** 2 * g_lam + 2.0 * rho0 * vs0 ** 2 * g_mu
    g_r   = rho0 * (vp0 ** 2 - 2.0 * vs0 ** 2) * g_lam + rho0 * vs0 ** 2 * g_mu + rho0 * g_rho
    return g_p, g_s, g_r


# =============================================================================
# plotting
# =============================================================================
def _np(a):
    return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)


def save_fig(fig, path_png: str, tight: bool = True, dpi=None):
    """save png and pdf (same name); tight bbox unless figures have to share one canvas."""
    dpi = PLOT_DPI if dpi is None else dpi
    kw = dict(bbox_inches='tight', pad_inches=0.15) if tight else {}
    base = os.path.splitext(path_png)[0]
    fig.savefig(base + '.png', dpi=dpi, **kw)
    fig.savefig(base + '.pdf', **kw)
    plt.close(fig)
    return base + '.png'


def colorbar_with_magnitude(fig, im, ax, unit='', n_ticks=5):
    """vertical colour bar on the right; x10^n and (unit) above it, same font size as the ticks."""
    lo, hi = im.get_clim()
    big = max(abs(lo), abs(hi))
    e = int(np.floor(np.log10(big))) if big > 0 else 0
    ticks = np.linspace(lo, hi, n_ticks)
    cb = fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.046, pad=0.03, shrink=0.82, ticks=ticks)
    step = (hi - lo) / max(n_ticks - 1, 1) / 10.0 ** e        # decimals from the tick step: no repeated labels
    dec = max(0, int(-np.floor(np.log10(step)))) if step > 0 else 0
    cb.ax.set_yticklabels([f'{t / 10.0 ** e:.{dec}f}' for t in ticks])
    text = (rf'$\times 10^{{{e}}}$' if e != 0 else '') + (f'\n({unit})' if unit else '')
    if text:
        cb.ax.set_title(text, fontsize=plt.rcParams['ytick.labelsize'], loc='left', pad=5)
    return cb


def plot_panels(arr_dict: dict, x_m, z_m, path_png: str, suptitle: str = '', cmap='gray',
                symmetric=True, perc=99.0, unit='', clip=None, interpolate=None, dpi=None):
    """1 x n (n <= 3) image panels; top x axis; km when an extent exceeds 3000 m.
    clip: one value (or list per panel) of the colour limit, else the perc-percentile of |arr|.
    One value of clip = one colour scale for all panels -> ONE colour bar, on the right of the last panel."""
    interpolate = PLOT_INTERPOLATE if interpolate is None else interpolate
    names = list(arr_dict)
    assert len(names) <= 3, "at most 3 panels per figure"
    x_m, z_m = np.asarray(x_m, float), np.asarray(z_m, float)
    s, u = (1e-3, 'km') if max(np.ptp(x_m), np.ptp(z_m)) > 3000 else (1.0, 'm')
    nz, nx = _np(arr_dict[names[0]]).shape
    w = PANEL_W * max(0.8, min(1.6, nx / nz))
    fig, axes = plt.subplots(1, len(names), figsize=(w * len(names), PANEL_H), squeeze=False,
                             constrained_layout=True)
    shared = clip is not None and not isinstance(clip, list)
    for i, (ax, name) in enumerate(zip(axes[0], names)):
        a = _np(arr_dict[name]).astype(np.float32)
        c = clip[i] if isinstance(clip, list) else clip
        if symmetric:
            v = c if c is not None else float(np.percentile(np.abs(a), perc))
            v = v if v > 0 else 1.0
            vmin, vmax = -v, v
        else:
            vmin, vmax = (c if c is not None else (float(a.min()), float(a.max())))
        im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto',
                       interpolation='bicubic' if interpolate else 'nearest',
                       extent=[x_m[0] * s, x_m[-1] * s, z_m[-1] * s, z_m[0] * s])
        ax.xaxis.set_label_position('top'); ax.xaxis.tick_top()
        ax.set_xlabel(f'Distance ({u})'); ax.set_ylabel(f'Depth ({u})')
        ax.set_title(name, y=-0.16 if len(name) < 60 else -0.22)
        if not shared or i == len(names) - 1:
            colorbar_with_magnitude(fig, im, ax, unit)
    if suptitle:
        fig.suptitle(suptitle)
    return save_fig(fig, path_png, dpi=dpi)


def plot_curves(curve_list: list, xlabel: str, ylabel: str, title: str, path_png: str,
                logy=False, hlines=None, figsize=(8, 5.6)):
    """curve_list: [(x, y, label), ...]; colour-blind-safe colours and different line styles;
    hlines: [(value, label)] horizontal reference lines (gray)."""
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    for i, (x, y, label) in enumerate(curve_list):
        ax.plot(x, y, color=CURVE_COLORS[i % 6], ls=CURVE_LINES[i % 6], label=label,
                marker='o' if len(x) < 25 else None, ms=4)
    for val, lab in (hlines or []):
        ax.axhline(val, color='0.5', lw=1.5, ls=(0, (2, 2)), label=lab)
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=min(3, len(curve_list) + len(hlines or [])),
              frameon=False)
    return save_fig(fig, path_png)


def plot_gathers(gather_dict: dict, t_s, x_m, path_png: str, suptitle='', perc=99.0, clip=None):
    """1 x n (n <= 3) shot gathers (time down), gray, common or per-panel clip."""
    names = list(gather_dict)
    assert len(names) <= 3
    shared = clip is not None and not isinstance(clip, list)     # one colour scale -> one colour bar (right)
    t_s, x_m = np.asarray(t_s, float), np.asarray(x_m, float)
    s, u = (1e-3, 'km') if np.ptp(x_m) > 3000 else (1.0, 'm')
    ts, tu = (1.0, 's') if t_s[-1] > 1.0 else (1e3, 'ms')
    fig, axes = plt.subplots(1, len(names), figsize=(PANEL_W * len(names), PANEL_H * 1.2), squeeze=False,
                             constrained_layout=True)
    for i, (ax, name) in enumerate(zip(axes[0], names)):
        a = _np(gather_dict[name])
        c = clip[i] if isinstance(clip, list) else clip
        v = c if c is not None else float(np.percentile(np.abs(a), perc))
        im = ax.imshow(a, cmap='gray', vmin=-v, vmax=v, aspect='auto',
                       interpolation='bicubic' if PLOT_INTERPOLATE else 'nearest',
                       extent=[x_m[0] * s, x_m[-1] * s, t_s[-1] * ts, t_s[0] * ts])
        ax.xaxis.set_label_position('top'); ax.xaxis.tick_top()
        ax.set_xlabel(f'Distance ({u})'); ax.set_ylabel(f'Time ({tu})')
        ax.set_title(name, y=-0.12)
        if not shared or i == len(names) - 1:
            colorbar_with_magnitude(fig, im, ax)
    if suptitle:
        fig.suptitle(suptitle)
    return save_fig(fig, path_png)


# =============================================================================
# setup figures and parameter log of a model object (Born_L_model_2D / Born_BP_model_2D), added 2026-11-19
# =============================================================================
def _background_arrays(M):
    if hasattr(M, 'vp0_np'):
        return M.vp0_np, M.vs0_np, M.rho0_np
    return tuple(np.full((M.NZ, M.NX), v, np.float32) for v in (M.VP0, M.VS0, M.RHO0))


def log_parameters(M, log_file, extra: dict = None):
    """every key parameter of the run in the log (model, grid, time, wavelet, acquisition, FD, PML, noise,
    taper, gradient sampling) plus the optimizer settings in extra."""
    vp0, vs0, rho0 = _background_arrays(M)
    d = M.solver.fd_design
    nyq = 1.0 / (2.0 * M.DT * M.NYQ_NS)
    rows = [
        ('model grid nz x nx', f'{M.NZ} x {M.NX}, dx = dz = {M.DX} m, {M.NZ * M.DX / 1e3:.2f} km x {M.NX * M.DX / 1e3:.2f} km'),
        ('padded grid (C-PML)', f'{M.pml.N_list}, PML {M.PML_W} cells each side'),
        ('background vp0 / vs0 / rho0', f'{vp0.min():.0f}-{vp0.max():.0f} m/s / {vs0.min():.0f}-{vs0.max():.0f} m/s / {rho0.min():.0f}-{rho0.max():.0f} kg/m3'),
        ('true vp / vs / rho', f'{M.vp_t.min():.0f}-{M.vp_t.max():.0f} / {M.vs_t.min():.0f}-{M.vs_t.max():.0f} / {M.rho_t.min():.0f}-{M.rho_t.max():.0f}'),
        ('max |relative perturbation|', ' / '.join(f'{n} {np.abs(M.r_true[i]).max() * 100:.1f} %' for i, n in enumerate(('vp', 'vs', 'rho')))),
        ('time', f'dt = {M.DT * 1e3:.3f} ms, lt = {M.LT}, record {(M.LT - 1) * M.DT:.2f} s, dt / dt_CFL = '
                 f'{M.DT / M.solver.cfl_dt(float(M.vp_t.max()), [M.DX, M.DX]):.3f}'),
        ('wavelet', f'Ricker f0 = {M.F0} Hz, delay {M.DELAY} samples ({M.DELAY * M.DT * 1e3:.0f} ms), f_max (2.5 f0) = {2.5 * M.F0} Hz, '
                    f'source scale {getattr(M, "SRC_SCALE", float("nan")):.4e}'),
        ('sources', f'{len(M.SX)} explosive (txx + tzz) at z = 0, x = {(M.SX * M.DX / 1e3).round(3).tolist()} km'),
        ('receivers', f'{len(M.GX)} (ux, uz) at z = 0, x = 0 - {(M.GX[-1]) * M.DX / 1e3:.2f} km every {M.DX:.0f} m'),
        ('FD stencil', f'{d["name"]}, 2nd-order leapfrog, beta = {d["beta"]:.4f}, k_max = '
                       f'{(d["k_max"] or 0) / np.pi:.3f} pi; S-wave points per wavelength at f_max: '
                       f'{float(vs0.min()) / (2.5 * M.F0) / M.DX:.2f}, P: {float(vp0.min()) / (2.5 * M.F0) / M.DX:.2f}'),
        ('PML', f'C-PML {M.PML_W} cells, R = 1e-5, N = 2, alpha_max = pi f0'),
        ('noise', f"{ {'wavelet': 'band-limited Gaussian (source spectrum)', 'smooth5': 'Gaussian smoothed 5 x 5 (time, receivers)', 'white': 'white Gaussian (not filtered)'}.get(getattr(M, 'NOISE_TYPE', 'wavelet'), getattr(M, 'NOISE_TYPE', 'wavelet')) }" + f', seed 2026, SNR = {M.SNR_DB} dB, noise level ||n||/||d_obs|| = '
                  f'{M.NOISE_NORM / M.OBS_NORM:.4f}'),
        ('gradient taper', f'rows 0-{M.TAPER_ZERO - 1} zero, cosine ramp rows {M.TAPER_ZERO}-{M.TAPER_ZERO + M.TAPER_RAMP - 1}; no preconditioner'),
        ('gradient sampling', f'every {M.NYQ_NS} steps ({M.NYQ_NS * M.DT * 1e3:.1f} ms, Nyquist of {nyq:.1f} Hz)'),
        ('inversion variables', 'r = (dvp/vp0, dvs/vs0, drho/rho0), first-order map to (dlambda, dmu, drho)'),
        ('starting model', 'first linearized iteration (steepest descent from 0, exact step), the same for all orders'),
        ('cache (data, r_init)', M.cache_dir),
    ] + list((extra or {}).items())
    w = max(len(k) for k, _ in rows)
    write_log(log_file, '---- parameters ----\n' + '\n'.join(f'  {k:<{w}s} : {v}' for k, v in rows) + '\n--------------------')


def plot_setup(M, out_dir):
    """figures of the run setup: acquisition (sources, receivers, both), wavelet (time + spectrum),
    background / true model, relative perturbations, gradient taper, FD stencil (dispersion, phase error with
    the slowest P and S waves at f_max), PML; all in out_dir/setup/."""
    from FD_coefficients_stagger import plot_stagger_fit
    import plot_utils
    sd = os.path.join(out_dir, 'setup'); os.makedirs(sd, exist_ok=True)
    vp0, vs0, rho0 = _background_arrays(M)
    x_km, zmax = M.x_axis / 1e3, M.z_axis[-1] / 1e3

    # acquisition: three figures, legend under the title (python-plotting-rules 12a)
    for tag, show_s, show_r in (('sources', True, False), ('receivers', False, True), ('sources_receivers', True, True)):
        fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
        ax.imshow(M.vp_t, cmap='turbo', aspect='auto', extent=[x_km[0], x_km[-1], zmax, 0], alpha=0.5)
        if show_r:
            ax.plot(M.GX * M.DX / 1e3, np.zeros(len(M.GX)) + 0.02, 'v', color='#0072B2', ms=3, label=f'{len(M.GX)} receivers (ux, uz)')
        if show_s:
            ax.plot(M.SX * M.DX / 1e3, np.zeros(len(M.SX)) + 0.05, '*', color='#D55E00', ms=12, label=f'{len(M.SX)} explosive sources')
        ax.xaxis.set_label_position('top'); ax.xaxis.tick_top()
        ax.set_xlabel('Distance (km)'); ax.set_ylabel('Depth (km)'); ax.set_ylim(zmax, -0.05)
        ax.set_title(f'Acquisition: {tag.replace("_", " and ")}', pad=62)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
        save_fig(fig, os.path.join(sd, f'acquisition_{tag}.png'))

    # wavelet: time and amplitude spectrum
    w = M.WAVELET / np.abs(M.WAVELET).max()
    t = np.arange(M.LT) * M.DT
    f = np.fft.rfftfreq(M.LT, M.DT); A = np.abs(np.fft.rfft(w)); A /= A.max()
    nyq = 1.0 / (2.0 * M.DT * M.NYQ_NS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    n_show = min(M.LT, 4 * M.DELAY)
    axes[0].plot(t[:n_show] * 1e3, w[:n_show], color='k'); axes[0].set_xlabel('Time (ms)'); axes[0].set_ylabel('Normalized amplitude')
    axes[0].set_title(f'Ricker {M.F0:g} Hz, delay {M.DELAY * M.DT * 1e3:.0f} ms')
    axes[1].plot(f, A, color='k'); axes[1].set_xlim(0, 4 * M.F0); axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Normalized amplitude')
    for v, lab, c in ((M.F0, 'f0', '#0072B2'), (2.5 * M.F0, 'f_max = 2.5 f0', '#D55E00'), (nyq, f'Nyquist of gradient step ({nyq:.0f} Hz)', '#009E73')):
        axes[1].axvline(v, color=c, ls=(0, (4, 2)), lw=1.8, label=lab)
    axes[1].set_title('Amplitude spectrum')
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    save_fig(fig, os.path.join(sd, 'wavelet.png'))

    # models
    plot_panels({'vp0 (m/s)': vp0, 'vs0 (m/s)': vs0, 'rho0 (kg/m$^3$)': rho0}, M.x_axis, M.z_axis,
                os.path.join(sd, 'model_background.png'), 'background model', cmap='turbo', symmetric=False)
    plot_panels({'vp (m/s)': M.vp_t, 'vs (m/s)': M.vs_t, 'rho (kg/m$^3$)': M.rho_t}, M.x_axis, M.z_axis,
                os.path.join(sd, 'model_true.png'), 'true model', cmap='turbo', symmetric=False)
    plot_panels({f'd{n}/{n}0 (%)': M.r_true[i] * 100 for i, n in enumerate(('vp', 'vs', 'rho'))}, M.x_axis, M.z_axis,
                os.path.join(sd, 'model_true_relative_perturbation.png'), 'true relative perturbations', cmap='RdBu_r',
                clip=[float(np.abs(M.r_true[i]).max() * 100) for i in range(3)])

    # gradient taper
    taper = cp.asnumpy(M.MASK[0, :, 0])
    fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)
    ax.plot(taper, M.z_axis / 1e3, color='k', marker='o', ms=3); ax.invert_yaxis()
    ax.set_xlabel('Gradient taper'); ax.set_ylabel('Depth (km)')
    ax.set_title(f'Gradient taper: rows 0-{M.TAPER_ZERO - 1} zero, ramp rows {M.TAPER_ZERO}-{M.TAPER_ZERO + M.TAPER_RAMP - 1}')
    ax.grid(alpha=0.3)
    save_fig(fig, os.path.join(sd, 'gradient_taper.png'))

    # FD stencil and PML
    kS = 2 * np.pi * 2.5 * M.F0 * M.DX / float(vs0.min()); kP = 2 * np.pi * 2.5 * M.F0 * M.DX / float(vp0.min())
    plot_stagger_fit([M.solver.fd_design], sd, tag=M.solver.fd_design['name'].replace(' ', '_'),
                     marks={f'S (vs min, {2.5 * M.F0:g} Hz)': kS, f'P (vp min, {2.5 * M.F0:g} Hz)': kP})
    plot_utils.plot_pml_attenuation(M.pml, os.path.join(sd, 'pml_attenuation.png'))
    # small numbers kept for re-plotting 
    np.savez(os.path.join(sd, 'setup.npz'), wavelet=M.WAVELET, dt=M.DT, freq=f, spectrum=A, taper=taper,
             sx=M.SX, gx=M.GX, dx=M.DX, vp0=vp0, vs0=vs0, rho0=rho0, r_true=M.r_true, k_S=kS, k_P=kP,
             fd_coeff=np.asarray(M.solver.fd_design['coeff_arr']), nyquist_ns=M.NYQ_NS)
    return sd
