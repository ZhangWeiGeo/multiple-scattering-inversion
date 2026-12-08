"""
Plotting code for the L model (models, middle traces, data, residuals, convergence curves).
Used by 17_paper_born_figs_120_130.py, which sets the test, noise and iteration.
"""
import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# -- global plotting switches (python-plotting-rules) --
PLOT_INTERPOLATE = True          # bicubic for seismic images
PLOT_DPI = 200                   # as the old paper figures (200 dpi)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '11_paper_born_figs_it80')
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
DATA = os.environ.get('BORN_DATA', os.path.join(os.path.dirname(HERE), 't_lsm'))   # run outputs (t_lsm/<test>/...) or BORN_DATA
ORDERS = [1, 2, 3, 4]
PAR = [('vp', r'$r_p$'), ('vs', r'$r_s$'), ('rho', r'$r_\rho$')]
COL = {1: '0.0', 2: '#0072B2', 3: '#E00000', 4: '#E69F00'}       # as in the slides
LS = {1: '-', 2: '-', 3: '--', 4: '-.'}
TERMS = ['U0V0', 'U1V0', 'U0V1', 'U2V0', 'U1V1', 'U0V2']
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                     'legend.fontsize': 12})
INTERP = 'bicubic' if PLOT_INTERPOLATE else 'nearest'
XL, ZL = 'Distance (km)', 'Depth (km)'
# margins in inches around the image axes (left, right, top, bottom): top holds the x label and ticks
ML, MR, MT, MB = 0.80, 0.15, 0.80, 0.12
AX_W = 5.0                       # (not used since the old-figure format)
# old paper figure formats (user 2026-11-24): hessian_inv2.png 951 x 586 px and vs-seismic.png 896 x 570 px at 200 dpi
IMG_FIG, IMG_AX, IMG_CAX = (4.75, 2.93), (0.13, 0.03, 0.67, 0.79), (0.815, 0.03, 0.03, 0.62)   # bar lower: r_p and x 10^n above it, below the x ticks
MOD_FIG, MOD_AX, MOD_CAX = (4.48, 2.85), (0.14, 0.03, 0.63, 0.79), (0.785, 0.06, 0.03, 0.70)


def log(t):
    print(t)
    with open(LOG, 'a') as f:
        f.write(t + '\n')


def save(fig, name, dpi=None):
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{e}'), dpi=dpi or PLOT_DPI)    # same canvas: no tight bbox
    plt.close(fig)


def new_axes(w, h, extra_right=0.0):
    """figure with one axes of w x h inches and fixed margins (same canvas for equal w, h)"""
    fw, fh = ML + w + MR + extra_right, MT + h + MB
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes((ML / fw, MB / fh, w / fw, h / fh))
    return fig, ax, (fw, fh)


def top_axis(ax, xl, yl, nx=None):
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    if nx:
        ax.xaxis.set_major_locator(plt.MaxNLocator(nx))


def image(a, ext, name, size=None, label='', cmap='gray', interp=None, arrow=None, xl=XL, yl=ZL, nx=None,
          aspect='auto', pct=99.5, clip=None):
    """image in the format of the old paper figures (hessian_inv2.png): 4.75 x 2.93 in, top x axis, colour bar right
    next to the image, x 10^n above the bar, label to its right; own symmetric clip = pct % of |a|"""
    clip = float(np.percentile(np.abs(a), pct)) if clip is None else clip
    fig = plt.figure(figsize=IMG_FIG)
    ax = fig.add_axes(IMG_AX)
    im = ax.imshow(a, cmap=cmap, vmin=-clip, vmax=clip, extent=ext, aspect=aspect, interpolation=interp or INTERP)
    top_axis(ax, xl, yl, nx)
    for tip, tail in ([] if arrow is None else arrow):
        ax.annotate('', xy=tip, xytext=tail, arrowprops=dict(arrowstyle='-|>', color='red', lw=2.0, mutation_scale=16))
    colorbar_mag(fig, im, fig.add_axes(IMG_CAX), label, label_top=True)
    save(fig, name)
    return clip


def colorbar_mag(fig, im, cax, label='', label_top=False):
    """colour bar as in the old paper figures: coefficient ticks, x 10^n above the bar, label (unit) on its right"""
    lo, hi = im.get_clim()
    big = max(abs(lo), abs(hi))
    e = int(np.floor(np.log10(big))) if big > 0 else 0
    cb = fig.colorbar(im, cax=cax)
    cb.locator = matplotlib.ticker.MaxNLocator(nbins=4)            # round tick values (as the old figures: 8, 4, 0, -4, -8)
    cb.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 10.0 ** e:g}')
    cb.update_ticks()
    top = rf'$\times 10^{{{e}}}$' if e != 0 else ''
    if label and label_top:                              # user 2026-11-24: r_p above the x 10^n, not on the side
        top = label + ('\n' + top if top else '')
    elif label:
        cb.set_label(label)
    if top:
        cb.ax.set_title(top, fontsize=plt.rcParams['ytick.labelsize'] - 1, loc='left', pad=6)
    return cb


def record(a, ext, name, pct=99.0, clip=None):
    """seismic record in the format of the old paper figures (8-record-refl.pdf): portrait 4.0 x 4.6 in, top distance
    axis, time axis, thin colour bar on the right with x 10^n above it; own symmetric clip = pct % of |a|"""
    clip = float(np.percentile(np.abs(a), pct)) if clip is None else clip
    fig = plt.figure(figsize=(4.0, 4.6))
    ax = fig.add_axes((0.19, 0.03, 0.58, 0.80))
    im = ax.imshow(a, cmap='gray', vmin=-clip, vmax=clip, extent=ext, aspect='auto', interpolation=INTERP)
    top_axis(ax, XL, 'Time (s)')
    ax.xaxis.set_major_locator(plt.MaxNLocator(4, prune='upper'))   # last tick would touch the x 10^n of the bar
    cax = fig.add_axes((0.785, 0.03, 0.03, 0.80))
    colorbar_mag(fig, im, cax)
    save(fig, name)
    return clip


def model_image(a, ext, name, label, interp, lo=None, hi=None):
    """true model in the format of the old paper figures (vs-seismic.png): 4.48 x 2.85 in, cmap seismic, own range,
    colour bar next to the image with x 10^n above it and the label, e.g. 'vs (m/s)', on its right"""
    fig = plt.figure(figsize=MOD_FIG)
    ax = fig.add_axes(MOD_AX)
    im = ax.imshow(a, cmap='seismic', vmin=float(a.min()) if lo is None else lo, vmax=float(a.max()) if hi is None else hi,
                   extent=ext, aspect='auto',
                   interpolation=interp)
    top_axis(ax, XL, ZL)
    colorbar_mag(fig, im, fig.add_axes(MOD_CAX), label)
    save(fig, name)


def curves(xs, ys, name, ylabel, hline=None, hlabel=None):
    fig = plt.figure(figsize=(6.4, 4.6))
    ax = fig.add_axes((0.17, 0.14, 0.78, 0.68))
    for n in ORDERS:
        ax.plot(xs[n], ys[n], color=COL[n], ls=LS[n], lw=2.4, label=f'$N={n}$')
    if hline is not None:
        ax.axhline(hline, color='0.55', lw=1.8, ls=':', label=hlabel)
    ax.set_xlabel('Iteration')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5 if hline is not None else 4, frameon=False,
              handlelength=1.6, columnspacing=0.9)        # legend above the axes, never on the curves
    save(fig, name)


def trace(z, true, inv, name, ylabel):
    """middle trace of the model: true relative perturbation and the inverted ones of N = 1-4 (one parameter)"""
    fig = plt.figure(figsize=(6.4, 4.6))
    ax = fig.add_axes((0.17, 0.14, 0.78, 0.68))
    ax.plot(z, true, color='0.65', lw=4.0, label='True', drawstyle='steps-mid')
    for n in ORDERS:
        ax.plot(z, inv[n], color=COL[n], ls=LS[n], lw=2.0, label=f'$N={n}$')
    ax.axhline(0.0, color='0.3', lw=0.8)
    ax.set_xlabel(ZL)
    ax.set_ylabel(ylabel)
    ax.set_xlim(z[0], z[-1])
    ax.grid(alpha=0.3)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, handlelength=1.6, columnspacing=0.9)
    save(fig, name)


log(f"\n=== 11_paper_born_figs_it80  {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
for M in ('L', 'BP'):
    if M == 'BP':                                       # 80 iterations; former data/BP (original Narval names)
        RUN = os.path.join(DATA, '110-inv-BP-born-order', '10_lsm_BP_born_order', 'nyq2')
        D, S = os.path.join(RUN, 'step_wolfe'), np.load(os.path.join(RUN, 'setup', 'setup.npz'))
    else:
        D = os.path.join(DATA, M)                       # 80 iterations
        S = np.load(os.path.join(D, 'setup.npz'))
    r_true, dx, dt = S['r_true'], float(S['dx']), float(S['dt'])
    nz, nx = r_true.shape[1:]
    xmax, zmax = (nx - 1) * dx / 1e3, (nz - 1) * dx / 1e3
    ext = [0.0, xmax, zmax, 0.0]
    size = (AX_W, AX_W * zmax / xmax)                    # equal scaling of depth and distance
    log(f"\n{M}: grid {nz} x {nx}, dx {dx:g} m, {xmax:.2f} x {zmax:.2f} km, image axes {size[0]:.2f} x {size[1]:.2f} in")

    # -- true models (absolute values) -------------------------------------------------------------------------
    pars = (('vp', 'vp0', 0, 'vp (m/s)'), ('vs', 'vs0', 1, 'vs (m/s)'), ('rho', 'rho0', 2, r'$\rho$ (kg/m$^3$)'))
    for p, base, i, lab in (pars if M == 'L' else pars[:2]):
        a = S[base] * (1.0 + r_true[i])                  # m/s and kg/m^3, as the old figures
        model_image(a, ext, f'{M}_model_{p}', lab, 'nearest')
        log(f"  model {p}: {a.min():.1f}-{a.max():.1f} {lab}")
        if M == 'BP':                                    # smoothed background model (old 4-s-vp-seismic.png), true range
            model_image(S[base], ext, f'BP_model0_{p}', lab, 'nearest', lo=float(a.min()), hi=float(a.max()))
            log(f"  background {p}: {S[base].min():.1f}-{S[base].max():.1f} (colour range of the true model)")

    # -- true and inverted relative perturbations (one clip per parameter) ---------------------------------------
    H, F = {}, {}
    for n in ORDERS:
        d = os.path.join(D, f'order{n}')
        H[n] = json.load(open(os.path.join(d, 'history.json')))
        F[n] = np.load(os.path.join(d, 'model_final.npz'))['r']
    CL = {}
    for i, (p, lab) in enumerate(PAR):                   # user: same scale for the true model and all orders
        CL[p] = float(np.percentile(np.abs(np.stack([F[n][i] for n in ORDERS])), 99.5))
        image(r_true[i], ext, f'{M}_true_{p}', size, lab, clip=CL[p])
        for n in ORDERS:
            image(F[n][i], ext, f'{M}_N{n}_{p}', size, lab, clip=CL[p])
        log(f"  {p}: one clip {CL[p]:.3f} (99.5 % of |inverted r| of N = 1-4) for the true model and all orders")
    if M == 'L':                                         # arrows at the crosstalk, positions of the slides (km)
        arrows = {'vp': [((3.85, 1.05), (3.62, 0.86))],        # 2026-11-24 user: shorter arrows (half length, same tip)
                  'vs': [((0.95, 1.48), (0.72, 1.29))],
                  'rho': [((0.95, 1.05), (0.72, 0.86)), ((3.85, 1.05), (3.62, 0.86))]}
        for i, (p, _) in enumerate(PAR):
            image(F[2][i], ext, f'L_N2_{p}_arrow', size, PAR[i][1], arrow=arrows[p], clip=CL[p])
        image(F[4][2], ext, 'L_N4_rho_arrow', size, PAR[2][1], arrow=arrows['rho'], clip=CL['rho'])   # user: arrows in N = 4 of rho too

    if M == 'L':                                         # user 2026-11-24: middle trace vs the true model, short depth window
        ix = nx // 2
        Z0, Z1 = 1.3, 2.0                                # km: horizontal bar (1.66-1.74 km) and bottom of the rho bar (1.48 km)
        iz = slice(int(round(Z0 * 1e3 / dx)), int(round(Z1 * 1e3 / dx)) + 1)
        z = np.arange(nz)[iz] * dx / 1e3
        for i, (p, lab) in enumerate(PAR):
            trace(z, r_true[i][iz, ix], {n: F[n][i][iz, ix] for n in ORDERS}, f'L_trace_{p}', lab)
        log(f"  middle trace x = {ix * dx / 1e3:.2f} km, depth {Z0}-{Z1} km: L_trace_vp, L_trace_vs, L_trace_rho")

    # -- middle shot: observed data and residuals (ux, same clip) -------------------------------------------------
    sh = {n: np.load(os.path.join(D, f'order{n}', 'shot_mid_latest.npz')) for n in ORDERS}
    obs = sh[1]['observed'][0]
    t_max = (obs.shape[0] - 1) * dt
    gext = [0.0, xmax, t_max, 0.0]
    gclip = record(obs, gext, f'{M}_obs')               # user 2026-11-24: records on the SAME scale (99 % of |observed|)
    for n in ORDERS:
        record(sh[n]['predicted'][0], gext, f'{M}_pred_N{n}', clip=gclip)
        record(sh[n]['residual'][0], gext, f'{M}_res_N{n}', clip=gclip)
    log(f"  middle shot {int(sh[1]['shot'])}, ux: observed, predicted and residuals on one scale, clip {gclip:.3e} (99 % of |observed|)")

    # -- convergence and model errors ----------------------------------------------------------------------------
    it = {n: np.array(H[n]['it']) for n in ORDERS}
    curves(it, {n: np.array(H[n]['rel_res']) for n in ORDERS}, f'{M}_conv',
           r'$\Vert\mathbf{d}_{res}\Vert\,/\,\Vert\mathbf{d}_{obs}\Vert$')
    for p, lab in PAR:
        curves(it, {n: np.array(H[n][f'err_{p}']) for n in ORDERS}, f'{M}_err_{p}', f'Model error of {lab}')
    curves(it, {n: np.array(H[n]['misfit']) / H[n]['misfit'][0] for n in ORDERS}, f'{M}_misfit',
           'Normalized objective function')
    curves(it, {n: np.array(H[n]['grad_norm']) / H[n]['grad_norm'][0] for n in ORDERS}, f'{M}_gradnorm',
           'Normalized gradient norm')
    for n in ORDERS:
        h = H[n]
        log(f"  N={n}: it {int(h['it'][-1])}  ||d_res||/||d_obs|| {h['rel_res'][0]:.4f} -> {h['rel_res'][-1]:.4f}  "
            f"err vp {h['err_vp'][-1]:.3f} vs {h['err_vs'][-1]:.3f} rho {h['err_rho'][-1]:.3f}  "
            f"solves/shot {h['props'][-1]:.0f}")

log('done')
