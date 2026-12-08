"""
Truncated Born inversion of the BP model (Section "Numerical examples", BP model).

Same inversion as t_lsm/120-inv-L-born-order/10_lsm_L_born_order.py (L-BFGS memory 40, weak Wolfe line search, no
preconditioner, starting model = first linearized iteration) on a part of the BP 1997 model (models/bp-1997-751-161.bin);
model, background and data: src/Born_BP_model_2D.py, data cache t_lsm/01-mod-BP-model/.

Setting of the paper: C-PML 60 cells, 12th-order L1-optimized FD, SNR 15 dB (noise=wavelet), at most 160 iterations or
stop at ||r|| <= ||n||.

Output: 10_lsm_BP_born_order/<noise>/step_wolfe/order<N>/.

Run:  python 10_lsm_BP_born_order.py 1 noise=wavelet      (one GPU, one order per job; N = 1 to 6)
"""

import os, sys, time, json
from contextlib import contextmanager
import numpy as np
import cupy as cp

HERE  = os.path.dirname(os.path.abspath(__file__))           # test folder
SRC   = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src')   # Elastic-2D/src (solver, born_lsm_utils.py)
sys.path.insert(0, SRC)

import born_lsm_utils as blu
from Born_BP_model_2D import Born_BP_model_2D, bp_tag

t_start = time.perf_counter()
ARGS = sys.argv[1:] or ['1', '2', '3', '4', '5', '6']
ORDERS = [int(a) for a in ARGS if a.isdigit()]
_ARG = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[1:] if '=' in a}
STEP = _ARG.get('step', 'wolfe')
if STEP != 'wolfe':                                       # tests 120/130: Wolfe only
    raise ValueError(f"tests 120/130 run the Wolfe line search only, got step={STEP}")
PML_W = int(_ARG.get('pml', 60))                          # C-PML width in cells (60)
NOISE = _ARG.get('noise', 'wavelet')                      # wavelet | smooth5
NYQ_ARG = int(_ARG.get('nyq', 2))                         # wavefield time sampling of the gradient: 0 = model default (L 9, BP 11), else every nyq steps (nyq=2)
H0_ON = int(_ARG.get('h0', 0))                            # 0: H0 = identity (no preconditioner, default), 1: P-wave illumination
H0_PCT = (5.0, 99.5)                                    # H0 stabilization (h0=1 only)
SNR, T_REC = float(_ARG.get('snr', 15.0)), float(_ARG.get('t', 4.0))
PERT = float(_ARG.get('pert', 0.2))                       # max |dvp/vp0|
BOT = int(_ARG.get('bot', 5))                             # bottom layer moved up (cells)
SIG = float(_ARG.get('sig', 8.0))                         # background Gaussian smoothing (cells): 8 = 160 m
MUTE = int(_ARG.get('mute', 1))                           # 1: direct-wave mask D (test 82), 0: off
# output folder (short names): 10_lsm_BP_born_order/nyq<N>[_nomask][_h0on][_<non-default args>]/;
# every model / data parameter (model tag) is written to log.txt
NYQ_DEFAULT = 11                                         # Born_BP_model_2D: int(0.9 / (2 * 2.5 f0 dt)) = 11 (dt 1.6 ms)
MODEL_DEFAULTS = dict(sig=8.0, pert=0.2, bot=5, snr=15.0, t=4.0)
MAX_ITER_ENV = os.environ.get('MAX_ITER')
MAX_ITER = int(MAX_ITER_ENV) if MAX_ITER_ENV else 160          # env MAX_ITER; != 80 adds _it<MAX_ITER> to the run folder (160)
RUN_NAME = (NOISE + ('' if NYQ_ARG == 2 else f'_nyq{NYQ_ARG or NYQ_DEFAULT}') + ('' if PML_W == 60 else f'_pml{PML_W}') + ('' if MUTE else '_nomask') + ('_h0on' if H0_ON else '')
            + ''.join(f'_{k}{_ARG[k]}' for k, v in MODEL_DEFAULTS.items() if k in _ARG and float(_ARG[k]) != float(v))
            + ''.join(f'_{k}{_ARG[k]}' for k in ('vmute', 'tafter', 'ttaper') if k in _ARG)
            + (f'_it{MAX_ITER}' if MAX_ITER != 160 else ''))
MODEL_TAG = bp_tag(SNR, T_REC, PERT, BOT, SIG, None, PML_W, NOISE) + ('_dmask' if MUTE else '')
OUT = os.path.join(HERE, '10_lsm_BP_born_order', RUN_NAME)
OUT_STEP = os.path.join(OUT, f'step_{STEP}')
os.makedirs(OUT_STEP, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
TAG = '_'.join(str(o) for o in ORDERS) or 'plot'      # one code zip / solver log per job (jobs run in parallel)
blu.zip_code(OUT_STEP, [os.path.abspath(__file__), SRC], name=f'code_order{TAG}.zip')
blu.write_log(LOG, f"\n=== 10_lsm_BP_born_order  {time.strftime('%Y-%m-%d %H:%M:%S')}  args={ARGS}  step={STEP} ===\n"
                   f"run folder {RUN_NAME}: model tag {MODEL_TAG} (background sigma {SIG:g} cells, max perturbation {PERT:g}, "
                   f"bottom layer {BOT} cells up, SNR {SNR:g} dB ({NOISE} noise), C-PML {PML_W}, record {T_REC:g} s, direct-wave mask {'on' if MUTE else 'off'}), "
                   f"nyquist_ns {NYQ_ARG or NYQ_DEFAULT}, H0 {'P-wave illumination' if H0_ON else 'identity'}")
DRAW_SHARED = bool(ORDERS) and min(ORDERS) == 1     # one job draws the shared figures





# -- BP model (background sigma 8 cells, max 20 %, bottom layer 5 cells up), data (20 dB, 4 s, 10 shots), taper,
#    direct-wave mask D (then noise), common starting model (first linearized iteration with D) -----------------
L = Born_BP_model_2D(LOG, snr_db=SNR, t_rec=T_REC, max_pert=PERT, bottom_up=BOT, smooth_sigma=SIG, pml_w=PML_W, noise_type=NOISE,
                     solver_log=os.path.join(OUT_STEP, f'solver_log_order{TAG}.txt'))
V_MUTE  = float(_ARG.get('vmute', L.vp_t[0].mean()))     # direct-wave velocity [m/s], default surface vp of the true model
T_AFTER = float(_ARG.get('tafter', 1.2 / L.F0))          # zero zone after the direct-wave peak [s], default 0.12 s
T_TAPER = float(_ARG.get('ttaper', 1.0 / L.F0))          # cosine taper length [s], default 0.10 s
if MUTE:
    L.set_direct_wave_mask(V_MUTE, T_AFTER, T_TAPER)
NZ, NX = L.NZ, L.NX
if NYQ_ARG:                                              # override the gradient time sampling (the starting model r_init stays the cached one)
    blu.write_log(LOG, f"nyquist_ns override: {L.NYQ_NS} -> {NYQ_ARG} (gradient wavefields stored every {NYQ_ARG} steps); r_init from the cache (same start as the default runs)")
    L.NYQ_NS = NYQ_ARG
PARAM, r_true, MASK, NYQ_NS = L.PARAM, L.r_true, L.MASK, L.NYQ_NS
d_obs, noise, NOISE_NORM, OBS_NORM = L.d_obs, L.noise, L.NOISE_NORM, L.OBS_NORM
x_axis, z_axis, t_axis = L.x_axis, L.z_axis, L.t_axis
model_error, misfit, forward_all, gradient_all = L.model_error, L.misfit, L.forward_all, L.gradient_all


def model_ncc(r):
    """normalized cross-correlation <r_i, r_true_i> / (||r_i|| ||r_true_i||) of r_p, r_s, r_rho (every iteration)"""
    r = cp.asnumpy(r) if isinstance(r, cp.ndarray) else r
    return [float(np.vdot(r[i], r_true[i]) / max(np.linalg.norm(r[i]) * np.linalg.norm(r_true[i]), 1e-30)) for i in range(3)]
ISHOT_PLOT = len(L.SX) // 2
r_init = L.starting_model()





# -- initial Hessian of L-BFGS: H0 = D = clip(smooth(sum_shots sum_t P^2)), the direction is divided by H0 ----------
#    P = dux/dx + duz/dz of the background wavefield; the same H0 for r_p, r_s, r_rho; fixed (background fixed)
if H0_ON:
    H0, H0_INFO = L.initial_hessian_p(pct_low=H0_PCT[0], pct_high=H0_PCT[1])
    if DRAW_SHARED:
        blu.plot_panels({'I_p raw (sum shots, t)': H0_INFO['illum'], f"I_p smoothed (sigma {H0_INFO['sigma_cells']:.1f} cells)": H0_INFO['illum_s'],
                         'H0 = D (clipped)': H0_INFO['h0']}, x_axis, z_axis, os.path.join(OUT, 'initial_hessian_H0.png'),
                        f"P-wave illumination and H0 = D, clip percentiles {H0_PCT[0]}/{H0_PCT[1]} (dynamic range {H0_INFO['hi'] / H0_INFO['lo']:.1f})",
                        cmap='gray', symmetric=False, perc=99.0)
        np.savez(os.path.join(OUT, 'initial_hessian_H0.npz'), **{k: v for k, v in H0_INFO.items()})
else:
    H0 = None

if DRAW_SHARED:                                         # true model (turbo) and true perturbations
    blu.plot_panels({'vp (m/s)': L.vp_t, 'vs (m/s)': L.vs_t, 'rho (kg/m$^3$)': L.rho_t}, x_axis, z_axis,
                    os.path.join(OUT, 'model_true.png'), f'true model (BP, sigma {SIG:g} cells, max {PERT * 100:.0f} %, bottom up {BOT} cells)',
                    cmap='turbo', symmetric=False)
    blu.plot_panels({f'true d{n} ({u})': r_true[i] * ref for i, (n, ref, u) in enumerate(PARAM)}, x_axis, z_axis,
                    os.path.join(OUT, 'model_true_perturbation.png'), 'true perturbations', cmap='RdBu_r',
                    clip=[float(np.abs(r_true[i] * PARAM[i][1]).max()) for i in range(3)])





# -- optimizer parameters -----------------------------------------------------------------------------------
#    L-BFGS memory 40; Pica trial = 4 % max update, at most 5 halvings; Wolfe c1 1e-4, c2 0.9, at most 10 trials
LBFGS_LEN, LBFGS_EPS = 40, 1e-10
TRIAL_UPDATE = 0.04                                     # Pica trial: max |a_t p| = 4 % (max |dvp/vp0| update)
PICA_HALVINGS = 5                                       # pica: halve while the misfit increases, at most 5 times
WOLFE_C1, WOLFE_C2, WOLFE_MAX = 1e-4, 0.9, 10           # weak Wolfe (N&W eq. 3.6), at most 10 trials
SNAP_EVERY = 5                                          # model snapshot / progress figure interval
STEP_TEXT = {'pica': f'Pica secant step every iteration (trial max update {TRIAL_UPDATE * 100:.0f} %), halving while the misfit '
                     f'increases (at most {PICA_HALVINGS})',
             'wolfe': f'weak Wolfe line search (c1 {WOLFE_C1}, c2 {WOLFE_C2}, at most {WOLFE_MAX} trials, bisection / doubling), '
                      f'initial step = previous accepted step (iteration 1: Pica secant estimate)'}[STEP]

if DRAW_SHARED:                                         # setup figures (acquisition, wavelet, taper, data)
    blu.plot_setup(L, OUT)
    j = len(L.SX) // 2
    for jc, c in enumerate(('ux', 'uz')):
        blu.plot_gathers({f'{c}, clean scattered': L.d_clean[j, jc], f'{c}, noise ({L.SNR_DB:g} dB)': L.noise[j, jc],
                          f'{c}, observed': L.d_clean[j, jc] + L.noise[j, jc]}, L.t_axis, L.x_axis,
                         os.path.join(OUT, 'setup', f'data_observed_{c}.png'), f'shot {j}, same clip',
                         clip=float(np.percentile(np.abs(L.d_clean[j, jc]), 99)))
blu.log_parameters(L, LOG, extra={
    'orders of this job': ORDERS,
    'direct-wave mask D': (f'ON: v_mute {V_MUTE:.0f} m/s, zero up to t_d + {T_AFTER:.3f} s, taper {T_TAPER:.3f} s; on d_clean (then {SNR:g} dB noise), d_pred, residual' if MUTE else 'OFF'),
    'step-length method of this job': f'{STEP}: {STEP_TEXT}',
    'optimizer (every order)': f'L-BFGS, memory {LBFGS_LEN}, eps {LBFGS_EPS}, direction scaled to max|p| = max|r|; initial Hessian: '
                               + (f'H0 from the P-wave illumination, clip percentiles {H0_PCT}' if H0_ON else 'identity (no preconditioner)')
                               + '; safeguard: memory cleared and one retry along -g / H0, then stop; no uphill step accepted',
    'stop': f'||r|| <= ||n|| (data SNR {L.SNR_DB:g} dB) or {MAX_ITER} iterations',
    'saved per order': 'history.json (every iteration), models_snapshots.npz (every 5), restart.npz (every iteration), '
                       'figures (convergence, step length, model error, middle shot every 5; models every 10)'})
if DRAW_SHARED:
    blu.plot_panels({f'd{n} ({u}), first iteration': cp.asnumpy(r_init[i]) * ref for i, (n, ref, u) in enumerate(PARAM)},
                    x_axis, z_axis, os.path.join(OUT, 'model_r_init.png'), 'common starting model = first linearized iteration',
                    cmap='RdBu_r', clip=[float(np.abs(r_true[i] * PARAM[i][1]).max()) for i in range(3)])





# -- per-iteration timing: every part of every iteration, wall time with GPU synchronization -----
#    script level  : lbfgs (direction + pair update + reset), forward (secant trial, forward_all), gradient (gradient_all =
#                    forward+save + adjoint), update (r + alpha p), misfit, step_algebra (secant / Wolfe tests),
#                    step (whole step-length search = forward + gradient + update + misfit + algebra), io (record,
#                    history, snapshots, restart, plots), total (whole iteration)
#    solver level  : per-iteration difference of L.timing (CUDA events per key function: extrapolation, recordings,
#                    store_fields, adj_extrapolation, grad_accumulate, preprocessing) -> hist['timing_it']
class IterTimer:
    KEYS = ('lbfgs', 'forward', 'gradient', 'update', 'misfit', 'step_algebra', 'step', 'io',
            'io_record', 'io_restart', 'io_plots')      # io_*: parts of io (record = misfit + model error + history + log)

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = {k: 0.0 for k in self.KEYS}; self.n = {k: 0 for k in self.KEYS}

    @staticmethod
    def start():
        cp.cuda.Stream.null.synchronize(); return time.perf_counter()

    def stop(self, key, t0):
        cp.cuda.Stream.null.synchronize(); self.t[key] += time.perf_counter() - t0; self.n[key] += 1

    @contextmanager
    def __call__(self, key):
        t0 = self.start()
        try:
            yield
        finally:
            self.stop(key, t0)


TIMING_HIST = ('t_index', 't_total', 't_lbfgs', 't_forward', 't_gradient', 't_grad_fwd_save', 't_grad_adjoint', 't_update',
               't_misfit', 't_step_algebra', 't_step', 't_io', 't_io_record', 't_io_restart', 't_io_plots', 't_other', 'n_forward', 'n_gradient', 'n_update', 'timing_it')





# -- L-BFGS two-loop recursion (Nocedal & Wright, Algorithm 7.4) with the diagonal initial Hessian h0 ----------
def lbfgs_direction(g, s_list, y_list, h0=None, eps=LBFGS_EPS):
    """h0 = diagonal of the initial HESSIAN (None: identity); the recursion starts from gamma * q / h0,
    gamma = s^T y / (y^T (y / h0)) of the newest pair."""
    q = g.copy(); m = len(s_list); alpha = [0.0] * m; rho = [0.0] * m
    for i in range(m - 1, -1, -1):
        ys = float(cp.vdot(y_list[i], s_list[i])); ss = float(cp.vdot(s_list[i], s_list[i]))
        yy = float(cp.vdot(y_list[i], y_list[i]))
        if ys <= eps * (ss * yy) ** 0.5:
            continue
        rho[i] = 1.0 / ys; alpha[i] = rho[i] * float(cp.vdot(s_list[i], q)); q -= alpha[i] * y_list[i]
    gamma = 1.0
    if m > 0:
        ys = float(cp.vdot(y_list[-1], s_list[-1])); yy = float(cp.vdot(y_list[-1], y_list[-1]))
        ss = float(cp.vdot(s_list[-1], s_list[-1]))
        yhy = yy if h0 is None else float(cp.vdot(y_list[-1], y_list[-1] / h0))
        gamma = ys / yhy if (yhy > 0 and ys > eps * (ss * yy) ** 0.5) else 1.0
    rr = gamma * q if h0 is None else gamma * (q / h0)
    for i in range(m):
        if rho[i] == 0.0:
            continue
        beta = rho[i] * float(cp.vdot(y_list[i], rr)); rr += s_list[i] * (alpha[i] - beta)
    return -rr





# -- inversion of one order ----------------------------------------------------------------------------------
def save_iteration_plots(od, it, r, tag):
    rn = cp.asnumpy(r)
    blu.plot_panels({f'd{n} ({u}), N={tag}, it {it}': rn[i] * ref for i, (n, ref, u) in enumerate(PARAM)},
                    x_axis, z_axis, os.path.join(od, f'model_it{it:03d}.png'), f'order {tag}, {STEP} step, iteration {it}',
                    cmap='RdBu_r', clip=[float(np.abs(r_true[i] * ref).max()) for i, (n, ref, u) in enumerate(PARAM)])


def run_order(order):
    od = os.path.join(OUT_STEP, f'order{order}'); os.makedirs(od, exist_ok=True)
    olog = os.path.join(od, 'log.txt')
    if os.environ.get('RESTART') != '1':
        open(olog, 'w').close()
    method = f'L-BFGS (memory {LBFGS_LEN}, H0 = ' + ('P-wave illumination' if H0_ON else 'identity') + f'), step {STEP}'
    blu.write_log(olog, f"order N={order}  method={method}  max_iter={MAX_ITER}  nyquist_ns={NYQ_NS}\n"
                        f"step: {STEP_TEXT}\nstop: ||r|| <= ||n|| = {NOISE_NORM:.4e} (relative {NOISE_NORM/OBS_NORM:.4f})")
    # every small per-iteration value kept as an array (history.json, rewritten every iteration); model snapshots
    # every SNAP_EVERY iterations in ONE file models_snapshots.npz; restart.npz overwritten every iteration
    hist = dict(order=order, step=STEP, method=method, it=[], misfit=[], rel_res=[], snr=[], alpha=[], grad_norm=[],
                props=[], time=[], ls_trials=[], memory_resets=[], wolfe_curv=[], err_vp=[], err_vs=[], err_rho=[], ncc_vp=[], ncc_vs=[], ncc_rho=[],
                noise_rel=NOISE_NORM / OBS_NORM, stop_reason='')
    r = r_init.copy(); props_total = 0.0; t_run = time.perf_counter()
    tm = IterTimer()
    tlog = os.path.join(od, 'inversion_solver_log.txt')               # timing of the inversion solver
    if os.environ.get('RESTART') != '1':
        open(tlog, 'w').close()
    blu.write_log(tlog, f"=== inversion solver timing  order N={order}  step {STEP}  L-BFGS memory {LBFGS_LEN}  nyquist_ns={NYQ_NS}  "
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')}{'  (RESTART)' if os.environ.get('RESTART') == '1' else ''} ===\n"
                        "per iteration (wall time, GPU synchronized): total | lbfgs (direction, pair update, reset) | step search ="
                        " forward (secant trial) + gradient (forward+save, adjoint) + model update (r + alpha p) + misfit + step algebra"
                        " | io (record, restart, model plots) | other = total - lbfgs - step - io;\n"
                        "second line: solver CUDA events of this iteration (per key function, summed over shots)")
    L.timing_reset()
    snaps = {'it': [], 'r': []}
    restart = None
    if os.environ.get('RESTART') == '1' and os.path.exists(os.path.join(od, 'restart.npz')):
        restart = dict(np.load(os.path.join(od, 'restart.npz'), allow_pickle=True))
        hist = json.load(open(os.path.join(od, 'history.json')))
        z = np.load(os.path.join(od, 'models_snapshots.npz'))
        snaps = {'it': list(z['it']), 'r': list(z['r'])}
        r = cp.asarray(restart['r']); props_total = float(restart['props_total'])
        blu.write_log(olog, f"RESTART from iteration {int(restart['it'])}")

    for k_ in TIMING_HIST:
        hist.setdefault(k_, [])

    def close_iteration(it, sol0, t_it0, failed=False):
        """per-iteration timing: script-level parts (tm) + solver CUDA-event deltas; appended to hist and logged."""
        cp.cuda.Stream.null.synchronize(); t_tot = time.perf_counter() - t_it0
        sol = {k: v - sol0.get(k, 0.0) for k, v in getattr(L, 'timing', {}).items() if v - sol0.get(k, 0.0) > 1e-6}
        fws = sum(v for k, v in sol.items() if k.startswith('forward+save') and k.endswith('TOTAL (wall)'))
        adj = sum(v for k, v in sol.items() if k.startswith('adjoint') and k.endswith('TOTAL (wall)'))
        parts = tm.t['lbfgs'] + tm.t['step'] + tm.t['io']
        vals = dict(t_index=it, t_total=t_tot, t_lbfgs=tm.t['lbfgs'], t_forward=tm.t['forward'], t_gradient=tm.t['gradient'],
                    t_grad_fwd_save=fws, t_grad_adjoint=adj, t_update=tm.t['update'], t_misfit=tm.t['misfit'],
                    t_step_algebra=tm.t['step_algebra'], t_step=tm.t['step'], t_io=tm.t['io'],
                    t_io_record=tm.t['io_record'], t_io_restart=tm.t['io_restart'], t_io_plots=tm.t['io_plots'], t_other=t_tot - parts,
                    n_forward=tm.n['forward'], n_gradient=tm.n['gradient'], n_update=tm.n['update'], timing_it=sol)
        for k_, v_ in vals.items():
            hist[k_].append(v_ if k_ == 'timing_it' else float(v_))
        blu.write_log(tlog, f"TIME it {it:3d}{' (failed)' if failed else ''}: total {t_tot:8.2f} s | lbfgs {tm.t['lbfgs']:.3f} s"
                            f" | step {tm.t['step']:.2f} s = forward {tm.t['forward']:.2f} s ({tm.n['forward']} calls)"
                            f" + gradient {tm.t['gradient']:.2f} s ({tm.n['gradient']} calls: forward+save {fws:.2f} s, adjoint {adj:.2f} s)"
                            f" + model update {tm.t['update']:.3f} s ({tm.n['update']}) + misfit {tm.t['misfit']:.3f} s"
                            f" + step algebra {tm.t['step_algebra']:.3f} s | io {tm.t['io']:.2f} s (record {tm.t['io_record']:.2f},"
                            f" restart {tm.t['io_restart']:.2f}, model plots {tm.t['io_plots']:.2f}) | other {t_tot - parts:.3f} s")
        blu.write_log(tlog, "     it %3d solver: " % it + '; '.join(f'{k} {v:.2f}' for k, v in sorted(sol.items())))
        with open(os.path.join(od, 'history.json'), 'w') as f:
            json.dump(hist, f, indent=1)

    def record(it, res, alpha, gnorm=0.0):
        J = misfit(res); rel = float(cp.linalg.norm(res)) / OBS_NORM; e = model_error(r); c_ = model_ncc(r)
        for k, v in zip(('ncc_vp', 'ncc_vs', 'ncc_rho'), c_):
            hist.setdefault(k, []).append(float(v))
        for k, v in zip(('it', 'misfit', 'rel_res', 'snr', 'alpha', 'grad_norm', 'props', 'time', 'err_vp', 'err_vs', 'err_rho'),
                        (it, J, rel, -20 * np.log10(rel), alpha, gnorm, props_total, time.perf_counter() - t_run, *e)):
            hist[k].append(float(v))
        blu.write_log(olog, f"it {it:3d}  misfit {J:.6e}  ||r||/||d|| {rel:.5f}  alpha {alpha:.4e}  |g| {gnorm:.3e}  "
                            f"err vp {e[0]:.4f} vs {e[1]:.4f} rho {e[2]:.4f}  ncc vp {c_[0]:.4f} vs {c_[1]:.4f} rho {c_[2]:.4f}  {time.perf_counter() - t_run:7.1f} s")
        with open(os.path.join(od, 'history.json'), 'w') as f:
            json.dump(hist, f, indent=1)
        if it % SNAP_EVERY == 0 or it == 1:
            snaps['it'].append(it); snaps['r'].append(cp.asnumpy(r))
            np.savez(os.path.join(od, 'models_snapshots.npz'), it=np.array(snaps['it']), r=np.array(snaps['r']))
            plot_progress(res)
            blu.write_log(olog, L.timing_report(f'order {order}, up to iteration {it}'))
        return float(cp.linalg.norm(res))

    def plot_progress(res):
        """redrawn at iteration 1 and every SNAP_EVERY iterations: convergence, step length, model error, and the
        middle shot (observed, predicted, residual; ux and uz; clip of the clean data)."""
        it_ = hist['it']
        j = ISHOT_PLOT
        res_j = cp.asnumpy(res[j]); obs_j = cp.asnumpy(d_obs[j]); pred_j = res_j + obs_j
        for jc, c in enumerate(('ux', 'uz')):
            blu.plot_gathers({f'{c}, observed ({SNR:g} dB)': obs_j[jc], f'{c}, predicted N={order}': pred_j[jc],
                              f'{c}, residual': res_j[jc]}, t_axis, x_axis, os.path.join(od, f'shot_mid_{c}.png'),
                             f'order {order}, {STEP}, iteration {int(it_[-1])}, shot {j} (same clip)',
                             clip=float(np.percentile(np.abs(L.d_clean[j, jc]), 99)))
        blu.plot_gathers({f'{c}, clean': L.d_clean[j, jc] for jc, c in enumerate(('ux', 'uz'))}, t_axis, x_axis,
                         os.path.join(od, 'shot_mid_clean.png'), f'shot {j}, clean scattered data',
                         clip=float(np.percentile(np.abs(L.d_clean[j]), 99)))
        np.savez(os.path.join(od, 'shot_mid_latest.npz'), it=int(it_[-1]), shot=j, observed=obs_j, predicted=pred_j,
                 residual=res_j, clean=L.d_clean[j])
        blu.plot_curves([(it_, hist['rel_res'], f'N={order}, {STEP}')], 'Iteration', '||r|| / ||d_obs||',
                        f'order {order}, {STEP}: data residual', os.path.join(od, 'convergence.png'),
                        hlines=[(hist['noise_rel'], f'noise level ({SNR:g} dB)')])
        if len(it_) > 1:
            blu.plot_curves([(it_[1:], hist['alpha'][1:], f'N={order}, {STEP}')], 'Iteration', 'Step length alpha',
                            f'order {order}, {STEP}: step length', os.path.join(od, 'step_length.png'), logy=True)
        if hist['t_index']:
            ti_ = hist['t_index']; f_ = lambda v: [max(x, 1e-3) for x in v]
            blu.plot_curves([(ti_, f_(hist['t_total']), 'total'), (ti_, f_(hist['t_step']), 'step search'),
                             (ti_, f_(hist['t_gradient']), 'gradient (fwd+save+adj)'), (ti_, f_(hist['t_forward']), 'forward (secant)'),
                             (ti_, f_(hist['t_lbfgs']), 'L-BFGS'), (ti_, f_(hist['t_update']), 'model update'),
                             (ti_, f_(hist['t_io']), 'io + plots')], 'Iteration', 'Time per iteration (s)',
                            f'order {order}, {STEP}: time per iteration', os.path.join(od, 'timing_per_iteration.png'), logy=True)
        blu.plot_curves([(it_, hist['err_vp'], 'vp'), (it_, hist['err_vs'], 'vs'), (it_, hist['err_rho'], 'rho')],
                        'Iteration', 'Relative model error', f'order {order}, {STEP}: model error',
                        os.path.join(od, 'model_error.png'))
        blu.plot_curves([(it_, hist['ncc_vp'], 'vp'), (it_, hist['ncc_vs'], 'vs'), (it_, hist['ncc_rho'], 'rho')],
                        'Iteration', 'Normalized cross-correlation', f'order {order}, {STEP}: correlation with the true model',
                        os.path.join(od, 'model_ncc.png'))

    def save_restart(it, **arrays):
        np.savez(os.path.join(od, 'restart.npz'), it=it, r=cp.asnumpy(r), props_total=props_total,
                 **{k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v)) for k, v in arrays.items()})

    if restart is None:
        tm.reset(); sol0 = dict(getattr(L, 'timing', {})); t_it0 = tm.start()
        t0_ = tm.start()
        with tm('gradient'):
            pred, g, n, _ = gradient_all(r, order)
        props_total += n
        with tm('misfit'):
            res = pred - d_obs; J = misfit(res)
        tm.stop('step', t0_); tm.n['step'] = 0                         # iteration 0: the first gradient
        with tm('io'):
            rn = record(0, res, 0.0, float(cp.linalg.norm(g))); save_iteration_plots(od, 0, r, order)
        close_iteration(0, sol0, t_it0)
        s_list, y_list = [], []; it0 = 1
        alpha_prev = None                                       # wolfe: no previous step yet (secant estimate)
    else:
        g, pred = cp.asarray(restart['g']), cp.asarray(restart['pred'])
        res = pred - d_obs; J = misfit(res); rn = float(cp.linalg.norm(res))
        s_list = [cp.asarray(a) for a in restart['s_list']]; y_list = [cp.asarray(a) for a in restart['y_list']]
        it0 = int(restart['it']) + 1
        alpha_prev = float(restart['alpha_prev']) if float(restart['alpha_prev']) > 0 else None

    for it in range(it0, MAX_ITER + 1):
        if rn <= NOISE_NORM:
            hist['stop_reason'] = 'noise level reached'; break
        tm.reset(); sol0 = dict(getattr(L, 'timing', {})); t_it0 = tm.start()
        with tm('lbfgs'):                                               # two-loop recursion, scaling, descent check
            p = lbfgs_direction(g, s_list, y_list, H0) * MASK
            p *= float(cp.abs(r).max()) / float(cp.abs(p).max())          # max|p| = max|r|
            if float(cp.vdot(g, p)) >= 0:                                   # not a descent direction: steepest descent
                pg = g if H0 is None else g / H0
                p = -pg * (float(cp.abs(r).max()) / float(cp.abs(pg).max()))
                s_list, y_list = [], []

        # -- step length ----------------------------------------------------------------------------------
        #    secant_step: Pica estimate from one forward of the trial model (max update 4 %)
        #    pica_search: secant step, halved while the misfit increases (at most PICA_HALVINGS times)
        #    wolfe_search: weak Wolfe, bracketing [lo, hi]: sufficient decrease fails -> hi = a, a = (lo + hi) / 2;
        #                  curvature fails -> lo = a, a = 2 a (hi = inf) or (lo + hi) / 2
        def secant_step(p_):
            trial_ = TRIAL_UPDATE / float(cp.abs(p_).max())
            with tm('update'):
                r_t = r + trial_ * p_
            with tm('forward'):
                pred_t, n_ = forward_all(r_t, order)
            with tm('step_algebra'):
                Jp = (pred_t - pred) / trial_
                a_ = -float(cp.vdot(Jp, res)) / float(cp.vdot(Jp, Jp))
            blu.write_log(olog, f"   trial step {trial_:.4e} (max update {TRIAL_UPDATE * 100:.0f} %), secant alpha {a_:.4e}")
            return (a_ if a_ > 0 else trial_), n_

        def pica_search(p_, alpha_):
            props_ = 0.0
            for bt in range(PICA_HALVINGS + 1):
                with tm('update'):
                    r_try = r + alpha_ * p_
                with tm('gradient'):
                    pred_try, g_try, n_, _ = gradient_all(r_try, order)
                props_ += n_
                with tm('misfit'):
                    res_try = pred_try - d_obs; J_try = misfit(res_try)
                blu.write_log(olog, f"   pica trial {bt + 1}: alpha {alpha_:.4e}  J {J_try:.6e}  < {J:.6e} ? {J_try < J}")
                if J_try < J:
                    return True, alpha_, r_try, pred_try, g_try, res_try, J_try, bt + 1, props_, -1
                alpha_ *= 0.5
            return False, alpha_, None, None, None, None, None, PICA_HALVINGS + 1, props_, -1

        def wolfe_search(p_, alpha_):
            with tm('step_algebra'):
                gTp_ = float(cp.sum(g * p_, dtype=cp.float64))
            props_ = 0.0
            lo, hi = 0.0, np.inf; best = None
            for ls_ in range(WOLFE_MAX):
                with tm('update'):
                    r_try = r + alpha_ * p_
                with tm('gradient'):
                    pred_try, g_try, n_, _ = gradient_all(r_try, order)
                props_ += n_
                with tm('misfit'):
                    res_try = pred_try - d_obs; J_try = misfit(res_try)
                with tm('step_algebra'):
                    armijo = J_try <= J + WOLFE_C1 * alpha_ * gTp_
                    curv = float(cp.sum(g_try * p_, dtype=cp.float64)) >= WOLFE_C2 * gTp_
                blu.write_log(olog, f"   wolfe trial {ls_ + 1}: alpha {alpha_:.4e}  J {J_try:.6e}  "
                                    f"sufficient decrease {armijo}  curvature {curv}")
                if armijo and curv:
                    return True, alpha_, r_try, pred_try, g_try, res_try, J_try, ls_ + 1, props_, 1
                if not armijo:
                    hi = alpha_; alpha_ = 0.5 * (lo + hi)
                else:                                                   # decrease met, step too short
                    if best is None or J_try < best[5]:
                        best = (alpha_, r_try, pred_try, g_try, res_try, J_try)
                    lo = alpha_; alpha_ = 2.0 * alpha_ if np.isinf(hi) else 0.5 * (lo + hi)
            if best is not None:                                        # only sufficient decrease met: accept it
                blu.write_log(olog, f"   curvature condition not met in {WOLFE_MAX} trials: accept alpha {best[0]:.4e} (sufficient decrease)")
                return (True, *best, WOLFE_MAX, props_, 0)
            return False, alpha_, None, None, None, None, None, WOLFE_MAX, props_, 0

        search = pica_search if STEP == 'pica' else wolfe_search
        t_step0 = tm.start()
        if STEP == 'pica' or alpha_prev is None:
            alpha, n = secant_step(p); props_total += n
        else:
            alpha = alpha_prev
        ok, alpha, r_new, pred_new, g_new, res_new, J_new, n_tr, n, curv_ok = search(p, alpha); props_total += n
        n_resets = 0
        if not ok:                                                      # safeguard: reset memory, steepest descent
            blu.write_log(olog, "   no acceptable step: L-BFGS memory cleared, retry along -g / H0")
            s_list, y_list = [], []; n_resets = 1
            with tm('lbfgs'):
                pg = g if H0 is None else g / H0
                p = -pg * (float(cp.abs(r).max()) / float(cp.abs(pg).max()))
            alpha, n = secant_step(p); props_total += n
            ok, alpha, r_new, pred_new, g_new, res_new, J_new, n_tr2, n, curv_ok = search(p, alpha); props_total += n
            n_tr += n_tr2
        tm.stop('step', t_step0)
        hist['ls_trials'].append(n_tr); hist['memory_resets'].append(n_resets); hist['wolfe_curv'].append(curv_ok)
        if not ok:
            hist['stop_reason'] = f'step search failed ({STEP}, also after the memory reset)'
            blu.write_log(olog, "   step search failed also along -g / H0: stop (no uphill step accepted)")
            close_iteration(it, sol0, t_it0, failed=True)
            break
        alpha_prev = alpha
        with tm('lbfgs'):                                               # new (s, y) pair, curvature check, memory 40
            s_, y_ = r_new - r, g_new - g
            ys, ss, yy = float(cp.vdot(y_, s_)), float(cp.vdot(s_, s_)), float(cp.vdot(y_, y_))
            if yy > 0 and ys > LBFGS_EPS * (ss * yy) ** 0.5:
                s_list.append(s_); y_list.append(y_)
                if len(s_list) > LBFGS_LEN:
                    s_list.pop(0); y_list.pop(0)
        r, g, pred, res, J = r_new, g_new, pred_new, res_new, J_new
        with tm('io'):                                                  # record (misfit, model error, history), restart, plots
            with tm('io_record'):                                       # (every 5 it also snapshots + progress plots)
                rn = record(it, res, alpha, float(cp.linalg.norm(g)))
            with tm('io_restart'):
                save_restart(it, g=g, pred=pred, alpha_prev=alpha_prev,
                             s_list=np.array([cp.asnumpy(a) for a in s_list]).reshape(-1, 3, NZ, NX),
                             y_list=np.array([cp.asnumpy(a) for a in y_list]).reshape(-1, 3, NZ, NX))
            if it % 10 == 0 or it == 1 or it == MAX_ITER:                  # iteration 1 at once (= migration)
                with tm('io_plots'):
                    save_iteration_plots(od, it, r, order)
        close_iteration(it, sol0, t_it0)
    else:
        hist['stop_reason'] = 'max_iter'

    # -- final result: model, residual, stop reason, figures ----------------------------------------------------
    it_last = hist['it'][-1]
    save_iteration_plots(od, int(it_last), r, order)
    rn_final = cp.asnumpy(r)
    np.savez(os.path.join(od, 'model_final.npz'), r=rn_final, it=it_last, stop_reason=hist['stop_reason'],
             d_vp=rn_final[0] * PARAM[0][1], d_vs=rn_final[1] * PARAM[1][1], d_rho=rn_final[2] * PARAM[2][1],
             misfit=hist['misfit'][-1], rel_res=hist['rel_res'][-1], snr=hist['snr'][-1],
             err_vp=hist['err_vp'][-1], err_vs=hist['err_vs'][-1], err_rho=hist['err_rho'][-1],
             ncc_vp=hist['ncc_vp'][-1], ncc_vs=hist['ncc_vs'][-1], ncc_rho=hist['ncc_rho'][-1])
    np.save(os.path.join(od, 'residual_final_all_shots.npy'), cp.asnumpy(res).astype(np.float32))   # (shots, 2, lt, nx)
    if not snaps['it'] or snaps['it'][-1] != int(it_last):
        snaps['it'].append(int(it_last)); snaps['r'].append(rn_final)
        np.savez(os.path.join(od, 'models_snapshots.npz'), it=np.array(snaps['it']), r=np.array(snaps['r']))
    with open(os.path.join(od, 'history.json'), 'w') as f:
        json.dump(hist, f, indent=1)
    plot_progress(res)
    blu.write_log(olog, L.timing_report(f'order {order}, whole run'))
    if hist['t_index']:
        tot_ = {k_: float(np.sum(hist[k_])) for k_ in TIMING_HIST if k_.startswith('t_') and k_ != 't_index'}
        blu.write_log(tlog, L.timing_report(f'order {order}, whole run (solver)'))
        blu.write_log(tlog, f"---- timing order {order}, whole run, script level (sum over {len(hist['t_index'])} iterations; "
                            f"forward {int(np.sum(hist['n_forward']))} calls, gradient {int(np.sum(hist['n_gradient']))} calls) ----\n"
                            + '\n'.join(f'  {k_[2:]:<16s} {v_:10.2f} s  ({100 * v_ / max(tot_["t_total"], 1e-9):5.1f} % of total, '
                                         f'{v_ / len(hist["t_index"]):8.2f} s per iteration)' for k_, v_ in tot_.items())
                            + f"\n  wall time of the run (this job) {time.perf_counter() - t_run:.1f} s")
    res_n = cp.asnumpy(res[ISHOT_PLOT, 1])
    blu.plot_gathers({'uz, observed': cp.asnumpy(d_obs[ISHOT_PLOT, 1]), f'uz, residual N={order}': res_n,
                      'uz, noise': noise[ISHOT_PLOT, 1]}, t_axis, x_axis, os.path.join(od, 'data_residual.png'),
                     f'order {order}, {STEP}, shot {ISHOT_PLOT}, final residual (same clip)',
                     clip=float(np.percentile(np.abs(cp.asnumpy(d_obs[ISHOT_PLOT, 1])), 99)))
    blu.write_log(olog, f"stop: {hist['stop_reason']}  iterations {int(it_last)}  time {time.perf_counter() - t_run:.1f} s")
    blu.write_log(LOG, f"{STEP} order {order}: {hist['stop_reason']}, it {int(it_last)}, ||r||/||d|| {hist['rel_res'][-1]:.5f}, "
                       f"err vp/vs/rho {hist['err_vp'][-1]:.4f}/{hist['err_vs'][-1]:.4f}/{hist['err_rho'][-1]:.4f}, "
                       f"ncc vp/vs/rho {hist['ncc_vp'][-1]:.4f}/{hist['ncc_vs'][-1]:.4f}/{hist['ncc_rho'][-1]:.4f}, "
                       f"{time.perf_counter() - t_run:.1f} s")


for order in ORDERS:
    run_order(order)





# -- comparisons from the saved histories (whatever exists): orders per step method, and pica vs wolfe per order --
#    iteration axis only (the cost in wave-equation solves is not evaluated)
H = {}
for st in ('wolfe',):
    for order in (1, 2, 3, 4, 5, 6):
        f = os.path.join(OUT, f'step_{st}', f'order{order}', 'history.json')
        if os.path.exists(f):
            H[(st, order)] = json.load(open(f))
if H:
    CMP = os.path.join(OUT, 'compare'); os.makedirs(CMP, exist_ok=True)
    noise_rel = list(H.values())[0]['noise_rel']
    for st in ('wolfe',):                                        # all orders, one step method
        hs = {o: h for (s, o), h in H.items() if s == st}
        if not hs:
            continue
        blu.plot_curves([(h['it'], h['rel_res'], f'N={o}') for o, h in hs.items()], 'Iteration', '||r|| / ||d_obs||',
                        f'Data residual, {st} step', os.path.join(CMP, f'residual_{st}.png'), hlines=[(noise_rel, 'noise level')])
        for key, name in (('err_vp', 'vp'), ('err_vs', 'vs'), ('err_rho', 'rho')):
            blu.plot_curves([(h['it'], h[key], f'N={o}') for o, h in hs.items()], 'Iteration', 'Relative model error',
                            f'Model error of {name}, {st} step', os.path.join(CMP, f'error_{name}_{st}.png'))
        for key, name in (('ncc_vp', 'vp'), ('ncc_vs', 'vs'), ('ncc_rho', 'rho')):
            if all(key in h for h in hs.values()):
                blu.plot_curves([(h['it'], h[key], f'N={o}') for o, h in hs.items()], 'Iteration', 'Normalized cross-correlation',
                                f'Correlation of {name} with the true model, {st} step', os.path.join(CMP, f'ncc_{name}_{st}.png'))
    for order in ():                                                    # pica vs wolfe: not in tests 120/130, one order
        hs = {s: h for (s, o), h in H.items() if o == order}
        if len(hs) < 2:
            continue
        blu.plot_curves([(h['it'], h['rel_res'], s) for s, h in hs.items()], 'Iteration', '||r|| / ||d_obs||',
                        f'Data residual, N={order}', os.path.join(CMP, f'residual_N{order}_pica_wolfe.png'),
                        hlines=[(noise_rel, 'noise level')])
        blu.plot_curves([(h['it'], h['err_vp'], f'vp, {s}') for s, h in hs.items()] +
                        [(h['it'], h['err_vs'], f'vs, {s}') for s, h in hs.items()] +
                        [(h['it'], h['err_rho'], f'rho, {s}') for s, h in hs.items()], 'Iteration', 'Relative model error',
                        f'Model error, N={order}', os.path.join(CMP, f'error_N{order}_pica_wolfe.png'))
    for st in ('wolfe',):                                        # final models, at most 3 panels per figure
        finals = {o: np.load(os.path.join(OUT, f'step_{st}', f'order{o}', 'model_final.npz'))['r'] for o in (1, 2, 3, 4, 5, 6)
                  if os.path.exists(os.path.join(OUT, f'step_{st}', f'order{o}', 'model_final.npz'))}
        ords = sorted(finals)
        for i, (n, ref, u) in enumerate(PARAM):
            for k in range(0, len(ords), 3):
                chunk = ords[k:k + 3]
                tag = '' if len(ords) <= 3 else f'_N{chunk[0]}-{chunk[-1]}'
                blu.plot_panels({f'd{n} ({u}), N={o}': finals[o][i] * ref for o in chunk}, x_axis, z_axis,
                                os.path.join(CMP, f'final_{n}_{st}{tag}.png'), f'final d{n}, {st} step, same clip',
                                cmap='RdBu_r', clip=float(np.abs(r_true[i] * ref).max()))
    lines = ["step  order  stop  it  ||r||/||d||  err_vp  err_vs  err_rho  ncc_vp  ncc_vs  ncc_rho  time(s)"]
    for (st, o), h in sorted(H.items()):
        lines.append(f"{st}  {o}  {h['stop_reason']}  {int(h['it'][-1])}  {h['rel_res'][-1]:.5f}  {h['err_vp'][-1]:.4f}  "
                     f"{h['err_vs'][-1]:.4f}  {h['err_rho'][-1]:.4f}  {h.get('ncc_vp', [np.nan])[-1]:.4f}  "
                     f"{h.get('ncc_vs', [np.nan])[-1]:.4f}  {h.get('ncc_rho', [np.nan])[-1]:.4f}  {h['time'][-1]:.0f}")
    blu.write_log(LOG, "\n".join(lines))
blu.write_log(LOG, f"Total time: {time.perf_counter() - t_start:.1f} s")
