"""Figures of the paper from the results included in this repository (no new run needed).

One image or one curve plot per file, in exactly the format of the paper (the plotting functions of
11_paper_born_figs_it80.py and 14_paper_born_figs_BP110.py with the paper format of 16_equal_aspect_figs.py and
17_paper_born_figs_120_130.py).  Input, below ../t_lsm (or the folder in the environment variable BORN_DATA):
    120-inv-L-born-order/10_lsm_L_born_order/wavelet/     setup/setup.npz, step_wolfe/order<N>/history.json,
                                                          paper_figure_data.npz (models of iteration 100, uz records)
    130-inv-BP-born-order/10_lsm_BP_born_order/wavelet/   setup/setup.npz, step_wolfe/order<N>/history.json,
                                                          paper_figure_data.npz (models of iteration 160, density
                                                          correlation at the stored snapshots, uz records)
    100-inv-L-born-gradient/10_gradient_terms_N3/snr15_nyq2_pml60/terms_nyq2.npz
Output (png and pdf, file names as in the paper):
    plot_basic_results/L/     L model, iteration 100: L_model_*, L_true_*, L_N<N>_*, L_N1_*_noise, L_N2_*_arrow,
                              L_N4_rho_arrow, L_trace_*, L_obs_uz, L_res_uz_N<N>, L_conv, L_err_*, L_misfit, L_gradnorm
    plot_basic_results/BP/    BP model, iteration 160: BP110_model_*, BP110_model0_*, BP110_true_*, BP110_N<N>_*,
                              BP110_N1_*_clip0p10, BP110_obs_uz, BP110_res_uz_N<N>, BP110_conv, BP110_err_*, BP110_cc_rho
    plot_basic_results/grad/  L_grad3_<p>_<term>: the six gradient terms of N = 3 at the first iteration
Every curve is drawn twice: N = 1-4 (name as above) and N = 1-6 (name + _N1-6).

Run:  python plot_basic_results.py
"""
import os
import sys
import shutil
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('BORN_DATA', os.path.join(os.path.dirname(HERE), 't_lsm'))
OUT = os.path.join(HERE, 'plot_basic_results')

_spec = importlib.util.spec_from_file_location('paper17', os.path.join(HERE, '17_paper_born_figs_120_130.py'))
P17 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P17)                       # paper format (OVERRIDE, TWICE, legends, ...); nothing is plotted
shutil.rmtree(os.path.join(HERE, '16_equal_aspect_figs'), ignore_errors=True)   # empty folder made by that import
rep = P17.rep


def definitions(script, marker, out, z_exag=None, extra=()):
    """plotting functions of <script> (text before <marker>) with the changes of the paper format; output folder <out>"""
    s = open(os.path.join(HERE, script)).read()
    s = s[:s.index(marker)]
    s = rep(s, "ORDERS = [1, 2, 3, 4]\n", P17.ORD6)
    s = rep(s, P17.EXP_OLD, P17.EXP_NEW)
    s = P17.legends(s)
    s = s.replace("os.path.join(HERE, '11_paper_born_figs_it80')", repr(out))
    s = s.replace("os.path.join(HERE, f'14_paper_born_figs_BP110_it{IT}')", repr(out))
    for a, b in extra:
        s = rep(s, a, b)
    ov = P17.OVERRIDE if z_exag is None else P17.OVERRIDE.replace('Z_EXAG = 1.25', f'Z_EXAG = {z_exag}')
    s += P17.ARROW_COLOR_DEF + ov + '\n' + P17.TWICE + '\n'
    return f"OUT_DIR = {out!r}\n" + s


def execute(name, src, args=()):
    sys.argv = [name] + list(args)
    exec(compile(src, name, 'exec'), {'__file__': os.path.join(HERE, name), '__name__': '__main__'})
    print(f'{name}: done')


# -- L model, iteration 100 (test 120, wavelet noise) --------------------------------------------------------------------
L_MAIN = r'''
OUT = OUT_DIR
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
M = 'L'
RUN = os.path.join(DATA_DIR, '120-inv-L-born-order', '10_lsm_L_born_order', 'wavelet')
D, S = os.path.join(RUN, 'step_wolfe'), np.load(os.path.join(RUN, 'setup', 'setup.npz'))
PD = np.load(os.path.join(RUN, 'paper_figure_data.npz'))
IT_SEL = int(PD['it'])
log(f"\n=== plot_basic_results L, iteration {IT_SEL}  {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
r_true, dx, dt = S['r_true'], float(S['dx']), float(S['dt'])
nz, nx = r_true.shape[1:]
xmax, zmax = (nx - 1) * dx / 1e3, (nz - 1) * dx / 1e3
ext = [0.0, xmax, zmax, 0.0]
size = (AX_W, AX_W * zmax / xmax)

for p, base, i, lab in (('vp', 'vp0', 0, 'vp (m/s)'), ('vs', 'vs0', 1, 'vs (m/s)'), ('rho', 'rho0', 2, r'$\rho$ (kg/m$^3$)')):
    model_image(S[base] * (1.0 + r_true[i]), ext, f'{M}_model_{p}', lab, 'nearest')


def _cut(h, it):
    n = int(np.sum(np.asarray(h['it']) <= it))
    assert h['it'][n - 1] == it
    return {k: (v[:n] if isinstance(v, list) and len(v) == len(h['it']) else v) for k, v in h.items()}


H = {n: _cut(json.load(open(os.path.join(D, f'order{n}', 'history.json'))), IT_SEL) for n in ORDERS}
F = {n: PD[f'r_N{n}'] for n in ORDERS}
CL = {}
for i, (p, lab) in enumerate(PAR):                   # one clip per parameter: 99.5 % of |r| of N = 1-4
    CL[p] = float(np.percentile(np.abs(np.stack([F[n][i] for n in ORD4])), 99.5))
    image(r_true[i], ext, f'{M}_true_{p}', size, lab, clip=CL[p])
    for n in ORDERS:
        image(F[n][i], ext, f'{M}_N{n}_{p}', size, lab, clip=CL[p])
arrows = {'vp': [((3.85, 1.05), (3.62, 0.86))],     # red arrows: crosstalk
          'vs': [((0.95, 1.48), (0.72, 1.29))],
          'rho': [((0.95, 1.05), (0.72, 0.86)), ((3.85, 1.05), (3.62, 0.86))]}
for i, (p, _) in enumerate(PAR):
    image(F[2][i], ext, f'L_N2_{p}_arrow', size, PAR[i][1], arrow=arrows[p], clip=CL[p])
image(F[4][2], ext, 'L_N4_rho_arrow', size, PAR[2][1], arrow=arrows['rho'], clip=CL['rho'])
ARROW_COLOR = 'blue'                                 # blue arrows: noise of the multiply scattered waves in N = 1
_tips = {'vp': [(3.45, 1.90), (4.45, 1.05)], 'vs': [(3.45, 1.88), (4.50, 1.20)], 'rho': [(3.30, 1.92), (4.45, 1.15)]}
for i, (p, lab) in enumerate(PAR):
    image(F[1][i], ext, f'L_N1_{p}_noise', size, lab, clip=CL[p], arrow=[((x, z), (x + 0.23, z - 0.19)) for x, z in _tips[p]])
ARROW_COLOR = 'red'

ix = nx // 2                                         # middle trace, depth 1.3-2.0 km
Z0, Z1 = 1.3, 2.0
iz = slice(int(round(Z0 * 1e3 / dx)), int(round(Z1 * 1e3 / dx)) + 1)
z = np.arange(nz)[iz] * dx / 1e3
for i, (p, lab) in enumerate(PAR):
    trace(z, r_true[i][iz, ix], {n: F[n][i][iz, ix] for n in ORDERS}, f'L_trace_{p}', lab)

obs_uz = PD['uz_obs']                                # middle shot, uz: observed and residuals on one clip
gext = [0.0, xmax, (obs_uz.shape[0] - 1) * dt, 0.0]
gclip_z = record(obs_uz, gext, f'{M}_obs_uz')
for n in ORDERS:
    record(PD[f'uz_res_N{n}'], gext, f'{M}_res_uz_N{n}', clip=gclip_z)

it = {n: np.array(H[n]['it']) for n in ORDERS}
curves(it, {n: np.array(H[n]['rel_res']) for n in ORDERS}, f'{M}_conv', r'$\Vert\mathbf{d}_{res}\Vert\,/\,\Vert\mathbf{d}_{obs}\Vert$')
for p, lab in PAR:
    curves(it, {n: np.array(H[n][f'err_{p}']) for n in ORDERS}, f'{M}_err_{p}', f'Model error of {lab}')
curves(it, {n: np.array(H[n]['misfit']) / H[n]['misfit'][0] for n in ORDERS}, f'{M}_misfit', 'Normalized objective function')
curves(it, {n: np.array(H[n]['grad_norm']) / H[n]['grad_norm'][0] for n in ORDERS}, f'{M}_gradnorm', 'Normalized gradient norm')
log('done')
'''

# -- BP model, iteration 160 (test 130, wavelet noise) -------------------------------------------------------------------
BP_MAIN = r'''
OUT = OUT_DIR
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
M = 'BP110'
RUN = os.path.join(DATA_DIR, '130-inv-BP-born-order', '10_lsm_BP_born_order', 'wavelet')
D, S = os.path.join(RUN, 'step_wolfe'), np.load(os.path.join(RUN, 'setup', 'setup.npz'))
PD = np.load(os.path.join(RUN, 'paper_figure_data.npz'))
IT = int(PD['it'])
log(f"\n=== plot_basic_results BP, iteration {IT}  {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
r_true, dx, dt = S['r_true'], float(S['dx']), float(S['dt'])
nz, nx = r_true.shape[1:]
xmax, zmax = (nx - 1) * dx / 1e3, (nz - 1) * dx / 1e3
ext = [0.0, xmax, zmax, 0.0]
size = (AX_W, AX_W * zmax / xmax)

for p, base, i, lab in (('vp', 'vp0', 0, 'vp (m/s)'), ('vs', 'vs0', 1, 'vs (m/s)')):
    a = S[base] * (1.0 + r_true[i])
    model_image(a, ext, f'{M}_model_{p}', lab, 'nearest')
    model_image(S[base], ext, f'{M}_model0_{p}', lab, 'nearest', lo=float(a.min()), hi=float(a.max()))

H, F, CC = {}, {}, {}
for n in ORDERS:
    h = json.load(open(os.path.join(D, f'order{n}', 'history.json')))
    k = np.array(h['it']) <= IT
    H[n] = {key: np.asarray(h[key])[k] for key in ('it', 'rel_res', 'err_vp', 'err_vs', 'err_rho', 'misfit', 'grad_norm', 'props')}
    F[n] = PD[f'r_N{n}']
    CC[n] = (PD[f'cc_it_N{n}'], PD[f'cc_rho_N{n}'])
CL = {'vp': 0.06, 'vs': 0.06, 'rho': 0.06}           # fixed clips of the paper
for i, (p, lab) in enumerate(PAR):
    image(r_true[i], ext, f'{M}_true_{p}', size, lab, clip=CL[p])
    for n in ORDERS:
        image(F[n][i], ext, f'{M}_N{n}_{p}', size, lab, clip=CL[p])
EXP_FORCE = -2                                       # N = 1 with clip 0.10, colour bar x 10^-2
for i, (p, lab) in enumerate(PAR):
    image(F[1][i], ext, f'{M}_N1_{p}_clip0p10', size, lab, clip=0.10)
EXP_FORCE = None

obs_uz = PD['uz_obs']                                # middle shot, uz: observed and residuals on one clip
gext = [0.0, xmax, (obs_uz.shape[0] - 1) * dt, 0.0]
gclip_z = record(obs_uz, gext, f'{M}_obs_uz')
for n in ORDERS:
    record(PD[f'uz_res_N{n}'], gext, f'{M}_res_uz_N{n}', clip=gclip_z)

it = {n: H[n]['it'] for n in ORDERS}
curves(it, {n: H[n]['rel_res'] for n in ORDERS}, f'{M}_conv', r'$\Vert\mathbf{d}_{res}\Vert\,/\,\Vert\mathbf{d}_{obs}\Vert$')
for p, lab in PAR:
    curves(it, {n: H[n][f'err_{p}'] for n in ORDERS}, f'{M}_err_{p}', f'Model error of {lab}')
itf = {n: np.arange(IT + 1) for n in ORDERS}
curves(itf, {n: np.interp(np.arange(IT + 1), *CC[n]) for n in ORDERS}, f'{M}_cc_rho', r'Cross-correlation of $r_\rho$')
curves(it, {n: H[n]['misfit'] / H[n]['misfit'][0] for n in ORDERS}, f'{M}_misfit', 'Normalized objective function')
curves(it, {n: H[n]['grad_norm'] / H[n]['grad_norm'][0] for n in ORDERS}, f'{M}_gradnorm', 'Normalized gradient norm')
log('done')
'''

if __name__ == '__main__':
    shutil.rmtree(OUT, ignore_errors=True)
    head = f"DATA_DIR = {DATA!r}\n"
    s = definitions('11_paper_born_figs_it80.py', "log(f\"\\n=== 11_paper_born_figs_it80", os.path.join(OUT, 'L'), z_exag=1.0,
                    extra=[("COL = {1: '0.0', 2: '#0072B2', 3: '#E00000', 4: '#E69F00'}       # as in the slides\n", ''),
                           ("LS = {1: '-', 2: '-', 3: '--', 4: '-.'}\n", '')])
    execute('plot_basic_results L', head + s + L_MAIN)
    s = definitions('14_paper_born_figs_BP110.py', "log(f\"\\n=== 14_paper_born_figs_BP110", os.path.join(OUT, 'BP'),
                    extra=[("COL = {1: '0.0', 2: '#0072B2', 3: '#E00000', 4: '#E69F00', 5: '#009E73'}       # as in the slides, + N = 5 green\n", ''),
                           ("LS = {1: '-', 2: '-', 3: '--', 4: '-.', 5: ':'}\n", ''),
                           ("{'nyq2': 80, 'nyq2_it160': 160}", "{'nyq2': 80, 'nyq2_it160': 160, 'wavelet': 160}")])
    execute('plot_basic_results BP', head + s + BP_MAIN, args=('run=wavelet',))
    P17.GRAD_DIR = os.path.join(DATA, '100-inv-L-born-gradient', '10_gradient_terms_N3', 'snr15_nyq2_pml60')
    P17.plot_grad(OUT)                                # -> plot_basic_results/L120_grad3/
    os.replace(os.path.join(OUT, 'L120_grad3'), os.path.join(OUT, 'grad'))
    print('figures in', OUT)
