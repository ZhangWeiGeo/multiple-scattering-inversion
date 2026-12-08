"""
Figures of the numerical examples (L model: t_lsm/120-inv-L-born-order, BP model: t_lsm/130-inv-BP-born-order,
gradient terms: t_lsm/100-inv-L-born-gradient).

Runs the plotting code of 11_paper_born_figs_it80.py (L model) and 14_paper_born_figs_BP110.py (BP model) with the paper
format of 16_equal_aspect_figs.py (equal-aspect images, one colour bar per image).  Reads the run outputs from ../t_lsm
(or from the folder in the environment variable BORN_DATA, same layout) and writes 17_paper_born_figs_120_130/.

Run:  python 17_paper_born_figs_120_130.py
"""
import os
import sys
import time
import shutil
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('eq16', os.path.join(HERE, '16_equal_aspect_figs.py'))
_eq16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eq16)
OVERRIDE = _eq16.OVERRIDE                       # equal-aspect image() and model_image() used for the paper figures
OVERRIDE = OVERRIDE.replace("color='red'", "color=ARROW_COLOR")   # arrow colour switchable (blue = multiple-scattering noise)
ARROW_COLOR_DEF = "ARROW_COLOR = 'red'\n"

ORD6 = ("ORDERS = [1, 2, 3, 4, 5, 6]               # 17: all orders are loaded and imaged\n"
        "ORD4 = [1, 2, 3, 4]                       # 17: orders of the paper (clips, curves without suffix)\n"
        "COL = {1: '0.0', 2: '#0072B2', 3: '#E00000', 4: '#E69F00', 5: '#009E73', 6: '#CC79A7'}\n"
        "LS = {1: '-', 2: '-', 3: '--', 4: '-.', 5: ':', 6: (0, (5, 1, 1, 1, 1, 1))}\n"
        "EXP_FORCE = None                          # colour-bar exponent forced (N = 1 of BP: -2), None = automatic\n")
EXP_OLD = "e = int(np.floor(np.log10(big))) if big > 0 else 0"
EXP_NEW = "e = EXP_FORCE if EXP_FORCE is not None else (int(np.floor(np.log10(big))) if big > 0 else 0)"
# every curve / trace twice: N = 1-4 (paper name) and N = 1-6 (name + '_N1-6'); inserted after the definitions
TWICE = r'''

def _leg(ax, ncol, **kw):
    """legend filled row by row (user 2026-11-25: 6 curves in two rows 3 + 3, with 'True' 4 + 3)"""
    h, l = ax.get_legend_handles_labels()
    if len(h) > 5:
        ncol = 3 if len(h) == 6 else 4
        nr = -(-len(h) // ncol)
        idx = [r * ncol + j for j in range(ncol) for r in range(nr) if r * ncol + j < len(h)]
        h, l = [h[i] for i in idx], [l[i] for i in idx]
    return ax.legend(h, l, ncol=ncol, **kw)

_curves0, _trace0 = curves, trace


def _twice(f, name, *a, **k):
    global ORDERS
    keep = ORDERS
    ORDERS = ORD4
    f(*a[:2], name, *a[2:], **k)
    ORDERS = [1, 2, 3, 4, 5, 6]
    f(*a[:2], name + '_N1-6', *a[2:], **k)
    ORDERS = keep


def curves(xs, ys, name, *a, **k):
    _twice(_curves0, name, xs, ys, *a, **k)


def trace(z, true, inv, name, *a, **k):
    global ORDERS
    keep = ORDERS
    ORDERS = ORD4
    _trace0(z, true, inv, name, *a, **k)
    ORDERS = [1, 2, 3, 4, 5, 6]
    _trace0(z, true, inv, name + '_N1-6', *a, **k)
    ORDERS = keep
'''
NCC = r'''
for p, lab in PAR:                                   # 17: cross-correlation with the true model, every iteration
    curves({n: np.array(HH[n]['it']) for n in ORDERS}, {n: np.array(HH[n][f'ncc_{p}']) for n in ORDERS}, f'{M}_ncc_{p}',
           f'Cross-correlation of {lab}')
for n in ORDERS:
    log(f"  N={n}: it {int(HH[n]['it'][-1])}  ncc vp {HH[n]['ncc_vp'][-1]:.3f} vs {HH[n]['ncc_vs'][-1]:.3f} "
        f"rho {HH[n]['ncc_rho'][-1]:.3f}  stop: {HH[n].get('stop_reason', '')}")
'''


def rep(src, old, new, count=1):
    assert src.count(old) == count, f'{old[:60]!r}: found {src.count(old)} times, expected {count}'
    return src.replace(old, new)


def run(name, src, marker, args=(), z_exag=None):
    i = src.index(marker)
    ov = OVERRIDE if z_exag is None else OVERRIDE.replace('Z_EXAG = 1.25', f'Z_EXAG = {z_exag}')
    src = src[:i] + ARROW_COLOR_DEF + ov + '\n' + TWICE + '\n' + src[i:]
    sys.argv = [name] + list(args)
    t0 = time.time()
    exec(compile(src, name, 'exec'), {'__file__': os.path.join(HERE, name), '__name__': '__main__'})
    print(f'{name}: done in {time.time() - t0:.1f} s')


LEG = [("ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5 if hline is not None else 4,",
        "_leg(ax, 5 if hline is not None else 4, loc='lower center', bbox_to_anchor=(0.5, 1.0),"),
       ("ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=6 if hline is not None else 5,",
        "_leg(ax, 6 if hline is not None else 5, loc='lower center', bbox_to_anchor=(0.5, 1.0),"),
       ("ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False,",
        "_leg(ax, 5, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False,")]


def legends(src):
    n = 0
    for a, b in LEG:
        n += src.count(a)
        src = src.replace(a, b)
    assert n == 2, f'{n} legend calls replaced, expected 2 (curves, trace)'
    return src


CUT = r'''
def _cut(h, it):
    """history up to iteration it (per-iteration lists cut, scalars kept)"""
    n = int(np.sum(np.asarray(h['it']) <= it))
    assert h['it'][n - 1] == it, f"history ends at {h['it'][-1]}, not at {it}"
    return {k: (v[:n] if isinstance(v, list) and len(v) == len(h['it']) else v) for k, v in h.items()}


def _snap(d, it):
    """model of iteration it from models_snapshots.npz"""
    z = np.load(os.path.join(d, 'models_snapshots.npz'))
    j = np.where(z['it'] == it)[0]
    assert len(j) == 1, f"{d}: no snapshot at iteration {it}"
    return z['r'][j[0]]


log(f"  models = snapshots of iteration {IT_SEL}; curves up to {IT_SEL}; predicted / residual from data/120-inv-L-born-order/20_shot_mid_it "
    f"(stored for the last iteration only); observed record as before")
'''


def plot_L(noise, out, tag, it=None):
    """L model (test 120): last iteration (it=None, folder L120_<noise>) or iteration it (folder L120_<noise>_it<it>)"""
    # -- L: test 120 ------------------------------------------------------------------------------------------------
    s = open(os.path.join(HERE, '11_paper_born_figs_it80.py')).read()
    s = rep(s, "ORDERS = [1, 2, 3, 4]\n", ORD6)
    s = rep(s, EXP_OLD, EXP_NEW)
    s = legends(s)
    s = rep(s, "os.path.join(HERE, '11_paper_born_figs_it80')", repr(os.path.join(out, f'L120_{noise}' + (f'_it{it}' if it else ''))))
    s = rep(s, "COL = {1: '0.0', 2: '#0072B2', 3: '#E00000', 4: '#E69F00'}       # as in the slides\n", '')
    s = rep(s, "LS = {1: '-', 2: '-', 3: '--', 4: '-.'}\n", '')
    s = rep(s, "log(f\"\\n=== 11_paper_born_figs_it80", f"log(f\"\\n=== {tag} L120 {noise} iteration {it or 'last'} (from 11)")
    s = rep(s, "for M in ('L', 'BP'):", "for M in ('L',):")
    s = rep(s, "D = os.path.join(DATA, M)                       # 80 iterations",
            f"D = os.path.join(DATA, '120-inv-L-born-order', '10_lsm_L_born_order', '{noise}', 'step_wolfe')   # test 120")
    s = rep(s, "S = np.load(os.path.join(D, 'setup.npz'))",
            "S = np.load(os.path.join(os.path.dirname(D), 'setup', 'setup.npz'))")
    s = rep(s, "np.stack([F[n][i] for n in ORDERS])", "np.stack([F[n][i] for n in ORD4])")   # paper clip from N = 1-4
    s = rep(s, "log('done')", "HH = H\n" + NCC + "log('done')")
    # user 2026-11-25: N = 1 of r_p with BLUE arrows at the noise caused by the multiply scattered wavefields
    # (visible in N = 1, absent in N = 3): distorted layer at the vs structure (x 4 km), dipping event at the bottom (x 3.4 km),
    # arcs above the layer (x 4.3 km); same arrow length as the red ones
    s = rep(s, "image(F[4][2], ext, 'L_N4_rho_arrow', size, PAR[2][1], arrow=arrows['rho'], clip=CL['rho'])",
            "image(F[4][2], ext, 'L_N4_rho_arrow', size, PAR[2][1], arrow=arrows['rho'], clip=CL['rho'])\n"
            "        ARROW_COLOR = 'blue'\n"
            "        _tips = {'vp': [(3.45, 1.90), (4.45, 1.05)],   # user: every N = 1 image, arrows from the right\n"
            "                 'vs': [(3.45, 1.88), (4.50, 1.20)],   # user: middle arrows (x 4.05-4.10 km, z 1.56 km) removed in vp, vs, rho\n"
            "                 'rho': [(3.30, 1.92), (4.45, 1.15)]}\n"
            "        for i, (p, lab) in enumerate(PAR):\n"
            "            image(F[1][i], ext, f'L_N1_{p}_noise', size, lab, clip=CL[p],\n"
            "                  arrow=[((x, z), (x + 0.23, z - 0.19)) for x, z in _tips[p]])\n"
            "        ARROW_COLOR = 'red'")
    if it:                                                   # model of iteration it (snapshot), curves up to it
        s = rep(s, "H[n] = json.load(open(os.path.join(d, 'history.json')))", f"H[n] = _cut(json.load(open(os.path.join(d, 'history.json'))), {it})")
        s = rep(s, "F[n] = np.load(os.path.join(d, 'model_final.npz'))['r']", f"F[n] = _snap(d, {it})")
        s = rep(s, "        record(sh[n]['predicted'][0], gext, f'{M}_pred_N{n}', clip=gclip)\n"
                   "        record(sh[n]['residual'][0], gext, f'{M}_res_N{n}', clip=gclip)\n",
                "        _f = os.path.join(DATA, '120-inv-L-born-order', '20_shot_mid_it', NOISE_SEL, f'order{n}', f'shot_mid_it{IT_SEL}.npz')\n"
                "        if os.path.exists(_f):                       # recomputed on Narval (20_shot_mid_it.py), user 2026-11-25\n"
                "            _z = np.load(_f)\n"
                "            assert int(_z['it']) == IT_SEL and np.allclose(_z['observed'][0], obs)\n"
                "            record(_z['predicted'][0], gext, f'{M}_pred_N{n}', clip=gclip)\n"
                "            record(_z['residual'][0], gext, f'{M}_res_N{n}', clip=gclip)\n"                "            if n == ORDERS[0]:                        # user 2026-11-25: ux AND uz (uz: own clip, 99 % of |observed uz|)\n"
                "                gclip_z = record(_z['observed'][1], gext, f'{M}_obs_uz')\n"
                "            record(_z['predicted'][1], gext, f'{M}_pred_uz_N{n}', clip=gclip_z)\n"
                "            record(_z['residual'][1], gext, f'{M}_res_uz_N{n}', clip=gclip_z)\n"
                "            log(f'  N={n}: predicted / residual of iteration {IT_SEL} from {_f}')\n"
                "        else:\n"
                "            log(f'  N={n}: {_f} missing: no predicted / residual record')\n")
        s = rep(s, "for M in ('L',):", f"IT_SEL = {it}\nNOISE_SEL = '{noise}'\n" + CUT + "for M in ('L',):")
    # user 2026-11-25: test 1 (L model) images at the TRUE size ratio of the model (5 km x 2 km = 5:2), no depth exaggeration
    run(f'{tag}_L120_{noise}' + (f'_it{it}' if it else '') + ' (11_paper_born_figs_it80.py)', s, "for M in ('L',):", z_exag=1.0)



GRAD_DIR = os.path.join(os.environ.get('BORN_DATA', os.path.join(os.path.dirname(HERE), 't_lsm')), '100-inv-L-born-gradient', '10_gradient_terms_N3', 'snr15_nyq2_pml60')


def plot_grad(out):
    """user 2026-11-25: the six gradient terms of N = 3 at the first iteration with the setting of test 120 (15 dB, C-PML 60,
    nyq 2), computed on Fir (t_lsm/100-inv-L-born-gradient/10_gradient_terms_N3.py snr=15 pml=60 nyq=2); paper format of
    the L model (true 5:2 size ratio), own clip per panel, negative gradient as in 10_paper_born_figs.py -> <out>/L120_grad3/"""
    f = os.path.join(GRAD_DIR, 'terms_nyq2.npz')
    if not os.path.exists(f):
        print(f'plot_grad: {f} missing, skipped')
        return
    s = open(os.path.join(HERE, '11_paper_born_figs_it80.py')).read()
    s = s[:s.index("log(f\"\\n=== 11_paper_born_figs_it80")]          # definitions only
    s = rep(s, "os.path.join(HERE, '11_paper_born_figs_it80')", repr(os.path.join(out, 'L120_grad3')))
    s += r"""
os.makedirs(OUT, exist_ok=True)
log(f"\n=== 17 L120_grad3  {time.strftime('%Y-%m-%d %H:%M:%S')}  gradient terms of N = 3, first iteration, from GRAD_FILE ===")
Z = np.load(GRAD_FILE)
S = np.load(os.path.join(DATA, '120-inv-L-born-order', '10_lsm_L_born_order', 'wavelet', 'setup', 'setup.npz'))
dx = float(S['dx']); nz, nx = S['r_true'].shape[1:]
ext = [0.0, (nx - 1) * dx / 1e3, (nz - 1) * dx / 1e3, 0.0]
for p, _ in PAR:
    g = Z[f'{p}_total']
    assert g.shape == (nz, nx), g.shape
    line = f"  gradient N=3 {p}:"
    for t in TERMS:
        a = -Z[f'{p}_{t}']
        image(a, ext, f'L_grad3_{p}_{t}', None)
        line += f"  {t} {100 * np.linalg.norm(a) / np.linalg.norm(g):.1f} %"
    log(line + "   (||term|| / ||total||)")
log('done')
"""
    s = f"GRAD_FILE = {f!r}\n" + s
    i = s.index('\nos.makedirs(OUT, exist_ok=True)\nlog(f"\\n=== 17 L120_grad3')
    ov = OVERRIDE.replace('Z_EXAG = 1.25', 'Z_EXAG = 1.0')
    s = s[:i] + '\n' + ARROW_COLOR_DEF + ov + s[i:]
    sys.argv = ['17_L120_grad3']
    exec(compile(s, '17_L120_grad3 (11_paper_born_figs_it80.py defs)', 'exec'), {'__file__': os.path.join(HERE, '11_paper_born_figs_it80.py'), '__name__': '__main__'})
    print('17_L120_grad3: done')


def main(noise='wavelet', out=os.path.join(HERE, '17_paper_born_figs_120_130'), tag='17'):
    for sub in (f'L120_{noise}', f'L120_{noise}_it100', f'BP130_{noise}'):          # fresh output (old N = 1-6-only figures removed)
        shutil.rmtree(os.path.join(out, sub), ignore_errors=True)
    os.makedirs(out, exist_ok=True)

    plot_L(noise, out, tag)
    plot_L(noise, out, tag, it=100)                          # user 2026-11-25: L at iteration 100

    # -- BP: test 130, iteration 160 ---------------------------------------------------------------------------------
    s = open(os.path.join(HERE, '14_paper_born_figs_BP110.py')).read()
    s = rep(s, "ORDERS = [1, 2, 3, 4]\n", ORD6)
    s = rep(s, EXP_OLD, EXP_NEW)
    s = legends(s)
    s = rep(s, "os.path.join(HERE, f'14_paper_born_figs_BP110_it{IT}')", repr(os.path.join(out, f'BP130_{noise}')))
    s = rep(s, "{'nyq2': 80, 'nyq2_it160': 160}", f"{{'nyq2': 80, 'nyq2_it160': 160, '{noise}': 160}}")
    s = rep(s, "COL = {1: '0.0', 2: '#0072B2', 3: '#E00000', 4: '#E69F00', 5: '#009E73'}       # as in the slides, + N = 5 green\n", '')
    s = rep(s, "LS = {1: '-', 2: '-', 3: '--', 4: '-.', 5: ':'}\n", '')
    s = rep(s, "os.path.join(DATA, '110-inv-BP-born-order', '10_lsm_BP_born_order', RUN_NAME)",
            "os.path.join(DATA, '130-inv-BP-born-order', '10_lsm_BP_born_order', RUN_NAME)")
    # user 2026-11-25: uz records as well (observed uz own clip, 99 % of |observed uz|; predicted / residual same clip)
    s = rep(s, "gclip = record(obs, gext, f'{M}_obs')",
            "gclip = record(obs, gext, f'{M}_obs')\n"
            "gclip_z = record(np.load(os.path.join(D, 'order1', 'shot_mid_latest.npz'))['observed'][1], gext, f'{M}_obs_uz')")
    s = rep(s, "        record(sh['residual'][0], gext, f'{M}_res_N{n}', clip=gclip)\n",
            "        record(sh['residual'][0], gext, f'{M}_res_N{n}', clip=gclip)\n"
            "        record(sh['predicted'][1], gext, f'{M}_pred_uz_N{n}', clip=gclip_z)\n"
            "        record(sh['residual'][1], gext, f'{M}_res_uz_N{n}', clip=gclip_z)\n")
    s = rep(s, "np.stack([F[n][i] for n in ORDERS])", "np.stack([F[n][i] for n in ORD4])")
    s = rep(s, "log(f\"\\n=== 14_paper_born_figs_BP110", f"log(f\"\\n=== {tag} BP130 (from 14)")
    n1clip = r'''
EXP_FORCE = -2                                       # N = 1 with the paper clip of 15_bp110_it160_N1_clip.py
for i, (p, lab) in enumerate(PAR):
    image(F[1][i], ext, f'{M}_N1_{p}_clip0p10', size, lab, clip=0.10)
EXP_FORCE = None
log("  N=1 also with clip 0.10 (x 10^-2), as 15_bp110_it160_N1_clip: BP110_N1_<p>_clip0p10")
HH = {n: json.load(open(os.path.join(D, f'order{n}', 'history.json'))) for n in ORDERS}
'''
    s = rep(s, "log('done')", n1clip + NCC + "log('done')")
    run(f'{tag}_BP130_{noise} (14_paper_born_figs_BP110.py)', s, f'log(f"\\n=== {tag} BP130', args=(f'run={noise}',))


if __name__ == '__main__':
    main('wavelet')
    plot_grad(os.path.join(HERE, '17_paper_born_figs_120_130'))
