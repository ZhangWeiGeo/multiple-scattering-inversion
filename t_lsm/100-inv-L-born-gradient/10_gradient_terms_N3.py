"""
Gradient terms of the truncated Born inversion with N = 3 at the first iteration (L model).

Splits the gradient into its single- and multiple-scattering terms and saves them with the total gradient.
Setting of the paper: snr=15 pml=60 nyq=2 (same model and data as t_lsm/120-inv-L-born-order).

Output: 10_gradient_terms_N3/snr<dB>_nyq<n>_pml<w>/terms_nyq<n>.npz, log.txt.

Run:  python 10_gradient_terms_N3.py snr=15 pml=60 nyq=2
"""

import os, sys, time
import numpy as np
import cupy as cp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src')    # Elastic-2D/src
sys.path.insert(0, SRC)
import born_lsm_utils as blu
from Born_L_model_2D import Born_L_model_2D, model_tag

t_start = time.perf_counter()
_ARG = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[1:] if '=' in a}
THICK, SNR, LT = int(_ARG.get('thick', 5)), float(_ARG.get('snr', 20.0)), int(_ARG.get('lt', 2001))
PERT, UP = float(_ARG.get('pert', 0.15)), int(_ARG.get('up', 5))
SX0, NS, DSX = int(_ARG.get('sx0', 12)), int(_ARG.get('ns', 10)), int(_ARG.get('dsx', 25))
NYQS = [int(_ARG['nyq'])] if 'nyq' in _ARG else [9, 1]
PML_W = int(_ARG.get('pml', 30))                          # 2026-11-25: pml=60 = setting of tests 120/130 (paper R1)
NOISE = _ARG.get('noise', 'wavelet')                      # wavelet | smooth5
ORDER = 3
MODEL_DEFAULTS = dict(thick=5, snr=20.0, lt=2001, pert=0.15, up=5, sx0=12, ns=10, dsx=25, nyq=0, pml=30, noise='wavelet')
OUT, RUN_NAME = blu.run_dir(HERE, '10_gradient_terms_N3', _ARG, MODEL_DEFAULTS)
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
MODEL_TAG = model_tag(THICK, SNR, LT, PERT, UP, SX0, NS, DSX, PML_W, NOISE)
blu.zip_code(OUT, [os.path.abspath(__file__), SRC])
blu.write_log(LOG, f"\n=== 10_gradient_terms_N3  {time.strftime('%Y-%m-%d %H:%M:%S')}  args={sys.argv[1:]} ===\n"
                   f"run folder {RUN_NAME}; model tag {MODEL_TAG} (thickness {THICK} cells, SNR {SNR:g} dB, lt {LT}, "
                   f"C-PML {PML_W}, noise {NOISE}, contrast {PERT:g}, shift up {UP} cells, {NS} shots from cell {SX0} every {DSX}); order N = {ORDER}; "
                   f"wavefield sampling nyq = {NYQS}")

TERMS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
TERM_NAME = {(0, 0): 'U0V0 single scattering', (1, 0): 'U1V0 source side', (0, 1): 'U0V1 receiver side',
             (2, 0): 'U2V0 source side, 2 events', (1, 1): 'U1V1 source + receiver', (0, 2): 'U0V2 receiver side, 2 events'}
TERM_SHORT = {pq: f'U{pq[0]}V{pq[1]}' for pq in TERMS}





# -- model, data and starting model of test 100 (data cache and r_init made by test 100) --------------------
L = Born_L_model_2D(LOG, thickness=THICK, snr_db=SNR, lt=LT, contrast=PERT, shift_up=UP, sx_start=SX0, n_shots=NS,
                    sx_step=DSX, pml_w=PML_W, noise_type=NOISE, solver_log=os.path.join(OUT, 'solver_log.txt'))
r_init = L.starting_model()
x, z, P = L.x_axis, L.z_axis, L.PARAM
mask = cp.asnumpy(L.MASK[0])
r_true = [cp.asnumpy(a) for a in L.r_true]


def cos(a, b):
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))





# -- the six terms at r_init, for every wavefield sampling ---------------------------------------------------
RES = {}
for nyq in NYQS:
    t0 = time.perf_counter()
    pred, g, props, terms = L.gradient_all(r_init, ORDER, return_terms=True, nyquist_ns=nyq)
    cp.cuda.Device().synchronize()
    t_grad = time.perf_counter() - t0
    res = pred - L.d_obs
    g = cp.asnumpy(g)
    terms = {pq: [cp.asnumpy(a) * mask for a in v] for pq, v in terms.items()}     # taper as in the inversion
    assert sorted(terms) == sorted(TERMS), f"terms {sorted(terms)}"
    RES[nyq] = (g, terms)
    blu.write_log(LOG, f"\nnyq={nyq}: ||r||/||d_obs||={float(cp.linalg.norm(res))/L.OBS_NORM:.5f}  "
                       f"{props:.0f} propagations/shot  gradient time {t_grad:.1f} s")
    save = {}
    for i, (n, ref, u) in enumerate(P):
        tsum = sum(terms[pq][i] for pq in TERMS)
        blu.write_log(LOG, f"  {n}: ||total||={np.linalg.norm(g[i]):.4e}  check ||sum(terms)-total||/||total||="
                           f"{np.linalg.norm(tsum - g[i]) / np.linalg.norm(g[i]):.2e}  cos(-total,true)={cos(-g[i], r_true[i]):+.3f}")
        save[f'{n}_total'] = g[i]
    for pq in TERMS:
        line = f"  {TERM_NAME[pq]:<30s}"
        for i, (n, ref, u) in enumerate(P):
            t = terms[pq][i]
            line += (f"  {n}: |term|/|g|={np.linalg.norm(t)/np.linalg.norm(g[i]):.4f} "
                     f"cos(-term,true)={cos(-t, r_true[i]):+.3f} cos(term,g)={cos(t, g[i]):+.3f}")
            save[f'{n}_{TERM_SHORT[pq]}'] = t
        blu.write_log(LOG, line)
    np.savez(os.path.join(OUT, f'terms_nyq{nyq}.npz'), **save)





    # -- figures: one per parameter and group, same clip (one colour bar) and own clip -------------------------
    for i, (n, ref, u) in enumerate(P):
        clip = float(np.percentile(np.abs(terms[(0, 0)][i]), 99.5))
        for tag, pqs in (('a', TERMS[:3]), ('b', TERMS[3:])):
            panels = {f'{n}: {TERM_NAME[pq]}': -terms[pq][i] for pq in pqs}
            blu.plot_panels(panels, x, z, os.path.join(OUT, f'nyq{nyq}_{n}_terms_{tag}.png'),
                            f'N=3, first iteration, nyq={nyq}: negative gradient terms of r_{n} (same clip)', cmap='gray', clip=clip)
            blu.plot_panels(panels, x, z, os.path.join(OUT, f'nyq{nyq}_{n}_terms_{tag}_ownclip.png'),
                            f'N=3, first iteration, nyq={nyq}: negative gradient terms of r_{n} (own clip)', cmap='gray', perc=99.5)
    blu.plot_panels({f'{n}: total': -g[i] for i, (n, ref, u) in enumerate(P)}, x, z,
                    os.path.join(OUT, f'nyq{nyq}_total.png'), f'N=3, first iteration, nyq={nyq}: negative total gradient (own clip)',
                    cmap='gray', perc=99.5)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.26
    for i, (n, ref, u) in enumerate(P):
        vals = [np.linalg.norm(terms[pq][i]) / np.linalg.norm(g[i]) for pq in TERMS]
        ax.bar(np.arange(len(TERMS)) + (i - 1) * w, vals, w, label=f'$r_{{{n}}}$' if n != 'rho' else r'$r_\rho$',
               color=['0.2', '0.5', '0.8'][i], edgecolor='k')
    ax.set_yscale('log')
    ax.set_xticks(np.arange(len(TERMS)))
    ax.set_xticklabels([TERM_SHORT[pq] for pq in TERMS])
    ax.set_ylabel('||term|| / ||total gradient||')
    ax.set_title(f'N=3, first iteration, nyq={nyq}', y=1.12)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.grid(axis='y', alpha=0.3)
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'nyq{nyq}_term_norms.{e}'), dpi=150)
    plt.close(fig)





# -- nyq 9 against nyq 1 ------------------------------------------------------------------------------------
if 9 in RES and 1 in RES:
    blu.write_log(LOG, "\nnyq 9 vs nyq 1 (relative difference ||g9-g1||/||g1||, cosine):")
    (g9, t9), (g1, t1) = RES[9], RES[1]
    for name, a, b in [('total', g9, g1)] + [(TERM_SHORT[pq], t9[pq], t1[pq]) for pq in TERMS]:
        line = f"  {name:<6s}"
        for i, (n, ref, u) in enumerate(P):
            line += f"  {n}: {np.linalg.norm(a[i]-b[i])/np.linalg.norm(b[i]):.3e} cos={cos(a[i], b[i]):+.5f}"
        blu.write_log(LOG, line)
blu.write_log(LOG, f"Total time: {time.perf_counter() - t_start:.1f} s")
