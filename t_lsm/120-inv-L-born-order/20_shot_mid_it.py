"""
Middle-shot predicted data and residual of the L-model inversions at a chosen iteration (default 100).

Recomputes the data of the model snapshot of iteration IT (models_snapshots.npz of 10_lsm_L_born_order.py) for N = 1-6.
Output: 20_shot_mid_it/<noise>/order<N>/shot_mid_it<IT>.npz (observed, predicted, residual; ux and uz).

Run:  python 20_shot_mid_it.py            (after 10_lsm_L_born_order.py)
"""
import os
import sys
import time
import numpy as np
import cupy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src')
sys.path.insert(0, SRC)
import born_lsm_utils as blu
from Born_L_model_2D import Born_L_model_2D

_A = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
IT = int(_A.get('it', 100))
NOISES = _A.get('noise', 'wavelet,smooth5').split(',')
ORDERS = [int(o) for o in _A.get('orders', '1,2,3,4,5,6').split(',')]
OUT = os.path.join(HERE, '20_shot_mid_it')
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
RUN = _A.get('run', os.path.join(HERE, '10_lsm_L_born_order'))   # folder with <noise>/step_wolfe/order<N>/ (local run: the downloaded copy)


def middle_shot(L, r, order, j):
    """order-N data of shot j, (2, lt, nx), as Born_L_model_2D.forward_all"""
    dl, dm, dr = L.to_lame(cp.asarray(r))
    out = L.solver.born_series_forward_v1(L.model0, L.pml, L.src_of(j, L.SRC_SCALE), L.rec, dl, dm, dr, order)
    d = cp.stack([out['recordings']['ux'], out['recordings']['uz']])
    if L.DMASK is not None:
        d = d * L.DMASK[j]
    return cp.asnumpy(d)


blu.write_log(LOG, f"\n=== 20_shot_mid_it  {time.strftime('%Y-%m-%d %H:%M:%S')}  it={IT}  noise={NOISES}  orders={ORDERS} ===")
for noise in NOISES:
    t0 = time.perf_counter()
    L = Born_L_model_2D(LOG, thickness=5, snr_db=15.0, lt=2001, contrast=0.15, shift_up=5, sx_start=12, n_shots=10,
                        sx_step=25, pml_w=60, noise_type=noise, solver_log=os.path.join(OUT, f'solver_log_{noise}.txt'))
    j = len(L.SX) // 2
    obs = cp.asnumpy(L.d_obs[j])
    blu.write_log(LOG, f"{noise}: model and data rebuilt in {time.perf_counter() - t0:.1f} s; middle shot {j}")
    D = os.path.join(RUN, noise, 'step_wolfe')
    # check against the stored last iteration of N = 1
    sl = np.load(os.path.join(D, 'order1', 'shot_mid_latest.npz'))
    z = np.load(os.path.join(D, 'order1', 'models_snapshots.npz'))
    k = list(z['it']).index(int(sl['it']))
    pred = middle_shot(L, z['r'][k], 1, j)
    e = np.linalg.norm(pred - sl['predicted']) / np.linalg.norm(sl['predicted'])
    eo = np.linalg.norm(obs - sl['observed']) / np.linalg.norm(sl['observed'])
    blu.write_log(LOG, f"  check N=1 it {int(sl['it'])}: ||pred - stored|| / ||stored|| = {e:.2e}, observed {eo:.2e}")
    for n in ORDERS:
        t1 = time.perf_counter()
        z = np.load(os.path.join(D, f'order{n}', 'models_snapshots.npz'))
        k = np.where(z['it'] == IT)[0]
        if len(k) != 1:
            blu.write_log(LOG, f"  N={n}: no snapshot at iteration {IT}, skipped")
            continue
        pred = middle_shot(L, z['r'][k[0]], n, j)
        res = pred - obs
        od = os.path.join(OUT, noise, f'order{n}')
        os.makedirs(od, exist_ok=True)
        np.savez(os.path.join(od, f'shot_mid_it{IT}.npz'), it=IT, shot=j, observed=obs, predicted=pred, residual=res,
                 clean=L.d_clean[j])
        blu.write_log(LOG, f"  N={n}: it {IT}, ||res|| / ||obs|| (middle shot) {np.linalg.norm(res) / np.linalg.norm(obs):.4f}, "
                           f"{time.perf_counter() - t1:.1f} s")
blu.write_log(LOG, 'done')
