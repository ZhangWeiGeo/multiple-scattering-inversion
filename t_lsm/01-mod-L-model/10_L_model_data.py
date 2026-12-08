"""
L model and its observed data (src/Born_L_model_2D.py): true model, smooth background, noisy data and the starting
model, written to the data cache.  The inversion scripts make the same cache when it is missing.

Run:  python 10_L_model_data.py
"""

import os, sys, time
import numpy as np
import cupy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src')    # Elastic-2D/src
sys.path.insert(0, SRC)
import born_lsm_utils as blu
from Born_L_model_2D import Born_L_model_2D, model_tag

t_start = time.perf_counter()
_ARG = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[1:] if '=' in a}   # thick=<cells> snr=<dB> lt=<steps>
THICK, SNR, LT = int(_ARG.get('thick', 2)), float(_ARG.get('snr', 15.0)), int(_ARG.get('lt', 1001))
OUT = os.path.join(HERE, '10_L_model_data' + model_tag(THICK, SNR, LT)); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
blu.zip_code(OUT, [os.path.abspath(__file__), SRC])
blu.write_log(LOG, f"\n=== 10_L_model_data  {time.strftime('%Y-%m-%d %H:%M:%S')} ===")





# -- model, data, starting model (cached in OUT) --------------------------------------------------------
L = Born_L_model_2D(LOG, cache_dir=OUT, thickness=THICK, snr_db=SNR, lt=LT)
r_init = L.starting_model()
x, z, t = L.x_axis, L.z_axis, L.t_axis
P = L.PARAM





# -- figures ------------------------------------------------------------------------------------------------
blu.plot_panels({f'true d{n} ({u})': L.r_true[i] * ref for i, (n, ref, u) in enumerate(P)}, x, z,
                os.path.join(OUT, 'model_true_perturbation.png'), 'true perturbations', cmap='gray')
ish = len(L.SX) // 2
for j, c in enumerate(('ux', 'uz')):
    blu.plot_gathers({f'{c}, clean scattered': L.d_clean[ish, j], f'{c}, noise (20 dB)': L.noise[ish, j],
                      f'{c}, observed': L.d_clean[ish, j] + L.noise[ish, j]}, t, x,
                     os.path.join(OUT, f'data_observed_{c}.png'), f'shot {ish} (x = {L.SX[ish]*L.DX:.0f} m), same clip',
                     clip=float(np.percentile(np.abs(L.d_clean[ish, j]), 99)))
zf = np.load(os.path.join(OUT, 'r_init.npz'))
if 'g0' in zf.files:
    blu.plot_panels({f'-gradient r_{n}': -zf['g0'][i] for i, (n, ref, u) in enumerate(P)}, x, z,
                    os.path.join(OUT, 'gradient_first_iteration.png'), 'first linearized gradient (masked)', cmap='gray')
rn = cp.asnumpy(r_init)
blu.plot_panels({f'd{n} ({u}), first iteration': rn[i] * ref for i, (n, ref, u) in enumerate(P)}, x, z,
                os.path.join(OUT, 'model_r_init.png'), 'common starting model = first linearized iteration', cmap='gray')
blu.write_log(LOG, f"Total time: {time.perf_counter() - t_start:.1f} s")
