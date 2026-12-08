"""
BP model and its observed data (src/Born_BP_model_2D.py), written to the data cache.  The inversion scripts make the
same cache when it is missing.

Run:  python 10_BP_model_data.py
"""

import os, sys, time
import numpy as np
import cupy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src')    # Elastic-2D/src
sys.path.insert(0, SRC)
import born_lsm_utils as blu
from Born_BP_model_2D import Born_BP_model_2D, bp_tag

_ARG = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[1:] if '=' in a}     # snr=<dB> t=<s>
SNR, T_REC = float(_ARG.get('snr', 20.0)), float(_ARG.get('t', 4.0))
t_start = time.perf_counter()
OUT = os.path.join(HERE, '10_BP_model_data' + bp_tag(SNR, T_REC)); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt')
blu.zip_code(OUT, [os.path.abspath(__file__), SRC])
blu.write_log(LOG, f"\n=== 10_BP_model_data  {time.strftime('%Y-%m-%d %H:%M:%S')}  snr={SNR} t={T_REC} ===")





# -- model, data, starting model --------------------------------------------------------------------------
B = Born_BP_model_2D(LOG, cache_dir=OUT, snr_db=SNR, t_rec=T_REC)
x, z, t, P = B.x_axis, B.z_axis, B.t_axis, B.PARAM
blu.plot_panels({'vp (m/s)': B.vp_t, 'vs (m/s)': B.vs_t, 'rho (kg/m$^3$)': B.rho_t}, x, z,
                os.path.join(OUT, 'model_true.png'), f'true model (perturbation x {B.pert_scale:.3f}, max 15 %)',
                cmap='turbo', symmetric=False)
blu.plot_panels({'vp0 (m/s)': B.vp0_np, 'vs0 (m/s)': B.vs0_np, 'rho0 (kg/m$^3$)': B.rho0_np}, x, z,
                os.path.join(OUT, 'model_background.png'), f'background: Gaussian smoothing sigma {B.SMOOTH_SIGMA:g} cells',
                cmap='turbo', symmetric=False)
blu.plot_panels({f'true d{n}/{n}0 (%)': B.r_true[i] * 100 for i, (n, ref, u) in enumerate(P)}, x, z,
                os.path.join(OUT, 'model_true_relative_perturbation.png'), 'true relative perturbations', cmap='gray',
                clip=[float(np.abs(B.r_true[i]).max() * 100) for i in range(3)])
ish = len(B.SX) // 2
for j, c in enumerate(('ux', 'uz')):
    blu.plot_gathers({f'{c}, clean scattered': B.d_clean[ish, j], f'{c}, noise ({SNR:g} dB)': B.noise[ish, j],
                      f'{c}, observed': B.d_clean[ish, j] + B.noise[ish, j]}, t, x,
                     os.path.join(OUT, f'data_observed_{c}.png'), f'shot {ish} (x = {B.SX[ish]*B.DX/1000:.2f} km), same clip',
                     clip=float(np.percentile(np.abs(B.d_clean[ish, j]), 99)))
r_init = cp.asnumpy(B.starting_model())
blu.plot_panels({f'd{n}/{n}0 (%), first iteration': r_init[i] * 100 for i, (n, ref, u) in enumerate(P)}, x, z,
                os.path.join(OUT, 'model_r_init.png'), 'common starting model = first linearized iteration', cmap='gray',
                clip=[float(np.abs(B.r_true[i]).max() * 100) for i in range(3)])
blu.write_log(LOG, f"Total time: {time.perf_counter() - t_start:.1f} s")
