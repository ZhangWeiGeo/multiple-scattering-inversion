"""
Born_BP_model_2D.py -- BP 1997 model for the truncated Born tests in t_lsm (laterally compressed by 1.5, 10 shots,
smooth background, perturbations scaled to at most 15 %).
Subclass of Born_L_model_2D: the data, starting model, forward / gradient of all shots and the cache logic are
inherited; only the model and the acquisition differ.

Model
-----
  vp   : models/bp-1997-751-161.bin (751 x 161, dx 20 m), 10 rows edge-padded on
         top (as the paper, EBorn-bp-1997-751-161 mode_input1.py), then RESAMPLED laterally 751 -> 501 columns
         (1.5 x narrower, linear interpolation), dx = dz = 20 m kept -> nz x nx = 171 x 501.
  bottom_up = n (default 0): the bottom layer (5000 m/s, rows 165-170 after the padding) starts n cells higher.
  vs   : vp / 1.5;   rho : 310 vp^0.25 (paper).
  background (vp0, vs0, rho0) : Gaussian smoothing sigma = smooth_sigma cells (default 4 = paper, smooth_simga_list[0];
         suffix _sig<sigma> otherwise).
  true model : v0 (1 + c r) with r = v / v0 - 1 of the BP model and ONE factor c for vp, vs, rho such that
         max |dvp / vp0| = max_pert (default 15 %; smoothing alone cannot reach 15 %: sigma 4 gives 38 %, more smoothing more).
         max_pert = 0 (true model not changed): NO scaling, c = 1, the true model IS the BP model
         (vp, vs = vp / 1.5, rho = 310 vp^0.25); the perturbations are set only by the smoothing (suffix _orig).
  smooth_sigma_rho (2026-11-24, test 112): own Gaussian sigma for rho0 (default None = smooth_sigma; suffix _sigrho<s>);
         vp0 and vs0 keep smooth_sigma.  Test 112: sigma 6 (vp, vs: max 41.7 %), rho 12 (max 11.2 %).
Acquisition: 10 explosive sources at z = 0, evenly spaced; 501 receivers (ux, uz) at z = 0; Ricker 10 Hz;
  dt = 0.8 dt_CFL rounded down to 0.1 ms; record 4 s by default; FD 12 (l1b); C-PML 30.
Gradient taper = the paper BP run (set_accuracte_length = 13, 16): rows 0-12 zero, cosine ramp on rows 13-15.
Inversion variables r = (dvp / vp0, dvs / vs0, drho / rho0) with a HETEROGENEOUS background (arrays).
Cache: t_lsm/01-mod-BP-model/10_BP_model_data[_snr<dB>dB][_t<s>s].
"""

import os
import numpy as np
import cupy as cp
from scipy.ndimage import gaussian_filter, zoom

from Wave_elastic_2D   import Wave_elastic_2D
from elastic_params_2d import ElasticModelPara2D, ElasticRecPara2D
from params_2d         import PML_convolution
import born_lsm_utils as blu
from Born_L_model_2D   import Born_L_model_2D

BP_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'bp-1997-751-161.bin')   # repository models/
_CACHE_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 't_lsm', '01-mod-BP-model')


def bp_tag(snr_db: float = 20.0, t_rec: float = 4.0, max_pert: float = 0.15, bottom_up: int = 0,
           smooth_sigma: float = 4.0, smooth_sigma_rho: float = None, pml_w: int = 30, noise_type: str = 'wavelet') -> str:
    """folder suffix: '' for 20 dB, 4 s, 15 %, bottom layer in place, else _snr<dB>dB / _t<s>s / _pert<%> (_orig for
    max_pert = 0, unscaled BP model) / _bot<cells> / _sig<sigma> / _sigrho<sigma>."""
    mp = float(max_pert)
    return (('' if float(snr_db) == 20.0 else f'_snr{snr_db:g}dB') + ('' if float(t_rec) == 4.0 else f'_t{t_rec:g}s')
            + ('_orig' if mp <= 0 else ('' if abs(mp - 0.15) < 1e-9 else f'_pert{round(mp * 100):d}'))
            + ('' if int(bottom_up) == 0 else f'_bot{int(bottom_up)}')
            + ('' if float(smooth_sigma) == 4.0 else f'_sig{smooth_sigma:g}')
            + ('' if smooth_sigma_rho is None or float(smooth_sigma_rho) == float(smooth_sigma) else f'_sigrho{smooth_sigma_rho:g}')
            + ('' if int(pml_w) == 30 else f'_pml{int(pml_w)}')                      # 2026-11-24 tests 120/130
            + ('' if noise_type == 'wavelet' else f'_n{noise_type}'))


class Born_BP_model_2D(Born_L_model_2D):
    DX, PML_W, FD_ORDER, F0 = 20.0, 30, 12, 10.0
    TAPER_ZERO, TAPER_RAMP = 13, 3
    SMOOTH_SIGMA, MAX_PERT, N_SHOTS, SHRINK = 4.0, 0.15, 10, 1.5

    def __init__(self, log_file: str, cache_dir: str = None, solver_log: str = None,
                 snr_db: float = 20.0, t_rec: float = 4.0, max_pert: float = 0.15,
                 bottom_up: int = 0, smooth_sigma: float = 4.0, smooth_sigma_rho: float = None,
                 pml_w: int = 30, noise_type: str = 'wavelet'):
        self.SNR_DB = float(snr_db)
        self.PML_W = int(pml_w)                                  # 2026-11-24 (test 130): C-PML width, default 30
        self.NOISE_TYPE = self._check_noise(noise_type)         # 'wavelet' (default) | 'smooth5' | 'white'
        self.SMOOTH_SIGMA = float(smooth_sigma)                  # background smoothing (cells), default 4 (paper)
        self.SMOOTH_SIGMA_RHO = float(smooth_sigma) if smooth_sigma_rho is None else float(smooth_sigma_rho)   # 2026-11-24
        self.MAX_PERT = float(max_pert)                          # instance value (2026-11-19: e.g. 20 %); 0 = unscaled BP model
        self.log_file = log_file
        self.cache_dir = cache_dir or os.path.join(_CACHE_ROOT, '10_BP_model_data' + bp_tag(snr_db, t_rec, max_pert, bottom_up,
                                                                                               smooth_sigma, smooth_sigma_rho,
                                                                                               self.PML_W, self.NOISE_TYPE))
        os.makedirs(self.cache_dir, exist_ok=True)

        # -- model ---------------------------------------------------------------------------------
        vp = np.fromfile(BP_FILE, np.float32).reshape(751, 161).T
        vp = np.pad(vp, ((10, 0), (0, 0)), mode='edge')
        vp = zoom(vp, (1.0, 501.0 / 751.0), order=1).astype(np.float32)
        self.bottom_up = int(bottom_up)       # 2026-11-19: bottom layer (5000 m/s, rows 165-170) moved up by this many cells
        if self.bottom_up > 0:
            for ix in range(vp.shape[1]):
                col = vp[:, ix]
                top = len(col) - 1
                while top > 0 and col[top - 1] == col[-1]:
                    top -= 1                  # first row of the bottom layer in this column
                col[max(0, top - self.bottom_up):top] = col[-1]
        vs, rho = (vp / 1.5).astype(np.float32), (310.0 * vp ** 0.25).astype(np.float32)
        vp0, vs0 = (gaussian_filter(a, self.SMOOTH_SIGMA).astype(np.float32) for a in (vp, vs))
        rho0 = gaussian_filter(rho, self.SMOOTH_SIGMA_RHO).astype(np.float32)
        r_bp = np.stack([vp / vp0 - 1, vs / vs0 - 1, rho / rho0 - 1]).astype(np.float32)
        self.pert_scale = 1.0 if self.MAX_PERT <= 0 else float(self.MAX_PERT / np.abs(r_bp[0]).max())   # 0: unscaled
        self.r_true = (self.pert_scale * r_bp).astype(np.float32)
        self.vp_t, self.vs_t, self.rho_t = (v0 * (1 + r) for v0, r in zip((vp0, vs0, rho0), self.r_true))
        self.vp0_np, self.vs0_np, self.rho0_np = vp0, vs0, rho0
        self.VP0, self.VS0, self.RHO0 = cp.asarray(vp0), cp.asarray(vs0), cp.asarray(rho0)   # arrays (heterogeneous)
        self.PARAM = [('vp', vp0, 'm/s'), ('vs', vs0, 'm/s'), ('rho', rho0, 'kg/m$^3$')]
        self.thickness = 0
        NZ, NX, DX = vp.shape[0], vp.shape[1], self.DX
        self.NZ, self.NX = NZ, NX

        # -- taper ---------------------------------------------------------------------------------
        taper = np.ones(NZ, np.float32)
        taper[:self.TAPER_ZERO] = 0
        ramp = np.arange(self.TAPER_RAMP, dtype=np.float32)
        taper[self.TAPER_ZERO:self.TAPER_ZERO + self.TAPER_RAMP] = 0.5 - 0.5 * np.cos(np.pi * (ramp + 1) / (self.TAPER_RAMP + 1))
        self.MASK = cp.asarray(np.tile(taper[None, :, None], (3, 1, NX)))

        # -- solver, acquisition -------------------------------------------------------------------
        vmax = float(max(self.vp_t.max(), vp0.max()))
        pml_tmp = PML_convolution([NZ, NX], self.PML_W, self.PML_W, self.PML_W, self.PML_W, DX, DX, vmax=1.1 * vmax,
                                  dt=1e-3, R=1e-5, N=2, alpha_max=float(np.pi * self.F0))
        self.solver = Wave_elastic_2D(FD_order=self.FD_ORDER, block_tuple=None,
                                      log_file=solver_log or os.path.join(os.path.dirname(log_file), 'solver_log.txt'),
                                      dims_for_block=pml_tmp.N_list)
        self.DT = float(np.floor(0.8 * self.solver.cfl_dt(vmax, [DX, DX]) * 1e4) / 1e4)
        self.LT = int(round(t_rec / self.DT)) + 1
        self.pml = PML_convolution([NZ, NX], self.PML_W, self.PML_W, self.PML_W, self.PML_W, DX, DX, vmax=1.1 * vmax,
                                   dt=self.DT, R=1e-5, N=2, alpha_max=float(np.pi * self.F0))
        self.model0 = ElasticModelPara2D(self.VP0, self.VS0, self.RHO0, DX, DX)
        self.SX = np.round(np.linspace(25, NX - 26, self.N_SHOTS)).astype(int)
        self.GX = np.arange(NX)
        self.NYQ_NS = max(1, int(0.9 / (2.0 * 2.5 * self.F0 * self.DT)))
        self.x_axis, self.z_axis = np.arange(NX) * DX, np.arange(NZ) * DX
        self.t_axis = np.arange(self.LT) * self.DT
        self.DELAY = int(1.2 / self.F0 / self.DT)
        self.WAVELET = blu.ricker(self.F0, self.DT, self.LT, self.DELAY, amp=1e10)
        self.rec = ElasticRecPara2D(np.zeros_like(self.GX), self.GX, components=('ux', 'uz'), module=cp)
        e = [float(np.abs(self.r_true[i]).max()) for i in range(3)]
        self.log(f"BP model {NZ}x{NX} dx={DX} (751 -> 501 columns, 10 rows padded, bottom layer up {self.bottom_up} cells); background Gaussian sigma "
                 f"{self.SMOOTH_SIGMA} (vp, vs), {self.SMOOTH_SIGMA_RHO} (rho); perturbation scale {self.pert_scale:.4f} -> max |r| vp {e[0]:.3f} vs {e[1]:.3f} "
                 f"rho {e[2]:.3f}; vp {self.vp_t.min():.0f}-{self.vp_t.max():.0f} m/s\n"
                 f"Ricker {self.F0} Hz dt={self.DT*1e3:.2f} ms (0.8 CFL, vmax {vmax:.0f}) lt={self.LT} ({t_rec} s); "
                 f"{len(self.SX)} shots sx={self.SX.tolist()} z=0; {NX} receivers z=0 (ux,uz); noise {self.SNR_DB} dB {self.NOISE_TYPE}; PML {self.PML_W}; "
                 f"nyquist_ns={self.NYQ_NS}; taper zero {self.TAPER_ZERO} + ramp {self.TAPER_RAMP} rows\ncache: {self.cache_dir}")
        self._load_or_make_data()
