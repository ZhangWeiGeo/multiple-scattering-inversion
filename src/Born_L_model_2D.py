"""
Born_L_model_2D.py -- the L-shaped elastic model of the JCP manuscript (Experiment I) for the truncated Born
tests in Elastic-2D/t_lsm (JCP R1, 2026-11-19): model, acquisition, observed data, common starting model, and
the order-N operators of all shots.  Shared by
    t_lsm/01-mod-L-model/10_L_model_data.py      (makes the data and the starting model, figures)
    t_lsm/20-grad-born-terms/10_gradient_terms.py
    t_lsm/30-inv-L-born-order/10_lsm_L_born_order.py
so that every test uses the same observed data and the same starting model.

Model (pyfunc/acq_info/EBorn-L-1 mode_input1.py): nz x nx = 101 x 251, dx = 20 m; background vp 3000 m/s,
vs 2000 m/s, rho 2000 kg/m3; horizontal reflector rows 88-89 (+300 m/s, +200 m/s, +200 kg/m3); vertical
bars rows 40-79 at x = 50-51 (vp), 125-126 (rho), 200-201 (vs).  thickness=T (cells) makes every perturbation
T cells thick (rows 88..87+T, columns 50.., 125.., 200..); T = 2 is the paper model, data and results of
T != 2 go to folders with the suffix _thick<T*20>m (model_tag).  snr_db (default 15) and lt (default 1001 = 2 s;
e.g. 2001 = 4 s for the late arrivals of higher orders) are parameters too (suffixes _snr<dB>dB, _t<s>s), and so
are contrast (default 0.10; _pert<%>), shift_up (model and taper moved up, default 0; _up<cells>) and sx_start (first
shot, default 0; _sx<cell>), n_shots and sx_step (default 16 shots every 15 cells; _ns<n>x<step>).  Explosive
sources (txx + tzz) at z = 0, x = sx_start + sx_step * k, k = 0..n_shots-1 (default 0, 15, ..., 225 cells); 251 receivers (ux, uz) at z = 0; Ricker 10 Hz; dt = 2 ms; lt = 1001 (default);
FD 12th order (l1b); C-PML 30 cells.

Observed data: forward_v1(true) - forward_v1(background) (two-way FD, direct wave removed), source scaled so
that max|d| = 1, plus band-limited Gaussian noise (white noise filtered by the source amplitude spectrum,
zero phase, seed 2026 in every test) at SNR = snr_db (default 15 dB).

Inversion variables: r = (r_p, r_s, r_rho) = (dvp/vp0, dvs/vs0, drho/rho0), first-order map to (dlambda,
dmu, drho) (born_lsm_utils.relative_to_lame); gradient taper MASK identical to the paper run (EBorn-L-1
grad_info1.py, grad_mask_up = [30, 35]; moved up by shift_up): 0 on rows 0-29, 0.0955 0.3455 0.6545 0.9045 on rows 30-33, 1 below.
No preconditioner (no illumination or Hessian scaling).  Relative perturbations of the true model (default contrast 0.10): 10 % for vp
(+300 m/s), vs (+200 m/s) and rho (+200 kg/m3).

Common starting model r_init: the FIRST ITERATION OF THE LINEARIZED INVERSION -- steepest descent from r = 0
with the exact step alpha0 = -<J p, r0> / <J p, J p>, p = -MASK * J^T r0, r0 = -d_obs.  Every inversion
(orders 1, 2, 3) and the gradient-term analysis start from it.

Cache (one folder, written atomically: tmp file + os.replace, so parallel jobs cannot read half files):
    observed_data.npz (d_clean, noise, src_scale), r_init.npz (r_init, alpha0).
"""

import os, time
import numpy as np
import cupy as cp

from Wave_elastic_2D   import Wave_elastic_2D
from elastic_params_2d import ElasticModelPara2D, ElasticSrcPara2D, ElasticRecPara2D
from params_2d         import PML_convolution
import born_lsm_utils as blu

_CACHE_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 't_lsm', '01-mod-L-model')
DEFAULT_CACHE_DIR = os.path.join(_CACHE_ROOT, '10_L_model_data')          # thickness 2 cells (the paper model)


def model_tag(thickness: int, snr_db: float = 15.0, lt: int = 1001, contrast: float = 0.10, shift_up: int = 0,
              sx_start: int = 0, n_shots: int = 16, sx_step: int = 15, pml_w: int = 30, noise_type: str = 'wavelet',
              bar_len: int = 40, bar_width: int = None, bar_top: int = None, nz: int = 101) -> str:
    """folder suffix of data and results: '' for the reference setting (2 cells = 40 m, 15 dB, lt 1001 = 2 s),
    else _thick<metres>m, _snr<dB>dB, _t<seconds>s for the settings that differ."""
    tag = '' if int(thickness) == 2 else f'_thick{int(thickness) * 20}m'
    tag += '' if float(snr_db) == 15.0 else f'_snr{snr_db:g}dB'
    tag += '' if int(lt) == 1001 else f'_t{(int(lt) - 1) * 0.002:g}s'
    tag += '' if abs(float(contrast) - 0.10) < 1e-9 else f'_pert{round(float(contrast) * 100):d}'
    tag += '' if int(shift_up) == 0 else f'_up{int(shift_up)}'
    tag += '' if int(sx_start) == 0 else f'_sx{int(sx_start)}'
    tag += '' if (int(n_shots), int(sx_step)) == (16, 15) else f'_ns{int(n_shots)}x{int(sx_step)}'
    tag += '' if int(pml_w) == 30 else f'_pml{int(pml_w)}'                 # 2026-11-24 tests 120/130: C-PML 60
    tag += '' if noise_type == 'wavelet' else f'_n{noise_type}'           # 2026-11-24: smooth5 = 5x5 smoothed white noise
    tag += '' if int(bar_len) == 40 else f'_bar{int(bar_len) * 20}m'      # 2026-11-26 test 126: shorter vertical bars
    tag += '' if bar_width is None or int(bar_width) == int(thickness) else f'_barw{int(bar_width) * 20}m'   # 2026-11-26: wider bars
    tag += '' if bar_top is None else f'_bartop{int(bar_top)}'           # 2026-11-26: first row of the blocks
    tag += '' if int(nz) == 101 else f'_nz{int(nz)}'                       # 2026-11-26 test 126: deeper model
    return tag


def default_cache_dir(thickness: int, snr_db: float = 15.0, lt: int = 1001, contrast: float = 0.10,
                      shift_up: int = 0, sx_start: int = 0, n_shots: int = 16, sx_step: int = 15,
                      pml_w: int = 30, noise_type: str = 'wavelet', bar_len: int = 40, bar_width: int = None, bar_top: int = None, nz: int = 101) -> str:
    return DEFAULT_CACHE_DIR + model_tag(thickness, snr_db, lt, contrast, shift_up, sx_start, n_shots, sx_step, pml_w, noise_type, bar_len, bar_width, bar_top, nz)


def l_model_arrays(thickness: int = 2, contrast: float = 0.10, shift_up: int = 0, bar_len: int = 40, bar_width: int = None, bar_top: int = None, nz: int = 101):
    """true vp, vs, rho (NZ x NX, float32) of the L model without the solver (also used by plot scripts, 2026-11-26):
    horizontal layer rows 88-U .. 87-U+T, vertical bars rows 40-U .. 39-U+bar_len (default 40 cells = 800 m) at
    columns 50.. (vp), 125.. (rho), 200.. (vs), each bar_width cells wide (default None = T, all tests before 126).
    With bar_width != thickness (symmetric positions), the blocks are CENTRED on columns 50, 125, 200
    (start = centre - bar_width // 2), so vp and vs are symmetric about the model centre (column 125) and rho is centred."""
    C = Born_L_model_2D
    T, U, c = int(thickness), int(shift_up), float(contrast)
    r0 = 88 - U
    b0 = 40 - U if bar_top is None else int(bar_top)   # bar_top: first row of the blocks (test 126: 37, lambda_P / 2 below the taper ramp)
    b1 = b0 + int(bar_len)
    W = T if bar_width is None else int(bar_width)
    centred = W != T                                  # earlier tests (bar width = thickness) keep columns 50, 125, 200
    cp_, cr_, cs_ = (50 - W // 2, 125 - W // 2, 200 - W // 2) if centred else (50, 125, 200)   # first column of the vp, rho, vs blocks
    vp, vs, rho = (np.full((int(nz), C.NX), v, np.float32) for v in (C.VP0, C.VS0, C.RHO0))
    vp[r0:r0 + T, :] = C.VP0 * (1 + c); vp[b0:b1, cp_:cp_ + W] = C.VP0 * (1 + c)
    vs[r0:r0 + T, :] = C.VS0 * (1 + c); vs[b0:b1, cs_:cs_ + W] = C.VS0 * (1 + c)
    rho[r0:r0 + T, :] = C.RHO0 * (1 + c); rho[b0:b1, cr_:cr_ + W] = C.RHO0 * (1 + c)
    return vp, vs, rho, (r0, b0, b1)


def _save_npz_atomic(path, **arrays):
    tmp = path + f'.tmp{os.getpid()}.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class Born_L_model_2D:
    NZ, NX, DX       = 101, 251, 20.0
    VP0, VS0, RHO0   = 3000.0, 2000.0, 2000.0
    PML_W, FD_ORDER  = 30, 12
    F0, DT, LT       = 10.0, 0.002, 1001
    SNR_DB           = 15.0                     # one test, 15 dB
    TAPER_ZERO, TAPER_RAMP = 30, 4             # = the paper run: grad_info1.py grad_mask_up = [30, 35]
    PARAM = [('vp', 3000.0, 'm/s'), ('vs', 2000.0, 'm/s'), ('rho', 2000.0, 'kg/m$^3$')]
    DMASK            = None                     # direct-wave data mask D (shots, 1, lt, nx), set_direct_wave_mask(); None = off
    R_INIT_NAME      = 'r_init.npz'             # cache name of the starting model ('r_init_dmask.npz' with the mask)

    def __init__(self, log_file: str, cache_dir: str = None, solver_log: str = None, thickness: int = 2,
                 snr_db: float = 15.0, lt: int = 1001, contrast: float = 0.10, shift_up: int = 0,
                 sx_start: int = 0, n_shots: int = 16, sx_step: int = 15, pml_w: int = 30, noise_type: str = 'wavelet',
                 bar_len: int = 40, bar_width: int = None, bar_top: int = None, nz: int = 101):
        """nz: grid rows (default 101).
        bar_len: length of the vertical bars in cells (default 40 = 800 m, all tests before 126; 2026-11-26).
        thickness: thickness of every perturbation in grid cells (2 = 40 m, the paper model; added 2026-11-19
        for the thick-layer test, e.g. 6 = 120 m).  The reflector starts at row 88, the bars at x = 50, 125, 200."""
        self.thickness = int(thickness)
        self.PML_W = int(pml_w)                            # 2026-11-24 (tests 120/130): C-PML width, default 30
        self.NOISE_TYPE = self._check_noise(noise_type)   # 'wavelet' (default) | 'smooth5' | 'white'
        self.SNR_DB, self.LT = float(snr_db), int(lt)      # instance values (class defaults 15 dB, 1001 = 2 s)
        self.contrast, self.shift_up = float(contrast), int(shift_up)   # 2026-11-19: e.g. 20 %, model 5 cells up
        self.bar_len = int(bar_len)
        self.bar_width = self.thickness if bar_width is None else int(bar_width)   # 2026-11-26 test 126: 2 x thickness
        self.bar_top = bar_top
        self.NZ = int(nz)                                  # instance value (class default 101)
        self.TAPER_ZERO = Born_L_model_2D.TAPER_ZERO - self.shift_up    # the taper moves up with the model
        self.sx_start = int(sx_start)       # first shot (cells); 16 shots every 15 cells; 12 -> 12..237, centred on 0..250
        self.n_shots, self.sx_step = int(n_shots), int(sx_step)   # 2026-11-19: e.g. 10 shots every 25 cells
        cache_dir = cache_dir or default_cache_dir(self.thickness, self.SNR_DB, self.LT, self.contrast, self.shift_up,
                                                   self.sx_start, self.n_shots, self.sx_step, self.PML_W, self.NOISE_TYPE,
                                                   self.bar_len, self.bar_width, self.bar_top, self.NZ)
        self.log_file, self.cache_dir = log_file, cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        NZ, NX, DX = self.NZ, self.NX, self.DX
        self.SX = self.sx_start + self.sx_step * np.arange(self.n_shots)
        self.GX = np.arange(NX)
        self.NYQ_NS = int(0.9 / (2.0 * 2.5 * self.F0 * self.DT))          # 0.9 x Nyquist of f_max = 2.5 f0 -> 9
        self.x_axis, self.z_axis = np.arange(NX) * DX, np.arange(NZ) * DX
        self.t_axis = np.arange(self.LT) * self.DT

        # true model and relative perturbations
        T, U, c = self.thickness, self.shift_up, self.contrast
        vp, vs, rho, (r0, b0, b1) = l_model_arrays(T, c, U, self.bar_len, self.bar_width, self.bar_top, self.NZ)   # reflector top row, bar rows (moved up by U cells)
        self.vp_t, self.vs_t, self.rho_t = vp, vs, rho
        self.r_true = np.stack([vp / self.VP0 - 1, vs / self.VS0 - 1, rho / self.RHO0 - 1]).astype(np.float32)

        taper = np.ones(NZ, np.float32)
        taper[:self.TAPER_ZERO] = 0
        ramp = np.arange(self.TAPER_RAMP, dtype=np.float32)
        taper[self.TAPER_ZERO:self.TAPER_ZERO + self.TAPER_RAMP] = 0.5 - 0.5 * np.cos(np.pi * (ramp + 1) / (self.TAPER_RAMP + 1))
        self.MASK = cp.asarray(np.tile(taper[None, :, None], (3, 1, NX)))

        # solver, background, acquisition
        self.model0 = ElasticModelPara2D(cp.full((NZ, NX), self.VP0, cp.float32), cp.full((NZ, NX), self.VS0, cp.float32),
                                         cp.full((NZ, NX), self.RHO0, cp.float32), DX, DX)
        self.pml = PML_convolution([NZ, NX], self.PML_W, self.PML_W, self.PML_W, self.PML_W, DX, DX, vmax=float(vp.max()) * 1.1,
                                   dt=self.DT, R=1e-5, N=2, alpha_max=float(np.pi * self.F0))
        self.solver = Wave_elastic_2D(FD_order=self.FD_ORDER, block_tuple=None,
                                      log_file=solver_log or os.path.join(os.path.dirname(log_file), 'solver_log.txt'),
                                      dims_for_block=self.pml.N_list)
        self.DELAY = int(1.2 / self.F0 / self.DT)
        self.WAVELET = blu.ricker(self.F0, self.DT, self.LT, self.DELAY, amp=1e10)
        self.rec = ElasticRecPara2D(np.zeros_like(self.GX), self.GX, components=('ux', 'uz'), module=cp)
        self.log(f"L model {NZ}x{NX} dx={DX}; perturbation thickness {T} cells = {T * DX:.0f} m, {c * 100:.0f} %, reflector rows {r0}-{r0 + T - 1}, bars rows {b0}-{b1 - 1} (shift up {U}); background vp {self.VP0} vs {self.VS0} rho {self.RHO0}; PML {self.PML_W}; "
                 f"FD {self.FD_ORDER} l1b; dt/dt_CFL(vp max {vp.max():.0f})={self.DT / self.solver.cfl_dt(float(vp.max()), [DX, DX]):.3f}\n"
                 f"Ricker {self.F0} Hz dt={self.DT} lt={self.LT}; {len(self.SX)} shots sx={self.SX.tolist()} z=0; "
                 f"{len(self.GX)} receivers z=0 (ux,uz); noise {self.SNR_DB} dB {self.NOISE_TYPE}; nyquist_ns={self.NYQ_NS}; "
                 f"taper zero {self.TAPER_ZERO} + ramp {self.TAPER_RAMP} rows\ncache: {cache_dir}")
        self._load_or_make_data()

    # -------------------------------------------------------------------------
    @staticmethod
    def _check_noise(noise_type):
        if noise_type not in ('wavelet', 'smooth5', 'white'):
            raise ValueError(f"noise_type must be wavelet, smooth5 or white, got {noise_type}")
        return noise_type

    def make_noise(self, shape):
        """seed-2026 white Gaussian noise, then
        'wavelet': filtered by the source amplitude spectrum (zero phase, the default of all earlier tests);
        'smooth5': smoothed by a 5 x 5 moving average over (time samples, receivers) of every shot and component;
        'white': the white Gaussian noise itself, i.i.d. over samples, receivers, components and shots (
                 white noise satisfies the Gaussian (C_d = sigma^2 I) assumption of the L2 misfit).
        Not scaled (the caller scales it to the SNR)."""
        rng = np.random.default_rng(2026)
        white = rng.standard_normal(shape).astype(np.float32)
        if self.NOISE_TYPE == 'white':
            return white
        if self.NOISE_TYPE == 'smooth5':
            from scipy.ndimage import uniform_filter
            return uniform_filter(white, size=(1, 1, 5, 5), mode='reflect').astype(np.float32)
        spec = np.abs(np.fft.rfft(self.WAVELET.astype(np.float64)))
        return np.fft.irfft(np.fft.rfft(white, axis=2) * (spec / spec.max())[None, None, :, None],
                            n=self.LT, axis=2).astype(np.float32)

    def log(self, msg):
        blu.write_log(self.log_file, msg)

    def _add_time(self, prefix, out):
        """accumulate the CUDA-event / CPU timings (time_dict) of one solver call: self.timing[prefix: key]."""
        t = self.__dict__.setdefault('timing', {})
        for k, v in out.get('time_dict', {}).items():
            t[f'{prefix}: {k}'] = t.get(f'{prefix}: {k}', 0.0) + float(v)
        t[f'{prefix}: TOTAL (wall)'] = t.get(f'{prefix}: TOTAL (wall)', 0.0) + float(out.get('elapsed', 0.0))
        c = self.__dict__.setdefault('timing_calls', {})
        c[prefix] = c.get(prefix, 0) + 1

    def timing_report(self, title=''):
        """text table of the accumulated timings (seconds, number of calls) since the last reset."""
        t, c = getattr(self, 'timing', {}), getattr(self, 'timing_calls', {})
        lines = [f'---- timing {title} (CUDA events per key function, summed over shots) ----']
        for k in sorted(t):
            lines.append(f'  {k:<55s} {t[k]:10.2f} s')
        lines.append('  calls: ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
        return '\n'.join(lines)

    def timing_reset(self):
        self.timing, self.timing_calls = {}, {}

    def src_of(self, i, scale):
        return ElasticSrcPara2D((self.WAVELET * scale)[:, None], [0], [int(self.SX[i])], self.DT, self.LT, self.DELAY,
                                components=('txx', 'tzz'))

    def model_error(self, r):
        r = cp.asnumpy(r) if isinstance(r, cp.ndarray) else r
        return [float(np.linalg.norm(r[i] - self.r_true[i]) / np.linalg.norm(self.r_true[i])) for i in range(3)]

    @staticmethod
    def misfit(res):
        return 0.5 * float(cp.sum(res.astype(cp.float64) ** 2))

    def to_lame(self, r):
        return blu.relative_to_lame(r[0], r[1], r[2], self.VP0, self.VS0, self.RHO0)

    # -------------------------------------------------------------------------
    def _load_or_make_data(self):
        path = os.path.join(self.cache_dir, 'observed_data.npz')
        if os.path.exists(path):
            z = np.load(path)
            d_clean, noise, self.SRC_SCALE = z['d_clean'], z['noise'], float(z['src_scale'])
            self.log(f"observed data read from {path}")
        else:
            t0 = time.perf_counter()
            model_t = ElasticModelPara2D(cp.asarray(self.vp_t), cp.asarray(self.vs_t), cp.asarray(self.rho_t), self.DX, self.DX)
            d_clean = np.zeros((len(self.SX), 2, self.LT, self.NX), np.float32)
            for i in range(len(self.SX)):
                dt_ = self.solver.forward_v1(model_t, self.pml, self.src_of(i, 1.0), self.rec, illumination_bool=False)['recordings']
                db_ = self.solver.forward_v1(self.model0, self.pml, self.src_of(i, 1.0), self.rec, illumination_bool=False)['recordings']
                for j, c in enumerate(('ux', 'uz')):
                    d_clean[i, j] = cp.asnumpy(dt_[c] - db_[c])
            self.SRC_SCALE = float(1.0 / np.abs(d_clean).max())   # data O(1); every order is linear in the source
            d_clean *= self.SRC_SCALE
            noise = self.make_noise(d_clean.shape)                 # 'wavelet', 'smooth5' (2026-11-24) or 'white' (2026-11-25)
            noise *= np.float32(np.linalg.norm(d_clean) / np.linalg.norm(noise) / 10.0 ** (self.SNR_DB / 20.0))
            _save_npz_atomic(path, d_clean=d_clean, noise=noise, src_scale=self.SRC_SCALE)
            self.log(f"observed data computed ({time.perf_counter() - t0:.1f} s), source scale {self.SRC_SCALE:.4e} -> {path}")
        self.d_clean, self.noise = d_clean, noise
        self.d_obs = cp.asarray(d_clean + noise)
        self.NOISE_NORM, self.OBS_NORM = float(np.linalg.norm(noise)), float(np.linalg.norm(d_clean + noise))
        self.log(f"||d_clean||={np.linalg.norm(d_clean):.4e}  ||noise||={self.NOISE_NORM:.4e}  "
                 f"SNR={20*np.log10(np.linalg.norm(d_clean)/self.NOISE_NORM):.2f} dB  "
                 f"noise level ||n||/||d_obs||={self.NOISE_NORM/self.OBS_NORM:.4f}")

    # -------------------------------------------------------------------------
    def set_direct_wave_mask(self, v_surf: float, t_after: float, t_taper: float):
        """direct-wave mute D as in Elastic-3D (src/data_mask.py, 2026-11-19): D (shots, 1, lt, nx), the same for ux
        and uz; zero up to t = offset / v_surf + t0 + t_after, cosine taper t_taper, t0 = wavelet peak.
        Order: FIRST the direct wave is cut, d_clean = D d_clean_raw, THEN
        the noise is added at snr_db of the CUT data: the same band-limited noise (seed 2026) rescaled so that
        ||n|| = ||D d_clean_raw|| 10^(-snr_db/20); the noise itself is NOT muted.  d_obs = D d_clean_raw + n.
        Raw copies: d_clean_raw, noise_raw.  forward_all returns D d_pred, gradient_all back-propagates
        D (D d_pred - d_obs) (gradient of 1/2 ||D d_pred - d_obs||^2); stopping rule ||r|| <= ||n||;
        the starting model is cached as r_init_dmask.npz."""
        from data_mask import direct_wave_mask
        t0 = self.DELAY * self.DT
        D = np.stack([direct_wave_mask((float(self.SX[i]) * self.DX, 0.0), self.GX * self.DX, np.zeros(len(self.GX)),
                                       self.DT, self.LT, v_surf, t0, t_after, t_taper)
                      for i in range(len(self.SX))])[:, None]                        # (shots, 1, lt, nx) float32
        self.DMASK_NP, self.DMASK = D, cp.asarray(D)
        self.DMASK_PARAM = dict(v_surf=float(v_surf), t0=float(t0), t_after=float(t_after), t_taper=float(t_taper))
        self.R_INIT_NAME = 'r_init_dmask.npz'
        self.d_clean_raw, self.noise_raw = self.d_clean, self.noise
        self.d_clean = (D * self.d_clean_raw).astype(np.float32)                      # 1. cut the direct wave
        scale = float(np.linalg.norm(self.d_clean) / np.linalg.norm(self.noise_raw) / 10.0 ** (self.SNR_DB / 20.0))
        self.noise = (self.noise_raw * np.float32(scale)).astype(np.float32)          # 2. noise at SNR of the cut data
        self.d_obs = cp.asarray(self.d_clean + self.noise)
        self.NOISE_NORM, self.OBS_NORM = float(np.linalg.norm(self.noise)), float(np.linalg.norm(self.d_clean + self.noise))
        self.log(f"direct-wave mask D (Elastic-3D data_mask): v_surf {v_surf:.0f} m/s, t0 {t0 * 1e3:.1f} ms, zero up to "
                 f"t_d + {t_after * 1e3:.0f} ms, cosine taper {t_taper * 1e3:.0f} ms; on d_clean (before the noise), d_pred "
                 f"and the residual\n"
                 f"  kept energy ||D d_clean||/||d_clean|| ux {np.linalg.norm(self.d_clean[:, 0]) / np.linalg.norm(self.d_clean_raw[:, 0]):.4f}"
                 f"  uz {np.linalg.norm(self.d_clean[:, 1]) / np.linalg.norm(self.d_clean_raw[:, 1]):.4f}\n"
                 f"  noise added AFTER the cut (same seed-2026 noise x {scale:.4f}, not muted): ||D d_clean||="
                 f"{np.linalg.norm(self.d_clean):.4e}  ||n||={self.NOISE_NORM:.4e}  "
                 f"SNR={20 * np.log10(np.linalg.norm(self.d_clean) / self.NOISE_NORM):.2f} dB  "
                 f"noise level ||n||/||d_obs||={self.NOISE_NORM / self.OBS_NORM:.4f}")

    def forward_all(self, r, order):
        """predicted data d^(order)(r) of all shots, (shots, 2, lt, nx), times the mask D when it is set;
        propagations per shot."""
        dl, dm, dr = self.to_lame(r)
        pred = cp.zeros_like(self.d_obs); props = 0
        for i in range(len(self.SX)):
            out = self.solver.born_series_forward_v1(self.model0, self.pml, self.src_of(i, self.SRC_SCALE), self.rec,
                                                     dl, dm, dr, order)
            pred[i, 0], pred[i, 1] = out['recordings']['ux'], out['recordings']['uz']
            if self.DMASK is not None:
                pred[i] *= self.DMASK[i]
            props += out['num_propagations']
            self._add_time(f'forward N={order}', out)
        return pred, props / len(self.SX)

    def gradient_all(self, r, order, residual=None, return_terms=False, nyquist_ns=None):
        """(pred, MASKED gradient w.r.t. r (3, nz, nx), propagations per shot, terms).
        residual given (order 1 only): the background-only forward stores U_0, the residual is used as given.
        terms (return_terms): {(p, q): [g_rp, g_rs, g_rrho]} UNMASKED, summed over the shots."""
        nyquist_ns = self.NYQ_NS if nyquist_ns is None else nyquist_ns
        dl, dm, dr = self.to_lame(r)
        pred = cp.zeros_like(self.d_obs) if residual is None else None
        g = cp.zeros((3, self.NZ, self.NX), cp.float32); props = 0; terms = {}
        for i in range(len(self.SX)):
            src = self.src_of(i, self.SRC_SCALE)
            if residual is None:
                out = self.solver.born_series_forward_v1(self.model0, self.pml, src, self.rec, dl, dm, dr, order,
                                                         save_fields=True, nyquist_ns=nyquist_ns)
                pred[i, 0], pred[i, 1] = out['recordings']['ux'], out['recordings']['uz']
                if self.DMASK is not None:
                    pred[i] *= self.DMASK[i]                                  # D d_pred (d_obs is already D d_obs)
                res_i = {'ux': pred[i, 0] - self.d_obs[i, 0], 'uz': pred[i, 1] - self.d_obs[i, 1]}
            else:
                assert order == 1
                out = self.solver.born_series_forward_v1(self.model0, self.pml, src, self.rec, None, None, None, 1,
                                                         save_fields=True, nyquist_ns=nyquist_ns)
                res_i = {'ux': residual[i, 0], 'uz': residual[i, 1]}
            if self.DMASK is not None:                                        # D^T on the residual before the adjoint
                res_i = {'ux': res_i['ux'] * self.DMASK[i, 0], 'uz': res_i['uz'] * self.DMASK[i, 0]}
            adj = self.solver.born_series_adjoint_v1(self.model0, self.pml, src, self.rec, dl, dm, dr, order, res_i,
                                                     out['fields'], return_terms=return_terms)
            props += out['num_propagations'] + adj['num_propagations']
            self._add_time(f'forward+save N={order}', out); self._add_time(f'adjoint N={order}', adj)
            gp = blu.lame_grad_to_relative(adj['grad_lambda'], adj['grad_mu'], adj['grad_rho'], self.VP0, self.VS0, self.RHO0)
            for j in range(3):
                g[j] += gp[j]
            if return_terms:
                for pq, (gl, gm, gr) in adj['terms'].items():
                    t = blu.lame_grad_to_relative(gl, gm, gr, self.VP0, self.VS0, self.RHO0)
                    terms.setdefault(pq, [cp.zeros((self.NZ, self.NX), cp.float32) for _ in range(3)])
                    for j in range(3):
                        terms[pq][j] += t[j]
        return pred, g * self.MASK, props / len(self.SX), terms

    # -------------------------------------------------------------------------
    def initial_hessian_p(self, sigma_cells: float = None, pct_low: float = 5.0, pct_high: float = 99.5):
        """diagonal initial HESSIAN H0 (nz, nx) for L-BFGS (2026-11-19, tests 62 / 82; L-BFGS DIVIDES by it):
        I = sum_shots sum_t P^2 of the BACKGROUND wavefield, P = d ux/dx + d uz/dz (forward_v1 illumination_type='p2',
        one forward per shot, cached as illum_p.npz), Gaussian smoothing (sigma_cells; default half the shortest P
        wavelength, min(vp0) / f0 / 2 / dx), then a SAFE stabilization without a fixed epsilon: I_s is clipped to the
        [pct_low, pct_high] percentiles of I_s inside the inversion region (gradient taper = 1), so the source hot spots
        (above pct_high) and the weakest areas (below pct_low) cannot set the dynamic range;
        H0 = D = clip(I_s, I_lo, I_hi), the one denominator of the preconditioner ("H0 is the Hessian,
        it equals the denominator"); the scale is set by gamma of L-BFGS.
        Returns (H0 = D cp float32 (nz, nx), info dict with I, I_s, H0 numpy arrays and the numbers)."""
        from scipy.ndimage import gaussian_filter
        path = os.path.join(self.cache_dir, 'illum_p.npz')
        if os.path.exists(path):
            illum = np.load(path)['illum']
            self.log(f"P-wave illumination read from {path}")
        else:
            t0 = time.perf_counter()
            illum = np.zeros((self.NZ, self.NX), np.float32)
            for i in range(len(self.SX)):
                out = self.solver.forward_v1(self.model0, self.pml, self.src_of(i, self.SRC_SCALE), None,
                                             illumination_bool=True, illumination_type='p2')
                illum += cp.asnumpy(out['illumination_arr'])
            _save_npz_atomic(path, illum=illum)
            self.log(f"P-wave illumination sum_shots sum_t (dux/dx + duz/dz)^2 of the background computed "
                     f"({time.perf_counter() - t0:.1f} s, {len(self.SX)} forward) -> {path}")
        vp0 = cp.asnumpy(self.VP0) if isinstance(self.VP0, cp.ndarray) else np.asarray(self.VP0)
        if sigma_cells is None:
            sigma_cells = float(np.min(vp0)) / self.F0 / 2.0 / self.DX
        illum_s = gaussian_filter(illum, sigma_cells).astype(np.float32)
        region = cp.asnumpy(self.MASK[0]) > 0.999
        lo, hi = (float(v) for v in np.percentile(illum_s[region], [pct_low, pct_high]))
        h0 = np.clip(illum_s, lo, hi).astype(np.float32)                  # H0 = D: Hessian diagonal, the one denominator
        self.log(f"initial Hessian H0 = D = clip(smooth(I_p), I_lo, I_hi) (L-BFGS divides by H0): sigma {sigma_cells:.2f} cells, percentiles "
                 f"{pct_low}/{pct_high} of the inversion region -> I_lo {lo:.4e}, I_hi {hi:.4e}, H0 range "
                 f"{h0.min():.4f}-{h0.max():.4f} (dynamic range {hi / lo:.1f}); raw I range {illum.min():.3e}-{illum.max():.3e}")
        return cp.asarray(h0), dict(illum=illum, illum_s=illum_s, h0=h0, sigma_cells=sigma_cells, lo=lo, hi=hi,
                                    pct_low=pct_low, pct_high=pct_high)

    def starting_model(self):
        """r_init = first iteration of the linearized inversion (steepest descent from 0, exact step); cached."""
        path = os.path.join(self.cache_dir, self.R_INIT_NAME)          # r_init_dmask.npz with the mask D
        if os.path.exists(path):
            z = np.load(path)
            r_init = cp.asarray(z['r_init'])
            self.log(f"r_init read from {path} (alpha0={float(z['alpha0']):.4e}, errors vp/vs/rho="
                     f"{[round(e, 4) for e in self.model_error(r_init)]})")
            return r_init
        t0 = time.perf_counter()
        r0 = cp.zeros((3, self.NZ, self.NX), cp.float32)
        _, g0, _, _ = self.gradient_all(r0, 1, residual=-self.d_obs)
        p0 = -g0
        Jp, _ = self.forward_all(p0, 1)
        alpha0 = -float(cp.vdot(Jp, -self.d_obs)) / float(cp.vdot(Jp, Jp))
        r_init = (alpha0 * p0).astype(cp.float32)
        res1 = alpha0 * Jp - self.d_obs
        _save_npz_atomic(path, r_init=cp.asnumpy(r_init), alpha0=alpha0, g0=cp.asnumpy(g0),
                         rel_res=float(cp.linalg.norm(res1)) / self.OBS_NORM)
        self.log(f"r_init (first linearized iteration): alpha0={alpha0:.4e}  ||r||/||d||="
                 f"{float(cp.linalg.norm(res1)) / self.OBS_NORM:.5f}  errors vp/vs/rho="
                 f"{[round(e, 4) for e in self.model_error(r_init)]}  ({time.perf_counter() - t0:.1f} s) -> {path}")
        return r_init
