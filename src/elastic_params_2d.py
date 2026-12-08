"""
elastic_params_2d.py -- Parameter container classes for 2-D isotropic elastic
(P-SV) forward modeling / FWI (displacement-stress staggered-grid FD).
2-D counterpart of Elastic-3D/src/elastic_params_3d.py.

Array convention throughout this codebase:  [nz, nx]  (C-contiguous, z first).
All spatial coordinates are in grid-point units (integer multiples of dz/dx).

Absorbing boundaries reuse PML_convolution (default) / PML_sochacki / PML_sponge
from params_2d.py unchanged.
"""

import numpy as np
import cupy  as cp


# -----------------------------------------------------------------------------
def vp_vs_rho_to_lame(vp: cp.ndarray, vs: cp.ndarray, rho: cp.ndarray):
    """
    (vp, vs, rho) -> Lame parameters:  mu = rho vs^2,  lambda = rho (vp^2 - 2 vs^2).
    """
    mu  = (rho * vs * vs).astype(cp.float32)
    lam = (rho * (vp * vp - cp.float32(2.0) * vs * vs)).astype(cp.float32)

    if bool(cp.any(mu < 0)):
        print("Warning: elastic mu contains negative values (check vs/rho).")
    if bool(cp.any(lam < 0)):
        print("Warning: elastic lambda contains negative values "
              "(vp must be > sqrt(2)*vs for lambda>=0).")
    return lam, mu


def lame_grad_to_velocity_grad(grad_lambda, grad_mu, grad_rho, vp, vs, rho):
    """
    Chain rule from the (lambda, mu, rho) gradients returned by adjoint_v1 to
    the (vp, vs, rho) parametrisation:

        lambda = rho (vp^2 - 2 vs^2),   mu = rho vs^2

        dJ/dvp          = 2 rho vp dJ/dlambda
        dJ/dvs          = 2 rho vs (dJ/dmu - 2 dJ/dlambda)
        dJ/drho|_{vp,vs} = (vp^2 - 2 vs^2) dJ/dlambda + vs^2 dJ/dmu + dJ/drho|_{lambda,mu}

    All inputs are arrays of the same shape (inner grid).  Returns
    (grad_vp, grad_vs, grad_rho_v).
    """
    grad_vp  = cp.float32(2.0) * rho * vp * grad_lambda
    grad_vs  = cp.float32(2.0) * rho * vs * (grad_mu - cp.float32(2.0) * grad_lambda)
    grad_rho_v = (vp * vp - cp.float32(2.0) * vs * vs) * grad_lambda + vs * vs * grad_mu + grad_rho
    return grad_vp, grad_vs, grad_rho_v


# -----------------------------------------------------------------------------
class ElasticModelPara2D:
    """
    Isotropic elastic model on a regular 2-D grid.

    Stores vp, vs, rho as given and converts them to (lambda, mu) used by the
    FD stress update.  Shapes must be (nz, nx).  Grid spacings dz, dx in metres.
    """

    def __init__(self,
                 vp:  cp.ndarray,
                 vs:  cp.ndarray,
                 rho: cp.ndarray,
                 dz: float, dx: float,
                 ):
        assert vp.ndim == 2, "vp must be 2-D: [nz, nx]"
        assert vp.shape == vs.shape == rho.shape, "vp, vs, rho must share the same shape"

        self.vp  = cp.ascontiguousarray(cp.asarray(vp,  dtype=cp.float32))
        self.vs  = cp.ascontiguousarray(cp.asarray(vs,  dtype=cp.float32))
        self.rho = cp.ascontiguousarray(cp.asarray(rho, dtype=cp.float32))

        self.lam, self.mu = vp_vs_rho_to_lame(self.vp, self.vs, self.rho)

        self.dz = np.float32(dz)
        self.dx = np.float32(dx)

        nz, nx = vp.shape
        self.nz = np.int32(nz)
        self.nx = np.int32(nx)

        self.dims      = [nz, nx]
        self.intervals = [dz, dx]
        self.dtype     = self.vp.dtype

    def __repr__(self):
        return f"ElasticModelPara2D(nz={self.nz}, nx={self.nx}, dz={self.dz}, dx={self.dx})"


# -----------------------------------------------------------------------------
class ElasticSrcPara2D:
    """
    Source time function, source positions, and injected field components.

      components=('txx','tzz')  -> explosive (isotropic moment tensor)
      components=('txz',)       -> shear (double-couple) source
      components=('uz',)        -> vertical point body force
      components=('ux',)        -> horizontal point body force

    Force sources are body-force densities f/(dx dz) [N/m^3 for f in N/m]
    added to rho u_tt; stress sources are moment-density terms M/(dx dz)
    added to the stress tensor.  source_func[n] acts at time t_n
    (see Wave_elastic_2D / time_dispersion.py for the sample convention).

    Parameters
    ----------
    source_func : np.ndarray or cp.ndarray, shape (lt_src, ns)
    sz_arr, sx_arr : 1-D int arrays of length ns  (inner-model grid points)
    dt, lt      : time step [s], number of time steps
    wavelet_ns  : informational wavelet delay in samples
    components  : subset of ('txx','tzz','txz','ux','uz')
    weights     : optional {component: scalar} amplitude weights (default 1)
    max_freq    : maximum frequency -> nyquist_ns for sub-sampled gradients
    """

    VALID_COMPONENTS = ('txx', 'tzz', 'txz', 'ux', 'uz')

    def __init__(self,
                 source_func,
                 sz_arr, sx_arr,
                 dt:         float,
                 lt:         int,
                 wavelet_ns: int,
                 components: tuple = ('txx', 'tzz'),
                 weights:    dict  = None,
                 max_freq:   float = 0.0,
                 ):
        for comp in components:
            assert comp in self.VALID_COMPONENTS, f"unknown source component '{comp}'"

        self.components = tuple(components)
        weights = weights or {}
        self.weights = {comp: np.float32(weights.get(comp, 1.0)) for comp in self.components}

        self.source_func = cp.ascontiguousarray(cp.asarray(source_func, dtype=cp.float32))
        self.sz_arr = np.asarray(sz_arr, dtype=np.int32)
        self.sx_arr = np.asarray(sx_arr, dtype=np.int32)
        self.dt         = np.float32(dt)
        self.lt         = np.int32(lt)
        self.wavelet_ns = np.int32(wavelet_ns)
        self.shot_num   = np.int32(len(sx_arr))
        self.max_freq   = float(max_freq)

        if max_freq == 0:
            self.nyquist_dt = float(dt)
            self.nyquist_ns = np.int32(1)
        else:
            self.nyquist_dt = 1.0 / (2.0 * max_freq)
            self.nyquist_ns = np.int32(max(1, int(self.nyquist_dt / dt)))

    def __repr__(self):
        return (f"ElasticSrcPara2D(lt={self.lt}, dt={self.dt}, shot_num={self.shot_num}, "
                f"components={self.components})")


# -----------------------------------------------------------------------------
class ElasticRecPara2D:
    """
    Receiver positions and the set of recorded field components:
      translational displacement : ux, uz
      rotation (curl u)/2        : wy = (ux_z - uz_x) / 2
      stress                     : txx, tzz, txz
      tpp                        : (lambda + 2 mu)(ux_x + uz_z) = rho vp^2 div(u)  (= -pressure in a fluid)
    Only ux / uz can be used as adjoint (FWI residual) components.

    module : np (recordings on host, default) or cp (on GPU).
    """

    TRANSLATIONAL    = ('ux', 'uz')
    ROTATIONAL       = ('wy',)
    STRESS           = ('txx', 'tzz', 'txz')
    DILATATION       = ('tpp',)                    # added 2026-10-15
    VALID_COMPONENTS = TRANSLATIONAL + ROTATIONAL + STRESS + DILATATION

    def __init__(self,
                 gz_arr, gx_arr,
                 components: tuple = ('ux', 'uz'),
                 module=np,
                 ):
        for comp in components:
            assert comp in self.VALID_COMPONENTS, f"unknown receiver component '{comp}'"

        self.components   = tuple(components)
        self.gz_arr       = np.asarray(gz_arr, dtype=np.int32)
        self.gx_arr       = np.asarray(gx_arr, dtype=np.int32)
        self.module       = module
        self.receiver_num = np.int32(len(gx_arr))

    def __repr__(self):
        return f"ElasticRecPara2D(nr={self.receiver_num}, components={self.components})"


# -----------------------------------------------------------------------------
class ElasticShotGather2D:
    """
    Multi-shot acquisition container (2-D counterpart of ElasticShotGather3D).

    Each entry: {'sz','sx': int, 'gz','gx': np.ndarray (nr,), 'data': dict or None}.
    Shared: source_func, dt, lt, wavelet_ns, max_freq, src/rec components.

        gather = ElasticShotGather2D.fixed_spread(sx_arr, sz_arr, gx, gz, source_func, dt, lt, wavelet_ns)
        for shot_id in gather:
            out = solver.forward_v1(model, pml, gather.get_src(shot_id), gather.get_rec(shot_id))
    """

    def __init__(self,
                 shots:           dict,
                 source_func,
                 dt:              float,
                 lt:              int,
                 wavelet_ns:      int,
                 src_components:  tuple = ('txx', 'tzz'),
                 src_weights:     dict  = None,
                 rec_components:  tuple = ('ux', 'uz'),
                 max_freq:        float = 0.0):
        self.shots_dict     = {int(k): dict(v) for k, v in shots.items()}
        self.source_func    = source_func
        self.dt             = float(dt)
        self.lt             = int(lt)
        self.wavelet_ns     = int(wavelet_ns)
        self.src_components = tuple(src_components)
        self.src_weights    = src_weights
        self.rec_components = tuple(rec_components)
        self.max_freq       = float(max_freq)
        self.shot_nums      = len(shots)

    def __len__(self):  return self.shot_nums
    def __repr__(self): return f"ElasticShotGather2D(shot_nums={self.shot_nums})"

    def __iter__(self):
        return iter(sorted(self.shots_dict.keys()))

    def __getitem__(self, shot_id: int) -> dict:
        return self.shots_dict[int(shot_id)]

    def get_src(self, shot_id: int) -> ElasticSrcPara2D:
        entry = self.shots_dict[int(shot_id)]
        return ElasticSrcPara2D(
            self.source_func,
            sz_arr=np.array([entry['sz']], dtype=np.int32),
            sx_arr=np.array([entry['sx']], dtype=np.int32),
            dt=self.dt, lt=self.lt, wavelet_ns=self.wavelet_ns,
            components=self.src_components, weights=self.src_weights,
            max_freq=self.max_freq,
        )

    def get_rec(self, shot_id: int, module=np) -> ElasticRecPara2D:
        entry = self.shots_dict[int(shot_id)]
        return ElasticRecPara2D(entry['gz'], entry['gx'], components=self.rec_components, module=module)

    def set_data(self, shot_id: int, data: dict):
        self.shots_dict[int(shot_id)]['data'] = data

    def get_data(self, shot_id: int):
        return self.shots_dict[int(shot_id)].get('data', None)

    @classmethod
    def fixed_spread(cls, sx_arr, sz_arr, gx, gz, source_func,
                     dt: float, lt: int, wavelet_ns: int,
                     src_components: tuple = ('txx', 'tzz'),
                     src_weights:    dict  = None,
                     rec_components: tuple = ('ux', 'uz'),
                     max_freq:       float = 0.0) -> 'ElasticShotGather2D':
        gz = np.asarray(gz, dtype=np.int32)
        gx = np.asarray(gx, dtype=np.int32)
        shots_dict = {i: {'sz': int(sz_i), 'sx': int(sx_i), 'gz': gz, 'gx': gx, 'data': None}
                      for i, (sz_i, sx_i) in enumerate(zip(np.asarray(sz_arr), np.asarray(sx_arr)))}
        return cls(shots_dict, source_func, dt, lt, wavelet_ns,
                   src_components, src_weights, rec_components, max_freq)
