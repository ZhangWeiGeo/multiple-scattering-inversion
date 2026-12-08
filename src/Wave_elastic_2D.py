"""
Wave_elastic_2D.py -- 2-D isotropic elastic (P-SV) forward modeling and FWI
                       gradient (displacement-stress, staggered-grid FD,
                       2nd-order leapfrog in time).  2-D counterpart of
                       Elastic-3D/src/Wave_elastic_3D.py.

Governing equations (x horizontal, z depth, array layout [nz, nx])
------------------------------------------------------------------
    rho u_tt  = d(txx)/dx + d(txz)/dz + fx
    rho w_tt  = d(txz)/dx + d(tzz)/dz + fz                 (u = ux, w = uz)
    txx = (lambda+2mu) ux_x + lambda uz_z
    tzz = (lambda+2mu) uz_z + lambda ux_x
    txz = mu (ux_z + uz_x)
    lambda = rho (vp^2 - 2 vs^2),  mu = rho vs^2

Staggering (same pairing as the 3-D solver, 'fw' = *_forw -> i+1/2, 'bw' = *_back -> i-1/2):
    step2 (strain)  ux_x = Dx_bw ux   uz_z = Dz_bw uz   ux_z = Dz_fw ux   uz_x = Dx_fw uz
    step1 (div tau) txx_x = Dx_fw txx tzz_z = Dz_fw tzz txz_x = Dx_bw txz txz_z = Dz_bw txz
Since D_fw^T = -D_bw, the stress divergence is exactly -G^T C G u with G the
strain operator of step2: the discrete stiffness K = G^T C G is symmetric and
the scheme below is self-adjoint.

Time stepping (one call of _advance_one_step, step n):
    [stress source]   tau(q^n) += m(t_n) / (dx dz)                (moment density)
    step1 + leapfrog  q^{n+1} = 2 q^n - q^{n-1} + dt^2/rho div tau
    [force source]    q^{n+1} += dt^2/rho * f(t_n) / (dx dz)       (body-force density)
    step2             tau(q^{n+1}) = C G q^{n+1}
i.e.   rho (q^{n+1} - 2 q^n + q^{n-1}) / dt^2 = -K q^n + f(t_n)
so q^n = u(t_n), and recordings[n] = q^{n+1} = u(t_{n+1})  (time_dispersion.FD_RECORD_SHIFT = 1).

Absorbing boundaries (selected by pml_obj.pml_type)
---------------------------------------------------
  PML_convolution (default everywhere) -- unsplit C-PML (Komatitsch & Martin 2007)
      on every staggered first derivative: psi = b psi + a dF, d~F = (1/kappa) dF + psi
      for the 4 stress derivatives of step1 and the 4 displacement derivatives of
      step2 (profiles at the staggered positions i +- 1/2, laid over the active PML
      width).  psi lives only in the PML slabs of its own direction.
  PML_sochacki -- Sochacki damped leapfrog on ux, uz.
  PML_sponge   -- plain leapfrog followed by a taper multiply.

FWI gradient (adjoint_v1) -- exact discrete adjoint
----------------------------------------------------
Misfit J = 1/2 sum_n sum_rec |R q^{n+1} - d_obs[n]|^2.  The Lagrange multiplier
satisfies the SAME recursion backwards in time (w = -lambda):
    w_k = 2 w_{k+1} - w_{k+2} - dt^2/rho K w_{k+1} + dt^2/rho R^T residual[k-1]
which is _advance_one_step with the residual injected like a force source
(amplitude dt^2/rho, no 1/(dx dz)).  With q^n the forward field and w_{n+1} the
adjoint field at level n+1 (per cell, summed over time):
    dJ/drho    = - sum_n ( ux_tt^n wx_{n+1} + uz_tt^n wz_{n+1} )
    dJ/dlambda = - sum_n div(q^n) div(w_{n+1})
    dJ/dmu     = - sum_n [ 2 ux_x wx_x + 2 uz_z wz_z + (ux_z+uz_x)(wx_z+wz_x) ]
These are the exact gradients of the discrete J w.r.t. the per-cell (lambda, mu,
rho) values (interior; the C-PML region is treated with the forward operator).
lame_grad_to_velocity_grad (elastic_params_2d.py) converts them to (vp, vs, rho).

Checkpointing: only (ux1, ux2, uz1, uz2) (+ the C-PML psi slabs) are stored;
tau is rebuilt from ux2, uz2 with the stored psi when a segment is resumed.
"""

import sys, os, time
import numpy as np
import cupy  as cp
import cupyx

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from FD_operators import (build_fd_dx_2D_forw, build_fd_dz_2D_forw,
                          build_fd_dx_2D_back, build_fd_dz_2D_back)
from FD_coefficients_stagger import design_stagger_coefficients, design_summary, dt_cfl_stagger
from common import (
    FD_first_derivative_coeff_stagger,
    candidate_block_func,
    dt_CFL_elastic,
    cal_grid_reverse,
    load_FD2d_kernels,
    acoustic_Sochacki,           # generic Sochacki leapfrog: p3 = f(r1,att_dt,p1,p2,coef,rhs,dt2)
    acoustic_cpml_leapfrog,      # generic plain leapfrog:    p3 = 2p2-p1+dt2*coef*rhs
    cpml_stretch_derivative,
    cpml_apply_derivative,
    save_oneslice,
    load_oneslice,
    cuda_record_time_dict,
    cpu_record_time_dict,
)
from elastic_params_2d import ElasticModelPara2D, ElasticSrcPara2D, ElasticRecPara2D

_DERIV_KEYS  = ('ux_x', 'ux_z', 'uz_x', 'uz_z')
_STRESS_KEYS = ('txx', 'tzz', 'txz')
# C-PML: (axis, staggering) of every stretched first derivative
_CPML_STEP1_KEYS = {'txx_x': ('x', 'fw'), 'tzz_z': ('z', 'fw'),
                    'txz_x': ('x', 'bw'), 'txz_z': ('z', 'bw')}
_CPML_STEP2_KEYS = {'ux_x': ('x', 'bw'), 'ux_z': ('z', 'fw'),
                    'uz_x': ('x', 'fw'), 'uz_z': ('z', 'bw')}
_STATE_KEYS = (('ux1', 'ux2', 'ux3', 'uz1', 'uz2', 'uz3') + _STRESS_KEYS
               + tuple(_CPML_STEP1_KEYS) + ('rhs_x', 'rhs_z') + _DERIV_KEYS)
_CHECKPOINT_KEYS = ('ux1', 'ux2', 'uz1', 'uz2')

# Hooke's law (isotropic, P-SV)
_hooke_2d = cp.ElementwiseKernel(
    'float32 l2m, float32 lam, float32 mu, float32 ux_x, float32 uz_z, float32 ux_z, float32 uz_x',
    'float32 txx, float32 tzz, float32 txz',
    '''
    txx = l2m * ux_x + lam * uz_z;
    tzz = l2m * uz_z + lam * ux_x;
    txz = mu * (ux_z + uz_x);
    ''',
    'elastic2d_hooke')

# gradient integrands, accumulated directly on the inner-region views
_grad_accumulate_2d = cp.ElementwiseKernel(
    'float32 fux_x, float32 fuz_z, float32 fux_z, float32 fuz_x, '
    'float32 aux_x, float32 auz_z, float32 aux_z, float32 auz_x, '
    'float32 fux_tt, float32 fuz_tt, float32 aux, float32 auz',
    'float32 g_lam, float32 g_mu, float32 g_rho',
    '''
    g_lam += (fux_x + fuz_z) * (aux_x + auz_z);
    g_mu  += 2.0f * (fux_x * aux_x + fuz_z * auz_z) + (fux_z + fuz_x) * (aux_z + auz_x);
    g_rho += fux_tt * aux + fuz_tt * auz;
    ''',
    'elastic2d_grad_accumulate')


# -- truncated Born series (born_series_*_v1, added 2026-11-19) ---------------------------
# Born secondary stress of order k from the strain of order k-1:  tau_k += dC G q_{k-1}
# (dl2m = dlambda + 2 dmu); step1 turns it into -dt^2/rho0 dK q_{k-1}, dK = G^T dC G.
_born_stress_add_2d = cp.ElementwiseKernel(
    'float32 dl2m, float32 dlam, float32 dmu, float32 ux_x, float32 uz_z, float32 ux_z, float32 uz_x',
    'float32 txx, float32 tzz, float32 txz',
    '''
    txx += dl2m * ux_x + dlam * uz_z;
    tzz += dl2m * uz_z + dlam * ux_x;
    txz += dmu * (ux_z + uz_x);
    ''',
    'elastic2d_born_stress_add')

# Born density term of order k:  q_k^{n+1} += -(drho/rho0) (q_{k-1}^{n+1} - 2 q_{k-1}^n + q_{k-1}^{n-1})
_born_rho_add_2d = cp.ElementwiseKernel(
    'float32 coef, float32 u3, float32 u2, float32 u1',
    'float32 s3',
    's3 += coef * (u3 - 2.0f * u2 + u1);',
    'elastic2d_born_rho_add')

# acceleration (q^{n+1} - 2 q^n + q^{n-1}) / dt^2 of a stored forward field
_accel_2d = cp.ElementwiseKernel(
    'float32 u3, float32 u2, float32 u1, float32 r_dt2',
    'float32 a',
    'a = (u3 - 2.0f * u2 + u1) * r_dt2;',
    'elastic2d_accel')

# one gradient term <L_m U_p, V_q>: stored forward strains / accelerations of U_p (exx, ezz,
# exz = ux_z + uz_x, ax, az) with the adjoint field V_q (its strains and displacement)
_grad_born_term_2d = cp.ElementwiseKernel(
    'float32 fexx, float32 fezz, float32 fexz, float32 fax, float32 faz, '
    'float32 aux_x, float32 auz_z, float32 aux_z, float32 auz_x, float32 aux, float32 auz',
    'float32 g_lam, float32 g_mu, float32 g_rho',
    '''
    g_lam += (fexx + fezz) * (aux_x + auz_z);
    g_mu  += 2.0f * (fexx * aux_x + fezz * auz_z) + fexz * (aux_z + auz_x);
    g_rho += fax * aux + faz * auz;
    ''',
    'elastic2d_grad_born_term')

_BORN_FIELD_KEYS = ('exx', 'ezz', 'exz', 'ax', 'az')


# -----------------------------------------------------------------------------
class Wave_elastic_2D:
    """
    2-D isotropic elastic forward-modeling / FWI-gradient solver.

    Parameters
    ----------
    FD_order        : spatial FD order of the staggered first derivatives (even).
    block_tuple     : CUDA block (bx, bz); None -> auto-tune over dims_for_block.
    block_size_list : total-thread targets for the auto-tune candidates.
    log_file        : plain-text run log (append mode).
    dims_for_block  : padded grid [nnz, nnx], required when block_tuple=None.
    fd_coeff_method : coefficients of the staggered first derivatives
                      (FD_coefficients_stagger.design_stagger_coefficients, case-insensitive):
                      'l1b' (default, L1-optimized, readme.tex "Default settings"), 'taylor' (scaled
        binomial window), 'ls', 'remez', 'maxnorm'.
    fd_tol          : error limitation epsilon of the optimized designs (default 1e-4).
    fd_k_max        : band [0, fd_k_max] (normalized wavenumber, rad) instead of epsilon.
    After construction: self.fd_design (coefficients, band, beta) and
    self.cfl_dt(vmax, d_list) = 2 / (sqrt(beta) d vmax) (fwi_wz.tex eq. st:combined).
    """

    def __init__(self,
                 FD_order:        int   = 12,
                 block_tuple:     tuple = None,
                 block_size_list: list  = [256, 512],
                 log_file:        str   = "Elastic2D_log.txt",
                 dims_for_block:  list  = None,
                 fd_coeff_method: str   = 'l1b',
                 fd_tol:          float = 1e-4,
                 fd_k_max:        float = None,
                 ):
        self.FD_order          = np.int32(FD_order)
        self.fd_stencil_radius = np.int32(FD_order // 2)
        self.fd_design = design_stagger_coefficients(FD_order, fd_coeff_method, tol=fd_tol, k_max=fd_k_max)
        self.fd_coeff_first_stagger_d = cp.asarray(self.fd_design['coeff_arr'], dtype=cp.float32)
        self.log_file = log_file
        self.fd_2d_kernel_dict = load_FD2d_kernels(log_file)
        self.candidate_block_list = candidate_block_func(block_size_list)
        self.pml_type_names_set = ('soch', 'spon', 'cpml', 'conv')

        if block_tuple is None:
            if dims_for_block is None:
                raise ValueError("block_tuple=None requires dims_for_block to be passed for auto-tune")
            self._auto_optimize_block(list(dims_for_block))
        else:
            self.block_tuple = tuple(block_tuple)

        self._log(f"\nElastic2D init: FD_order={int(FD_order)}  radius={int(self.fd_stencil_radius)}  "
                  f"block_tuple={self.block_tuple}\n"
                  f"  staggered stencil: {design_summary(self.fd_design)}\n")

    def cfl_dt(self, vmax: float, d_list) -> float:
        """largest stable leapfrog time step 2 / (sqrt(beta) d vmax) of this stencil (eq. st:combined)."""
        return dt_cfl_stagger(self.fd_design, vmax, d_list)

    # -------------------------------------------------------------------------
    def _log(self, msg: str):
        with open(self.log_file, 'a') as f:
            f.write(msg)
        print(msg, end='')

    def _log_run_info(self, func_name: str, src_obj, rec_obj, pml_obj):
        def _arr2str(arr):
            arr = np.asarray(arr).ravel()
            return '[' + ', '.join(str(v) for v in arr[:2]) + (', ...' if len(arr) > 2 else '') + ']'
        nnz, nnx = pml_obj.N_list
        lines = [f"\n--- {func_name}() ---\n",
                 f"  block         = {self.block_tuple}\n",
                 f"  FD_order      = {int(self.FD_order)}\n",
                 f"  pml_type      = {pml_obj.pml_type}  widths(u,d,l,r)=({int(pml_obj.bu)},{int(pml_obj.bd)},"
                 f"{int(pml_obj.bl)},{int(pml_obj.br)})\n",
                 f"  padded grid   = ({nnz}, {nnx})  [nz, nx]\n",
                 f"  dt            = {float(self.dt):.4e} s\n",
                 f"  lt            = {int(src_obj.lt)}\n",
                 f"  shot_num      = {int(src_obj.shot_num)}  components={src_obj.components}\n",
                 f"  src z/x       = {_arr2str(src_obj.sz_arr)} / {_arr2str(src_obj.sx_arr)}\n"]
        if rec_obj is not None:
            lines.append(f"  receiver_num  = {int(rec_obj.receiver_num)}  components={rec_obj.components}\n")
            lines.append(f"  rec z/x       = {_arr2str(rec_obj.gz_arr)} / {_arr2str(rec_obj.gx_arr)}\n")
        lines.append("---\n")
        self._log(''.join(lines))

    def _log_timing(self, func_name: str, time_dict: dict, total_elapsed_seconds: float):
        lines = [f"\n--- {func_name}() timing ---\n"]
        for key, val in time_dict.items():
            pct = 100.0 * val / total_elapsed_seconds if total_elapsed_seconds > 0 else 0.0
            lines.append(f"  {key:<30s}: {val:9.3f} s  ({pct:5.1f}%)\n")
        lines.append(f"  {'TOTAL':<30s}: {total_elapsed_seconds:9.3f} s\n---\n")
        self._log(''.join(lines))

    # -------------------------------------------------------------------------
    def _build_operators(self, N_list, dz, dx, block_tuple):
        r = int(self.fd_stencil_radius)
        grid = cal_grid_reverse(N_list, block_tuple)
        N_radius = [N_list[0] - 2 * r, N_list[1] - 2 * r]
        args = (self.fd_2d_kernel_dict, grid, block_tuple, N_radius, [float(dz), float(dx)],
                self.fd_coeff_first_stagger_d)
        return {'dx_forw': build_fd_dx_2D_forw(*args), 'dz_forw': build_fd_dz_2D_forw(*args),
                'dx_back': build_fd_dx_2D_back(*args), 'dz_back': build_fd_dz_2D_back(*args)}

    def _auto_optimize_block(self, N_list: list, n_bench: int = 50):
        """Benchmark the four staggered derivative kernels for every candidate block."""
        a = cp.random.rand(*N_list).astype(cp.float32)
        b = cp.zeros(N_list, dtype=cp.float32)
        timing = {}
        for blk in self.candidate_block_list:
            ops = self._build_operators(N_list, 1.0, 1.0, blk)
            for op in ops.values():
                op(a, b)                                   # warm-up / compile
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record()
            for _ in range(n_bench):
                for op in ops.values():
                    op(a, b)
            e1.record(); e1.synchronize()
            timing[blk] = cp.cuda.get_elapsed_time(e0, e1)
        self.block_tuple = min(timing, key=timing.get)
        lines = [f"Block auto-tune (4 staggered derivatives x{n_bench}, grid={N_list}):\n"]
        for blk, ms in sorted(timing.items(), key=lambda kv: kv[1]):
            lines.append(f"  {str(blk):<12s}: {ms:8.2f} ms{'  <-- best' if blk == self.block_tuple else ''}\n")
        self._log(''.join(lines))

    # -------------------------------------------------------------------------
    def _check_cfl(self, model_obj: ElasticModelPara2D, src_obj: ElasticSrcPara2D):
        vp_max = float(cp.max(model_obj.vp).get())
        dt_max = dt_CFL_elastic(vp_max, int(self.FD_order), [float(model_obj.dz), float(model_obj.dx)])
        ratio  = float(src_obj.dt) / dt_max
        msg = (f"CFL check (elastic staggered): vp_max={vp_max:.0f} m/s  dt={float(src_obj.dt):.3e} s  "
               f"dt_max={dt_max:.3e} s  ratio={ratio:.4f}\n")
        if ratio > 1.0:
            msg += "*** WARNING: dt/dt_max > 1.0 -- elastic simulation will DIVERGE! ***\n"
        self._log(msg)

    # -------------------------------------------------------------------------
    def _build_context(self, model_obj: ElasticModelPara2D, pml_obj, src_obj: ElasticSrcPara2D) -> dict:
        self.dt         = np.float32(src_obj.dt)
        self.dt_squared = cp.float32(self.dt * self.dt)

        lam_ext = cp.ascontiguousarray(pml_obj.expand_vel(model_obj.lam).astype(cp.float32))
        mu_ext  = cp.ascontiguousarray(pml_obj.expand_vel(model_obj.mu).astype(cp.float32))
        rho_ext = cp.ascontiguousarray(pml_obj.expand_vel(model_obj.rho).astype(cp.float32))
        reciprocal_rho_ext = (cp.float32(1.0) / rho_ext).astype(cp.float32)

        pml_type = pml_obj.pml_type
        self._lam2mu_ext = (lam_ext + cp.float32(2.0) * mu_ext).astype(cp.float32)   # for the 'tpp' recording
        ctx = dict(
            lam2mu_arr=self._lam2mu_ext,
            lam_arr=lam_ext, mu_arr=mu_ext, reciprocal_rho_arr=reciprocal_rho_ext,
            operator_dict=self._build_operators(pml_obj.N_list, model_obj.dz, model_obj.dx, self.block_tuple),
            pml_type=pml_type,
            attenuation_arr_dt=None, reciprocal_1_attenuation_arr_dt=None, sponge_taper_arr=None,
            cpml_specs=None,
        )
        if pml_type[:4] == 'soch':
            adt = (pml_obj.attenuation_arr * self.dt).astype(cp.float32)
            ctx['attenuation_arr_dt'] = adt
            ctx['reciprocal_1_attenuation_arr_dt'] = (cp.float32(1.0) / (cp.float32(1.0) + adt)).astype(cp.float32)
        elif pml_type[:4] in ('cpml', 'conv'):
            ctx['cpml_specs'] = self._build_cpml_specs(pml_obj)
        else:
            ctx['sponge_taper_arr'] = pml_obj.attenuation_arr

        # source positions / per-source injection scales
        cell = float(model_obj.dz) * float(model_obj.dx)
        sz = cp.asarray(src_obj.sz_arr + int(pml_obj.bu), dtype=cp.int32)
        sx = cp.asarray(src_obj.sx_arr + int(pml_obj.bl), dtype=cp.int32)
        ctx['source_index']       = (sz, sx)
        ctx['source_force_scale'] = (self.dt_squared * reciprocal_rho_ext[sz, sx] / cp.float32(cell)).astype(cp.float32)
        ctx['source_stress_scale'] = cp.float32(1.0 / cell)
        return ctx

    def _receiver_index(self, rec_obj, pml_obj):
        return (cp.asarray(rec_obj.gz_arr + int(pml_obj.bu), dtype=cp.int32),
                cp.asarray(rec_obj.gx_arr + int(pml_obj.bl), dtype=cp.int32))

    # -------------------------------------------------------------------------
    # -- C-PML (first-derivative formulation) ---------------------------------
    # -------------------------------------------------------------------------
    def _build_cpml_specs(self, pml_obj) -> dict:
        """key -> list of (slab index, b, a, 1/kappa) at the staggered position of that derivative."""
        radius = int(self.fd_stencil_radius)
        prof = {'fw': pml_obj.build_profiles(fd_radius=radius, shift=+0.5),
                'bw': pml_obj.build_profiles(fd_radius=radius, shift=-0.5)}
        nnz, nnx = pml_obj.N_tuple
        S = slice(None)
        widths = {'x': (int(pml_obj.bl), int(pml_obj.br), nnx, 1),
                  'z': (int(pml_obj.bu), int(pml_obj.bd), nnz, 0)}
        specs = {}
        for key, (axis, stag) in {**_CPML_STEP1_KEYS, **_CPML_STEP2_KEYS}.items():
            left, right, n_tot, ax = widths[axis]
            shape = [1, 1]; shape[ax] = n_tot
            b2, a2, k2 = (cp.asarray(v.reshape(shape), dtype=cp.float32) for v in prof[stag][axis])
            slab_list = []
            for lo, hi, w in ((0, left, left), (n_tot - right, n_tot, right)):
                if w <= 0:
                    continue
                ix = [S, S]; ix[ax] = slice(lo, hi); ix = tuple(ix)
                slab_list.append((ix, cp.ascontiguousarray(b2[ix]), cp.ascontiguousarray(a2[ix]),
                                  cp.ascontiguousarray(k2[ix])))
            specs[key] = slab_list
        return specs

    @staticmethod
    def _alloc_cpml_memory(ctx: dict, N_tuple) -> dict:
        return {key: [cp.zeros(tuple(len(range(*sl.indices(n))) for sl, n in zip(ix, N_tuple)), dtype=cp.float32)
                      for ix, _, _, _ in slab_list]
                for key, slab_list in ctx['cpml_specs'].items()}

    @staticmethod
    def _cpml_stretch(ctx: dict, state: dict, keys, update: bool = True):
        specs, memory = ctx['cpml_specs'], state['cpml_psi']
        for key in keys:
            for (ix, b, a, ki), psi in zip(specs[key], memory[key]):
                if update:
                    cpml_stretch_derivative(b, a, ki, psi, state[key][ix])
                else:
                    cpml_apply_derivative(ki, psi, state[key][ix])

    @staticmethod
    def _save_cpml_memory(entry: dict, state: dict):
        module = cp if isinstance(entry['ux1'], cp.ndarray) else np
        if 'cpml' not in entry:
            entry['cpml'] = {k: [module.zeros(p.shape, dtype=module.float32) for p in lst]
                             for k, lst in state['cpml_psi'].items()}
        for k, lst in state['cpml_psi'].items():
            for dst, psi in zip(entry['cpml'][k], lst):
                save_oneslice(dst, psi)

    @staticmethod
    def _load_cpml_memory(entry: dict, state: dict):
        for k, lst in state['cpml_psi'].items():
            for src, psi in zip(entry['cpml'][k], lst):
                load_oneslice(psi, src)

    # -------------------------------------------------------------------------
    # -- one leapfrog step ------------------------------------------------------
    # -------------------------------------------------------------------------
    def _alloc_state(self, ctx: dict, N_tuple) -> dict:
        state = {k: cp.zeros(N_tuple, dtype=cp.float32) for k in _STATE_KEYS}
        if ctx['pml_type'][:4] in ('cpml', 'conv'):
            state['cpml_psi'] = self._alloc_cpml_memory(ctx, N_tuple)
        return state

    @staticmethod
    def _cycle_state(state: dict):
        state['ux1'], state['ux2'], state['ux3'] = state['ux2'], state['ux3'], state['ux1']
        state['uz1'], state['uz2'], state['uz3'] = state['uz2'], state['uz3'], state['uz1']

    @staticmethod
    def _compute_u_derivatives(operator_dict: dict, ux, uz, out: dict):
        """out['ux_x','ux_z','uz_x','uz_z'] = strain derivatives (step2 staggering)."""
        operator_dict['dx_back'](ux, out['ux_x']); operator_dict['dz_forw'](ux, out['ux_z'])
        operator_dict['dx_forw'](uz, out['uz_x']); operator_dict['dz_back'](uz, out['uz_z'])

    def _hooke(self, ctx: dict, state: dict):
        _hooke_2d(ctx['lam2mu_arr'], ctx['lam_arr'], ctx['mu_arr'],
                  state['ux_x'], state['uz_z'], state['ux_z'], state['uz_x'],
                  state['txx'], state['tzz'], state['txz'])

    def _advance_one_step(self, ctx: dict, state: dict, stress_injection=None, force_injection=None):
        """
        One leapfrog step in place: tau(q^n) [+ stress source] -> q^{n+1} [+ force/residual] -> tau(q^{n+1}).
        stress_injection(state), force_injection(state) are optional callbacks adding
        into state['txx'|'tzz'|'txz'] (before step1) and state['ux3'|'uz3'] (after the leapfrog).
        """
        op = ctx['operator_dict']
        pml_type = ctx['pml_type'][:4]
        if stress_injection is not None:
            stress_injection(state)

        # step1: stress divergence
        op['dx_forw'](state['txx'], state['txx_x'])
        op['dz_forw'](state['tzz'], state['tzz_z'])
        op['dx_back'](state['txz'], state['txz_x'])
        op['dz_back'](state['txz'], state['txz_z'])
        if pml_type in ('cpml', 'conv'):
            self._cpml_stretch(ctx, state, _CPML_STEP1_KEYS)
        cp.add(state['txx_x'], state['txz_z'], out=state['rhs_x'])
        cp.add(state['txz_x'], state['tzz_z'], out=state['rhs_z'])

        r_rho, dt2 = ctx['reciprocal_rho_arr'], self.dt_squared
        if pml_type == 'soch':
            r1, adt = ctx['reciprocal_1_attenuation_arr_dt'], ctx['attenuation_arr_dt']
            acoustic_Sochacki(r1, adt, state['ux1'], state['ux2'], r_rho, state['rhs_x'], dt2, state['ux3'])
            acoustic_Sochacki(r1, adt, state['uz1'], state['uz2'], r_rho, state['rhs_z'], dt2, state['uz3'])
        else:
            acoustic_cpml_leapfrog(state['ux1'], state['ux2'], r_rho, state['rhs_x'], dt2, state['ux3'])
            acoustic_cpml_leapfrog(state['uz1'], state['uz2'], r_rho, state['rhs_z'], dt2, state['uz3'])
            if pml_type == 'spon':
                taper = ctx['sponge_taper_arr']
                state['ux2'] *= taper; state['uz2'] *= taper
                state['ux3'] *= taper; state['uz3'] *= taper

        if force_injection is not None:
            force_injection(state)

        # step2: stress of the new displacement (also fills the strain derivatives)
        self._compute_u_derivatives(op, state['ux3'], state['uz3'], state)
        if pml_type in ('cpml', 'conv'):
            self._cpml_stretch(ctx, state, _CPML_STEP2_KEYS)
        self._hooke(ctx, state)

    def _rebuild_stress(self, ctx: dict, state: dict):
        """tau(q^n) from state['ux2'], state['uz2'] (C-PML memory already restored, not updated)."""
        self._compute_u_derivatives(ctx['operator_dict'], state['ux2'], state['uz2'], state)
        if ctx['pml_type'][:4] in ('cpml', 'conv'):
            self._cpml_stretch(ctx, state, _CPML_STEP2_KEYS, update=False)
        self._hooke(ctx, state)

    def _source_callbacks(self, ctx: dict, src_obj: ElasticSrcPara2D, time_step_index: int):
        """(stress_injection, force_injection) callbacks for source_func[time_step_index] (or None)."""
        if time_step_index >= src_obj.source_func.shape[0]:
            return None, None
        wavelet = src_obj.source_func[time_step_index, :]
        index = ctx['source_index']
        stress_comps = [c for c in src_obj.components if c in _STRESS_KEYS]
        force_comps  = [c for c in src_obj.components if c in ('ux', 'uz')]

        def stress_injection(state):
            for c in stress_comps:
                cupyx.scatter_add(state[c], index, wavelet * (ctx['source_stress_scale'] * src_obj.weights[c]))

        def force_injection(state):
            for c in force_comps:
                cupyx.scatter_add(state[c + '3'], index, wavelet * ctx['source_force_scale'] * src_obj.weights[c])

        return (stress_injection if stress_comps else None), (force_injection if force_comps else None)

    def _select_component(self, state: dict, comp: str):
        if comp == 'ux': return state['ux3']
        if comp == 'uz': return state['uz3']
        if comp == 'wy': return cp.float32(0.5) * (state['ux_z'] - state['uz_x'])
        if comp in _STRESS_KEYS: return state[comp]
        # 'tpp' (added 2026-10-15): (lambda + 2 mu)(ux_x + uz_z) = rho vp^2 div(u), at the stress (integer) grid
        # points and the same time as txx / tzz; = -pressure in a fluid (vs = 0, mu = 0: tpp = txx = tzz)
        if comp == 'tpp': return self._lam2mu_ext * (state['ux_x'] + state['uz_z'])
        raise ValueError(f"unknown component '{comp}'")

    # -------------------------------------------------------------------------
    # -- FORWARD ----------------------------------------------------------------
    # -------------------------------------------------------------------------
    def forward_v1(self,
                   model_obj: ElasticModelPara2D,
                   pml_obj,
                   src_obj:   ElasticSrcPara2D,
                   rec_obj:   ElasticRecPara2D = None,
                   *,
                   checkpoint_para_obj=None,
                   save_checkpoints:    bool = False,
                   illumination_bool:   bool = True,
                   check_cfl_condition: bool = False,
                   snapshot_steps=None,
                   snapshot_components: tuple = ('uz',),
                   illumination_type:   str = 'u2',
                   ) -> dict:
        """
        2-D elastic forward propagation.
        illumination_type (2026-11-19): 'u2' = sum_t (ux^2 + uz^2) (default, unchanged);
                          'p2' = sum_t P^2, P = d ux / dx + d uz / dz (divergence of the displacement, P wave),
                          centred second-order differences on the padded grid, then the inner region.

        Returns dict with
          'recordings'       : {component: array(lt, nr)}  (recordings[n] = field at t_{n+1}) or None
          'illumination_arr' : cp (nz, nx)  sum_t (ux^2 + uz^2), or sum_t P^2 with illumination_type='p2'
          'checkpoints_list' : list of {'ux1','ux2','uz1','uz2'[, 'cpml']}  (save_checkpoints)
          'snapshots'        : {step: {component: np (nnz, nnx)}} of q^{step+1} on the padded grid
          'time_dict'        : timing breakdown
        """
        pml_type = pml_obj.pml_type
        assert pml_type[:4] in self.pml_type_names_set, f"unknown pml_type '{pml_type}'"
        self._log(f"\n\n=== Wave_elastic_2D.forward_v1  pml_type={pml_type} ===\n")
        time_start, time_dict = time.time(), {}
        t_pre = time.time()

        ctx = self._build_context(model_obj, pml_obj, src_obj)
        num_time_steps = int(src_obj.lt)
        self._log_run_info('forward_v1', src_obj, rec_obj, pml_obj)
        if check_cfl_condition:
            self._check_cfl(model_obj, src_obj)

        state = self._alloc_state(ctx, pml_obj.N_tuple)
        use_cpml = pml_type[:4] in ('cpml', 'conv')

        if rec_obj is not None:
            receiver_index  = self._receiver_index(rec_obj, pml_obj)
            recordings_dict = {c: rec_obj.module.zeros((num_time_steps, int(rec_obj.receiver_num)), dtype=np.float32)
                               for c in rec_obj.components}
        else:
            receiver_index, recordings_dict = None, None

        illumination_arr = cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32) if illumination_bool else None
        assert illumination_type in ('u2', 'p2'), f"unknown illumination_type '{illumination_type}'"
        if illumination_bool and illumination_type == 'p2':
            div_buf = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)        # P = d ux/dx + d uz/dz, (nz, nx) padded
            inv2dx, inv2dz = 0.5 / float(model_obj.dx), 0.5 / float(model_obj.dz)
        snapshot_set = set(int(s) for s in (snapshot_steps or []))
        snapshots = {}

        if save_checkpoints:
            assert checkpoint_para_obj is not None, "checkpoint_para_obj required"
            interval = int(checkpoint_para_obj.interval)
            module = cp if checkpoint_para_obj.device == 'cuda' else np
            checkpoints_list = [{k: module.zeros(pml_obj.N_tuple, dtype=module.float32) for k in _CHECKPOINT_KEYS}
                                for _ in range(num_time_steps // interval + 1)]
            if use_cpml:
                for entry in checkpoints_list:                   # allocate + initial (zero) memory
                    self._save_cpml_memory(entry, state)
        else:
            checkpoints_list, interval = None, None

        cp.cuda.Stream.null.synchronize()
        cpu_record_time_dict(time_dict, 'preprocessing', t_pre, time.time())

        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        for it in range(num_time_steps):
            e0.record()
            stress_inj, force_inj = self._source_callbacks(ctx, src_obj, it)
            self._advance_one_step(ctx, state, stress_inj, force_inj)
            e1.record(); cuda_record_time_dict(time_dict, 'extrapolation+source', e0, e1)

            if recordings_dict is not None:
                e0.record()
                for c in rec_obj.components:
                    save_oneslice(recordings_dict[c][it, :], self._select_component(state, c)[receiver_index])
                e1.record(); cuda_record_time_dict(time_dict, 'recordings', e0, e1)

            if illumination_bool:
                e0.record()
                if illumination_type == 'p2':
                    ux_, uz_ = state['ux3'], state['uz3']                   # arrays (nz, nx): axis 0 = z, axis 1 = x
                    div_buf[1:-1, 1:-1] = ((ux_[1:-1, 2:] - ux_[1:-1, :-2]) * inv2dx
                                           + (uz_[2:, 1:-1] - uz_[:-2, 1:-1]) * inv2dz)
                    illumination_arr += div_buf[pml_obj.inner_index] ** 2
                else:
                    illumination_arr += (state['ux3'][pml_obj.inner_index] ** 2 + state['uz3'][pml_obj.inner_index] ** 2)
                e1.record(); cuda_record_time_dict(time_dict, 'illumination', e0, e1)

            if it in snapshot_set:
                snapshots[it] = {c: cp.asnumpy(self._select_component(state, c)) for c in snapshot_components}

            if checkpoints_list is not None and (it + 1) % interval == 0 and (it + 1) // interval < len(checkpoints_list):
                e0.record()
                entry = checkpoints_list[(it + 1) // interval]
                save_oneslice(entry['ux1'], state['ux2']); save_oneslice(entry['ux2'], state['ux3'])
                save_oneslice(entry['uz1'], state['uz2']); save_oneslice(entry['uz2'], state['uz3'])
                if use_cpml:
                    self._save_cpml_memory(entry, state)
                e1.record(); cuda_record_time_dict(time_dict, 'checkpoint_save', e0, e1)

            self._cycle_state(state)

        cp.cuda.Stream.null.synchronize()
        total = time.time() - time_start
        self._log_timing('forward_v1', time_dict, total)

        result = dict(recordings=recordings_dict, time_dict=time_dict, elapsed=total)
        if illumination_bool:
            result['illumination_arr'] = illumination_arr
        if checkpoints_list is not None:
            result['checkpoints_list'] = checkpoints_list
        if snapshot_set:
            result['snapshots'] = snapshots
        return result

    # -------------------------------------------------------------------------
    # -- ADJOINT / FWI GRADIENT ---------------------------------------------------
    # -------------------------------------------------------------------------
    def adjoint_v1(self,
                   model_obj: ElasticModelPara2D,
                   pml_obj,
                   src_obj:   ElasticSrcPara2D,
                   rec_obj:   ElasticRecPara2D,
                   residual_dict: dict,
                   checkpoints_list: list,
                   checkpoint_para_obj,
                   ) -> dict:
        """
        Gradient of J = 1/2 sum |recordings - d_obs|^2 w.r.t. (lambda, mu, rho) per cell.

        residual_dict : {'ux': array(lt, nr), 'uz': array(lt, nr)} (either or both) --
                        residual[n] = recordings[n] - d_obs[n] from forward_v1 at the SAME receivers.
        checkpoints_list, checkpoint_para_obj : from forward_v1(..., save_checkpoints=True)
                        with the SAME model_obj / pml_obj / src_obj.

        Returns dict 'grad_lambda', 'grad_mu', 'grad_rho' : cp (nz, nx)  (raw, unnormalised),
        plus 'time_dict'.  Use elastic_params_2d.lame_grad_to_velocity_grad for (vp, vs, rho).

        Amplitude note: dJ/dlambda ~ J / lambda.  In SI units with a unit source
        (J ~ 1e-30) this is ~1e-41 and underflows float32 to 0 -- use physical
        source amplitudes (e.g. 1e10 - 1e15 N m) so the data are O(1e-6 .. 1).
        """
        pml_type = pml_obj.pml_type
        assert pml_type[:4] in self.pml_type_names_set, f"unknown pml_type '{pml_type}'"
        bad = [c for c in residual_dict if c not in ('ux', 'uz')]
        if bad:
            raise ValueError(f"adjoint_v1 supports only 'ux'/'uz' residual components, got {bad}")
        self._log(f"\n\n=== Wave_elastic_2D.adjoint_v1  pml_type={pml_type} ===\n")
        time_start, time_dict = time.time(), {}
        t_pre = time.time()

        ctx = self._build_context(model_obj, pml_obj, src_obj)
        op = ctx['operator_dict']
        num_time_steps = int(src_obj.lt)
        self._log_run_info('adjoint_v1', src_obj, rec_obj, pml_obj)

        interval   = int(checkpoint_para_obj.interval)
        nyquist_ns = max(1, int(checkpoint_para_obj.nyquist_ns))
        if len(checkpoints_list) == 0 or not all(k in checkpoints_list[0] for k in _CHECKPOINT_KEYS):
            raise ValueError("checkpoints_list must come from forward_v1(..., save_checkpoints=True)")
        use_cpml = pml_type[:4] in ('cpml', 'conv')
        if use_cpml and 'cpml' not in checkpoints_list[0]:
            raise ValueError("C-PML adjoint needs checkpoints from forward_v1 with a PML_convolution")

        receiver_index = self._receiver_index(rec_obj, pml_obj)
        residual_scale = (self.dt_squared * ctx['reciprocal_rho_arr'][receiver_index]).astype(cp.float32)
        residual_gpu = {c: cp.asarray(r, dtype=cp.float32) for c, r in residual_dict.items() if r is not None}

        def residual_injection(n):
            def inject(state):
                for c, r in residual_gpu.items():
                    state[c + '3'][receiver_index] += r[n, :] * residual_scale
            return inject

        inner = pml_obj.inner_index
        grad_lambda = cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32)
        grad_mu     = cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32)
        grad_rho    = cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32)

        fwd_state = self._alloc_state(ctx, pml_obj.N_tuple)      # psi reloaded every segment
        adj_state = self._alloc_state(ctx, pml_obj.N_tuple)      # persistent, never reset
        fwd_deriv = {k: cp.zeros(pml_obj.N_tuple, dtype=cp.float32) for k in _DERIV_KEYS}

        cp.cuda.Stream.null.synchronize()
        cpu_record_time_dict(time_dict, 'preprocessing', t_pre, time.time())
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()

        for ck in range(len(checkpoints_list) - 1, -1, -1):
            it_start = ck * interval
            it_end   = min((ck + 1) * interval, num_time_steps)
            n_seg    = it_end - it_start
            if n_seg <= 0:
                continue

            # (a) resume forward from checkpoint ck and re-run the segment
            e0.record()
            entry = checkpoints_list[ck]
            for k in _CHECKPOINT_KEYS:
                load_oneslice(fwd_state[k], entry[k])
            if use_cpml:
                self._load_cpml_memory(entry, fwd_state)
            self._rebuild_stress(ctx, fwd_state)
            e1.record(); cuda_record_time_dict(time_dict, 'load_checkpoint', e0, e1)

            n_sub = (n_seg + nyquist_ns - 1) // nyquist_ns
            seg_shape = [n_sub] + list(pml_obj.N_list)
            seg = {k: cp.zeros(seg_shape, dtype=cp.float32) for k in ('ux_tt', 'uz_tt', 'ux', 'uz')}

            for sub in range(n_seg):
                it = it_start + sub
                e0.record()
                stress_inj, force_inj = self._source_callbacks(ctx, src_obj, it)
                self._advance_one_step(ctx, fwd_state, stress_inj, force_inj)
                e1.record(); cuda_record_time_dict(time_dict, 'fwd_extrapolation', e0, e1)
                if sub % nyquist_ns == 0:
                    k = sub // nyquist_ns
                    seg['ux_tt'][k] = (fwd_state['ux3'] - cp.float32(2.0) * fwd_state['ux2'] + fwd_state['ux1']) / self.dt_squared
                    seg['uz_tt'][k] = (fwd_state['uz3'] - cp.float32(2.0) * fwd_state['uz2'] + fwd_state['uz1']) / self.dt_squared
                    seg['ux'][k] = fwd_state['ux2']
                    seg['uz'][k] = fwd_state['uz2']
                self._cycle_state(fwd_state)

            # (b) adjoint backward through the segment
            for sub in range(n_seg - 1, -1, -1):
                it = it_start + sub
                e0.record()
                self._advance_one_step(ctx, adj_state, None, residual_injection(it))
                e1.record(); cuda_record_time_dict(time_dict, 'adj_extrapolation', e0, e1)

                if sub % nyquist_ns == 0:
                    e0.record()
                    k = sub // nyquist_ns
                    self._compute_u_derivatives(op, seg['ux'][k], seg['uz'][k], fwd_deriv)
                    _grad_accumulate_2d(
                        fwd_deriv['ux_x'][inner], fwd_deriv['uz_z'][inner], fwd_deriv['ux_z'][inner], fwd_deriv['uz_x'][inner],
                        adj_state['ux_x'][inner], adj_state['uz_z'][inner], adj_state['ux_z'][inner], adj_state['uz_x'][inner],
                        seg['ux_tt'][k][inner], seg['uz_tt'][k][inner], adj_state['ux3'][inner], adj_state['uz3'][inner],
                        grad_lambda, grad_mu, grad_rho)
                    e1.record(); cuda_record_time_dict(time_dict, 'grad_accumulate', e0, e1)

                self._cycle_state(adj_state)
            del seg

        scale = cp.float32(-1.0 * nyquist_ns)          # w = -lambda; nyquist sub-sampling weight
        grad_lambda *= scale; grad_mu *= scale; grad_rho *= scale

        cp.cuda.Stream.null.synchronize()
        self._log_timing('adjoint_v1', time_dict, time.time() - time_start)
        return dict(grad_lambda=grad_lambda, grad_mu=grad_mu, grad_rho=grad_rho, time_dict=time_dict)

    # =========================================================================
    # -- TRUNCATED BORN SERIES (any order N), added 2026-11-19 -----------------
    # =========================================================================
    #
    # Discrete Born-Neumann series of forward_v1 about the background model_obj (inversion.tex /
    # JCP R1, main-60 eqs. appendix_Un_recursive, appendix_gradient_symmetric):
    #     rho0 D2 q_0 = -K0 q_0 + f                               (background, the source)
    #     rho0 D2 q_k = -K0 q_k - dK q_{k-1} - drho D2 q_{k-1}    (k >= 1, order-k scattering)
    #     d^(N) = R sum_{k=1..N} q_k ,   D2 q^n = (q^{n+1} - 2 q^n + q^{n-1}) / dt^2 ,   dK = G^T dC G
    # The sum over all k is the exact discrete solution in the full model; d^(N) is a polynomial of
    # degree N in (dlambda, dmu, drho).  All N+1 fields run in ONE time loop (on the fly): order k
    # takes its secondary sources from order k-1 at the same time step.
    #
    # Gradient of E = 1/2 ||d^(N) - d_obs||^2 (reverse mode of the recursion):
    #     dE/dm = sum_{p+q <= N-1} < L_m U_p , V_q >       N(N+1)/2 terms (1, 3, 6 for N = 1, 2, 3)
    # U_p = q_p (forward, order p), V_0 = backward field of the residual, V_q = backward field driven
    # by the Born sources of V_{q-1}.  Because the scheme is self-adjoint (K symmetric), the adjoint
    # scattering V_{q-1} -> V_q uses exactly the same two secondary sources as the forward scattering,
    # in the backward time loop; each term is the kernel of adjoint_v1 (dE/dlambda, dE/dmu, dE/drho).
    #
    # Memory (2-D): the forward strains / accelerations of U_0..U_{N-1} are stored on the inner grid at
    # every nyquist_ns-th step (5 arrays per order: exx, ezz, exz = ux_z + uz_x, ax, az) -- on the GPU
    # when they fit, otherwise in pinned host memory.  No checkpoints and no re-run: one gradient costs
    # N+1 forward and N backward propagations.  The adjoint fields are never stored; every term is
    # accumulated on the fly in the backward loop at the same nyquist_ns steps.
    #
    # Perturbations are edge-extended into the PML (pml_obj.expand_vel, as forward_v1 extends the
    # model); the gradient is returned on the inner grid (as adjoint_v1).
    # -------------------------------------------------------------------------
    def _born_perturbation(self, ctx: dict, pml_obj, delta_lambda, delta_mu, delta_rho) -> dict:
        def _extend(arr):
            if arr is None:
                return cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
            return cp.ascontiguousarray(pml_obj.expand_vel(cp.asarray(arr, dtype=cp.float32)).astype(cp.float32))
        dlam = _extend(delta_lambda)
        dmu  = _extend(delta_mu)
        return dict(dlam=dlam, dmu=dmu,
                    dl2m=(dlam + cp.float32(2.0) * dmu).astype(cp.float32),
                    rho_coef=(-_extend(delta_rho) * ctx['reciprocal_rho_arr']).astype(cp.float32))

    def _born_coupled_step(self, ctx: dict, states: list, pert: dict, stress_inj0=None, force_inj0=None):
        """
        One time step of the coupled fields states[0..n-1] (forward or backward, same code):
          (1) tau_k += dC G q_{k-1} for k >= 1, from the strain of order k-1 left by its last step2
              (time level n) -- done for all k BEFORE any field is advanced;
          (2) advance order 0 with its own injections (source or residual);
          (3) advance order k = 1, 2, ... with the density term of order k-1, which has already
              been advanced in this step (its q^{n+1}, q^n, q^{n-1} = ux3, ux2, ux1).
        """
        for k in range(len(states) - 1, 0, -1):
            prev, cur = states[k - 1], states[k]
            _born_stress_add_2d(pert['dl2m'], pert['dlam'], pert['dmu'],
                                prev['ux_x'], prev['uz_z'], prev['ux_z'], prev['uz_x'],
                                cur['txx'], cur['tzz'], cur['txz'])
        self._advance_one_step(ctx, states[0], stress_inj0, force_inj0)
        coef = pert['rho_coef']
        for k in range(1, len(states)):
            prev = states[k - 1]

            def rho_injection(state, prev=prev):
                _born_rho_add_2d(coef, prev['ux3'], prev['ux2'], prev['ux1'], state['ux3'])
                _born_rho_add_2d(coef, prev['uz3'], prev['uz2'], prev['uz1'], state['uz3'])
            self._advance_one_step(ctx, states[k], None, rho_injection)

    def _born_field_store(self, order: int, n_sub: int, inner_shape: tuple, field_device: str) -> dict:
        """Storage of the forward fields U_0..U_{order-1}: {key: array (order, n_sub, nz, nx)}, reused
        between calls with the same size (allocated once, before the shot loop of the caller)."""
        nbytes = len(_BORN_FIELD_KEYS) * order * n_sub * int(np.prod(inner_shape)) * 4
        cache = getattr(self, '_born_store_cache', None)
        if (cache is not None and cache['shape'][1:] == (n_sub,) + tuple(inner_shape) and cache['shape'][0] >= order
                and field_device in ('auto', cache['device'])):
            return cache                       # 2026-11-26: a larger store (more orders) is reused for smaller orders
        if field_device == 'auto':
            free_bytes = cp.cuda.runtime.memGetInfo()[0]
            field_device = 'cuda' if nbytes < free_bytes - 1.5e9 else 'host'
        shape = (order, n_sub) + tuple(inner_shape)
        cache = getattr(self, '_born_store_cache', None)
        if cache is not None and cache['shape'] == shape and cache['device'] == field_device:
            return cache
        self._born_store_cache = None
        cp.get_default_memory_pool().free_all_blocks()
        if field_device == 'cuda':
            arrays = {k: cp.zeros(shape, dtype=cp.float32) for k in _BORN_FIELD_KEYS}
        else:
            arrays = {k: cupyx.zeros_pinned(shape, dtype=np.float32) for k in _BORN_FIELD_KEYS}
        self._born_store_cache = dict(shape=shape, device=field_device, arrays=arrays, nbytes=nbytes)
        self._log(f"  born field store: order={order} n_sub={n_sub} inner={inner_shape} "
                  f"device={field_device} size={nbytes / 1e9:.3f} GB\n")
        return self._born_store_cache

    # -------------------------------------------------------------------------
    def born_series_forward_v1(self,
                               model_obj: ElasticModelPara2D,
                               pml_obj,
                               src_obj:   ElasticSrcPara2D,
                               rec_obj:   ElasticRecPara2D,
                               delta_lambda,
                               delta_mu,
                               delta_rho,
                               order:     int,
                               *,
                               save_fields:   bool = False,
                               nyquist_ns:    int  = 1,
                               field_device:  str  = 'auto',
                               record_orders: bool = False,
                               record_background: bool = False,
                               ) -> dict:
        """
        Truncated Born modelling of order N = `order`:  d^(N) = R sum_{k=1..N} q_k  (see the block
        comment above).  delta_lambda, delta_mu, delta_rho : (nz, nx) on the inner grid, numpy or cupy,
        None = 0.  If all three are None only the background is propagated (recordings = 0); this is
        the cheap way to store U_0 for the order-1 gradient.

        save_fields   : store U_0..U_{N-1} (strains + accelerations, inner grid, every nyquist_ns-th
                        step) for born_series_adjoint_v1.  The store is shared by all calls: it is valid
                        until the next call with save_fields=True (one shot at a time).
        nyquist_ns    : sub-sampling step of the stored fields and of the gradient sum.
        field_device  : 'cuda', 'host' (pinned) or 'auto' (GPU if it fits, 1.5 GB reserve).
        record_orders : also return the recordings of every order k separately.
        record_background (2026-11-26, t_fwi/150): also return 'recordings_background' {comp: (lt, nr)},
                        the recordings of the background field U_0 (= forward_v1 of model_obj), so that one
                        call gives the full FWI data and stores U_0 for the gradient (no checkpoint recompute).

        Returns dict 'recordings' {comp: (lt, nr)} (sum of orders 1..N), optionally
        'recordings_orders' {k: {comp: (lt, nr)}}, 'fields' (the store, if save_fields), 'time_dict',
        'num_propagations'.
        """
        pml_type = pml_obj.pml_type
        assert pml_type[:4] in self.pml_type_names_set, f"unknown pml_type '{pml_type}'"
        order = int(order)
        assert order >= 1, "order must be >= 1"
        time_start, time_dict = time.time(), {}
        t_pre = time.time()

        ctx = self._build_context(model_obj, pml_obj, src_obj)
        num_time_steps = int(src_obj.lt)
        background_only = delta_lambda is None and delta_mu is None and delta_rho is None
        pert = self._born_perturbation(ctx, pml_obj, delta_lambda, delta_mu, delta_rho)
        n_fields = 1 if background_only else order + 1
        states = [self._alloc_state(ctx, pml_obj.N_tuple) for _ in range(n_fields)]

        receiver_index = self._receiver_index(rec_obj, pml_obj)
        module = rec_obj.module
        recordings = {c: module.zeros((num_time_steps, int(rec_obj.receiver_num)), dtype=np.float32)
                      for c in rec_obj.components}
        rec_orders = ({k: {c: module.zeros((num_time_steps, int(rec_obj.receiver_num)), dtype=np.float32)
                           for c in rec_obj.components} for k in range(1, order + 1)}
                      if (record_orders and not background_only) else None)
        rec_bg = ({c: module.zeros((num_time_steps, int(rec_obj.receiver_num)), dtype=np.float32)
                   for c in rec_obj.components} if record_background else None)

        nyquist_ns = max(1, int(nyquist_ns))
        inner = pml_obj.inner_index
        r_dt2 = cp.float32(1.0 / float(self.dt_squared))
        if save_fields:
            n_sub = (num_time_steps + nyquist_ns - 1) // nyquist_ns
            store = self._born_field_store(order, n_sub, pml_obj.inner_N_tuple, field_device)
            on_gpu = store['device'] == 'cuda'
            arrays = store['arrays']
            n_store = min(order, n_fields)            # background_only: only U_0 (order must be 1)
            if background_only and order > 1:
                raise ValueError("background-only forward can store U_0 only (order = 1)")
            scratch = None if on_gpu else {k: cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32)
                                           for k in _BORN_FIELD_KEYS}
        cp.cuda.Stream.null.synchronize()
        cpu_record_time_dict(time_dict, 'preprocessing', t_pre, time.time())

        def _put(key, p, k, value_fn):
            """write one stored array (value_fn(out) fills a contiguous GPU array)."""
            if on_gpu:
                value_fn(arrays[key][p, k])
            else:
                value_fn(scratch[key])
                scratch[key].get(out=arrays[key][p, k])

        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        for it in range(num_time_steps):
            save_now = save_fields and it % nyquist_ns == 0
            k_sub = it // nyquist_ns
            if save_now:                       # strains G q_p^n (left by the last step2), before advancing
                e0.record()
                for p in range(n_store):
                    s = states[p]
                    _put('exx', p, k_sub, lambda out, s=s: out.__setitem__(Ellipsis, s['ux_x'][inner]))
                    _put('ezz', p, k_sub, lambda out, s=s: out.__setitem__(Ellipsis, s['uz_z'][inner]))
                    _put('exz', p, k_sub, lambda out, s=s: cp.add(s['ux_z'][inner], s['uz_x'][inner], out=out))
                e1.record(); cuda_record_time_dict(time_dict, 'store_fields', e0, e1)

            e0.record()
            stress_inj, force_inj = self._source_callbacks(ctx, src_obj, it)
            self._born_coupled_step(ctx, states, pert, stress_inj, force_inj)
            e1.record(); cuda_record_time_dict(time_dict, 'extrapolation (%d fields)' % n_fields, e0, e1)

            if save_now:                       # accelerations D2 q_p^n
                e0.record()
                for p in range(n_store):
                    s = states[p]
                    _put('ax', p, k_sub, lambda out, s=s: _accel_2d(s['ux3'][inner], s['ux2'][inner], s['ux1'][inner], r_dt2, out))
                    _put('az', p, k_sub, lambda out, s=s: _accel_2d(s['uz3'][inner], s['uz2'][inner], s['uz1'][inner], r_dt2, out))
                e1.record(); cuda_record_time_dict(time_dict, 'store_fields', e0, e1)

            if rec_bg is not None:
                for c in rec_obj.components:
                    save_oneslice(rec_bg[c][it, :], self._select_component(states[0], c)[receiver_index])
            if not background_only:
                e0.record()
                for c in rec_obj.components:
                    total = self._select_component(states[1], c)[receiver_index]
                    if rec_orders is not None:
                        save_oneslice(rec_orders[1][c][it, :], total)
                    for k in range(2, order + 1):
                        part = self._select_component(states[k], c)[receiver_index]
                        if rec_orders is not None:
                            save_oneslice(rec_orders[k][c][it, :], part)
                        total = total + part
                    save_oneslice(recordings[c][it, :], total)
                e1.record(); cuda_record_time_dict(time_dict, 'recordings', e0, e1)

            for s in states:
                self._cycle_state(s)

        cp.cuda.Stream.null.synchronize()
        total_time = time.time() - time_start
        if getattr(self, 'born_log_timing', False):
            self._log_timing(f'born_series_forward_v1 (order {order})', time_dict, total_time)
        result = dict(recordings=recordings, time_dict=time_dict, elapsed=total_time, num_propagations=n_fields)
        if rec_orders is not None:
            result['recordings_orders'] = rec_orders
        if rec_bg is not None:
            result['recordings_background'] = rec_bg
        if save_fields:
            result['fields'] = dict(store=store, order=order, n_store=n_store, nyquist_ns=nyquist_ns,
                                    n_sub=n_sub, lt=num_time_steps)
        return result

    # -------------------------------------------------------------------------
    def born_series_adjoint_v1(self,
                               model_obj: ElasticModelPara2D,
                               pml_obj,
                               src_obj:   ElasticSrcPara2D,
                               rec_obj:   ElasticRecPara2D,
                               delta_lambda,
                               delta_mu,
                               delta_rho,
                               order:     int,
                               residual_dict: dict,
                               fields:    dict,
                               *,
                               return_terms: bool = False,
                               ) -> dict:
        """
        Gradient of E = 1/2 ||d^(N) - d_obs||^2 w.r.t. (dlambda, dmu, drho), N = `order`.

        residual_dict : {'ux'/'uz': (lt, nr)} = d^(N) - d_obs at the receivers of rec_obj.
        fields        : born_series_forward_v1(..., save_fields=True)['fields'] of the SAME shot,
                        background and perturbation (for order 1 the background-only forward is enough).
        return_terms  : also return every term {(p, q): (g_lambda, g_mu, g_rho)}, p + q <= N - 1
                        (p = scattering order of the forward field, q of the adjoint field).

        Returns dict 'grad_lambda', 'grad_mu', 'grad_rho' : cp (nz, nx) raw, optionally 'terms',
        'time_dict', 'num_propagations' (= N backward fields).
        """
        pml_type = pml_obj.pml_type
        assert pml_type[:4] in self.pml_type_names_set, f"unknown pml_type '{pml_type}'"
        order = int(order)
        bad = [c for c in residual_dict if c not in ('ux', 'uz')]
        if bad:
            raise ValueError(f"born_series_adjoint_v1 supports only 'ux'/'uz' residuals, got {bad}")
        if fields is None or fields['n_store'] < order:
            raise ValueError("fields must come from born_series_forward_v1(save_fields=True) of the same order")
        time_start, time_dict = time.time(), {}
        t_pre = time.time()

        ctx = self._build_context(model_obj, pml_obj, src_obj)
        num_time_steps = int(src_obj.lt)
        pert = self._born_perturbation(ctx, pml_obj, delta_lambda, delta_mu, delta_rho)
        states = [self._alloc_state(ctx, pml_obj.N_tuple) for _ in range(order)]

        receiver_index = self._receiver_index(rec_obj, pml_obj)
        residual_scale = (self.dt_squared * ctx['reciprocal_rho_arr'][receiver_index]).astype(cp.float32)
        residual_gpu = {c: cp.asarray(r, dtype=cp.float32) for c, r in residual_dict.items() if r is not None}

        def residual_injection(n):
            def inject(state):
                for c, r in residual_gpu.items():
                    state[c + '3'][receiver_index] += r[n, :] * residual_scale
            return inject

        nyquist_ns = int(fields['nyquist_ns'])
        store = fields['store']
        arrays, on_gpu = store['arrays'], store['device'] == 'cuda'
        scratch = None if on_gpu else [{k: cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32)
                                        for k in _BORN_FIELD_KEYS} for _ in range(order)]
        inner = pml_obj.inner_index
        pairs = [(p, q) for p in range(order) for q in range(order - p)]
        terms = {pq: [cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32) for _ in range(3)] for pq in pairs}

        cp.cuda.Stream.null.synchronize()
        cpu_record_time_dict(time_dict, 'preprocessing', t_pre, time.time())
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()

        for it in range(num_time_steps - 1, -1, -1):
            e0.record()
            self._born_coupled_step(ctx, states, pert, None, residual_injection(it))
            e1.record(); cuda_record_time_dict(time_dict, 'adj_extrapolation (%d fields)' % order, e0, e1)

            if it % nyquist_ns == 0:
                e0.record()
                k_sub = it // nyquist_ns
                for p in range(order):
                    if on_gpu:
                        f = {key: arrays[key][p, k_sub] for key in _BORN_FIELD_KEYS}
                    else:
                        f = scratch[p]
                        for key in _BORN_FIELD_KEYS:
                            f[key].set(arrays[key][p, k_sub])
                    for q in range(order - p):
                        a = states[q]
                        g = terms[(p, q)]
                        _grad_born_term_2d(f['exx'], f['ezz'], f['exz'], f['ax'], f['az'],
                                           a['ux_x'][inner], a['uz_z'][inner], a['ux_z'][inner], a['uz_x'][inner],
                                           a['ux3'][inner], a['uz3'][inner],
                                           g[0], g[1], g[2])
                e1.record(); cuda_record_time_dict(time_dict, 'grad_accumulate (%d terms)' % len(pairs), e0, e1)

            for s in states:
                self._cycle_state(s)

        scale = cp.float32(-1.0 * nyquist_ns)          # w = -lambda; nyquist sub-sampling weight
        for g in terms.values():
            for arr in g:
                arr *= scale
        grad_lambda = sum(terms[pq][0] for pq in pairs)
        grad_mu     = sum(terms[pq][1] for pq in pairs)
        grad_rho    = sum(terms[pq][2] for pq in pairs)

        cp.cuda.Stream.null.synchronize()
        total_time = time.time() - time_start
        if getattr(self, 'born_log_timing', False):
            self._log_timing(f'born_series_adjoint_v1 (order {order})', time_dict, total_time)
        result = dict(grad_lambda=grad_lambda, grad_mu=grad_mu, grad_rho=grad_rho,
                      time_dict=time_dict, elapsed=total_time, num_propagations=order)
        if return_terms:
            result['terms'] = {pq: tuple(g) for pq, g in terms.items()}
        return result
