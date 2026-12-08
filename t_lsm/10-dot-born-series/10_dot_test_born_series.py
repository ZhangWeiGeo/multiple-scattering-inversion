"""
Dot-product (adjoint) tests of the truncated Born operators and their Frechet derivatives.

Checks <J p, q> = <p, J^T q> for random vectors for every truncation order; results in 10_dot_test_born_series/log.txt.

Run:  python 10_dot_test_born_series.py
"""

import os, sys, time
import numpy as np
import cupy as cp
from scipy.ndimage import gaussian_filter

HERE  = os.path.dirname(os.path.abspath(__file__))           # test folder (01-mod-*, 10-dot-*, 20-grad-*, 30-inv-*)
SRC   = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src')   # Elastic-2D/src (solver, born_lsm_utils.py)
sys.path.insert(0, SRC)

from Wave_elastic_2D   import Wave_elastic_2D
from elastic_params_2d import ElasticModelPara2D, ElasticSrcPara2D, ElasticRecPara2D
from params_2d         import PML_convolution
import born_lsm_utils as blu

t_start = time.perf_counter()
OUT = os.path.join(HERE, '10_dot_test_born_series'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, 'log.txt'); open(LOG, 'w').close()
blu.zip_code(OUT, [os.path.abspath(__file__), SRC])
blu.write_log(LOG, f"10_dot_test_born_series  {time.strftime('%Y-%m-%d %H:%M:%S')}\noutput: {OUT}")





# -- model, source, receivers -------------------------------------------------------------------
# small model; background with a smooth random variation (the operators must not rely on homogeneity)
NZ, NX, DX, PML_W, RING = 40, 50, 10.0, 20, 7
FD_ORDER, F0, LT = 12, 25.0, 500
rng = np.random.default_rng(2026)

def smooth_random(scale, sigma=3.0, ring=0):
    a = gaussian_filter(rng.standard_normal((NZ, NX)), sigma).astype(np.float32)
    a *= np.float32(scale / np.abs(a).max())
    if ring:
        a[:ring] = 0; a[-ring:] = 0; a[:, :ring] = 0; a[:, -ring:] = 0
    return a

vp0  = (3000.0 * (1 + smooth_random(0.05, 6))).astype(np.float32)
vs0  = (1800.0 * (1 + smooth_random(0.05, 6))).astype(np.float32)
rho0 = (2000.0 * (1 + smooth_random(0.05, 6))).astype(np.float32)
model = ElasticModelPara2D(cp.asarray(vp0), cp.asarray(vs0), cp.asarray(rho0), DX, DX)
lam0, mu0 = cp.asnumpy(model.lam), cp.asnumpy(model.mu)

pml = PML_convolution([NZ, NX], PML_W, PML_W, PML_W, PML_W, DX, DX, vmax=1.1 * float(vp0.max()), dt=1e-3,
                      R=1e-5, N=2, alpha_max=float(np.pi * F0))
solver = Wave_elastic_2D(FD_order=FD_ORDER, block_tuple=None, log_file=os.path.join(OUT, 'solver_log.txt'),
                         dims_for_block=pml.N_list)
dt = 0.5 * solver.cfl_dt(1.1 * float(vp0.max()), [DX, DX])
pml = PML_convolution([NZ, NX], PML_W, PML_W, PML_W, PML_W, DX, DX, vmax=1.1 * float(vp0.max()), dt=dt,
                      R=1e-5, N=2, alpha_max=float(np.pi * F0))
wavelet = blu.ricker(F0, dt, LT, int(1.2 / F0 / dt), amp=1e10)
src = ElasticSrcPara2D(wavelet[:, None], [10], [25], dt, LT, int(1.2 / F0 / dt), components=('txx', 'tzz'))
gx = np.arange(8, 42); rec = ElasticRecPara2D(np.full_like(gx, 10), gx, components=('ux', 'uz'), module=np)
blu.write_log(LOG, f"model {NZ}x{NX} dx={DX} m, PML {PML_W}, RING={RING}; FD {FD_ORDER} (l1b); dt={dt*1e3:.4f} ms "
                   f"lt={LT}; Ricker {F0} Hz; source (10,25) txx+tzz; {len(gx)} receivers ux,uz at z=10")

dm0 = [smooth_random(0.05, 2, RING) * lam0, smooth_random(0.05, 2, RING) * mu0, smooth_random(0.05, 2, RING) * rho0]
x   = [smooth_random(0.05, 2, RING) * lam0, smooth_random(0.05, 2, RING) * mu0, smooth_random(0.05, 2, RING) * rho0]
x_axis, z_axis = np.arange(NX) * DX, np.arange(NZ) * DX
blu.plot_panels({'dlambda0': dm0[0], 'dmu0': dm0[1], 'drho0': dm0[2]}, x_axis, z_axis,
                os.path.join(OUT, 'model_dm0.png'), 'expansion point dm0 (zero outer ring)', cmap='RdBu_r')
blu.plot_panels({'x lambda': x[0], 'x mu': x[1], 'x rho': x[2]}, x_axis, z_axis,
                os.path.join(OUT, 'model_x.png'), 'random direction x (zero outer ring)', cmap='RdBu_r')





# -- operators --------------------------------------------------------------------------------------
def fwd(dm, order, **kw):
    return solver.born_series_forward_v1(model, pml, src, rec, dm[0], dm[1], dm[2], order, **kw)

def data_vec(rec_dict):
    return np.concatenate([np.asarray(rec_dict[c], np.float64).ravel() for c in ('ux', 'uz')])

def jacobian_times(order, x, e=0.5):
    if order == 1:
        return data_vec(fwd(x, 1)['recordings'])
    d = {}
    for s in (1, -1, 2, -2):
        d[s] = data_vec(fwd([m + s * e * xi for m, xi in zip(dm0, x)], order)['recordings'])
    D1, D2 = d[1] - d[-1], d[2] - d[-2]
    return (8.0 * D1 - D2) / (12.0 * e)

def jacobian_T_times(order, y, nyquist_ns=1):
    out = fwd(dm0, order, save_fields=True, nyquist_ns=nyquist_ns)
    adj = solver.born_series_adjoint_v1(model, pml, src, rec, dm0[0], dm0[1], dm0[2], order,
                                        {'ux': y['ux'], 'uz': y['uz']}, out['fields'], return_terms=True)
    return adj





# -- dot-product tests --------------------------------------------------------------------------------
y = {c: rng.standard_normal((LT, len(gx))).astype(np.float32) for c in ('ux', 'uz')}
y_vec = data_vec(y)
rows, errors = [], {}
for ns in (1, 3):
    for order in (1, 2, 3, 4):
        t0 = time.perf_counter()
        Jx = jacobian_times(order, x)
        adj = jacobian_T_times(order, y, nyquist_ns=ns)
        lhs = float(np.dot(Jx, y_vec))
        g = [cp.asnumpy(adj['grad_lambda']), cp.asnumpy(adj['grad_mu']), cp.asnumpy(adj['grad_rho'])]
        rhs_parts = [float(np.sum(np.asarray(xi, np.float64) * gi)) for xi, gi in zip(x, g)]
        rhs = sum(rhs_parts)
        eps = abs(lhs - rhs) / abs(lhs)
        errors[(ns, order)] = eps
        line = (f"nyquist_ns={ns}  order N={order}  terms={len(adj['terms'])}  <Jx,y>={lhs:+.9e}  "
                f"<x,J^T y>={rhs:+.9e}  eps={eps:.3e}  (lambda {rhs_parts[0]:+.3e}, mu {rhs_parts[1]:+.3e}, "
                f"rho {rhs_parts[2]:+.3e})  {time.perf_counter() - t0:.1f} s")
        blu.write_log(LOG, line); rows.append(line)
        if ns == 1:   # gradient terms of this order, one figure per term (lambda, mu, rho)
            for (p, q), (gl, gm, gr) in adj['terms'].items():
                blu.plot_panels({f'lambda, U{p} x V{q}': gl, f'mu, U{p} x V{q}': gm, f'rho, U{p} x V{q}': gr},
                                x_axis, z_axis, os.path.join(OUT, f'grad_terms_N{order}_U{p}V{q}.png'),
                                f'N={order}: term <L_m U{p}, V{q}> of J^T y', interpolate=False)





# -- data of each order at dm0 (forward check) --------------------------------------------------------
out = fwd(dm0, 3, record_orders=True)
t_axis = np.arange(LT) * dt
ro = out['recordings_orders']
blu.plot_gathers({f'uz, order {k}': ro[k]['uz'] for k in (1, 2, 3)}, t_axis, gx * DX,
                 os.path.join(OUT, 'data_orders_uz.png'), 'scattered data of each order at dm0 (own clip)')
for k in (1, 2, 3):
    blu.write_log(LOG, f"order {k}: ||uz||={np.linalg.norm(ro[k]['uz']):.4e}  ||ux||={np.linalg.norm(ro[k]['ux']):.4e}")

blu.plot_curves([([1, 2, 3, 4], [errors[(1, n)] for n in (1, 2, 3, 4)], 'nyquist_ns = 1'),
                 ([1, 2, 3, 4], [errors[(3, n)] for n in (1, 2, 3, 4)], 'nyquist_ns = 3')],
                'Truncation order N', 'Relative error eps', 'Dot-product test of the order-N Born operators',
                os.path.join(OUT, 'dot_test_error.png'), logy=True, hlines=[(1e-6, 'float32 precision')])
np.savez(os.path.join(OUT, 'dot_test.npz'), orders=np.array([1, 2, 3, 4]),
         eps_ns1=np.array([errors[(1, n)] for n in (1, 2, 3, 4)]), eps_ns3=np.array([errors[(3, n)] for n in (1, 2, 3, 4)]),
         data_orders_uz=np.stack([ro[k]['uz'] for k in (1, 2, 3)]))
blu.write_log(LOG, f"Total time: {time.perf_counter() - t_start:.1f} s")
