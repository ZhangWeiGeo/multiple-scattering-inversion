"""Table of Appendix B: convergence of the Born-Neumann series for a layer of thickness h at 10 Hz.

For a 1-D elastic layer at normal incidence (background vp 3000 m/s, vs 2000 m/s, rho 2000 kg/m^3), the spectral
radius rho(K) of K = G0 dL is computed from all eigenvalues of the discretized operator (born_radius_1d.py), and the
negative and positive critical relative perturbations r_p (P wave) and r_s (S wave) with rho(K) = 1 are found by
bisection, for h / lambda = 0.5, 1.0, ..., 3.0.

Output: appB_table/log.txt (one line per h / lambda and parameter), appB_table/results.json.
Run:  python appB_table.py      (CPU only, a few minutes)
"""
import os, json
here = os.path.dirname(os.path.abspath(__file__))
g = {'__file__': os.path.join(here, 'born_radius_1d.py')}
exec(open(g['__file__']).read().split('t0 = time.time()')[0], g)
out, res = [], {}
for q in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    for wave, par, lam in [('P', 'vp', 300.0), ('S', 'vs', 200.0)]:
        h = q*lam
        cp, cm = g['critical'](wave, par, h, +1), g['critical'](wave, par, h, -1)
        r15 = g['radius'](wave, par, 0.15, h)
        res[f'{par}_{q}'] = dict(h=h, h_over_lambda=q, crit_pos=cp, crit_neg=cm, radius_015=r15)
        s = f'h/lam={q:3.1f} {par} h={h:5.0f} m crit+={cp:+.3f} crit-={cm:+.3f} rho(K)@15%={r15:.3f}'
        print(s, flush=True); out.append(s)
os.makedirs(os.path.join(here, 'appB_table'), exist_ok=True)
open(os.path.join(here, 'appB_table', 'log.txt'), 'w').write('\n'.join(out) + '\n')
json.dump(res, open(os.path.join(here, 'appB_table', 'results.json'), 'w'), indent=1)
