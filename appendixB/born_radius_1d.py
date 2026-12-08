"""Spectral radius of K = G0 dL for a 1D elastic layer (normal incidence).
P: -w^2 rho u - d/dz((lam+2mu) du/dz);  S: -w^2 rho u - d/dz(mu du/dz).
Perturb vp, vs or rho of a layer of thickness L; find the critical relative
perturbation eps where rho(K)=1."""
import numpy as np, json, os, time
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'born_radius_1d')
os.makedirs(OUT, exist_ok=True)
vp0, vs0, rho0, f = 3000.0, 2000.0, 2000.0, 10.0
dz, Lin, npml = 5.0, 3000.0, 150
w = 2*np.pi*f

def op(rho, M, dz, npml):
    n = rho.size
    # PML stretching s = 1 + i sigma/w on nodes and half nodes
    idx = np.arange(n); half = idx + 0.5
    def sig(x):
        d = np.maximum(np.maximum(npml - x, x - (n - 1 - npml)), 0) / npml
        return 3*np.log(1e4)*vs0/(2*npml*dz) * 0 + 40.0*d**2*w  # strong quadratic damping
    s = 1 + 1j*sig(idx)/w; sh = 1 + 1j*sig(half[:-1])/w
    Mh = 0.5*(M[:-1] + M[1:]) / sh
    A = np.zeros((n, n), complex)
    A[idx, idx] = -w**2*rho
    c = Mh/dz**2
    for i in range(n-1):
        A[i, i] += c[i]/s[i]; A[i+1, i+1] += c[i]/s[i+1]
        A[i, i+1] -= c[i]/s[i]; A[i+1, i] -= c[i]/s[i+1]
    return A

n = int(Lin/dz) + 1 + 2*npml
z = (np.arange(n) - npml)*dz
cache = {}
def radius(wave, par, eps, L):
    v0 = vp0 if wave == 'P' else vs0
    rho = np.full(n, rho0); v = np.full(n, v0)
    key = wave
    if key not in cache:
        A0 = op(rho, rho*v**2, dz, npml); cache[key] = (A0, np.linalg.inv(A0))
    A0, G0 = cache[key]
    lay = np.abs(z - Lin/2) <= L/2
    r1, v1 = rho.copy(), v.copy()
    if par == 'rho': r1[lay] *= 1 + eps
    else: v1[lay] *= 1 + eps
    dL = op(r1, r1*v1**2, dz, npml) - A0
    ev = np.linalg.eigvals(G0 @ dL)
    return np.abs(ev).max()

def critical(wave, par, L, sign):
    lo, hi = 0.0, 1.0*sign
    if radius(wave, par, hi, L) < 1:
        hi = 3.0 if sign > 0 else -0.9
        if radius(wave, par, hi, L) < 1: return np.nan
    for _ in range(30):
        m = 0.5*(lo + hi)
        if radius(wave, par, m, L) < 1: lo = m
        else: hi = m
    return 0.5*(lo + hi)

t0 = time.time()
Ls = [50, 100, 200, 400, 800]
res = {}
lines = []
for wave, par in [('P', 'vp'), ('S', 'vs'), ('P', 'rho'), ('S', 'rho')]:
    for L in Ls:
        cp, cm = critical(wave, par, L, +1), critical(wave, par, L, -1)
        lam = (vp0 if wave == 'P' else vs0)/f
        r10 = radius(wave, par, 0.1, L)
        res[f'{wave}_{par}_{L}'] = dict(L=L, L_over_lambda=L/lam, eps_crit_pos=cp,
                                       eps_crit_neg=cm, radius_eps10=r10)
        s = f'{wave} {par:3s} L={L:4d} m L/lam={L/lam:4.2f} rho(K)@+10%={r10:6.3f} eps_crit+={cp:+.3f} eps_crit-={cm:+.3f}'
        print(s, flush=True); lines.append(s)
json.dump(dict(vp0=vp0, vs0=vs0, rho0=rho0, f=f, dz=dz, Lin=Lin, npml=npml), open(f'{OUT}/params.json', 'w'), indent=1)
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)
open(f'{OUT}/log.txt', 'w').write('\n'.join(lines) + f'\nelapsed {time.time()-t0:.1f} s\n')
