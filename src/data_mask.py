"""
data_mask.py -- 2D version of Elastic-3D/src/data_mask.py (2026-11-19, test 80-inv6-BP-born-order): data-domain
mask D that removes the direct wave and everything that arrives before it (diving / head waves at far offsets),
computed for one shot from the surface velocity.

For a receiver at distance r from the source, the direct wave arrives at
    t_d(r) = r / v_surf + t0,
with t0 the time of the wavelet peak (the source wavelet is delayed by t0).  The mask is
    0                                                     for t <= t_d + t_after,
    1/2 - 1/2 cos(pi (t - t_d - t_after) / t_taper)       for t_d + t_after < t < t_d + t_after + t_taper,
    1                                                     after.

The mask is applied to every data set that enters the misfit: the observed data, the predicted data (after
each Born-series modeling) and the residual before the adjoint, so that the misfit is
1/2 || D (d_pred - d_obs) ||^2 and its gradient is L^T D^T D (d_pred - d_obs), D = diag(mask).

Sample convention of Wave_elastic_2D: recordings[n] is the field at t_{n+1} = (n + 1) dt (record_shift = 1).
"""

import numpy as np


def direct_wave_mask(src_xz_m, rec_x_m, rec_z_m, dt, lt, v_surf, t0, t_after, t_taper, record_shift=1):
    """
    Mask (lt, nr), float32, of one shot.

    src_xz_m      : (x, z) of the source [m]
    rec_x_m/z_m   : receiver coordinates [m], arrays (nr,)
    dt, lt        : time step [s] and number of samples of the recordings
    v_surf        : velocity of the direct wave near the surface [m/s] (vp of the top layer)
    t0            : time of the wavelet peak [s]
    t_after       : length of the direct wave after its peak [s] (zero up to t_d + t_after)
    t_taper       : length of the cosine taper [s]
    record_shift  : recordings[n] is the field at (n + record_shift) dt (1 for Wave_elastic_2D)
    """
    # float64 only for the offsets / times of one (lt, nr) mask (built once per shot, outside every loop)
    r = np.sqrt((np.asarray(rec_x_m, np.float64) - src_xz_m[0]) ** 2
                + (np.asarray(rec_z_m, np.float64) - src_xz_m[1]) ** 2)
    t_start = r / v_surf + t0 + t_after                          # (nr,): end of the zero zone
    t = (np.arange(lt, dtype=np.float64) + record_shift) * dt    # (lt,)
    s = np.clip((t[:, None] - t_start[None, :]) / t_taper, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * s)).astype(np.float32)
