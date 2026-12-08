"""
plot_utils.py -- Visualisation helpers for 2-D acoustic FWI tests.

All functions save a PNG and print the path.  No display is required
(backend is set to 'Agg' at import time).

Array convention throughout:  [nz, nx]  (C-contiguous, z first).
Inputs: spatial axes in metres, time axes in seconds.

Figure rules (applied by every helper)
--------------------------------------
  (1) at most 3 subplots per figure (images and curves); large axis labels
  (2) curve plots: one axes per figure, large legend / title / labels / ticks
  (3) 2-D plots: horizontal axis on top; spatial axes in km when the extent
      exceeds 3000 m (otherwise m); time axes in s when longer than 1 s
      (otherwise ms)
"""

import numpy as np
import cupy as cp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# Global figure style
# =============================================================================
LEGEND_FS       = 14
MAX_PANELS      = 3
KM_THRESHOLD_M  = 3000.0
S_THRESHOLD_S   = 1.0

plt.rcParams.update({
    'font.size':        13,
    'axes.titlesize':   15,
    'axes.labelsize':   15,
    'xtick.labelsize':  13,
    'ytick.labelsize':  13,
    'legend.fontsize':  LEGEND_FS,
    'figure.titlesize': 16,
    'lines.linewidth':  1.8,
})

# (5) curve comparisons: no curve may hide another.  Reference = thick translucent
# gray solid line drawn underneath; compared curves = thinner colour-blind-safe
# (Okabe-Ito) coloured dashed / dotted / dash-dot lines drawn on top.
# Use CURVE_STYLES[0] for the reference and CURVE_STYLES[1:] for the others.
CURVE_STYLES = [
    dict(color='0.45',    ls='-',              lw=5.0, alpha=0.45, zorder=1),   # reference
    dict(color='#0072B2', ls=(0, (6, 3)),      lw=2.2, zorder=3),               # blue, dashed
    dict(color='#D55E00', ls=(0, (1.5, 1.5)),  lw=2.6, zorder=4),               # vermillion, dotted
    dict(color='#009E73', ls=(0, (8, 3, 2, 3)), lw=2.2, zorder=2),              # green, dash-dot
]


# =============================================================================
# Internal helpers
# =============================================================================
def array_to_numpy(array):
    """Convert a CuPy array / list / NumPy array to a NumPy array."""
    if isinstance(array, (list, tuple)):
        output = np.asarray(array)
    elif isinstance(array, cp.ndarray):
        output = cp.asnumpy(array)
    elif isinstance(array, np.ndarray):
        output = array
    else:
        raise RuntimeError(f"Unsupported array type: {type(array)}")
    return output


def space_unit(*axes_m):
    """(scale, unit) for spatial axes in metres: km if any extent exceeds 3000 m, else m."""
    extent = max(float(np.ptp(np.asarray(a, dtype=np.float64))) for a in axes_m)
    return (1.0e-3, 'km') if extent > KM_THRESHOLD_M else (1.0, 'm')


def time_unit(t_axis_s):
    """(scale, unit) for a time axis in seconds: s if longer than 1 s, else ms."""
    return (1.0, 's') if float(np.max(t_axis_s)) > S_THRESHOLD_S else (1.0e3, 'ms')


def _km(axis):
    """Metres -> kilometres (kept for backward compatibility; prefer space_unit)."""
    return np.asarray(axis, dtype=np.float64) / 1000.0


def _xaxis_top(ax, xlabel):
    """Put the horizontal axis (ticks + label) on top, seismic-section style."""
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.set_xlabel(xlabel)


def _check_panels(n):
    if n > MAX_PANELS:
        raise ValueError(f"at most {MAX_PANELS} panels per figure (got {n}); split into several figures")


def _clip(arr, perc=98):
    v = np.percentile(np.abs(arr), perc)
    return np.clip(arr, -v, v), v


def _save(fig, save_path, **kw):
    fig.savefig(save_path, dpi=150, **kw)
    plt.close(fig)
    print(f"  saved: {save_path}")


# =============================================================================
# Shot gathers
# =============================================================================

def plot_shot_gather(data, t_axis, r_axis, title, save_path, perc=98,
                     r_label='Receiver x'):
    """Plot one shot gather (lt, nr); receiver axis on top, units chosen automatically."""
    xs, xu = space_unit(r_axis)
    ts, tu = time_unit(t_axis)
    r_ax, t_ax = np.asarray(r_axis) * xs, np.asarray(t_axis) * ts
    r_label = r_label.split('[')[0].strip()
    data = array_to_numpy(data)
    _, vmax = _clip(data, perc)
    vmax = vmax if vmax > 0 else 1.0

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(data, aspect='auto', cmap='gray', vmin=-vmax, vmax=vmax,
                   extent=[r_ax[0], r_ax[-1], t_ax[-1], t_ax[0]])
    _xaxis_top(ax, f'{r_label} [{xu}]')
    ax.set_ylabel(f'Time [{tu}]')
    ax.set_title(title, pad=40)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    _save(fig, save_path)


def plot_gather_row(recordings_dict, t_axis, r_axis, save_path, title='', perc=98):
    """1 row × N (≤3) shot gathers; all panels use the clip of the first entry."""
    labels   = list(recordings_dict.keys())
    n_panels = len(labels)
    _check_panels(n_panels)
    xs, xu = space_unit(r_axis)
    ts, tu = time_unit(t_axis)
    r_ax, t_ax = np.asarray(r_axis) * xs, np.asarray(t_axis) * ts

    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7.5), squeeze=False)
    axes = axes[0]
    _, clip_value = _clip(array_to_numpy(recordings_dict[labels[0]]), perc)
    clip_value = clip_value if clip_value > 0 else 1.0
    imshow_kw  = dict(aspect='auto', cmap='gray', vmin=-clip_value, vmax=clip_value,
                      extent=[r_ax[0], r_ax[-1], t_ax[-1], t_ax[0]])

    for ax, label in zip(axes, labels):
        im = ax.imshow(array_to_numpy(recordings_dict[label]), **imshow_kw)
        ax.set_title(label, pad=40)
        _xaxis_top(ax, f'Receiver x [{xu}]')
        ax.set_ylabel(f'Time [{tu}]')
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _save(fig, save_path, bbox_inches='tight')


# =============================================================================
# Models / images
# =============================================================================

def plot_models(vp_dict, x_axis, z_axis, title, save_path,
                cmap='jet', vmin=None, vmax=None,
                sx_arr=None, sz_arr=None, gx_arr=None, gz_arr=None):
    """
    Plot one to three 2-D velocity models side by side (shared colour scale).

    Optional source (red stars) / receiver (white triangles) positions in
    grid-point units are overlaid on every panel.
    """
    labels   = list(vp_dict.keys())
    n_panels = len(labels)
    _check_panels(n_panels)
    arrs     = [array_to_numpy(vp_dict[k]) for k in labels]
    vmin     = min(a.min() for a in arrs) if vmin is None else vmin
    vmax     = max(a.max() for a in arrs) if vmax is None else vmax
    nz, nx   = arrs[0].shape
    width    = 7.0 * n_panels * min(2.0, max(0.8, nx / nz)) / 1.2

    s, u = space_unit(x_axis, z_axis)
    x_ax, z_ax = np.asarray(x_axis) * s, np.asarray(z_axis) * s
    extent = [x_ax[0], x_ax[-1], z_ax[-1], z_ax[0]]
    dxp = x_ax[1] - x_ax[0] if len(x_ax) > 1 else 1.0
    dzp = z_ax[1] - z_ax[0] if len(z_ax) > 1 else 1.0

    fig, axes = plt.subplots(1, n_panels, figsize=(width, 5.5), squeeze=False)
    axes = axes[0]
    for ax, label, arr in zip(axes, labels, arrs):
        im = ax.imshow(arr, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
        if gx_arr is not None:
            ax.plot(np.asarray(gx_arr) * dxp, np.asarray(gz_arr) * dzp, 'w^', ms=3, alpha=0.6)
        if sx_arr is not None:
            ax.plot(np.asarray(sx_arr) * dxp, np.asarray(sz_arr) * dzp, 'r*', ms=12)
        ax.set_title(label, pad=40)
        _xaxis_top(ax, f'x [{u}]')
        ax.set_ylabel(f'z [{u}]')
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label='m/s')

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _save(fig, save_path)


def plot_image(arr, x_axis, z_axis, title, save_path, cmap='gray', label='', perc=98):
    """Plot one 2-D field (gradient, RTM image, ...) with a symmetric clipped colour scale."""
    arr = array_to_numpy(arr)
    _, vmax = _clip(arr, perc)
    vmax = vmax if vmax > 0 else 1.0
    nz, nx = arr.shape
    s, u = space_unit(x_axis, z_axis)
    x_ax, z_ax = np.asarray(x_axis) * s, np.asarray(z_axis) * s

    fig, ax = plt.subplots(figsize=(min(15, max(7, 6.5 * nx / nz)), 6))
    im = ax.imshow(arr, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax,
                   extent=[x_ax[0], x_ax[-1], z_ax[-1], z_ax[0]])
    _xaxis_top(ax, f'x [{u}]')
    ax.set_ylabel(f'z [{u}]')
    ax.set_title(title, pad=40)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=label)
    fig.tight_layout()
    _save(fig, save_path)


def plot_image_row(image_dict, x_axis, z_axis, save_path, title='', cmap='gray', perc=98,
                   shared_clip=False, hlines=None):
    """
    1 row × N (≤3) panels of 2-D images.

    shared_clip : use the clip of the first image for all panels (direct comparison)
    hlines      : optional depths [m] drawn as sparse red dashed lines on every panel
    """
    labels   = list(image_dict.keys())
    n_panels = len(labels)
    _check_panels(n_panels)
    s, u = space_unit(x_axis, z_axis)
    x_ax, z_ax = np.asarray(x_axis) * s, np.asarray(z_axis) * s
    _, clip0 = _clip(array_to_numpy(image_dict[labels[0]]), perc)

    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6), squeeze=False)
    axes = axes[0]
    for ax, label in zip(axes, labels):
        arr = array_to_numpy(image_dict[label])
        vmax = clip0 if shared_clip else _clip(arr, perc)[1]
        vmax = vmax if vmax > 0 else 1.0
        im = ax.imshow(arr, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=[x_ax[0], x_ax[-1], z_ax[-1], z_ax[0]])
        for zl in (hlines or []):          # sparse thin dashes: reflector stays visible between dashes
            ax.axhline(zl * s, color='r', ls=(0, (6, 14)), lw=1.0)
        ax.set_title(label, pad=40)
        _xaxis_top(ax, f'x [{u}]')
        ax.set_ylabel(f'z [{u}]')
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _save(fig, save_path)


def plot_snapshot_row(snapshot_dict, pml_dict, dx, dz, time_s, save_path, title='', perc=99.5):
    """
    1 row × N (≤3) wavefield snapshots on the padded grid (e.g. one per ABC).

    snapshot_dict : {label: np.ndarray (nnz, nnx)}
    pml_dict      : {label: pml_obj} -- the dashed rectangle marks the inner model
    Axes are in m / km measured from the inner-model origin (PML region < 0).
    """
    labels = list(snapshot_dict.keys())
    _check_panels(len(labels))
    fig, axes = plt.subplots(1, len(labels), figsize=(7 * len(labels), 6.5), squeeze=False)
    axes = axes[0]
    vmax = np.percentile(np.concatenate([np.abs(snapshot_dict[k]).ravel() for k in labels]), perc)
    vmax = vmax if vmax > 0 else 1.0
    for ax, label in zip(axes, labels):
        pml = pml_dict[label]
        nnz, nnx = snapshot_dict[label].shape
        bu, bl   = int(pml.bu), int(pml.bl)
        nz, nx   = pml.inner_N_list
        x_m = (np.arange(nnx) - bl) * dx
        z_m = (np.arange(nnz) - bu) * dz
        s, u = space_unit(x_m, z_m)
        ax.imshow(snapshot_dict[label], cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto',
                  extent=[x_m[0] * s, x_m[-1] * s, z_m[-1] * s, z_m[0] * s])
        ax.add_patch(plt.Rectangle((0, 0), (nx - 1) * dx * s, (nz - 1) * dz * s,
                                   fill=False, ec='k', ls='--', lw=1.2))
        ax.set_title(f'{label}', pad=40)
        _xaxis_top(ax, f'x [{u}]')
        ax.set_ylabel(f'z [{u}]')
    fig.suptitle(title if title else f't = {time_s:.3f} s')
    fig.tight_layout()
    _save(fig, save_path)


# =============================================================================
# Wavelet (two single-axes curve figures)
# =============================================================================

def plot_wavelet(wavelet, dt, f0, save_path):
    """
    Save the wavelet (save_path) and its amplitude spectrum (save_path with
    '_spectrum' appended) as two separate single-axes figures.
    """
    lt   = len(wavelet)
    t    = np.arange(lt) * dt
    freq = np.fft.rfftfreq(lt, d=dt)
    spec = np.abs(np.fft.rfft(wavelet))
    ts, tu = time_unit(t)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(t * ts, wavelet, 'b', label=f'Ricker f0={f0} Hz, dt={dt*1e3:.3f} ms')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylabel('Amplitude')
    ax.set_title('Source wavelet', pad=40)
    ax.grid(True, alpha=0.4); ax.legend()
    _xaxis_top(ax, f'Time [{tu}]')
    fig.tight_layout()
    _save(fig, save_path)

    root, ext = (save_path.rsplit('.', 1) + ['png'])[:2]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(freq, spec, 'r', label=f'|S(f)|, dt={dt*1e3:.3f} ms')
    ax.axvline(f0, color='gray', ls='--', lw=1.2, label=f'f0={f0} Hz')
    ax.set_xlim(0, min(4 * f0, freq[-1]))
    ax.set_ylabel('Amplitude')
    ax.set_title('Amplitude spectrum', pad=40)
    ax.grid(True, alpha=0.4); ax.legend()
    _xaxis_top(ax, 'Frequency [Hz]')
    fig.tight_layout()
    _save(fig, f'{root}_spectrum.{ext}')


# =============================================================================
# PML attenuation (single 2-D image)
# =============================================================================

def plot_pml_attenuation(pml, save_path):
    """
    Visualise the absorbing boundary of any of the three PML types as one 2-D image
    (grid-index axes, horizontal axis on top).

    PML_sochacki   : ``attenuation_arr`` (α field, units 1/s)
    PML_sponge     : ``1 - attenuation_arr`` (per-step effective loss)
    PML_convolution: ``1 - b_z ⊗ b_x`` (combined per-step decay)

    In all cases the plotted field is ≥ 0 in the PML and 0 in the interior.
    """
    pml_type = pml.pml_type[:4]
    if pml_type == 'soch':
        arr        = cp.asnumpy(pml.attenuation_arr)
        cb_label   = 'α  [1/s]'
        type_label = 'PML_sochacki  α'
    elif pml_type == 'spon':
        arr        = 1.0 - cp.asnumpy(pml.attenuation_arr)
        cb_label   = '1 − taper'
        type_label = 'PML_sponge  (1−taper)'
    elif pml_type in ('cpml', 'conv'):
        nnz, nnx = pml.N_tuple
        bz = pml.b_z.reshape(nnz, 1).astype(np.float64)
        bx = pml.b_x.reshape(1, nnx).astype(np.float64)
        arr        = (1.0 - bz * bx).astype(np.float32)
        cb_label   = '1 − b_z·b_x'
        type_label = 'PML_convolution  (1−b)'
    else:
        raise TypeError(f"plot_pml_attenuation: unrecognised PML object {type(pml)}")

    nnz, nnx = arr.shape
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(arr, aspect='auto', cmap='hot_r', origin='upper', vmin=0, vmax=max(arr.max(), 1e-12))
    _xaxis_top(ax, 'ix'); ax.set_ylabel('iz')
    ax.set_title(f'{type_label}  shape=({nnz},{nnx})  max={arr.max():.4g}', pad=40)
    plt.colorbar(im, ax=ax, fraction=0.04, label=cb_label)
    fig.tight_layout()
    _save(fig, save_path)
