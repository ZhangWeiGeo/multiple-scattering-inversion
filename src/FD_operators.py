"""
FD_operators.py -- Python wrappers that bind the 2-D / 1-D CUDA FD kernels
(kernel/D2_fd_global.py), grid/block sizes, FD coefficients and spatial
intervals into simple callables  op(input, output[, ...]).

Array layout: [nz, nx]  (C-contiguous, z first).
Kernel arg order: (nnx_radius, nnz_radius) — x first as required by CUDA kernels.
N_list = [nnz_radius, nnx_radius],  d_list = [dz, dx].
"""
import numpy as np
import cupy  as cp


### ── D2_fd_global: 2nd-order operators ────────────────────────────────────

def build_fd_lap_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2 = cp.float32(1.0/dx/dx);  _idz2 = cp.float32(1.0/dz/dz)
    fd_lap_2D = lambda x, y: FD2d_dict['lap_2D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx2, _idz2, radius))
    return fd_lap_2D

def build_fd_dxx_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idx2 = cp.float32(1.0/dx/dx)
    fd_dxx_2D = lambda x, y: FD2d_dict['dxx_2D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx2, radius))
    return fd_dxx_2D

def build_fd_dzz_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idz2 = cp.float32(1.0/dz/dz)
    fd_dzz_2D = lambda x, y: FD2d_dict['dzz_2D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz2, radius))
    return fd_dzz_2D

def build_fd_dxx_dzz_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    """
    Build the fused dxx_dzz_2D operator.

    Returns a lambda (input, out_dxx, out_dzz) that reads the input
    array only once and writes both second derivatives in a single CUDA
    kernel launch — 2× less memory bandwidth than calling dxx/dzz separately.

    N_list : [nnz_radius, nnx_radius]
    d_list : [dz, dx]
    """
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2  = cp.float32(1.0 / dx / dx)
    _idz2  = cp.float32(1.0 / dz / dz)
    fd_dxx_dzz_2D = lambda x, y_dxx, y_dzz: FD2d_dict['dxx_dzz_2D'](
        grid, block,
        (x, y_dxx, y_dzz, coe_2_d,
         cp.int32(nnx_radius), cp.int32(nnz_radius),
         _idx2, _idz2, radius),
    )
    return fd_dxx_dzz_2D

def build_fd_dx_dz_dxx_dzz_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d, coe_2_d):
    """
    Build the fused dx_dz_dxx_dzz_2D operator (second-order C-PML).

    Returns a lambda (input, out_dx, out_dz, out_dxx, out_dzz): centered first
    derivatives (coe_1_d, standard coefficients) and second derivatives (coe_2_d)
    from a single read of the input.  len(coe_1_d) must equal len(coe_2_d).

    N_list : [nnz_radius, nnx_radius]
    d_list : [dz, dx]
    """
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    assert len(coe_1_d) == len(coe_2_d)
    radius = cp.int32(len(coe_2_d) - 1)
    _idx,  _idz  = cp.float32(1.0 / dx), cp.float32(1.0 / dz)
    _idx2, _idz2 = cp.float32(1.0 / dx / dx), cp.float32(1.0 / dz / dz)
    fd_dx_dz_dxx_dzz_2D = lambda x, y_dx, y_dz, y_dxx, y_dzz: FD2d_dict['dx_dz_dxx_dzz_2D'](
        grid, block,
        (x, y_dx, y_dz, y_dxx, y_dzz, coe_1_d, coe_2_d,
         cp.int32(nnx_radius), cp.int32(nnz_radius),
         _idx, _idz, _idx2, _idz2, radius),
    )
    return fd_dx_dz_dxx_dzz_2D

def build_fd_lap_2D_double(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2 = np.float64(1.0/dx/dx);  _idz2 = np.float64(1.0/dz/dz)
    fd_lap_2D_double = lambda x, y: FD2d_dict['lap_2D_double'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx2, _idz2, radius))
    return fd_lap_2D_double


### ── D2_fd_global: staggered-forward 1st-order operators ──────────────────
def build_fd_grad_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_grad_2D_forw = lambda x, y1, y2: FD2d_dict['grad_2D_forw'](grid, block, (x, y1, y2, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_grad_2D_forw

def build_fd_div_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_div_2D_forw = lambda x, y: FD2d_dict['div_2D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_div_2D_forw

def build_fd_dx_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_2D_forw = lambda x, y: FD2d_dict['dx_2D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_2D_forw

def build_fd_dz_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_2D_forw = lambda x, y: FD2d_dict['dz_2D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_2D_forw

### ── D2_fd_global: staggered-backward 1st-order operators ─────────────────

def build_fd_grad_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_grad_2D_back = lambda x, y1, y2: FD2d_dict['grad_2D_back'](grid, block, (x, y1, y2, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_grad_2D_back

def build_fd_div_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_div_2D_back = lambda x, y: FD2d_dict['div_2D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_div_2D_back

def build_fd_dx_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_2D_back = lambda x, y: FD2d_dict['dx_2D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_2D_back

def build_fd_dz_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_2D_back = lambda x, y: FD2d_dict['dz_2D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_2D_back

### ── D2_fd_global: centered 1st-order operators ───────────────────────────

def build_fd_grad_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_grad_2D = lambda x, y1, y2: FD2d_dict['grad_2D'](grid, block, (x, y1, y2, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_grad_2D

def build_fd_div_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_div_2D = lambda x, y: FD2d_dict['div_2D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_div_2D

def build_fd_dx_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_2D = lambda x, y: FD2d_dict['dx_2D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_2D

def build_fd_dz_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_2D = lambda x, y: FD2d_dict['dz_2D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_2D

### ── D2_fd_global: 1D operators ───────────────────────────────────────────

def build_fd_dx_1D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnx_radius, = N_list;  dx, = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_1D_forw = lambda x, y: FD2d_dict['dx_1D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), _idx, radius))
    return fd_dx_1D_forw

def build_fd_dx_1D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnx_radius, = N_list;  dx, = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_1D_back = lambda x, y: FD2d_dict['dx_1D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), _idx, radius))
    return fd_dx_1D_back

def build_fd_dxx_1D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnx_radius, = N_list;  dx, = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idx2 = cp.float32(1.0/dx/dx)
    fd_dxx_1D = lambda x, y: FD2d_dict['dxx_1D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), _idx2, radius))
    return fd_dxx_1D
