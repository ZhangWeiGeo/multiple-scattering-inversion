# Elastic multiple-scattering inversion with a truncated Born series

This repository contains the code, the run settings and the basic results of the paper

> Wei Zhang and Mauricio D. Sacchi, *Multiple-scattering waveform inversion based on a truncated Born series*,
> Journal of Computational Physics (under review).

## What the code does

Conventional linearized (Born) inversion models only single scattering. Here the forward operator is the Born series
of the elastic wave equation truncated at order N, so the predicted data contain waves scattered up to N times by the
model perturbation. For N = 1 the method is the conventional linearized inversion.

- **Forward modeling**: 2-D isotropic elastic wave equation (vp, vs, rho), velocity-stress staggered-grid finite
  differences, 12th-order L1-optimized spatial operators, second-order time stepping, C-PML boundaries.
  Everything runs on the GPU with CuPy and CUDA kernels.
- **Truncated Born operator**: the scattered wavefield of order n is computed from the field of order n - 1 with one
  wave-equation solve, so a forward evaluation of order N needs N + 1 solves per shot.
- **Gradient**: adjoint-state method for every scattering order; the gradient of order N is the sum of the
  correlations between the source-side and receiver-side scattered fields (for N = 3, six terms).
- **Optimization**: L-BFGS (memory 40) with a weak Wolfe line search; matrix-free, no explicit Jacobian or Hessian.
- **Unknowns**: relative perturbations r_p = dvp / vp0, r_s = dvs / vs0, r_rho = drho / rho0 with respect to a smooth
  background.

## Requirements

- An NVIDIA GPU with at least 20 GB of memory and CUDA (the paper runs used a 20 GB slice of an A100).
- Python 3.9 or newer with NumPy, SciPy, Matplotlib and CuPy (`requirements.txt`).

```bash
conda create -n tborn python=3.9
conda activate tborn
pip install -r requirements.txt      # choose the CuPy package that matches your CUDA version, e.g. cupy-cuda12x
```

The scripts for the table of Appendix B, the radiation patterns and the result plots run on the CPU.

## Repository layout

| Folder | Content |
|---|---|
| `src/` | elastic FD solver (`Wave_elastic_2D.py`), FD coefficients (`FD_coefficients_stagger.py`, `fd_stencils/`), model and acquisition classes (`Born_L_model_2D.py`, `Born_BP_model_2D.py`), inversion utilities (`born_lsm_utils.py`) |
| `kernel/` | CUDA kernels (CuPy raw kernels) |
| `models/` | BP 1997 velocity model, 751 x 161 grid, 20 m |
| `t_lsm/01-mod-L-model/`, `t_lsm/01-mod-BP-model/` | true models, smooth backgrounds and noisy observed data |
| `t_lsm/10-dot-born-series/` | dot-product (adjoint) tests of the truncated Born operators |
| `t_lsm/100-inv-L-born-gradient/` | the gradient terms of N = 3 at the first iteration |
| `t_lsm/120-inv-L-born-order/` | inversions of the L-shaped model, N = 1 to 6 |
| `t_lsm/130-inv-BP-born-order/` | inversions of the BP 1997 model, N = 1 to 6 |
| `figures/` | scripts for the figures of the numerical examples |
| `radiation/` | radiation patterns of the vp, vs and rho perturbations |
| `schematic/` | TikZ sources of the scattering schematics (Figure 1) |
| `appendixB/` | spectral radius of the Born-Neumann series for a layer (table of Appendix B) |
| `run_paper.sh` | all runs of the paper, one after another |

Every script writes its output into a folder with the name of the script, next to the script.

## Reproducing the paper

```bash
# adjoint tests
cd t_lsm/10-dot-born-series && python 10_dot_test_born_series.py && cd ../..

# inversions (one GPU job per order N; the first job also makes the data)
cd t_lsm/120-inv-L-born-order  && python 10_lsm_L_born_order.py  1 noise=wavelet && cd ../..
cd t_lsm/130-inv-BP-born-order && python 10_lsm_BP_born_order.py 1 noise=wavelet && cd ../..
#   ... the same for N = 2 to 6, or run everything with:  bash run_paper.sh

# gradient terms of N = 3
cd t_lsm/100-inv-L-born-gradient && python 10_gradient_terms_N3.py snr=15 pml=60 nyq=2 && cd ../..

# figures, radiation patterns, schematics, table of Appendix B
cd figures    && python 17_paper_born_figs_120_130.py && cd ..
cd radiation  && python plot_radiation_patterns1.py && python plot_radiation_patterns2.py && cd ..
cd schematic  && pdflatex figure1a.tex && pdflatex figure1b.tex && pdflatex figure1c.tex && cd ..
cd appendixB  && python appB_table.py && cd ..
```

Settings of the paper (script defaults): Ricker wavelet 10 Hz, dt = 2 ms, 4 s records, 10 shots, receivers at the
surface (ux and uz), band-limited noise with SNR 15 dB, C-PML 60 cells, L-BFGS memory 40, weak Wolfe line search
(c1 = 1e-4, c2 = 0.9), at most 160 iterations (stop when the data residual reaches the noise level), no
preconditioner, starting model = first linearized iteration.

Run time of one inversion (160 iterations, 20 GB A100 slice): L model about 2.7 h for N = 1, 4.4 h for N = 2,
6.1 h for N = 3 and 7.4 h for N = 4; the BP model takes about 1.2 times longer.

## Results included

The basic results of the paper runs are in the folders where the scripts write them, so the figures can be drawn
without any new run:

| Folder | Files |
|---|---|
| `t_lsm/120-inv-L-born-order/10_lsm_L_born_order/wavelet/` | `setup/setup.npz` (true model, background, wavelet, acquisition), `log.txt`, `paper_figure_data.npz` (models of iteration 100, uz records of the middle shot) |
| `.../wavelet/step_wolfe/order<N>/`, N = 1-6 | `model_final.npz` (final r_p, r_s, r_rho), `history.json` (objective, data residual, model errors, correlations, step lengths and run time of every iteration), `log.txt` |
| `t_lsm/130-inv-BP-born-order/10_lsm_BP_born_order/wavelet/` | the same for the BP model; `paper_figure_data.npz` (models of iteration 160, density correlation, uz records) |
| `t_lsm/100-inv-L-born-gradient/10_gradient_terms_N3/snr15_nyq2_pml60/` | the six gradient terms of N = 3 (`terms_nyq2.npz`) |
| `t_lsm/10-dot-born-series/10_dot_test_born_series/` | dot-product test (`dot_test.npz`, `log.txt`) |
| `appendixB/appB_table/` | critical relative perturbations of the table of Appendix B (`log.txt`, `results.json`) |

Figures are not stored in the repository. Draw the figures of the numerical examples, one image or curve per file
and in the format of the paper, from the included results:

```bash
cd figures && python plot_basic_results.py        # -> figures/plot_basic_results/{L,BP,grad}/
```

The model snapshots and the full shot records (about 700 MB) are not included; `17_paper_born_figs_120_130.py`
draws the same figures after a complete rerun.

## BP model

`models/bp-1997-751-161.bin` is part of the BP 1997 model (Etgen and Regone, 1998, *Strike shooting, dip shooting,
widepatch shooting: does prestack depth migration care? A model study*, SEG Technical Program Expanded Abstracts,
66-69). Please cite that paper when you use the model.

## Citation

Please cite the paper when you use this code (`CITATION.cff`).

## License

MIT, see `LICENSE`.
