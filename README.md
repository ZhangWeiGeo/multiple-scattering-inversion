# Elastic multiple-scattering inversion with a truncated Born series

This repository contains the code, the run settings and the basic results of the paper

> Wei Zhang and Mauricio D. Sacchi, *Multiple-scattering waveform inversion based on a truncated Born series*,
> Journal of Computational Physics (under review).

## Basic principle

**Truncated Born series.** The wave equation in the background model $`\mathbf{m}_0`$ is
$`\mathbf{L}_0\mathbf{U}_0=\mathbf{F}`$, with Green's function $`\mathbf{G}_0`$. A model perturbation $`\delta\mathbf{m}`$
changes the wave operator by $`\delta\mathbf{L}=\sum_i \delta m_i\,\mathbf{L}_{m_i}`$, which is linear in
$`\delta\mathbf{m}`$. The total wavefield satisfies the Lippmann-Schwinger equation
$`\mathbf{U}=\mathbf{U}_0+\mathbf{G}_0[\delta\mathbf{L}\,\mathbf{U}]`$, and its Born (Neumann) series is

$$
\mathbf{U}=\sum_{n=0}^{\infty}\mathbf{U}_n ,\qquad
\mathbf{U}_n=\mathbf{G}_0\big[\delta\mathbf{L}\,\mathbf{U}_{n-1}\big]=(\mathbf{G}_0\delta\mathbf{L})^n\mathbf{U}_0 ,
$$

where $`\mathbf{U}_n`$ is the wavefield scattered exactly $`n`$ times. Truncating the series at order $`N`$ gives the
forward operator of the inversion

$$
\mathbf{d}_{pre}^{(N)}(\delta\mathbf{m})=\mathbf{S}\sum_{n=1}^{N}\mathbf{U}_n ,
$$

with $`\mathbf{S}`$ the sampling at the receivers. For $`N=1`$ this is the conventional linearized (single-scattering)
Born inversion; for $`N\ge 2`$ the predicted data also contain the multiply scattered waves. Each order costs one more
wave-equation solve, because $`\mathbf{U}_n`$ is computed from $`\mathbf{U}_{n-1}`$ with the background solver.

**Objective and gradient.** The objective function is
$`E^{(N)}=\tfrac12\Vert\mathbf{d}_{pre}^{(N)}-\mathbf{d}_{obs}\Vert^2`$. The adjoint wavefield $`\mathbf{V}_0`$ is the
back-propagated data residual, $`\mathbf{L}_0^{\dagger}\mathbf{V}_0=\mathbf{S}^{\dagger}\mathbf{d}_{res}`$, and the
scattered adjoint wavefields follow the same recursion,
$`\mathbf{V}_q=\mathbf{G}_0^{\dagger}\delta\mathbf{L}^{\dagger}\mathbf{V}_{q-1}`$. The gradient is the sum of the
cross-correlations of every forward field $`\mathbf{U}_p`$ with every adjoint field $`\mathbf{V}_q`$ with
$`p+q\le N-1`$

$$
\frac{\partial E^{(N)}}{\partial\,\delta m_i}(\mathbf{x}')=
\sum_{p=0}^{N-1}\sum_{q=0}^{N-1-p}\int d\mathbf{x}_s\int d\omega\;
\big[\mathbf{L}_{m_i}(\mathbf{x}')\,\mathbf{U}_p(\mathbf{x}',\omega,\mathbf{x}_s)\big]^{\dagger}\,
\mathbf{V}_q(\mathbf{x}',\omega,\mathbf{x}_s).
$$

In the time domain, the frequency integral is the zero-lag cross-correlation of the time-domain fields. The
third-order inversion ($`N=3`$) has six gradient terms:

| (a) $`\mathbf{U}_0\,\mathbf{V}_0`$ | (b) $`\mathbf{U}_1\,\mathbf{V}_0`$ | (c) $`\mathbf{U}_0\,\mathbf{V}_1`$ |
|:---:|:---:|:---:|
| <img src="gradient_schematic/schematic_a.png" width="260"> | <img src="gradient_schematic/schematic_b.png" width="260"> | <img src="gradient_schematic/schematic_c.png" width="260"> |
| **(d) $`\mathbf{U}_2\,\mathbf{V}_0`$** | **(e) $`\mathbf{U}_1\,\mathbf{V}_1`$** | **(f) $`\mathbf{U}_0\,\mathbf{V}_2`$** |
| <img src="gradient_schematic/schematic_d.png" width="260"> | <img src="gradient_schematic/schematic_e.png" width="260"> | <img src="gradient_schematic/schematic_f.png" width="260"> |

Dashed arrows are forward wavefields $`\mathbf{U}_p`$ from the source $`\mathbf{x}_s`$, solid arrows are adjoint
wavefields $`\mathbf{V}_q`$ from the receiver $`\mathbf{x}_r`$, and the dark body marks the gradient point
$`\mathbf{x}'`$. (a) is the gradient of linearized inversion. (b) and (c) are added by the second-order inversion: the
wave is scattered once by another anomaly on the source side (b) or on the receiver side (c) before the correlation.
(d)-(f) are added by the third-order inversion, with two scattering events before the correlation: both on the source
side (d), one on each side (e), or both on the receiver side (f). These terms let the inversion use the energy
of multiply scattered waves, which linearized inversion treats as noise.

**Inversion.** The unknowns are the relative perturbations $`r_p=\delta v_p/v_{p0}`$, $`r_s=\delta v_s/v_{s0}`$ and
$`r_\rho=\delta\rho/\rho_0`$ of the 2-D isotropic elastic medium. The objective is minimized with L-BFGS (memory 40)
and a weak Wolfe line search, without forming the Jacobian or the Hessian; the starting model is the first
linearized iteration.

**Implementation.** Displacement-stress staggered-grid finite differences (12th-order L1-optimized spatial operators,
second-order time stepping, C-PML), on the GPU with CuPy and CUDA kernels. The strains and accelerations of the
forward displacement fields needed by the gradient are stored on the GPU.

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
| `gradient_schematic/` | schematics of the six gradient terms of N = 3 shown above (`python make_schematic.py`) |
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

Apart from the schematics above, figures are not stored in the repository. Draw the figures of the numerical examples, one image or curve per file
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
