#!/bin/bash
# All runs of the paper, one after another on one GPU.  On a cluster, submit each line as its own GPU job instead
# (each inversion line is independent; the first job of a model makes the data cache, the others wait for it).
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)

cd "$ROOT/t_lsm/10-dot-born-series"      && python 10_dot_test_born_series.py
cd "$ROOT/t_lsm/100-inv-L-born-gradient" && python 10_gradient_terms_N3.py snr=15 pml=60 nyq=2
for N in 1 2 3 4 5 6; do
    cd "$ROOT/t_lsm/120-inv-L-born-order"  && python 10_lsm_L_born_order.py  $N noise=wavelet
    cd "$ROOT/t_lsm/130-inv-BP-born-order" && python 10_lsm_BP_born_order.py $N noise=wavelet
done
cd "$ROOT/t_lsm/120-inv-L-born-order" && python 20_shot_mid_it.py
cd "$ROOT/figures" && python 17_paper_born_figs_120_130.py
