"""
Noise of the simulation box: covariance of wp(rp) measured in many small AbacusSummit boxes (500 Mpc/h).

The model is computed in ONE box of 2000 Mpc/h, which has its own cosmic variance. The errors of the data are small
(about 1 %), so this noise must be added to the covariance of the data. We populate independent small boxes with the same
HOD, down-sampled to the density of the data, and take the covariance of their wp. fit_hod.py then divides it by the ratio
of the volumes, 64 = (2000 / 500)^3.

You do not need to run this script to repeat our fits: its results are already in the files box_cov of the configs.

Usage, on a compute node (about 1 h for 500 boxes):
    python box_covariance.py LRG 0.6-0.8 500        tracer, redshift bin, number of boxes
Output: $SCRATCH/HOD_LGE_LRG/box_covariance_LRG_z0.8.npz
"""
import os
import sys
import numpy as np
from fit_hod import load_nbar
from hod_model import load_box, slot_params, wp_box

# Measurements (for the density and the rp bins), and small boxes prepared for AbacusHOD
DATA_DIR = '/global/cfs/cdirs/desi/users/titouan/these/hod/inputs_HOD_LGE_LRG'
SIM_DIR = '/global/cfs/cdirs/desi/cosmosim/Abacus/small/'
SUBSAMPLE_DIR = '/global/cfs/cdirs/desi/users/sihany/summit_subsamples_cleaned_small/'
NTHREAD = 64
# Snapshot used for each redshift bin
ZSNAP = {'0.4-0.6': 0.5, '0.6-0.8': 0.8}
# LRG HOD of Yuan et al. 2024 (table 3, "wp + n"): logM_cut, logM1, sigma, alpha, kappa.
# We also use it for the LGE, with the density of the LGE: their box noise is then overestimated (about 1.5 times in
# variance), with a small effect on the chi2.
YUAN_HOD = {'0.4-0.6': [12.89, 14.08, 0.27, 1.20, 0.65], '0.6-0.8': [12.78, 13.94, 0.23, 1.07, 0.55]}

if __name__ == '__main__':
    tracer, zbin, nboxes = sys.argv[1], sys.argv[2], int(sys.argv[3])
    zsnap = ZSNAP[zbin]
    nbar = load_nbar(DATA_DIR, tracer, zbin)
    edges = np.load(f'{DATA_DIR}/wp_LRG_z0.6-0.8_NGC.npz')['rp_edges']
    rp_edges = np.append(edges[:, 0], edges[-1, 1])  # all the bins of the data, 0.01 - 80 Mpc/h
    output = os.path.join(os.environ['SCRATCH'], 'HOD_LGE_LRG', f'box_covariance_{tracer}_z{zsnap}.npz')
    os.makedirs(os.path.dirname(output), exist_ok=True)

    wp_boxes = []  # wp of each box
    phases = []    # number of each box
    # The small boxes are numbered from ph3000 to ph4999. Some of them do not exist: we take the first nboxes available.
    for phase in range(3000, 5000):
        if len(wp_boxes) == nboxes:
            break
        sim_name = f'AbacusSummit_small_c000_ph{phase}'
        if not os.path.isdir(f'{SUBSAMPLE_DIR}/{sim_name}/z{zsnap:.3f}') or not os.path.isdir(f'{SIM_DIR}/{sim_name}'):
            continue
        # force_mt = False: files made for LRG only, 6 times lighter than the multi-tracer files
        sim = {'sim_name': sim_name, 'sim_dir': SIM_DIR, 'subsample_dir': SUBSAMPLE_DIR, 'force_mt': False}
        tracers = {'LRG': slot_params(YUAN_HOD[zbin], 1.)}
        try:
            ball = load_box(sim, zsnap, tracers)
        except Exception as error:  # missing or unreadable file: go to the next box
            print(sim_name, 'skipped:', error, flush=True)
            continue
        # Same method as HODModel.populate: keep a fraction 'ic' of the galaxies, to have the density of the data
        ngal, fsat = ball.compute_ngal(tracers=tracers, Nthread=NTHREAD)
        n_hod = ngal['LRG'] / ball.lbox**3
        tracers['LRG']['ic'] = min(1., nbar / n_hod)
        galaxies = ball.run_hod(tracers, want_rsd=True, Nthread=NTHREAD)['LRG']
        # Check the density. At z = 0.8, 16 boxes (ph3078-3085 and ph3170-3185) were prepared differently: their density
        # is 3 times too low and their small-scale wp 16 times too high. They must not enter the covariance.
        n_cat = len(galaxies['x']) / ball.lbox**3
        if abs(n_cat / min(nbar, n_hod) - 1.) > 0.1:
            print(f'{sim_name} excluded: density {n_cat:.2e}, expected {min(nbar, n_hod):.2e}', flush=True)
            continue
        wp_boxes.append(wp_box(galaxies, None, rp_edges, ball.lbox, NTHREAD))
        phases.append(phase)
        print(f'{len(wp_boxes)} / {nboxes}: {sim_name}', flush=True)

    # cov_small is the covariance of wp in ONE small box. The division by 64 is done in fit_hod.py (load_box_cov).
    np.savez(output, rp_edges=rp_edges, wp_boxes=wp_boxes, phases=phases, cov_small=np.cov(np.array(wp_boxes).T))
    print('saved', output)
