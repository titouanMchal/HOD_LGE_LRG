"""
Test: recompute the chi2 of our six fits at their best-fit point, and compare it with the saved value.

The model uses the same random numbers at each call, so the two values must be equal. If they are different, the code, the
software versions or the input files have changed. Run this test before a new fit if you have changed something.

Usage, on a compute node (about 5 minutes for the three fits of one redshift, after bash copy_box.sh 0.5):
    python check_best_fits.py configs/lrg_z0.5.yaml configs/lge_z0.5.yaml configs/joint_z0.5.yaml
"""
import sys
import numpy as np
import yaml
import fit_hod

# Directory of our fits, and name of each of them
HOD_DIR = '/global/cfs/cdirs/desi/users/titouan/these/hod'
ARCHIVE = {'lrg_z0.5': 'lrg_z0.4-0.6', 'lge_z0.5': 'lge_z0.4-0.6_qso', 'joint_z0.5': 'lge_z0.4-0.6_qso_joint',
           'lrg_z0.8': 'lrg_z0.6-0.8_v2', 'lge_z0.8': 'lge_z0.6-0.8_qso', 'joint_z0.8': 'lge_z0.6-0.8_qso_joint'}

all_ok = True
for config_file in sys.argv[1:]:
    name = config_file.split('/')[-1].replace('.yaml', '')
    config = yaml.safe_load(open(config_file))
    archived = np.load(f'{HOD_DIR}/{ARCHIVE[name]}/fit_result.npz', allow_pickle=True)
    fit_hod.model = None  # free the memory of the previous box
    fit_hod.model, fit_hod.blocks = fit_hod.build_model(config)
    chi2_wp, chi2_n, wp, info = fit_hod.compute_chi2(archived['best_fit'])
    # same chi2 to better than 0.01?
    ok = abs(chi2_wp - float(archived['chi2_best'])) < 0.01
    all_ok = all_ok and ok
    print(f'{name}: chi2 = {chi2_wp:.4f}, archived {float(archived["chi2_best"]):.4f}, '
          f'f_ic = {info["f_ic"]:.4f}, archived {float(archived["fic_best"]):.4f} -> {"OK" if ok else "DIFFERENT"}', flush=True)
print('all checks passed' if all_ok else 'SOME CHECKS FAILED')
