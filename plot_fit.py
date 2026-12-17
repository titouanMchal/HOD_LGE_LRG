"""
Figures of a fit: wp(rp) with the best-fit model, and the posterior of the HOD parameters.

Usage (a login node is fine):
    python plot_fit.py <fit_result.npz> <output directory>
for example:
    python plot_fit.py $SCRATCH/HOD_LGE_LRG/lrg_z0.8/fit_result.npz figures
Output: wp_<tracer>_z<bin>.png and posterior_<tracer>_z<bin>.png
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # write the figures in files, without opening a window
import matplotlib.pyplot as plt
from getdist import MCSamples, plots

COLORS = {'LRG': 'red', 'LGE': 'blue'}
LABELS = [r'\log M_{\rm cut}', r'\log M_1', r'\sigma', r'\alpha', r'\kappa']

fit = np.load(sys.argv[1], allow_pickle=True)
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
tracer = str(fit['tracer'])
name = f'{tracer}_z{fit["zbin"]}'

# One column for the auto-correlation, and one for the cross-correlation if it was fitted
titles = [f'{tracer} auto-correlation']
suffixes = ['']
colors = [COLORS[tracer]]
if 'wp_data_cross' in fit.files:
    name = name + '_joint'
    titles.append(r'LRG $\times$ LGE cross-correlation')
    suffixes.append('_cross')
    colors.append('purple')

# 1) wp(rp). Top: data and best-fit model, multiplied by rp to see all the scales. Bottom: relative difference.
fig, axes = plt.subplots(2, len(titles), figsize=(5.5 * len(titles), 6), sharex=True, squeeze=False,
                         gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.05})
first = 0  # position of the block in the model vector wp_best
for i in range(len(titles)):
    rp = fit['rp' + suffixes[i]]
    wp = fit['wp_data' + suffixes[i]]
    # total error: jackknife error of the data + noise of the simulation box
    cov = fit['cov_data' + suffixes[i]] + fit['cov_box' + suffixes[i]]
    error = np.sqrt(np.diag(cov))
    wp_model = fit['wp_best'][first:first + len(rp)]
    first += len(rp)
    top, bottom = axes[0, i], axes[1, i]
    top.errorbar(rp, rp * wp, rp * error, fmt='o', ms=4, color=colors[i], label='data')
    top.plot(rp, rp * wp_model, color='black', label='best-fit HOD')
    top.set_title(f'{titles[i]}, {fit["zbin"].item().replace("-", " < z < ")}')
    top.set_ylabel(r'$r_p \, w_p(r_p)$ [(Mpc/$h$)$^2$]')
    top.legend()
    top.grid(alpha=0.3)
    bottom.errorbar(rp, wp / wp_model - 1., error / wp_model, fmt='o', ms=4, color=colors[i])
    bottom.axhline(0., color='black')
    bottom.set_xscale('log')
    bottom.set_xlabel(r'$r_p$ [Mpc/$h$]')
    bottom.set_ylabel('data / model - 1')
    bottom.grid(alpha=0.3)
ndof = first - 5  # number of points - 5 free parameters
fig.suptitle(rf'$\chi^2$ / ndof = {float(fit["chi2_best"]):.1f} / {ndof}')
fig.savefig(f'{out_dir}/wp_{name}.png', dpi=150, bbox_inches='tight')

# 2) Posterior of the 5 parameters: 68 % and 95 % contours.
# 'ranges' gives the limits of the priors that the contours must not cross.
samples = MCSamples(samples=fit['samples'], weights=fit['weights'], names=list(fit['param_names']), labels=LABELS,
                    ranges={'sigma': [0., None], 'alpha': [0., None], 'kappa': [0., None]}, sampler='nested',
                    settings={'ignore_rows': 0})
plotter = plots.get_subplot_plotter()
plotter.triangle_plot(samples, filled=True, contour_colors=[COLORS[tracer]])
plotter.export(f'{out_dir}/posterior_{name}.png')
print('saved', f'{out_dir}/wp_{name}.png', 'and', f'{out_dir}/posterior_{name}.png')
