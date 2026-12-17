"""
HOD fit of wp(rp), with nested sampling (dynesty).

Usage, on a compute node (see submit_fit.sh):
    python fit_hod.py configs/lrg_z0.8.yaml
Output, in $SCRATCH/HOD_LGE_LRG/<name of the config file>/:
    fit_result.npz (posterior samples, best fit, data and model), dynesty.save (checkpoint), config.yaml (copy)
If the job is stopped by the time limit, submit it again with the same command: it restarts from dynesty.save.

The script has three parts:
    1) read the data and build their covariance,
    2) prior and likelihood: compare wp(rp) of the model (hod_model.py) with the data,
    3) nested sampling, then best fit and output file.

The model is slow (a few seconds per call), so several processes work at the same time. Each process loads its own copy of
the simulation box, and computes the likelihood of the points sent by dynesty.
"""
import os
import sys
import time
import shutil
import multiprocessing
from importlib.metadata import version
import numpy as np
import yaml
import dynesty
from scipy import stats
from hod_model import HODModel, PARAM_NAMES, box_directory

NJACK = 60                 # jackknife regions in each cap (NGC, SGC)
RPMIN, RPMAX = 0.14, 33.   # Mpc/h, we keep the 12 bins of rp between 0.148 and 32.6 Mpc/h

# Priors of Yuan et al. 2024 (arXiv:2306.06314, table 2): Gaussian (mean, std) truncated to [min, max].
# Only difference: our minimum for sigma is 0.001 instead of 0, to avoid a division by zero in N_cen.
PRIORS = {
    'logM_cut': (13.0, 1.0, 12.0, 13.8),
    'logM1': (14.0, 1.0, 12.5, 15.5),
    'sigma': (0.5, 0.5, 0.001, 3.0),
    'alpha': (1.0, 0.5, 0.0, 2.0),
    'kappa': (0.5, 0.5, 0.0, 10.0),
}


# ----------------------------------------------------------------------------------------------------------------------
# 1) Data and covariance
# ----------------------------------------------------------------------------------------------------------------------
def load_wp(data_dir, name, zbin):
    """
    Measured wp(rp) and its jackknife covariance, for the two caps together.
        name : 'LRG', 'LGE' or 'LRGxLGE'
        zbin : '0.4-0.6' or '0.6-0.8'
    The NGC and the SGC are averaged in each rp bin, with inverse-variance weights.
    """
    ngc = np.load(f'{data_dir}/wp_{name}_z{zbin}_NGC.npz')
    sgc = np.load(f'{data_dir}/wp_{name}_z{zbin}_SGC.npz')

    # keep the rp bins used in the fit
    edges = ngc['rp_edges']
    keep = (edges[:, 0] > RPMIN) & (edges[:, 1] < RPMAX)
    rp_edges = np.append(edges[keep, 0], edges[keep, 1][-1])
    cov_ngc = ngc['cov'][np.ix_(keep, keep)]
    cov_sgc = sgc['cov'][np.ix_(keep, keep)]

    # average of the two caps, and covariance of this average (the two caps are independent)
    a = (1. / np.diag(cov_ngc)) / (1. / np.diag(cov_ngc) + 1. / np.diag(cov_sgc))  # weight of the NGC
    b = 1. - a                                                                    # weight of the SGC
    wp = a * ngc['wp'][keep] + b * sgc['wp'][keep]
    cov = np.diag(a) @ cov_ngc @ np.diag(a) + np.diag(b) @ cov_sgc @ np.diag(b)
    return {'rp': ngc['rp'][keep], 'rp_edges': rp_edges, 'wp': wp, 'cov_data': cov}


def load_box_cov(filename, lbox):
    """
    Covariance of wp due to the noise of the simulation box, made by box_covariance.py with boxes of 500 Mpc/h.
    This noise decreases with the volume, so we rescale it to the volume of our box (side lbox).
    """
    box = np.load(filename)
    edges = box['rp_edges']
    keep = (edges[:-1] > RPMIN) & (edges[1:] < RPMAX)
    return box['cov_small'][np.ix_(keep, keep)] * (500. / lbox)**3


def load_nbar(data_dir, tracer, zbin):
    """Mean density of the data in the redshift bin, (h/Mpc)^3."""
    for line in open(f'{data_dir}/nbar.txt'):
        words = line.split()  # tracer, zmin, zmax, density
        if words[0] == tracer and f'{words[1]}-{words[2]}' == zbin:
            return float(words[3])
    raise ValueError(f'no density for {tracer} {zbin}')


def load_data(config, lbox):
    """
    List of data blocks: [auto] or [auto, cross]. Each block contains wp, its covariance and the inverse covariance.
    The fit treats the two blocks as independent: the covariance between the auto- and the cross-correlation is neglected.
    """
    auto = load_wp(config['data_dir'], config['tracer'], config['zbin'])
    auto['cov_box'] = load_box_cov(config['box_cov'], lbox)
    blocks = [auto]

    if config['use_cross']:
        cross = load_wp(config['data_dir'], 'LRGxLGE', config['zbin'])
        # Box noise of the cross-correlation (approximation): error = geometric mean of the LRG and LGE errors,
        # correlation between bins = the one of the LGE
        cov_lge = auto['cov_box']
        cov_lrg = load_box_cov(config['box_cov_lrg'], lbox)
        sigma = (np.diag(cov_lge) * np.diag(cov_lrg))**0.25
        corr = cov_lge / np.sqrt(np.outer(np.diag(cov_lge), np.diag(cov_lge)))
        cross['cov_box'] = corr * np.outer(sigma, sigma)
        blocks.append(cross)

    for block in blocks:
        # total covariance = errors of the data + noise of the box
        block['cov'] = block['cov_data'] + block['cov_box']
        nbins = len(block['wp'])
        # Hartlap factor: the inverse of a covariance estimated from a few realisations is biased
        hartlap = (NJACK - nbins - 2.) / (NJACK - 1.)
        block['inv_cov'] = hartlap * np.linalg.inv(block['cov'])
    return blocks


# ----------------------------------------------------------------------------------------------------------------------
# 2) Prior and likelihood
# ----------------------------------------------------------------------------------------------------------------------
# dynesty calls log_likelihood(theta) with the HOD parameters only. The box and the data are therefore global variables,
# filled once in each process by init_worker().
model = None   # HODModel
blocks = None  # data blocks


def check_files(config):
    """Stop now, with a clear message, if an input file is missing or if we are not allowed to read it."""
    paths = [config['data_dir'], config['box_cov'], config['box_cov_lrg'], config['fixed_lrg'],
             os.path.join(config['sim']['sim_dir'], config['sim']['sim_name']),
             box_directory(config['sim'], config['zsnap'])]
    for path in paths:
        if path is not None and not os.access(path, os.R_OK):
            sys.exit(f'cannot read {path}: check the config file and your access rights')


def build_model(config):
    """Load the box and the data. Returns the model and the data blocks."""
    fixed_lrg = None
    if config['fixed_lrg'] is not None:
        # steps 2 and 3: the LRG are added to the box with the best fit of step 1
        lrg = np.load(config['fixed_lrg'], allow_pickle=True)
        fixed_lrg = {'theta': lrg['best_fit'], 'f_ic': float(lrg['fic_best'])}
    nbar = load_nbar(config['data_dir'], config['tracer'], config['zbin'])
    rp_edges = load_wp(config['data_dir'], config['tracer'], config['zbin'])['rp_edges']
    new_model = HODModel(config['sim'], config['zsnap'], config['slot'], nbar, rp_edges, fixed_lrg=fixed_lrg,
                         use_cross=config['use_cross'], nthread=config['nthread'])
    return new_model, load_data(config, new_model.lbox)


def init_worker(config):
    """Run once in each process: every process has its own copy of the box."""
    global model, blocks
    start = time.time()
    model, blocks = build_model(config)
    print(f'box loaded in {time.time() - start:.0f} s', flush=True)


def prior_transform(u):
    """
    Nested sampling draws points u in a unit cube (5 numbers between 0 and 1). This function transforms them into HOD
    parameters which follow the priors: theta = inverse of the cumulative distribution of the prior, at u.
    """
    theta = np.zeros(5)
    for i in range(5):
        mean, std, low, high = PRIORS[PARAM_NAMES[i]]
        # scipy wants the limits in units of std, relative to the mean
        theta[i] = stats.truncnorm.ppf(u[i], (low - mean) / std, (high - mean) / std, loc=mean, scale=std)
    return theta


def compute_chi2(theta):
    """chi2 of wp (sum over the blocks), chi2 of the density, model wp, catalogue information."""
    wp, info = model.predict(theta)
    if wp is None:  # almost empty box: reject this point
        return 1e30, 0., None, info
    chi2_wp = 0.
    for i in range(len(blocks)):
        diff = wp[i] - blocks[i]['wp']
        chi2_wp += diff @ blocks[i]['inv_cov'] @ diff
    # Density: only penalised if the box has fewer galaxies than the data, with an error of 10 %
    chi2_n = 0.
    if info['n_cat'] < model.nbar:
        chi2_n = ((info['n_cat'] - model.nbar) / (0.1 * model.nbar))**2
    return chi2_wp, chi2_n, wp, info


def get_blocks():
    """Data blocks of one process, to save them in the output file."""
    return blocks


def log_likelihood(theta):
    """Gaussian likelihood, called by dynesty."""
    chi2_wp, chi2_n, wp, info = compute_chi2(theta)
    return -0.5 * (chi2_wp + chi2_n)


# ----------------------------------------------------------------------------------------------------------------------
# 3) Nested sampling
# ----------------------------------------------------------------------------------------------------------------------
# Principle: nlive "live" points are drawn from the prior. At each iteration, the point with the lowest likelihood is
# removed and replaced by a new point with a higher likelihood. The live points move towards the best region, and the
# removed points, with their weights, are the samples of the posterior. The fit stops when the live points can no longer
# change the evidence Z: delta log Z < dlogz.

def print_progress(results, niter, ncall, dlogz=None, **kwargs):
    """Called by dynesty at each iteration. Writes one line in the log every 100 iterations."""
    if niter % 100 == 0:
        print(f'iteration {niter}, {ncall} calls, chi2 of the worst live point {-2. * results.loglstar:.1f}, '
              f'delta log Z = {results.delta_logz:.2f} (stops at {dlogz})', flush=True)


if __name__ == '__main__':
    # --- Settings and output directory
    config_file = sys.argv[1]
    config = yaml.safe_load(open(config_file))
    name = os.path.basename(config_file).replace('.yaml', '')
    out_dir = os.path.join(os.environ['SCRATCH'], 'HOD_LGE_LRG', name)
    checkpoint = os.path.join(out_dir, 'dynesty.save')
    config_copy = os.path.join(out_dir, 'config.yaml')
    # An error inside a process of the pool would not stop the job (the pool starts a new process again and again), so we
    # check the files before.
    check_files(config)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(checkpoint):
        # never continue a fit with different settings
        assert yaml.safe_load(open(config_copy)) == config, f'the config file has changed: delete {out_dir} to start again'
    else:
        shutil.copy(config_file, config_copy)
    versions = ', '.join(f'{package} {version(package)}' for package in ['dynesty', 'abacusutils', 'Corrfunc', 'numpy'])
    print(f'fit {name}, output in {out_dir}\nversions: {versions}', flush=True)

    # --- Processes. One process = one copy of the box + nthread threads
    nworkers = config['nworkers']
    assert nworkers * config['nthread'] <= len(os.sched_getaffinity(0)), 'too many processes x threads for this node'
    pool = multiprocessing.get_context('spawn').Pool(nworkers, initializer=init_worker, initargs=(config,))

    # --- Sampler: continue from the checkpoint if there is one, otherwise start a new fit
    if os.path.exists(checkpoint):
        print('restart from', checkpoint, flush=True)
        sampler = dynesty.NestedSampler.restore(checkpoint, pool=pool)
        finished = sampler.added_live  # True if the sampling was already complete
    else:
        # bound = 'multi' and sample = 'unif': the new points are drawn uniformly in ellipsoids around the live points.
        # enlarge = 1.25 and bootstrap = 0: the default bootstrap makes these ellipsoids far too large (2 % of the points
        # accepted). queue_size = 4 x nworkers: the processes spend less time waiting for the slowest one.
        sampler = dynesty.NestedSampler(log_likelihood, prior_transform, 5, nlive=config['nlive'], bound='multi',
                                        sample='unif', enlarge=1.25, bootstrap=0, pool=pool, queue_size=4 * nworkers,
                                        rstate=np.random.default_rng(config['seed']))
        finished = False
    if not finished:
        # The checkpoint is written every 600 s.
        # Do not use the maxcall option of dynesty: a run stopped by maxcall cannot be restarted
        sampler.run_nested(dlogz=config['dlogz'], checkpoint_file=checkpoint, checkpoint_every=600,
                           resume=os.path.exists(checkpoint), print_func=print_progress)
    results = sampler.results

    # --- Best fit: the sample with the highest likelihood (there is no minimisation)
    weights = np.exp(results.logwt - results.logz[-1])  # posterior weights, their sum is 1
    best_fit = results.samples[np.argmax(results.logl)]
    # the main process has no box: ask one process of the pool to compute the model at the best fit
    chi2_wp, chi2_n, wp_best, info = pool.apply(compute_chi2, (best_fit,))
    blocks = pool.apply(get_blocks)
    pool.close()
    pool.join()

    # --- Output file (see "Output" in the README)
    output = {
        'param_names': PARAM_NAMES, 'samples': results.samples, 'weights': weights, 'logl': results.logl,
        'logz': results.logz[-1], 'logzerr': results.logzerr[-1], 'ncall': np.sum(results.ncall),
        'best_fit': best_fit, 'chi2_best': chi2_wp, 'chi2_n_best': chi2_n, 'wp_best': np.concatenate(wp_best),
        'fic_best': info['f_ic'], 'fsat_best': info['f_sat'], 'tracer': config['tracer'], 'zbin': config['zbin'],
        'zsnap': config['zsnap'], 'nbar_data': load_nbar(config['data_dir'], config['tracer'], config['zbin']),
        'versions': versions,
    }
    ndof = -5  # degrees of freedom = number of data points - 5 parameters
    for block, suffix in zip(blocks, ['', '_cross']):
        output['rp' + suffix] = block['rp']
        output['wp_data' + suffix] = block['wp']
        output['cov_data' + suffix] = block['cov_data']
        output['cov_box' + suffix] = block['cov_box']
        ndof += len(block['wp'])
    np.savez(os.path.join(out_dir, 'fit_result.npz'), **output)

    # --- Summary in the log
    print(f'\n{len(results.samples)} samples, {output["ncall"]} calls of the model')
    for i in range(5):
        mean = np.sum(weights * results.samples[:, i]) / np.sum(weights)
        std = np.sqrt(np.sum(weights * (results.samples[:, i] - mean)**2) / np.sum(weights))
        print(f'{PARAM_NAMES[i]:9s} best fit {best_fit[i]:7.3f}   posterior {mean:7.3f} +- {std:.3f}')
    print(f'chi2 = {chi2_wp:.2f} for {ndof} degrees of freedom, f_ic = {info["f_ic"]:.3f}, f_sat = {info["f_sat"]:.3f}')
    print('results in', out_dir)
