"""
HOD model: populate an AbacusSummit box with AbacusHOD, then measure wp(rp) in the box.

This file is not run directly. It is used by fit_hod.py, which calls HODModel.predict() at each step of the fit.

Occupation (Zheng et al. 2007), for a halo of mass M:
    N_cen(M) = 1/2 erfc[ (logM_cut - log10 M) / (sqrt(2) sigma) ]
    N_sat(M) = [ (M - kappa M_cut) / M1 ]^alpha          (0 if M < kappa M_cut)
Five free parameters: logM_cut, logM1, sigma, alpha, kappa.

AbacusHOD has three tracer "slots": LRG, ELG and QSO. We use two of them:
    LRG slot: the LRG. In this slot, AbacusHOD multiplies N_sat by N_cen.
    QSO slot: the LGE. Same N_cen, but N_sat is NOT multiplied by N_cen.
When both slots are filled, AbacusHOD puts at most one central galaxy in each halo, and the LRG are served first.
This is why the LGE are fitted with the LRG already in the box.

Units: distances in Mpc/h, masses in Msun/h, densities in (h/Mpc)^3.
"""
import os
import numpy as np
from Corrfunc.theory import DDrppi
from abacusnbody.hod.abacus_hod import AbacusHOD

PARAM_NAMES = ['logM_cut', 'logM1', 'sigma', 'alpha', 'kappa']
PIMAX = 40  # Mpc/h, wp is the integral of xi(rp, pi) over -PIMAX < pi < PIMAX, as in the data


def slot_params(theta, f_ic):
    """
    Parameters of one AbacusHOD slot, in the format of AbacusHOD (a dictionary).
        theta : the 5 HOD parameters, in the order of PARAM_NAMES
        f_ic  : fraction of the galaxies that we keep, between 0 and 1 ("ic" = incompleteness in AbacusHOD)
    """
    params = {}
    for i in range(5):
        params[PARAM_NAMES[i]] = float(theta[i])
    params['ic'] = f_ic

    # No velocity bias: centrals move with their halo, satellites with their dark matter particle.
    # WARNING if you want alpha_c > 0 with the z = 0.8 subsamples of the base box: in these files the random velocity of
    # the centrals ('randoms_gaus_vrms') has one component per halo instead of three. AbacusHOD then repeats the array
    # three times and reshapes it to (N, 3), so each central gets random velocities drawn for OTHER halos, with the wrong
    # dispersion. With alpha_c = 0 these numbers are multiplied by zero, so our fits are not affected. To use
    # alpha_c > 0, first replace them with Gaussian draws of width sigmav3d_L2com / sqrt(3) along each axis.
    # The z = 0.5 files do not have this problem.
    params['alpha_c'] = 0.
    params['alpha_s'] = 1.

    # s, s_v, s_p, s_r = 0: the satellites follow the dark matter particles, without any re-ranking.
    # Acent, Asat, Bcent, Bsat = 0: no assembly bias, the occupation only depends on the halo mass.
    for name in ['s', 's_v', 's_p', 's_r', 'Acent', 'Asat', 'Bcent', 'Bsat']:
        params[name] = 0.
    return params


def box_directory(sim, zsnap):
    """
    Directory of the subsamples (halos and particles prepared for AbacusHOD) of one box. Stops if it does not exist.
        sim   : 'sim' block of the config file
        zsnap : redshift of the snapshot
    """
    subsample_dir = os.path.expandvars(sim['subsample_dir'])  # replaces $SCRATCH by its value
    directory = os.path.join(subsample_dir, sim['sim_name'], f'z{zsnap:.3f}')
    if not os.path.isdir(directory):
        raise FileNotFoundError(f'no simulation box in {directory}: run "bash copy_box.sh {zsnap}", or change '
                                'subsample_dir in the config file')
    return directory


def load_box(sim, zsnap, tracers):
    """
    Load the halos and particles of one box in memory (about 40 GB for a 2000 Mpc/h box).
        sim     : 'sim' block of the config file
        zsnap   : redshift of the snapshot
        tracers : dictionary {slot: parameters}, with the slots that we will populate
    """
    box_directory(sim, zsnap)  # clear error message if the box is missing
    sim_params = {
        'sim_name': sim['sim_name'],
        'sim_dir': sim['sim_dir'],
        'subsample_dir': os.path.expandvars(sim['subsample_dir']),
        'output_dir': '.',  # not used (write_to_disk is False)
        'z_mock': zsnap,
        'force_mt': sim.get('force_mt', True),  # True: "multi-tracer" files, which go to lower halo masses
    }
    HOD_params = {
        'tracer_flags': {'LRG': 'LRG' in tracers, 'ELG': False, 'QSO': 'QSO' in tracers},
        'want_ranks': True,      # read the files with the ranks of the particles (not used when s = s_v = s_p = s_r = 0)
        'want_AB': False,        # no assembly bias
        'want_rsd': True,        # redshift-space distortions along z
        'write_to_disk': False,  # keep the catalogues in memory
    }
    for slot in tracers:
        HOD_params[slot + '_params'] = tracers[slot]
    return AbacusHOD(sim_params, HOD_params)


def wp_box(cat1, cat2, rp_edges, lbox, nthread):
    """
    wp(rp) in a periodic box. Auto-correlation of cat1 if cat2 is None, otherwise cross-correlation cat1 x cat2.
        cat1, cat2 : catalogues of AbacusHOD, with the positions 'x', 'y', 'z'. The line of sight is z.
        rp_edges   : edges of the rp bins
        lbox       : side of the box
    """
    # AbacusHOD returns centrals in [-L/2, L/2) and satellites in [0, L): wrap everything into [0, L).
    # Without this, Corrfunc can miss pairs in a cross-correlation without any error message.
    x1 = np.mod(np.asarray(cat1['x'], dtype='f8'), lbox)
    y1 = np.mod(np.asarray(cat1['y'], dtype='f8'), lbox)
    z1 = np.mod(np.asarray(cat1['z'], dtype='f8'), lbox)
    n1 = len(x1)
    npi = 2 * PIMAX  # bins in pi. Their width is 1 Mpc/h: Corrfunc counts the pairs from pi = -PIMAX to +PIMAX

    # 1) Count the pairs DD(rp, pi)
    if cat2 is None:
        result = DDrppi(1, nthread, rp_edges, float(PIMAX), npi, x1, y1, z1, periodic=True, boxsize=lbox)
        npairs = n1 * (n1 - 1.)
    else:
        x2 = np.mod(np.asarray(cat2['x'], dtype='f8'), lbox)
        y2 = np.mod(np.asarray(cat2['y'], dtype='f8'), lbox)
        z2 = np.mod(np.asarray(cat2['z'], dtype='f8'), lbox)
        result = DDrppi(0, nthread, rp_edges, float(PIMAX), npi, x1, y1, z1, periodic=True, boxsize=lbox,
                        X2=x2, Y2=y2, Z2=z2)
        npairs = n1 * float(len(x2))
    DD = result['npairs'].reshape(len(rp_edges) - 1, npi).astype('f8')

    # 2) Number of pairs expected without clustering, in a cylindrical shell of height 1 Mpc/h.
    #    In a periodic box no randoms are needed: this number is known exactly.
    RR = npairs / lbox**3 * np.pi * (rp_edges[1:]**2 - rp_edges[:-1]**2)

    # 3) xi(rp, pi), then its integral over pi (the width of the pi bins is 1)
    xi = DD / RR[:, None] - 1.
    return np.sum(xi, axis=1)


class HODModel:
    """
    Model used in the fits: it keeps the box in memory, and gives wp(rp) for any value of the 5 HOD parameters.
        sim       : 'sim' block of the config file
        zsnap     : redshift of the snapshot
        slot      : AbacusHOD slot of the fitted tracer ('LRG' for the LRG, 'QSO' for the LGE)
        nbar      : mean density of the data, (h/Mpc)^3
        rp_edges  : edges of the rp bins of the data
        fixed_lrg : None, or {'theta': ..., 'f_ic': ...}: LRG added to the box with parameters that never change
        use_cross : if True, predict() also returns the cross-correlation LRG x LGE (needs fixed_lrg)
        nthread   : number of threads
    """

    def __init__(self, sim, zsnap, slot, nbar, rp_edges, fixed_lrg=None, use_cross=False, nthread=16):
        self.slot = slot
        self.nbar = nbar
        self.rp_edges = rp_edges
        self.use_cross = use_cross
        self.nthread = nthread
        self.tracers = {}  # parameters of each slot that we populate
        if fixed_lrg is not None:
            self.tracers['LRG'] = slot_params(fixed_lrg['theta'], fixed_lrg['f_ic'])
        self.tracers[slot] = slot_params([13., 14., 0.5, 1., 0.5], 1.)  # starting values, replaced at each call
        self.ball = load_box(sim, zsnap, self.tracers)
        self.lbox = self.ball.lbox

    def populate(self, theta):
        """
        Galaxy catalogue for the parameters theta = [logM_cut, logM1, sigma, alpha, kappa], with RSD along z.
        Returns the catalogue of each slot, for example mock['QSO']['x'], and a dictionary of densities and fractions.

        Density: if the HOD gives more galaxies than the data, we keep a random fraction f_ic = n_data / n_HOD of them.
        This does not change wp on average. If it gives fewer galaxies, f_ic = 1 and the chi2 is penalised (fit_hod.py).

        The random numbers are the same at each call: the same theta always gives the same catalogue.
        """
        # 1) Number of galaxies expected from the halo mass function, if we keep all of them (f_ic = 1)
        self.tracers[self.slot] = slot_params(theta, 1.)
        ngal, fsat = self.ball.compute_ngal(tracers={self.slot: self.tracers[self.slot]}, Nthread=self.nthread)
        n_hod = ngal[self.slot] / self.lbox**3

        # 2) Catalogue with the density of the data
        f_ic = min(1., self.nbar / n_hod)
        self.tracers[self.slot]['ic'] = f_ic
        mock = self.ball.run_hod(self.tracers, want_rsd=True, Nthread=self.nthread)
        n_cat = len(mock[self.slot]['x']) / self.lbox**3

        # 3) The catalogue can have slightly fewer galaxies than expected (some LGE centrals are lost to LRG centrals):
        #    correct f_ic once if the density is wrong by more than 1 %
        if f_ic < 1. and n_cat > 0. and abs(n_cat / self.nbar - 1.) > 0.01:
            f_ic = min(1., f_ic * self.nbar / n_cat)
            self.tracers[self.slot]['ic'] = f_ic
            mock = self.ball.run_hod(self.tracers, want_rsd=True, Nthread=self.nthread)
            n_cat = len(mock[self.slot]['x']) / self.lbox**3

        # f_sat: satellite fraction. n_hod: density with f_ic = 1. n_cat: density of the final catalogue
        info = {'f_ic': f_ic, 'f_sat': fsat[self.slot], 'n_hod': n_hod, 'n_cat': n_cat}
        return mock, info

    def predict(self, theta):
        """List [wp_auto] or [wp_auto, wp_cross], and the densities and fractions of the catalogue."""
        mock, info = self.populate(theta)
        galaxies = mock[self.slot]
        if len(galaxies['x']) < 1000:  # almost empty box: wp is not defined
            return None, info
        wp = [wp_box(galaxies, None, self.rp_edges, self.lbox, self.nthread)]
        if self.use_cross:
            wp.append(wp_box(mock['LRG'], galaxies, self.rp_edges, self.lbox, self.nthread))
        return wp, info
