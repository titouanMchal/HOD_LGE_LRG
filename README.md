# HOD_LGE_LRG

HOD fits of the projected correlation function $w_p(r_p)$ of two DESI galaxy samples:

- the LRG (Luminous Red Galaxies);
- the LGE (Luminous Galaxies Extended), selected just below the LRG boundary in colour and magnitude: they are bluer or
  less luminous than the LRG.

A halo occupation distribution (HOD) gives the mean number of galaxies in a dark matter halo as a function of its mass. To
find its parameters, we populate the halos of a simulation with galaxies, measure wp(rp) in the simulation, and compare it
with the data for 0.15 < rp < 32.6 Mpc/h. The mean density of the galaxies is also used in the fit. We first fit the LRG
alone, then the LGE in a box which already contains the LRG.


## In short

- **Model**: at each step, [AbacusHOD](https://github.com/abacusorg/abacusutils) populates an AbacusSummit box of
  2000 Mpc/h with galaxies, and wp(rp) is measured in the box. 
- **Sampler**: nested sampling with [dynesty](https://github.com/joshspeagle/dynesty), 5 free parameters. The best fit is the sample with the highest likelihood.
- **Cost**: 40 000 to 75 000 calls of the model, 6 to 17 hours on one CPU node.

## The three steps

Each step is done in two redshift bins: 0.4 < z < 0.6 (snapshot z = 0.5) and 0.6 < z < 0.8 (snapshot z = 0.8).

| Step | Config files | Fitted data | In the box |
|---|---|---|---|
| 1 | `lrg_z0.5`, `lrg_z0.8` | LRG auto-correlation | LRG |
| 2 | `lge_z0.5`, `lge_z0.8` | LGE auto-correlation | LGE, and the LRG fixed at the best fit of step 1 |
| 3 | `joint_z0.5`, `joint_z0.8` | LGE auto-correlation and LRG x LGE cross-correlation | same as step 2 |

The LRG parameters never change in steps 2 and 3: only the 5 parameters of the LGE are free.

Steps 2 and 3 are two alternative fits of the LGE. Step 3 tests if one HOD can describe both the auto- and the
cross-correlation.

## Quick start

On a login node:

```bash
git clone https://github.com/titouanMchal/HOD_LGE_LRG.git
cd HOD_LGE_LRG
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
```

Short test of the whole chain in a small box (one node, about 15 minutes):

```bash
salloc -A desi -C cpu -q interactive -N 1 -t 00:30:00
python fit_hod.py configs/quick_test.yaml
python plot_fit.py $SCRATCH/HOD_LGE_LRG/quick_test/fit_result.npz figures
```

To look at our best fits and at the galaxies in a small box, open `example.ipynb`.

To run a real fit, copy the simulation box to `$SCRATCH`, then submit the job. For example, for the LRG at 0.6 < z < 0.8:

```bash
bash copy_box.sh 0.8
sbatch submit_fit.sh configs/lrg_z0.8.yaml
```

All the fits use the same simulation, `AbacusSummit_base_c000_ph000` (2000 Mpc/h, Planck 2018 cosmology), at two different
times: the snapshot z = 0.5 for the galaxies at 0.4 < z < 0.6, and the snapshot z = 0.8 for those at 0.6 < z < 0.8. You only
need to copy the snapshot of your fit (47 GB at z = 0.5, 31 GB at z = 0.8, a few minutes), once for all the fits which use it.
We copy it because the 6 to 8 processes of a fit each load the box in memory: this takes about 2 minutes from `$SCRATCH`, and
more than 20 minutes from the project directories.

If the fit is not finished at the end of the job (12 hours), submit it again with the same command: it restarts from its
checkpoint.

By default, steps 2 and 3 read our LRG fits. To use your own, change `fixed_lrg` in the config file.

If you change the code or the software versions, run `check_best_fits.py`: it recomputes the χ² at the best-fit point of our
six fits and compares it with the saved value. If they agree, the model has not changed.

## Files

| File | Content |
|---|---|
| `hod_model.py` | HOD model: loads the box, populates it, measures wp(rp) |
| `fit_hod.py` | data, covariance, priors, likelihood, nested sampling |
| `copy_box.sh` | copies the simulation box to `$SCRATCH`, where the config files look for it |
| `box_covariance.py` | noise of the simulation box, from small boxes |
| `plot_fit.py` | figures of a fit: wp(rp) and posterior |
| `example.ipynb` | example: best fits, number of galaxies per halo, galaxies in a small box |
| `check_best_fits.py` | test: does the code still give the χ² of our six fits? |
| `configs/` | settings of each fit, one file per fit (see below) |
| `submit_fit.sh` | Slurm job |
| `prepare_box_z0.5.yaml` | how the z = 0.5 box was prepared for AbacusHOD |

## Config files

`fit_hod.py` is the same for all the fits. What changes from one fit to another is written in a small text file of `configs/`,
in YAML format (`key: value`). To make a new fit, copy one of these files, change the values, and give it to `fit_hod.py`:

| Key | Content |
|---|---|
| `tracer`, `zbin`, `zsnap` | fitted galaxies, redshift bin of the data, snapshot of the simulation |
| `slot` | AbacusHOD slot of the fitted galaxies (see Model) |
| `fixed_lrg` | result of the LRG fit, to add the LRG to the box (steps 2 and 3 only) |
| `use_cross` | `true` in step 3, to add the cross-correlation to the fit |
| `data_dir` | measured wp(rp) with its jackknife covariance, and densities |
| `box_cov`, `box_cov_lrg` | noise of the simulation box, made by `box_covariance.py` |
| `sim` | name and directories of the simulation box |
| `nlive`, `dlogz`, `seed` | sampler settings |
| `nworkers`, `nthread` | number of processes, and of threads per process |

The data and the boxes stay at NERSC and are readable by the DESI group.

AbacusHOD does not read the AbacusSummit halo catalogues directly: it needs lighter files, called subsamples. They already
existed at z = 0.8 for the 2000 Mpc/h box, but not at z = 0.5, so we prepared them with `prepare_box_z0.5.yaml`. These are
the files copied by `copy_box.sh`.

## Method

### Model

Occupation of a halo of mass M (Zheng et al. 2007):

$$N_{\rm cen}(M) = \frac{1}{2}\,{\rm erfc}\left[\frac{\log_{10} M_{\rm cut} - \log_{10} M}{\sqrt{2}\,\sigma}\right]
\qquad
N_{\rm sat}(M) = \left[\frac{M - \kappa M_{\rm cut}}{M_1}\right]^{\alpha}$$

with N_sat = 0 below κ M_cut. The free parameters are log M_cut, log M_1, σ, α and κ.

- **LRG and LGE in the same box.** AbacusHOD has three tracer slots: LRG, ELG and QSO. The LRG use the LRG slot and the LGE
  use the QSO slot. A halo has at most one central galaxy, and the LRG are served first.
- **Small difference between the slots.** In the LRG slot, N_sat is multiplied by N_cen. In the QSO slot, it is not.
- **Density.** If the HOD gives more galaxies than the data, a random fraction f_ic = n_data / n_HOD is kept. This does not
  change wp on average. If it gives fewer galaxies, the term [(n_HOD − n_data) / (0.1 n_data)]² is added to the χ².
- **Not included.** No velocity bias (α_c = 0, α_s = 1) and no assembly bias.

### Data and covariance

- The fits use 12 rp bins, from 0.15 to 32.6 Mpc/h.
- NGC and SGC are combined bin by bin, with inverse-variance weights.
- The covariance is the sum of two terms: the jackknife covariance of the data (60 regions per cap), and the noise of the
  simulation box. The second term is needed because the box has its own cosmic variance. It is measured in about 500 small
  boxes of 500 Mpc/h, then divided by the ratio of the volumes (64).
- The inverse covariance is multiplied by the Hartlap factor, 0.78 for 12 bins.

In step 3, we fit the LGE auto-correlation and the LRG x LGE cross-correlation together. Each one has its own covariance, as
above, and we add their χ²:

$$\chi^2 = \chi^2_{\rm LGE} + \chi^2_{\rm LRG \times LGE}$$

- The covariance between the two correlations is neglected. This is an approximation, because they share the same LGE.
- The LRG auto-correlation is not in this χ². The LRG parameters are fixed, and their uncertainty is not propagated to the LGE.
- The box noise of the cross-correlation is not measured but approximated: its error is the geometric mean of the LRG and LGE
  errors, with the same correlation between bins as the LGE.

### Priors and sampler

The priors are truncated Gaussians. For both tracers, we use those of Yuan et al. 2024 for the LRG (with a minimum of 0.001
instead of 0 for σ).

| Parameter | Mean | Std | Min | Max |
|---|---|---|---|---|
| log M_cut | 13.0 | 1.0 | 12.0 | 13.8 |
| log M_1 | 14.0 | 1.0 | 12.5 | 15.5 |
| σ | 0.5 | 0.5 | 0.001 | 3 |
| α | 1.0 | 0.5 | 0 | 2 |
| κ | 0.5 | 0.5 | 0 | 10 |

dynesty settings: 300 live points, stop at Δ log Z = 0.5, `bound='multi'`, `sample='unif'`, `enlarge=1.25`, `bootstrap=0`.
The last two are important: in a first try with the default bootstrap, the fraction of accepted points fell to about 2 %.

## Output

`fit_hod.py` writes in `$SCRATCH/HOD_LGE_LRG/<config name>/`. The file `fit_result.npz` contains:

- `samples`, `weights`, `logl`, `logz`: posterior samples. Always use the weights.
- `best_fit`, `fic_best`, `fsat_best`: best-fit parameters, fraction f_ic and satellite fraction. To make a galaxy
  catalogue from a fit, give `best_fit` to `HODModel.populate` in `hod_model.py`.
- `chi2_best`, `chi2_n_best`: χ² of wp and of the density.
- `rp`, `wp_data`, `cov_data`, `cov_box`, `wp_best`: data, covariances and best-fit model. In step 3, `wp_best` contains the
  auto- then the cross-correlation, and the cross-correlation data have the suffix `_cross`.

## Software versions

Our fits used dynesty 3.0.0, abacusutils 2.1.3.dev17+g5f1acb167, Corrfunc 2.5.1 (DESI version) and numpy 2.4.3, from the
`main` version of the cosmodesi environment. This environment is updated regularly. `fit_hod.py` writes the versions that it
uses in the log and in `fit_result.npz`. With the same versions and the same `seed`, a fit gives the same result.

## Known limits

- **Velocities at z = 0.8.** The random velocities of the central galaxies are wrong in the z = 0.8 subsamples. This has no
  effect here because α_c = 0, but they must be replaced before using α_c > 0. See the comment in `hod_model.py`.
- **Process killed during a fit.** If one process dies (for example, not enough memory), the job waits without an error
  message. The log is not a good indicator, because a normal fit can write nothing for 3 hours. Look at `dynesty.save` in the
  output directory instead: if it has not changed for more than one hour, cancel the job and submit it again.

## References

- Yuan et al. 2024 ([arXiv:2306.06314](https://arxiv.org/abs/2306.06314)): HOD of the DESI LRG, our starting point
- Yuan et al. 2022 ([arXiv:2110.11412](https://arxiv.org/abs/2110.11412)): AbacusHOD
- Maksimova et al. 2021 ([arXiv:2110.11398](https://arxiv.org/abs/2110.11398)): AbacusSummit
- Zheng et al. 2007 ([arXiv:astro-ph/0703457](https://arxiv.org/abs/astro-ph/0703457)): HOD parametrisation
- Speagle 2020 ([arXiv:1904.02180](https://arxiv.org/abs/1904.02180)): dynesty
- Sinha & Garrison 2020 ([arXiv:1911.03545](https://arxiv.org/abs/1911.03545)): Corrfunc
- Hartlap et al. 2007 ([arXiv:astro-ph/0608064](https://arxiv.org/abs/astro-ph/0608064)): inverse covariance
