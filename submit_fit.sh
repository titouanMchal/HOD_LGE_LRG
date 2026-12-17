#!/bin/bash
# Slurm job for one fit, on one CPU node.
#
# Usage, on a login node, from the directory of this repository:
#     sbatch submit_fit.sh configs/lrg_z0.8.yaml
#
# The log is written in slurm-<job number>.out, in the same directory.
# If the fit is not finished after 12 h, submit it again with the same command: it restarts from its checkpoint.

#SBATCH -A desi
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH -J hod_fit

source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main

# Maximum number of threads accepted by numexpr (a library used by AbacusHOD): all the logical cores of the node
export NUMEXPR_MAX_THREADS=256

# Only one task: fit_hod.py starts its own processes. It can use the whole node (-c 256), and Slurm must not attach the
# processes to specific cores (--cpu-bind=none).
srun -n 1 -c 256 --cpu-bind=none python fit_hod.py "$1"
