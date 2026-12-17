#!/bin/bash
# Copy the simulation box of a fit to $SCRATCH, where the config files look for it.
#
# Usage, on a login node (a few minutes):
#     bash copy_box.sh 0.5        snapshot z = 0.5, for the fits at 0.4 < z < 0.6 (47 GB)
#     bash copy_box.sh 0.8        snapshot z = 0.8, for the fits at 0.6 < z < 0.8 (31 GB)
#
# If the copy is interrupted, run the same command again: the files already copied are skipped.
# NERSC regularly deletes the old files of $SCRATCH. If a fit says that the box is missing, run this script again.

set -e    # stop at the first error

BOX=AbacusSummit_base_c000_ph000

# The two snapshots are not stored in the same place
case "$1" in
    0.5) SOURCE=/global/cfs/cdirs/desi/users/titouan/these/hod/subsamples ;;
    0.8) SOURCE=/global/cfs/cdirs/desi/users/sihany/summit_subsamples_cleaned_lite ;;
    *)   echo "Usage: bash copy_box.sh 0.5   or   bash copy_box.sh 0.8"; exit 1 ;;
esac

# Same directory structure as the source: AbacusHOD needs <subsample_dir>/<box name>/z0.500/
mkdir -p "$SCRATCH/subsamples/$BOX"
rsync -rt --info=progress2 "$SOURCE/$BOX/z${1}00" "$SCRATCH/subsamples/$BOX/"
echo "Box copied in $SCRATCH/subsamples/$BOX/z${1}00"
