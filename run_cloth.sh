#!/bin/sh
# Usage: [BODY_MODEL=bodies_female.npz NCOMP=10] sh run_cloth.sh <subject> <run_name> <old|new> <known_height_m>
set -e
S=data/people_snapshot_public/$1; R=runs/$2
KNOWN_HEIGHT=$4 python prep_snapshot.py $S $R
python skin.py $R $S
if [ "$3" = new ]; then W_IN=${W_IN:-0.2} python fit_real2.py $R $S ${NCOMP:-30}; else W_IN=1.0 python fit_real2.py $R $S ${NCOMP:-30}; fi
python compare_real.py $R $S
python overlay_real.py $R $S $R/overlay_fit.png
echo FINISHED $2
