#!/bin/bash
# Put a garment that is already draped on one body onto another body of the same vertex order (other height or build),
# without dressing it again: the body morphs from the old shape to the new one under the garment, then the cloth settles.
# Usage: bash drape/refit_body.sh <name> <draped out dir> <body it was draped on (arms down)> <new body (arms down)> <new out dir> [ENV=val ...]
#   BEND / MASS as in fit_tee.sh (use the values the garment was draped with). FRAMES=morph end,total (default 30,50).
#   Writes <new out dir>/draped.npz and the sim's own front/side/back pictures (no photo-quality render).
name=$1; src=$2; b0=$3; b1=$4; o=$5; shift 5
for kv in "$@"; do export "$kv"; done
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; mkdir -p $o; export PYTHONPATH=.pylib
box=$src/box_mesh.npz; [ -f $box ] || box=drape/${name}_box_mesh.npz; cp $box $o/box_mesh.npz
IFS=, read m1 fr <<< "${FRAMES:-30,50}"; t0=$(date +%s%N)
env START=$src/draped.npz BODY_THICK=${BODY_THICK:-0.001} CLOTH_DIST=${CLOTH_DIST:-0.002} BODY_FRICTION=1 POSE_FRAMES=1,$m1 QUALITY=${QUALITY:-8} LOOK=${COLOR:-0.93,0.85,0.45} \
    BODY2=$b1/fitted.npz BEND=${BEND:-10} MASS=${MASS:-0.25} "$BL" -b --factory-startup -P drape/sim_blender.py -- $b0 $box "$(pwd -W)/$o" 0 $fr 2>&1 | grep -E "frame +$fr |Error|Traceback"
python drape/measure_drape.py $o/draped.npz $b1/fitted.npz 2>&1 | grep -E "hem:"
echo "refit $(( ($(date +%s%N) - t0) / 100000000 )) ds" | tee -a $o/timing.txt
