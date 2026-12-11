#!/bin/bash
# One tee run + measurements. Usage: bash drape/run_tee.sh <out name> <pattern name> [ENV=val ...]
o=$1; pat=$2; shift 2; mkdir -p drape/$o
env BODY_FRICTION=1 GRAV_FRAMES=80,120 POSE_FRAMES=160,250 LOOK=0.93,0.85,0.45 BODY2=runs/proxy167_down/fitted.npz "$@" "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b -P drape/sim_blender.py -- runs/proxy167 drape/${pat}_box_mesh.npz "$(pwd -W)/drape/$o" 0 290 2>&1 | grep -E "frame +290 |DONE|Error|Traceback"
echo "--- $o $pat $*"
PYTHONPATH=.pylib python drape/measure_drape.py drape/$o/draped.npz runs/proxy167_down/fitted.npz 2>&1 | grep -E "neck edge|hem:|left cuff|widest"
PYTHONPATH=.pylib python drape/measure_folds.py drape/$o/draped.npz drape/${pat}_box_mesh.npz drape/${pat}.json 2>&1 | tail -3
