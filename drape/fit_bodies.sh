#!/bin/bash
# One garment on several bodies, dressed from the start on each (as fit_tee.sh), several at once, then the bodies side
# by side. The pattern and triangulation are made once (they do not depend on the body).
# Usage: bash drape/fit_bodies.sh <chart.json> <size> <name> <body> [<body> ...] [-- ENV=val ...]
#   <body>: a run dir prefix with _am30 / (plain) / _down poses beside it, e.g. runs/proxy_short155 (make one with
#   make_proxy_body.py + pose_body.py, see HARNESS.md). runs/proxy167 = the baseline body.
#   Results: drape/out_<base>_<body tag>/ (tag = the body dir's name without "proxy_"; the baseline body writes to
#   drape/out_<base>), and drape/out_<base>/bodies_front.png, bodies_side.png. <base> = OUTBASE (default <name>).
#   JOBS=3  how many bodies at once (default 3; measured on this laptop, see LOG.md).
#   No Cycles render (RENDER=0): the pictures are the sim's own. Pass RENDER=1 after -- to render as well.
chart=$1; size=$2; name=$3; shift 3; bodies=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do bodies+=("$1"); shift; done; [ "$1" = "--" ] && shift
envs=("RENDER=0" "$@"); rest=(); for e in "${envs[@]}"; do [[ $e == FORCE=* ]] || rest+=("$e"); done   # FORCE only on the first body
for e in "$@"; do [[ $e == OUTBASE=* ]] && export "$e"; done; base=${OUTBASE:-$name}; JOBS=${JOBS:-3}; t0=$(date +%s)
tag() { local b=$(basename $1); [ $b = proxy167 ] && echo "" || echo "_${b#proxy_}"; }
one() { local b=$1; shift; bash drape/fit.sh $chart $size $name OUT=$base$(tag $b) BODY=${b}_am30 BODY_MID=$b BODY_DOWN=${b}_down "$@" 2>&1 \
          | grep -E "frame +150|hem:|Error|Traceback" | sed "s|^|$(basename $b): |" | cut -c1-160; }
# the first body alone: it makes the pattern and triangulation if they are stale; the rest share them
one ${bodies[0]} "${envs[@]}"
for b in "${bodies[@]:1}"; do
  while [ $(jobs -rp | wc -l) -ge $JOBS ]; do wait -n; done
  one $b "${rest[@]}" &
done; wait
export PYTHONPATH=.pylib
for v in front side; do a=""; for b in "${bodies[@]}"; do a="$a drape/out_$base$(tag $b)/$v.png::$(basename $b)"; done
  python drape/side_by_side.py drape/out_$base/bodies_$v.png $a; done
echo "all bodies: $(( $(date +%s) - t0 )) s"
