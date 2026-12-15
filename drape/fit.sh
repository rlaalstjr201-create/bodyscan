#!/bin/bash
# Chart -> pattern -> flat mesh -> panels stood round the body (box_mesh.npz). The cloth itself is computed on the GPU host (drape/gpu/).
# Usage: bash drape/fit.sh <chart.json> <size> <name> [ENV=val ...]
#   Writes drape/<name>.json (pattern), drape/<name>_mesh.npz (triangles and sewing pairs) and drape/out_<name>/box_mesh.npz.
#   A step is redone only when what it is made from changed (it says "reused" otherwise); FORCE=1 redoes all three.
#     pattern        <- the chart, make_tee.py               (does not depend on the body)
#     triangulation  <- the pattern, prep_tee.py             (always laid out on runs/proxy167_am30)
#     box mesh       <- the triangulation, prep_tee_box.py, and the bodies / rib settings it was made for
#   OUT=<name>  write to drape/out_<name> instead.   CUFF_HOLD=0  leaves a ribbed cuff free.
#   BODY / BODY_MID / BODY_DOWN: proxy body run dirs: arms raised (the garment is stood round this one, so that the sleeve closes in free
#   space under the arm), half way, arms at the sides.
#   The Blender way of dressing, trousers and shoes are in git at the tag before-cleanup.
set -o pipefail      # a step that crashes before `| tail` or `| grep` fails its stage: it ended in 0 and the mesh of the size before was dressed (code review, 2026-12-13)
chart=$1; size=$2; name=$3; shift 3
for kv in "$@"; do export "$kv"; done
python -c "import json,sys; sys.exit(3 if json.load(open(sys.argv[1],encoding='utf-8')).get('category')=='bottom' else 0)" $chart || { [ $? = 3 ] && echo "fit.sh dresses tops only: $chart is for trousers (their steps are in git at the tag before-cleanup)"; exit 1; }
BODY=${BODY:-runs/proxy167_am30}; BODY_MID=${BODY_MID:-runs/proxy167}; BODY_DOWN=${BODY_DOWN:-runs/proxy167_down}
o=drape/out_${OUT:-$name}; mkdir -p $o; export PYTHONPATH=.pylib; T=$o/timing.txt; echo "== $(date '+%F %T') $chart $size $*" >> $T
stage() { local n=$1; shift; local t0=$(date +%s%N); "$@"; local rc=$?; local d=$(( ($(date +%s%N) - t0) / 100000000 )); printf "%-8s %4d.%d s\n" $n $((d / 10)) $((d % 10)) | tee -a $T; return $rc; }
get() { python -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8'))['sizes'][sys.argv[2]].get(sys.argv[3],sys.argv[4]))" $chart $size "$1" "$2"; }
rib() { python -c "import json,sys; c=json.load(open(sys.argv[1],encoding='utf-8'))['sizes'][sys.argv[2]]; r=c.get(sys.argv[3]); print('%g,%.3f'%(r[0],1-r[1]/c[sys.argv[4]])+(',%g'%r[1] if len(sys.argv)>5 else '') if r else '')" $chart $size $1 $2 $3; }
stale() { local t=$1; shift; [ "${FORCE:-0}" = 1 ] || [ ! -f $t ] && return 0; for f in "$@"; do [ $f -nt $t ] && return 0; done; return 1; }
HEM_RIB=$(rib 밑단립 밑단단면) || exit 1; CUFF_RIB=$(rib 소매립 소매통단면 width) || exit 1      # a rib the chart cannot place was dropped without a word (code review, 2026-12-14)
key="$BODY $BODY_MID $BODY_DOWN hem=$HEM_RIB cuff=$CUFF_RIB hold=${CUFF_HOLD:-1} stretch=${CUFF_STRETCH:-1} clear=${CLEAR:-} top=${TOP_CLEAR:-}"
pattern() { SLEEVE_OPEN=$(get 소매통단면 19.5) python drape/make_tee.py std $chart $size $name | grep -E "^measure|^WARNING|Error|Traceback"; }
tri() { python drape/prep_tee.py runs/proxy167_am30 $name $(get 어깨너비 0) | tail -1; }
box() { HEM_RIB=$HEM_RIB CUFF_RIB=$CUFF_RIB POSES="$BODY_MID/fitted.npz;$BODY_DOWN/fitted.npz" BOX_OUT=$o/box_mesh.npz python drape/prep_tee_box.py $BODY $name \
          | grep -E "reversed|dropped|raised|pushed|^cuff|^start|RIB|Error|Traceback" && echo "$key" > $o/box_mesh.key; }
if stale drape/$name.json $chart drape/make_tee.py; then stage pattern pattern || exit 1; else echo "pattern  reused" | tee -a $T; fi
if stale drape/${name}_mesh.npz drape/$name.json drape/prep_tee.py; then stage tri tri || exit 1; else echo "tri      reused" | tee -a $T; fi
if stale $o/box_mesh.npz drape/${name}_mesh.npz drape/prep_tee_box.py || [ "$(cat $o/box_mesh.key 2>/dev/null)" != "$key" ]; then stage mesh box || exit 1; else echo "mesh     reused" | tee -a $T; fi
