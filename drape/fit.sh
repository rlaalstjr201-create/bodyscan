#!/bin/bash
# Chart -> pattern -> dressed mesh -> cloth sim -> measurements -> render -> picture beside the product photo, in one go.
# Usage: bash drape/fit.sh <chart.json> <size> <name> [ENV=val ...]
#   The chart's "category" picks the garment: "bottom" = trousers (make_pants.py std, wrapped round the body by
#   prep_panels.py, waistband held on the body), anything else = a tee or sweatshirt (make_tee.py, panels stood round
#   the body by prep_tee_box.py). drape/fit_tee.sh is the old name of this script.
#   Writes drape/<name>.json (pattern), drape/<name>_mesh.npz (triangulation and sewing pairs), and in
#   drape/out_<name>/: box_mesh.npz (the panels stood round this body), draped.npz, views/, compare.png, timing.txt.
#   Each step is redone only when what it is made from changed (it says "reused" otherwise):
#     pattern        <- the chart, make_tee.py               (does not depend on the body: a new body reuses it)
#     triangulation  <- the pattern, prep_tee.py             (always laid out on runs/proxy167_am30, also body-independent)
#     box mesh       <- the triangulation, prep_tee_box.py, and the bodies / rib settings it was made for
#   FORCE=1  redo all three.
#   Fabric defaults = our baseline (BEND 10, MASS 0.25). Override with BEND=.. MASS=.. on the command line.
#   OUT=<name>  write to drape/out_<name> instead (same pattern, other fabric values or another body).
#   PHOTO=<product photo>  picture to put beside the render.   COLOR=r,g,b  garment colour.
#   Cloth stands 3 mm off the skin (BODY_THICK 1 mm + CLOTH_DIST 2 mm). The earlier 8 mm made the neck rib float.
#   QUICK=1  rough sim for exploring (4 solver steps a frame instead of 8: about 40% faster, hang differs by up to ~0.5 cm).
#   RENDER=0  no Cycles render: the comparison uses the sim's own front/side/back pictures (free; for comparing bodies).
#   FINAL=1  full-quality render of front, side, back and the product-shot view (default: one quick product-shot view).
#   Sim: 155 frames (seams close without gravity to 20, gravity in by 45, arms lowered 60-130, settle). The same hang as
#   the earlier 290-frame schedule to within 0.5 cm.
#   Ribbed cuff (chart has 소매립) on a sleeve long enough to reach the hand: the cuff's edge is led to where the hand
#   gets as wide as the cuff and held there (prep_tee_box.py). CUFF_HOLD=0 leaves the cuff free.
#   SNAP=2,10,22  save the cloth at those frames; python drape/snap_view.py <out dir> <BODY> <name> draws them.
#   BODY / BODY_MID / BODY_DOWN: proxy body run dirs. The garment is dressed on BODY (arms raised: default
#   runs/proxy167_am30, so the sleeve's under-arm seam can close in free space below the arm), then the body moves
#   through BODY_MID (runs/proxy167) to BODY_DOWN (runs/proxy167_down, arms at the sides).
#   Several bodies at once: drape/fit_bodies.sh.
set -o pipefail      # a step that crashes before `| tail` or `| grep` fails its stage: it ended in 0 and the mesh of the size before was dressed (code review, 2026-12-13)
chart=$1; size=$2; name=$3; shift 3
for kv in "$@"; do export "$kv"; done
BODY=${BODY:-runs/proxy167_am30}; BODY_MID=${BODY_MID:-runs/proxy167}; BODY_DOWN=${BODY_DOWN:-runs/proxy167_down}; COLOR=${COLOR:-0.93,0.85,0.45}
BL="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.3/blender.exe}"; o=drape/out_${OUT:-$name}; mkdir -p $o; export PYTHONPATH=.pylib
T=$o/timing.txt; echo "== $(date '+%F %T') $chart $size $*" >> $T
# SHOES=auto: shoes made for this body (make_shoe.py, 3 cm sole), the cloth collides with them and they are rendered.
# Trousers that reach the floor break over the shoes as in the product photos (2026-12-10, OHESHIO denim).
if [ "${SHOES:-}" = auto ]; then
  export SHOES=drape/shoes_$(basename $BODY_DOWN)_${SHOE_STYLE:-}${SOLE_MM:-30}.npz      # made from the final pose
  [ -f $SHOES ] || SHOE_STYLE=${SHOE_STYLE:-} python drape/make_shoe.py $BODY_DOWN $SHOES ${SOLE_MM:-30} | tail -1 || exit 1
fi
[ -n "${SHOES:-}" ] && export START_LIFT_CM=${START_LIFT_CM:-9}     # trousers start clear of the shoes (prep_panels.py)
stage() { local n=$1; shift; local t0=$(date +%s%N); "$@"; local rc=$?; local d=$(( ($(date +%s%N) - t0) / 100000000 )); printf "%-8s %4d.%d s\n" $n $((d / 10)) $((d % 10)) | tee -a $T; return $rc; }
get() { python -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8'))['sizes'][sys.argv[2]].get(sys.argv[3],sys.argv[4]))" $chart $size "$1" "$2"; }
KIND=$(python -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8')).get('category','top'))" $chart)
rib() { python -c "import json,sys; c=json.load(open(sys.argv[1],encoding='utf-8'))['sizes'][sys.argv[2]]; r=c.get(sys.argv[3]); print('%g,%.3f'%(r[0],1-r[1]/c[sys.argv[4]]) if r else '')" $chart $size $1 $2; }
stale() { local t=$1; shift; [ "${FORCE:-0}" = 1 ] || [ ! -f $t ] && return 0; for f in "$@"; do [ $f -nt $t ] && return 0; done; return 1; }

if [ "$KIND" = bottom ]; then
  # Trouser defaults (2026-12-09, OHESHIO check pants): only the waistband's top edge is held (PIN_TOP=1) so the band
  # can gather. Plain physics, no stand-ins: cloth points 0.75 cm apart (SP_CM) and cloth-cloth collision from frame 45
  # (SELF_COLL 3 mm), so the elastic's gathers fold and stack and the extra cloth falls instead of puffing out at the hip.
  # At 1.5 cm the mesh could not fold that small. BEND 250, MASS 1.0 per point: thick fleece, re-chosen against
  # the photo with the flat rest shape (BEND 10-80 crinkled like paper, 150 and 500 kinked at the knee, MASS 0.5 left
  # the hip fuller). ~5 min a body.
  # Old stand-in: SP_CM=1.5 SELF_COLL=0 GATHER_COMP=0.1 (cloth within GATHER_CM of the top may shorten in-plane).
  # Softening the whole garment (COMPRESSION=0.1) made the legs shrink into smooth tubes: do not.
  # Waistband 5 cm (BAND_CM) that bends 4x stiffer (BAND_BEND): a separate doubled band round the elastic, which
  # stays a smooth ring on the waist while the cloth under it gathers and stands out (user's own sweatpants photos).
  # REST_FLAT=1 (2026-12-09): the cloth's rest shape is the flat pattern (sim_blender.py). Before it, Blender kept the
  # wrapped start as rest and the crotch blend stayed stretched 15-35% and sheared ~25 deg (bent checks).
  WAIST=$(python -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8')).get('waist'))" $chart)
  # A fixed waistband (chart "waist": "fixed", 2026-12-10: jeans): cut to 2 x 허리단면 and brought to it (prep_panels
  # shrinks the band the few % its pattern is over, 84 -> 82 on OHESHIO denim), nothing holds it: it slides down the
  # body until the body is as wide as the band, as jeans do. Defaults chosen on 167 against the OHESHIO denim photos
  # (each can be overridden on the command line):
  #   BEND 15000 / MASS 1.4 (2026-12-10): the cantilever test at this mesh (calib/jeans_sp075*.json, QUALITY 8) gives
  #   bending length c 2.46 cm, washed 13-14 oz denim's ~2.5-3.5. BEND 600 was c 0.75 cm (one mesh step: as floppy as
  #   the mesh allows), and the hem crumpled in tight foil-like creases on the shoes. 40000 (c 3.1) flared the hem.
  #   The sewn waist loop holds the whole weight now. At TENSION 12 it stretched 7% and the jeans slid over the
  #   90 cm hips to the floor (free fall in the snapshots); TENSION 250 alone opened the seams (sewing springs at 8):
  #   SEW_FORCE 300, and the band itself (doubled, interfaced) stretches 20x less (BAND_TENSION).
  #   BAND_BEND 15: at 4 the extra waist (band 84 on a body of ~78 where it sits) collapsed into one sharp pinch at
  #   the back and twisted a back pocket; 15 stands off as a ring; 40 sat 9 cm low and lopsided.
  if [ "$WAIST" = fixed ]; then
    PIN_TOP=${PIN_TOP:-0}; BEND=${BEND:-15000}; MASS=${MASS:-1.4}
    export REST_ALIGN=${REST_ALIGN:-1} SEAM_EASE_CM=${SEAM_EASE_CM:-2} BODY_FRICTION=${BODY_FRICTION:-10} HEM_BEND=${HEM_BEND:-1} FLY_BEND=${FLY_BEND:-6} SELF_COLL=${SELF_COLL:-0.003} SELF_FROM=${SELF_FROM:-45} BAND_CM=${BAND_CM:-4} BAND_BEND=${BAND_BEND:-15} TENSION=${TENSION:-250} BAND_TENSION=${BAND_TENSION:-20} SEW_FORCE=${SEW_FORCE:-300}
  fi
  PIN_TOP=${PIN_TOP:-1}; export BAND_CM=${BAND_CM:-5} BAND_BEND=${BAND_BEND:-4} REST_FLAT=${REST_FLAT:-1} SP_CM=${SP_CM:-0.75} SELF_COLL=${SELF_COLL:-0.003} SELF_FROM=${SELF_FROM:-45} GATHER_COMP=${GATHER_COMP:-0} GATHER_CM=${GATHER_CM:-20} PLEAT_CM=${PLEAT_CM:-0}; BEND=${BEND:-250}; MASS=${MASS:-1.0}
  pattern() { python drape/make_pants.py std $chart $size $name | grep -E "^fit|Error|Traceback" | tail -1; }
  ELASTIC=$(python -c "import json,sys; c=json.load(open(sys.argv[1],encoding='utf-8')); print(2*c['sizes'][sys.argv[2]]['허리단면'] if c.get('waist') in ('elastic', 'fixed') else 0)" $chart $size)
  # SEAM_EASE_CM (fixed waist): the band is cut this much shorter. Sliding down, the sim's band stretches and its
  # seams open (~0.5 cm each), so a band of the true length slid past the hips. On the 160 cm model's body (with
  # BODY_FRICTION 10) 0-1 cm slid down to the thighs, 1.5 sat at 85 cm, and 2, 3 and 4 all sat at 92 cm, on the top
  # of the pelvis as in her photos (the shirt hides the band; the back photo shows it well above the wrists).
  # SELF_COLL (fixed waist, default on): without cloth-cloth collision the stacked hem passed through itself and
  # crumpled in a way denim cannot. TUCK_CM (sim_blender.py): the waist taken in by a pinned fold inward along each
  # side seam, as people wear a waist that is too big (2026-12-10, two shorts); the band keeps its length and folds.
  # TUCK_CM=7 puts the 160 cm model's size 1 where her photos show it, smooth outside.
  # BELT_CM (fixed waist): a belt through the loops takes this much out of the band, gathered evenly all round.
  # The 160 cm model wears size 1 (82 cm round) at her natural waist (crotch at her own, fly ending at 78 cm, the
  # back smooth); without a belt it sits on her pelvis 8 cm lower. BELT_CM=14 (+ the 2 of SEAM_EASE) matches her
  # photos by height (2026-12-10) but it is wrong: the band itself shrank 21% and rippled all round and the 104 cm hip
  # ballooned below it. A real belt leaves the band its length (it folds in a few large folds). Use TUCK_CM.
  [ "$WAIST" = fixed ] && ELASTIC=$(python -c "print($ELASTIC - ${SEAM_EASE_CM:-0} - ${BELT_CM:-0})")
  [ "${PIN_WAIST:-0}" = 1 ] && ELASTIC=0     # PIN_WAIST=1: the old way, waistband pinned to the body (no gathers)
  key="$BODY $BODY_MID $BODY_DOWN elastic=$ELASTIC band=${BAND_CM:-} pintop=${PIN_TOP:-0} pleat=${PLEAT_CM:-} gather=${GATHER_CM} sp=${SP_CM:-1.5} hem=${HEM_CINCH:-0} lift=${HEM_LIFT_CM:-8} hb=${HEM_BAND_CM:-0.5} slift=${START_LIFT_CM:-0}"
  box() { ELASTIC=$ELASTIC PIN_TOP=${PIN_TOP:-0} MESH_OUT=$o/box_mesh.npz python drape/prep_panels.py $BODY $name | grep -E "verts|waist band|elastic|gather|hem cinch|start lift|Error|Traceback" && echo "$key" > $o/box_mesh.key; }
  measure_kind() { python drape/measure_pants.py $o/draped.npz $BODY_DOWN/fitted.npz $name; }
else
  measure_kind() { python drape/measure_drape.py $o/draped.npz $BODY_DOWN/fitted.npz 2>&1 | grep -E "neck edge|hem:|left cuff|widest"; }
fi
[ "$KIND" = bottom ] || pattern() { SLEEVE_OPEN=$(get 소매통단면 19.5) python drape/make_tee.py std $chart $size $name | grep -E "^measure|^WARNING|Error|Traceback"; }
[ "$KIND" = bottom ] || tri() { python drape/prep_tee.py runs/proxy167_am30 $name $(get 어깨너비 0) | tail -1; }
HEM_RIB=$(rib 밑단립 밑단단면) || exit 1; CUFF_RIB=$(rib 소매립 소매통단면) || exit 1      # a rib the chart cannot place was dropped without a word (code review, 2026-12-14)
[ "$KIND" = bottom ] || key="$BODY $BODY_MID $BODY_DOWN hem=$HEM_RIB cuff=$CUFF_RIB hold=${CUFF_HOLD:-1} stretch=${CUFF_STRETCH:-1} clear=${CLEAR:-} top=${TOP_CLEAR:-}"
[ "$KIND" = bottom ] || box() { HEM_RIB=$HEM_RIB CUFF_RIB=$CUFF_RIB POSES="$BODY_MID/fitted.npz;$BODY_DOWN/fitted.npz" BOX_OUT=$o/box_mesh.npz python drape/prep_tee_box.py $BODY $name \
          | grep -E "reversed|dropped|raised|pushed|^cuff|^start|RIB|Error|Traceback" && echo "$key" > $o/box_mesh.key; }
sim() { env BODY_THICK=${BODY_THICK:-0.001} CLOTH_DIST=${CLOTH_DIST:-0.002} BODY_FRICTION=${BODY_FRICTION:-1} GRAV_FRAMES=20,45 POSE_FRAMES=60,130 QUALITY=${QUALITY:-$([ "${QUICK:-0}" = 1 ] && echo 4 || echo 8)} LOOK=$COLOR "BODY2=$BODY_MID/fitted.npz;$BODY_DOWN/fitted.npz" BEND=${BEND:-10} MASS=${MASS:-0.25} ${COMPRESSION:+COMPRESSION=$COMPRESSION} ${GATHER_COMP:+GATHER_COMP=$GATHER_COMP} ${SELF_COLL:+SELF_COLL=$SELF_COLL} ${SELF_FROM:+SELF_FROM=$SELF_FROM} \
        "$BL" -b --factory-startup --python-exit-code 1 -P drape/sim_blender.py -- $BODY $o/box_mesh.npz "$(pwd -W)/$o" 0 155 2>&1 | grep -E "frame +150 |cuff edge|DONE|Error|Traceback"; }
measure() { measure_kind || return 1
            python drape/diag_seams.py $name $o/draped.npz 2>&1 | tail -4; }
render() { if [ "${FINAL:-0}" = 1 ]; then q="SAMPLES=96 RES=900,1400"; v=front,side,back,photo; else q="SAMPLES=12 RES=450,700"; v=photo; fi
           local det=""; python -c "import json,sys; sys.exit(0 if 'details' in json.load(open(sys.argv[1],encoding='utf-8')) else 1)" $chart && det="DETAILS=$o/box_mesh.npz;$o/draped.npz;$chart"   # sewn details, a named look (denim)
           env $q ${det:+"$det"} VIEWS=${VIEWS:-$v} "$BL" -b --factory-startup --python-exit-code 1 -P drape/render_cycles.py -- $BODY_DOWN/fitted.npz "$(pwd -W)/$o/views" $o/draped.npz:$COLOR 2>&1 | grep -E "Saved|Error|Traceback"; }
compare() { if [ "${RENDER:-1}" = 0 ]; then a="${PHOTO:+$PHOTO::photo} $o/front.png::front $o/side.png::side"
            else a="${PHOTO:+$PHOTO::photo} $o/views/photo.png::ours"; for w in side back; do [ $o/views/$w.png -nt $o/draped.npz ] && a="$a $o/views/$w.png::$w"; done; fi
            python drape/side_by_side.py $o/compare.png $a; }

if stale drape/$name.json $chart drape/$([ "$KIND" = bottom ] && echo make_pants.py || echo make_tee.py); then stage pattern pattern || exit 1; else echo "pattern  reused" | tee -a $T; fi
if [ "$KIND" = bottom ]; then prep=drape/prep_panels.py; src=drape/$name.json      # trousers: wrapped straight from the pattern
else prep=drape/prep_tee_box.py; src=drape/${name}_mesh.npz
  if stale drape/${name}_mesh.npz drape/$name.json drape/prep_tee.py; then stage tri tri || exit 1; else echo "tri      reused" | tee -a $T; fi; fi
if stale $o/box_mesh.npz $src $prep || [ "$(cat $o/box_mesh.key 2>/dev/null)" != "$key" ]; then stage mesh box || exit 1
else echo "mesh     reused" | tee -a $T; fi
[ "${MESH_ONLY:-0}" = 1 ] && exit 0     # MESH_ONLY=1: stop at box_mesh.npz, the cloth is done on the GPU host (drape/gpu/)
stage sim sim || exit 1; stage measure measure || exit 1
[ "${RENDER:-1}" = 1 ] && { stage render render || exit 1; }
stage compare compare
