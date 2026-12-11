#!/bin/bash
# OHESHIO denim 1 on the studio model's stand-in (model160t: feet 15 cm apart, toes out 9 deg), derby shoes, rendered
# against the shop photos. Usage: bash drape/run_photo160.sh <name> [KEY=VAL ...]   -> drape/out_<name>/compare_*.png
n=$1; shift
cd "$(dirname "$0")/.."
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; B=runs/model160t
bash drape/fit.sh charts/oheshio_denim.json 1 oheshio_denim OUT=$n BODY=${B}_am30 BODY_MID=$B BODY_DOWN=${B}_down COLOR=denim RENDER=0 \
  SHOES=auto SHOE_STYLE=derby SOLE_MM=25 TUCK_CM=7 "$@" 2>&1 | grep -E "waistband top|left leg|Trace|Error" | sed "s/^/$n /" | cut -c1-170
o=drape/out_$n; D=products/oheshio_denim
SHOE_LEATHER=0.022,0.009,0.005 SHOES=drape/shoes_model160t_down_derby25.npz DETAILS="$o/box_mesh.npz;$o/draped.npz;charts/oheshio_denim.json" \
  SAMPLES=32 RES=700,1100 VIEWS=front,az-35,legs0,legs180,legs90 "$BL" -b --factory-startup -P drape/render_cycles.py -- \
  ${B}_down/fitted.npz "$(pwd -W)/$o/views" $o/draped.npz:denim 2>&1 | grep -E "Error|Trace"
PYTHONPATH=.pylib python drape/compare_photo.py $o/compare_front.png 163 $D/m160_front.png $o/views/front.png $D/m160_q30.png $o/views/az-35.png | tail -1
PYTHONPATH=.pylib python - "$o" "$D" <<'PY'
import sys
from PIL import Image
o, D = sys.argv[1] + "/", sys.argv[2] + "/"
ims = [Image.open(f).convert("RGB") for f in [D + "m160_legs_side.png", o + "views/legs0.png", o + "views/legs90.png", D + "m160_legs_back.png", o + "views/legs180.png"]]
ims = [i.resize((int(i.width * 700 / i.height), 700)) for i in ims]
x = Image.new("RGB", (sum(i.width + 6 for i in ims), 700), "white"); k = 0
for i in ims:
    x.paste(i, (k, 0)); k += i.width + 6
x.save(o + "compare_legs.png")
PY
