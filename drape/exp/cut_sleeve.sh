# A product's job with the sleeve cut to a width and a cap given by hand, under another name (nothing of the product is touched).
#   bash drape/exp/cut_sleeve.sh <product> <size> <body> <width cm> <cap cm> <new name>
set -e
export PYTHONPATH=.pylib PYTHONUTF8=1
p=$1; s=$2; B=$3; n=$6; o=drape/out_$n; mkdir -p $o
python - "$p" "$s" "$4" "$5" "$o/chart.json" <<'P'
import json, sys
p, s, w, c, out = sys.argv[1:]
j = json.load(open(f"products/{p}/chart.json", encoding="utf-8"))
j["sizes"][s].update({"소매폭": float(w), "소매산": float(c)})
json.dump(j, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
P
E="ARMHOLE_STRAIGHT=keep RIB_CM=0"
env $E SLEEVE_OPEN=10 python drape/make_tee.py std $o/chart.json $s $n > $o/pattern1.log 2>&1
for cm in 1.5 0.5; do
  env FORCE=1 $E SP_CM=$cm bash drape/fit.sh $o/chart.json $s $n BODY=${B}_am30 BODY_MID=$B BODY_DOWN=${B}_down > $o/fit_$cm.log 2>&1
  [ $cm = 1.5 ] && mv $o/box_mesh.npz $o/box_mesh_c.npz
done
grep -h "under-arm moved" $o/*.log | tail -1
python -W ignore drape/gpu/pack_job.py $o/box_mesh.npz $o/box_mesh_c.npz "${B}_am30/fitted.npz;$B/fitted.npz;${B}_down/fitted.npz" drape/gpu/jobs/$n.npz products/$p/worn.json tee
