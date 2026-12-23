#!/bin/bash
# An experiment's cloth in the real viewer, with the product's texture: six pictures in drape/out_exp/look_<name>/
#   bash drape/exp/look.sh <name> <result.npz> <box_mesh.npz> <pattern.json> <products/m...> <body shown, fitted.npz>
set -e
n=$1; o=drape/out_exp/look_$n; mkdir -p $o/flat; export PYTHONPATH='.pylib;drape'
python - "$2" "$3" "$o" "$6" <<'P'
import sys, numpy as np
sys.path[:0] = ["drape"]
import quality_gate as q
R, G, o = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
if "body" in R.files:      # the green tee worn on another pose was drawn on this body: bare shoulders through the cloth (2026-12-23)
    from scipy.spatial import cKDTree
    b = R["body"][R["body"][:, 2] > 0.55 * R["body"][:, 2].max()]
    far = cKDTree(np.load(sys.argv[4])["V"]).query(b)[0].max()
    assert far < 2e-3, f"worn on another body or pose than the one shown: {far * 100:.1f} cm off"
V = R["V"].astype(float); inv = q.weld_pairs(len(V), G["sew"]); inv = inv[0] if isinstance(inv, tuple) else inv
C = np.zeros((inv.max() + 1, 3)); np.add.at(C, inv, V); C /= np.maximum(np.bincount(inv), 1)[:, None]
np.savez(o + "/draped.npz", V=C[inv], F=G["F"], UV=G["UV"], sew=G["sew"])
P
cp drape/out_m6120599/fabric_used.json $o/      # the same cloth, SED-1044
cp "$3" $o/box_mesh.npz
if [ -n "$FLAT" ]; then cp $FLAT/* $o/flat/; else python drape/flat_texture.py $o/draped.npz $4 $5 $o/flat/tex > $o/texture.log 2>&1; fi
SEAM_RELAX=0 SMOOTH=1 EDGE_MM=${EDGE_MM:-2.0} python drape/export_viewer.py viewer/_$n.html $6 "$o/draped.npz:$n:tex=$o/flat/tex.png;$o/flat/tex_uv.npz" > $o/viewer.log 2>&1
rm -f $o/view_*.png      # one at a time (shoot.py): three at once failed when memory was short
PYTHONUTF8=1 python drape/exposure.py viewer/_$n.html
for k in 1 2 3; do python drape/exp/shoot.py $n 100 | tail -1; done
ls $o
