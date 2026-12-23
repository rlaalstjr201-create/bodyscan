"""The gap between the arm and the trunk beside it at each height, cm, for bodies with the arms hanging.
python drape/exp/arm_gap.py runs/<body>_down ...      rows: share of the body's height; the armpit is where the two join"""
import sys

import numpy as np
import trimesh

print("share of height   " + "  ".join(f"{0.60 + 0.01 * k:5.2f}" for k in range(16)))
for run in sys.argv[1:]:
    d = np.load(f"{run}/fitted.npz")
    m = trimesh.Trimesh(d["V"], d["F"], process=False)
    h = np.ptp(d["V"][:, 2])
    low = d["V"][:, 2].min()
    row = []
    for k in range(16):
        cut = m.section([0, 0, 1], [0, 0, low + (0.60 + 0.01 * k) * h])
        loops = sorted((np.asarray(c)[:, :2] for c in cut.discrete), key=lambda c: -np.ptp(c[:, 0])) if cut else []
        if len(loops) < 3:      # arm and trunk are one outline: above the armpit
            row.append(None)
            continue
        trunk = loops[0]
        row.append(min(np.linalg.norm(trunk[:, None] - a[None], axis=2).min() for a in loops[1:3]) * 100)
    print(f"{run[5:]:17} " + "  ".join("    -" if v is None else f"{v:5.2f}" for v in row))
