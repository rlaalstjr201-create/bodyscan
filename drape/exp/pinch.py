"""Where the cloth lies between arm and side: python drape/exp/pinch.py <job.npz>,<worn_film.npz> ...   The film's last frame (coarse cloth, arms down).
The under-arm seam's height as a share of the body's, and at each level the gap between arm and trunk (mm, left right) and the cloth points within 12 mm of both"""
import sys

import numpy as np
import trimesh
from garment_steps import Cloth
from scipy.spatial import cKDTree


def rings(V, F, z):
    cut = trimesh.Trimesh(V, F, process=False).section([0, 0, 1], [0, 0, z])
    w = np.linspace(0, 1, 8, endpoint=False)[:, None, None]
    out = [((1 - w) * c[:-1] + w * c[1:]).reshape(-1, 2) for c in (np.asarray(q)[:, :2] for q in cut.discrete)]
    return sorted(out, key=lambda c: c[:, 0].min() + c[:, 0].max())


for a in sys.argv[1:]:
    J, film = (np.load(f) for f in a.split(","))
    c = Cloth(J, "c_")
    C, B = film["cloth"][-1].astype(float)[c.inv], film["body"][-1].astype(float)
    H, sleeve = float(J["height"]), np.zeros(len(J["c_V"]), bool)
    sleeve[J["c_F"][J["c_sleeve"] != 0]] = True
    sew = J["c_sew"]
    hole = C[sew[sleeve[sew[:, 0]] != sleeve[sew[:, 1]]][:, 0]]
    print(a.split(",")[0][-16:], "under-arm seam at", [round(hole[hole[:, 0] * s > 0][:, 2].min() / H, 3) for s in (-1, 1)])
    for z in np.arange(0.66, 0.79, 0.01):
        r = rings(B, J["BF"], z * H)
        if len(r) < 3:
            print(f"  {z:.2f} one outline")
            continue
        T, at = cKDTree(np.concatenate(r[1:-1])), np.abs(C[:, 2] - z * H) < 0.006
        arms = (r[0], r[-1])
        n = [int((at & (cKDTree(q).query(C[:, :2])[0] < 0.012) & (T.query(C[:, :2])[0] < 0.012)).sum()) for q in arms]
        print(f"  {z:.2f} gap", *(f"{T.query(q)[0].min() * 1000:6.1f}" for q in arms), "  cloth between", *n)
