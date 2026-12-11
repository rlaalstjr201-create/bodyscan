"""Start for putting a draped top on over draped trousers: the top as it hangs on the body alone, with every point that
lies inside the trousers lifted out along its body normal to just over them (trousers' stand-off there + GAP).
sim_blender.py then lets it settle with the trousers as a still collider (START=<this> EXTRA=<trousers>).
Dressing the top round the body with the trousers already there twisted a long loose tee (its starting panels cross
the trousers' waist), and growing the trousers out from the skin under a draped tee tucked its hem in (2026-12-11).
Usage: python drape/over_layer.py <top draped.npz> <trousers draped.npz> <body fitted.npz> <out.npz>"""
import sys
import numpy as np
from scipy.spatial import cKDTree

top_p, low_p, body_p, out = sys.argv[1:5]
GAP = 0.006
T = dict(np.load(top_p)); V = T["V"].copy(); J = np.load(low_p)["V"]; BV = np.load(body_p)["V"]
bt = cKDTree(BV)
dj, ij = bt.query(J)                                   # trousers: stand-off from the body at each body point
off = np.zeros(len(BV)); np.maximum.at(off, ij, dj)
# spread the stand-off to body points nearby (the trousers' points are ~0.75 cm apart, the body's ~1-2 cm)
has = np.nonzero(off > 0)[0]; ht = cKDTree(BV[has])
d_, i_ = ht.query(BV, k=6, distance_upper_bound=0.03)
off_s = np.zeros(len(BV))
for k in range(6):
    ok = np.isfinite(d_[:, k]); idx = np.minimum(i_[:, k], len(has) - 1)
    off_s[ok] = np.maximum(off_s[ok], off[has[idx[ok]]])
ztop = J[:, 2].max()
db, ib = bt.query(V)
need = off_s[ib] + GAP
lift = (V[:, 2] < ztop + 0.02) & (off_s[ib] > 0) & (db < need)
n = (V - BV[ib]) / np.maximum(db, 1e-6)[:, None]
V[lift] = BV[ib[lift]] + n[lift] * need[lift, None]
moved = np.linalg.norm(V - T["V"], axis=1) * 100
T["V"] = V; np.savez(out, **T)
print(f"lifted {lift.sum()} of {len(V)} points over the trousers: median {np.median(moved[lift]):.1f} cm, max {moved.max():.1f} cm -> {out}")
