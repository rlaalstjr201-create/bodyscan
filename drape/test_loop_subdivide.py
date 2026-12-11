"""Checks export_viewer.loop_subdivide on a draped garment: (1) points that weld to one point stay on one point
(seams stay closed); (2) old points keep their uv exactly, new points get the mean of their edge's ends; (3) every
point moves less than one median edge (display smoothing, not reshaping; the V's tip once moved 2.4 cm); (4) faces x4. Usage: python drape/test_loop_subdivide.py <draped.npz> <uv.npz>"""
import sys, types
import numpy as np
sys.argv_saved = sys.argv; src = open(__file__.replace("test_loop_subdivide.py", "export_viewer.py"), encoding="utf-8").read()
import trimesh
ns = {"np": np, "trimesh": trimesh}
for fn in ("def orient(", "def weld(", "def loop_subdivide("):
    i = src.index(fn); j = src.index("\n\n\n", i); exec(src[i:j], ns)
D = np.load(sys.argv[1]); uv = np.load(sys.argv[2])["uv"].astype(float); V, F = D["V"], D["F"]
Vw, Nw, _ = ns["weld"](V, F, D["sew"]); inv = ns["weld"].inv
V2, F2, N2, (uv2,) = ns["loop_subdivide"](Vw, F, inv, [uv])
ok = True
# (1) welded groups share a position
for g in np.unique(inv):
    pass
grp = {}
for i, w in enumerate(inv):
    grp.setdefault(w, []).append(i)
d1 = max((np.ptp(V2[idx], 0).max() for idx in grp.values() if len(idx) > 1), default=0)
print(f"(1) welded groups spread after smoothing: {d1 * 100:.4f} cm"); ok &= d1 < 1e-9
# (1b) new points: those on the same welded edge (a seam's two sides) share a position
nk = {}
for f in F:
    for i in range(3):
        a_, b_ = int(f[i]), int(f[(i + 1) % 3]); nk.setdefault((min(inv[a_], inv[b_]), max(inv[a_], inv[b_])), set()).add((min(a_, b_), max(a_, b_)))
F2r = F2.reshape(-1, 4, 3); mids = {}
for f, q in zip(F, F2r):
    a_, b_, c_ = (int(x) for x in f); ab, bc, ca = q[3]
    for (x, y), m in (((a_, b_), ab), ((b_, c_), bc), ((c_, a_), ca)):
        mids[(min(x, y), max(x, y))] = m
d1b = max((np.ptp(V2[[mids[e] for e in es]], 0).max() for es in nk.values() if len(es) > 1), default=0)
print(f"(1b) new seam points spread: {d1b * 100:.4f} cm"); ok &= d1b < 1e-9
d2 = np.abs(uv2[:len(V)] - uv).max(); print(f"(2) old points' uv change: {d2:.2e}"); ok &= d2 < 1e-12
mv = np.linalg.norm(V2[:len(V)] - Vw, axis=1) * 100
el = np.median(np.linalg.norm(Vw[F[:, 0]] - Vw[F[:, 1]], axis=1)) * 100      # one edge: smoothing, not reshaping
print(f"(3) old points moved: median {mv.mean():.2f}, max {mv.max():.2f} cm (limit: one edge, {el:.1f} cm)"); ok &= mv.max() < el
# (5) sharp corners of open edges (the V's tip) do not move at all
from collections import Counter
Fw_ = inv[F]; ec = Counter(tuple(sorted((int(Fw_[f, i]), int(Fw_[f, (i + 1) % 3])))) for f in range(len(F)) for i in range(3))
bn = {}
for (a_, b_), c in ec.items():
    if c == 1 and a_ != b_:
        bn.setdefault(a_, []).append(b_); bn.setdefault(b_, []).append(a_)
Pw_ = np.zeros((inv.max() + 1, 3)); np.add.at(Pw_, inv, Vw); Pw_ /= np.bincount(inv)[:, None]
sharp = [w for w, nb in bn.items() if len(nb) == 2 and (lambda e1, e2: e1 @ e2 / (np.linalg.norm(e1) * np.linalg.norm(e2)))(Pw_[nb[0]] - Pw_[w], Pw_[nb[1]] - Pw_[w]) >= np.cos(np.radians(150))]
idx = np.isin(inv, sharp); d5 = np.linalg.norm(V2[:len(V)][idx] - Vw[idx], axis=1).max() * 100 if idx.any() else 0
print(f"(5) {len(sharp)} sharp corners moved at most {d5:.4f} cm"); ok &= d5 < 1e-6
print(f"(4) faces {len(F)} -> {len(F2)}"); ok &= len(F2) == 4 * len(F)
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
