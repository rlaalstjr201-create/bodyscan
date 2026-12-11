# Property test for drape/details.py locate(): a pattern point maps onto the draped cloth through its flat triangle.
# Run: PYTHONPATH=".pylib;drape" python drape/test_details.py [N]
# Properties on the real OHESHIO pattern mesh (drape/out_oheshio_pants_v10/box_mesh.npz), random points in a panel:
#   1. round trip: with the cloth "draped" flat as its own pattern (V = (UV, 0)), locate(q) == (q, 0)
#   2. follows the cloth: under any random affine map of the flat cloth, locate(q) == the same map of (q, 0)
# A failure prints the seed and the point.
import sys
import numpy as np
import details

M = dict(np.load("drape/out_oheshio_pants_v10/box_mesh.npz"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
fails = 0
for sd in range(N):
    rng = np.random.default_rng(sd)
    k = int(rng.choice(np.unique(M["pid"])))
    Fk = M["F"][(M["pid"][M["F"]] == k).all(1)]
    t = Fk[rng.integers(len(Fk))]; w = rng.dirichlet([1, 1, 1])
    q = (w[:, None] * M["UV"][t]).sum(0)                      # a point inside the panel
    flat = np.c_[M["UV"], np.zeros(len(M["UV"]))]
    A = rng.normal(size=(3, 3)); b = rng.normal(size=3)
    for name, Vd, want in (("flat", flat, np.r_[q, 0]), ("affine", flat @ A.T + b, np.r_[q, 0] @ A.T + b)):
        got = details.locate(M, Vd, k, q[None])[0]
        if np.abs(got - want).max() > 1e-6:
            fails += 1; print(f"FAIL seed {sd} {name}: panel {k} q {q.round(4)} got {got.round(5)} want {want.round(5)}")
print(f"{N} cases, {fails} failing"); sys.exit(1 if fails else 0)
