"""python hem_kinks.py <result.npz | draped.npz> ... <box_mesh.npz>: how sharply each opening's edge turns, over 1 cm to each side (deg)"""
import sys

import numpy as np

import quality_gate as q

G = np.load(sys.argv[-1])
F, UV = G["F"], G["UV"]
inv = q.weld_pairs(len(G["V"]), G["sew"])
inv = inv[0] if isinstance(inv, tuple) else inv
e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
_, k, n = np.unique(np.sort(inv[e], 1), axis=0, return_inverse=True, return_counts=True)
near = {}
for a, b in inv[e[n[k.ravel()] == 1]]:
    near.setdefault(a, []).append(b)
    near.setdefault(b, []).append(a)
loops, seen = [], set()
for s in near:
    if s in seen:
        continue
    loop, last, at = [], None, s
    while at not in seen:
        seen.add(at)
        loop.append(at)
        last, at = at, next((x for x in near[at] if x != last and x not in seen), at)
    loops.append(np.array(loop))
for name in sys.argv[1:-1]:
    V = np.load(name)["V"].astype(float)
    W = np.zeros((inv.max() + 1, 3))
    W[inv] = V
    print(name)
    for L in loops:
        P = W[L]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1))]
        at = np.arange(0, s[-1], 0.0025)
        Q = np.array([np.interp(at, s, np.r_[P, P[:1]][:, i]) for i in range(3)]).T
        a, b = Q - np.roll(Q, 4, 0), np.roll(Q, -4, 0) - Q
        t = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))
        print(f"   {s[-1] * 100:5.0f} cm at {P.mean(0).round(2)}: mean {t.mean():4.1f}, 95% {np.percentile(t, 95):3.0f}, sharpest {t.max():3.0f}; over 40 deg: {(t > 40).mean() * 100:3.0f} %")
