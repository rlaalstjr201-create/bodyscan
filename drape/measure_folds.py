"""How crumpled is each part of a draped garment? Angle between neighbouring triangles (0 = flat), per panel group,
and how many triangle pairs of the sleeve cut through each other (cloth passing through itself).
Usage: python drape/measure_folds.py <draped.npz> <mesh.npz with pid> <pattern.json>"""
import sys, json, numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
G = np.load(sys.argv[1]); M = np.load(sys.argv[2]); names = list(json.load(open(sys.argv[3]))["panels"])
V, F, pid = G["V"], G["F"], M["pid"]
n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
adj = defaultdict(list)
for fi, f in enumerate(F):
    for i in range(3):
        adj[tuple(sorted((int(f[i]), int(f[(i + 1) % 3]))))].append(fi)
pairs = np.array([v for v in adj.values() if len(v) == 2])
ang = np.degrees(np.arccos(np.clip((n[pairs[:, 0]] * n[pairs[:, 1]]).sum(1), -1, 1)))
grp = np.array(["sleeve" if "sleeve" in names[pid[F[p, 0]]] else "torso" for p in pairs[:, 0]])
for g in ("torso", "sleeve"):
    a = ang[grp == g]
    print(f"{g:6s}: fold angle median {np.median(a):.1f} deg, 90th pct {np.percentile(a, 90):.1f}, sharper than 60 deg {np.mean(a > 60) * 100:.1f}%, than 120 deg {np.mean(a > 120) * 100:.1f}%")


def seg_tri(p, q, a, b, c):
    e1, e2 = b - a, c - a; d = q - p; h = np.cross(d, e2); det = e1 @ h
    if abs(det) < 1e-14:
        return False
    s = p - a; u = (s @ h) / det
    if u < 0 or u > 1:
        return False
    qv = np.cross(s, e1); v = (d @ qv) / det
    if v < 0 or u + v > 1:
        return False
    t = (e2 @ qv) / det
    return 1e-6 < t < 1 - 1e-6


sf = np.nonzero(np.array(["sleeve" in names[pid[f[0]]] for f in F]))[0]
cen = V[F[sf]].mean(1); tree = cKDTree(cen); hit = 0
for i, fi in enumerate(sf):
    for j in tree.query_ball_point(cen[i], 0.03):
        fj = sf[j]
        if fj <= fi or len(set(F[fi]) & set(F[fj])):
            continue
        a, b, c = V[F[fj]]
        if any(seg_tri(V[F[fi][k]], V[F[fi][(k + 1) % 3]], a, b, c) for k in range(3)):
            hit += 1
print(f"sleeve triangles cutting through each other: {hit} pairs (of {len(sf)} sleeve triangles)")
