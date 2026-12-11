"""Per-seam diagnosis of a dressed garment: for every pair of panels that is sewn together, the seam's rest length on
each side (from the flat pattern), the gap between sewn points at the start (box mesh) and, if given, after draping.
Usage: python drape/diag_seams.py <name> [draped.npz]     (reads drape/<name>.json and the box mesh: box_mesh.npz beside
       draped.npz if there is one (fit_tee.sh puts it there), else drape/<name>_box_mesh.npz)
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
names = list(json.load(open(os.path.join(HERE, name + ".json")))["panels"])
_bx = os.path.join(os.path.dirname(sys.argv[2]), "box_mesh.npz") if len(sys.argv) > 2 else ""
M = np.load(_bx if _bx and os.path.exists(_bx) else os.path.join(HERE, name + "_box_mesh.npz")); V, UV, pid, sew = M["V"], M["UV"], M["pid"], M["sew"]
D = None
if len(sys.argv) > 2:
    d = np.load(sys.argv[2]); D = d["V"] if "V" in d else d[d.files[0]]
    print("draped keys", d.files, "verts", len(D), "mesh verts", len(V))


def chain_len(idx):
    """Length of the polyline through points idx in the flat pattern, ordered by a greedy nearest-neighbour walk
    starting from an end point (the point farthest from the centroid)."""
    idx = np.unique(idx); P = UV[idx]
    if len(P) < 2:
        return 0.0
    cur = int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1))); left = set(range(len(P))) - {cur}; L = 0.0
    while left:
        ls = np.array(sorted(left)); dd = np.linalg.norm(P[ls] - P[cur], axis=1); j = int(np.argmin(dd))
        L += dd[j]; cur = int(ls[j]); left.discard(cur)
    return L


key = np.sort(np.c_[pid[sew[:, 0]], pid[sew[:, 1]]], 1)
print(f"{'seam (panel A - panel B)':42s} pairs  restA  restB  diff | start gap med/max" + ("  | draped gap med/max" if D is not None else ""))
for ka, kb in np.unique(key, axis=0):
    m = (key[:, 0] == ka) & (key[:, 1] == kb); s = sew[m]
    a = np.where(pid[s[:, 0]] == ka, s[:, 0], s[:, 1]); b = np.where(pid[s[:, 0]] == ka, s[:, 1], s[:, 0])
    if ka == kb:                      # a seam inside one panel: split by which column
        a, b = s[:, 0], s[:, 1]
    la, lb = chain_len(a) * 100, chain_len(b) * 100
    g0 = np.linalg.norm(V[s[:, 0]] - V[s[:, 1]], axis=1) * 100
    line = f"{names[ka][:20]:20s}-{names[kb][:20]:20s} {len(s):5d} {la:6.1f} {lb:6.1f} {la - lb:+6.1f} | {np.median(g0):5.1f} {g0.max():5.1f}"
    if D is not None and len(D) == len(V):
        g1 = np.linalg.norm(D[s[:, 0]] - D[s[:, 1]], axis=1) * 100
        line += f"  | {np.median(g1):5.1f} {g1.max():5.1f}"
    print(line)
