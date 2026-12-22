"""Neck edge -> armhole seam -> sleeve end, seen from the front: the photo's three points (read by eye on a 3x picture,
+-1 px = 0.15 cm) and the same three on ours.  python sleeve_parts.py <box_mesh.npz> <result.npz> ..."""
import sys

import numpy as np

PX = 6.8
PHOTO = {"viewer's left": [(425, 247), (330, 301), (292, 424)], "viewer's right": [(535, 248), (622, 307), (659, 425)]}


def line(tag, p):
    p = np.asarray(p, float)
    a, b = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])
    d = np.abs(p - p[0])
    print(f"{tag:34} neck-seam {a:5.1f} seam-end {b:5.1f} | seam out {d[1, 0]:5.1f} down {d[1, 1]:5.1f} | end out {d[2, 0]:5.1f} down {d[2, 1]:5.1f}")


BACK = {"back, viewer's left": [None, (1785, 160), (1700, 458)], "back, viewer's right": [None, (2470, 172), (2545, 475)]}      # on slv.png as shown
for k, p in BACK.items():
    print("photo", k, "seam-end", round(np.linalg.norm(np.subtract(p[2], p[1])) * 1.304 / 3 / PX, 1))
for k, p in PHOTO.items():
    line("photo " + k, np.array(p) / PX)
G = np.load(sys.argv[1])
if len(sys.argv) < 3:
    print({k: G[k].shape for k in G.files})
    sys.exit()
print("pattern: shoulder 47.5, neck hole 17.0, sleeve 21.0 (chart)")
names = [str(n) for n in G["names"]]
print(names)
pid, sew = G["pid"], G["sew"]
sleeve = np.array(["sl" in names[p].lower() for p in pid])
body = ~sleeve
F = np.sort(np.vstack([G["F"][:, e] for e in ([0, 1], [1, 2], [2, 0])]), 1)
E, n = np.unique(F, axis=0, return_counts=True)
edge = np.unique(E[n == 1])
sewn = np.unique(sew)
hem = np.setdiff1d(edge[sleeve[edge]], sewn)      # a sleeve's open edge
a, b = sew.T
arm = a[(sleeve[a] & body[b]) | (body[a] & sleeve[b])]
front = np.array(["ftorso" in names[p] for p in pid])
shoulder = a[body[a] & body[b] & (front[a] != front[b])]      # shoulder and side seams
for r in sys.argv[2:]:
    V = np.load(r)["V"] * 100
    for side, s in (("x<0", -1), ("x>0", 1)):
        X = V[:, 0] * s
        on = lambda ids: ids[X[ids] > 0]
        top = on(shoulder)[V[on(shoulder), 2] > V[on(arm), 2].max() - 1]      # the shoulder seam alone
        q = [top[X[top].argmin()], on(arm)[V[on(arm), 2].argmax()], on(hem)[X[on(hem)].argmax()]]
        line(r.split("/")[-1] + " " + side, np.c_[V[q, 0], -V[q, 2]])
        print("      depth (y) of the three", V[q, 1].round(1), "| in 3D", np.linalg.norm(np.diff(V[q], axis=0), axis=1).round(1))
