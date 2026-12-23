"""python size_sheet.py <out.png> <job.npz>,<worn or draped .npz> ...   each garment from the front, the side and the back, all at one scale, feet on one line"""
import sys

import numpy as np
from PIL import Image

S = 480


def picture(P, T, skin, vn, deg, c, h):
    r = np.radians(deg)
    ax, to = np.array([np.cos(r), np.sin(r), 0]), np.array([np.sin(r), -np.cos(r), 0])
    near = np.linalg.norm(P[T].mean(1) - c, axis=1) < h
    T, skin = T[near], skin[near]
    b = np.linspace(0, 1, int(S / h * 0.012) + 3)
    uv = np.array([(x, y) for x in b for y in b if x + y <= 1.0001])
    w = np.c_[1 - uv.sum(1), uv]
    q, n = (np.einsum("kj,fjd->fkd", w, A[T]).reshape(-1, 3) for A in (P, vn))
    k = np.repeat(skin, len(w))
    u, v = ((q - c) @ ax * S / h + S / 2).astype(int), (S / 2 - (q[:, 2] - c[2]) * S / h).astype(int)
    ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
    u, v, q, n, k = u[ok], v[ok], q[ok], n[ok], k[ok]
    o = np.argsort(q @ to)
    n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)
    n *= np.where(n @ to < 0, -1, 1)[:, None]
    lamp = to * 0.5 + ax * -0.7 + np.array([0, 0, 0.5])
    shade = 0.2 + 0.8 * np.clip(n @ lamp / np.linalg.norm(lamp), 0, 1)
    im = np.full((S, S, 3), 235.0)
    im[v[o], u[o]] = (np.where(k[:, None], [205, 170, 150], [150, 205, 175]) * shade[:, None])[o]
    return im


cells = []
for a in sys.argv[2:]:
    J, R = (np.load(f) for f in a.split(","))
    F = J["F"].copy()
    turned = J["V"][F][:, :, 1].mean(1) > 0
    F[turned] = F[turned][:, [0, 2, 1]]
    V, B = R["V"].astype(float), J["body"][-1].astype(float)
    P, T = np.r_[V, B], np.r_[F, J["BF"] + len(V)]
    N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    vn = np.zeros_like(P)
    for i in range(3):
        np.add.at(vn, T[:, i], N)
    for p, q in J["sew"]:
        vn[p] = vn[q] = vn[p] + vn[q]
    skin = np.arange(len(T)) >= len(F)
    cells.append(np.hstack([picture(P, T, skin, vn, d, np.array([0, 0, 1.25]), 1.25)[:, 90:390] for d in (0, 90, 180)]))
rows = [np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)]
Image.fromarray(np.vstack(rows).astype(np.uint8)).save(sys.argv[1])
