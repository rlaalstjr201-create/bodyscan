"""Plain-cloth pictures of worn results side by side, front, side and back, and their fold contrast (folds.py), in seconds
and without the GPU. No shadows: for choosing between experiments, not for judging a garment.
  python quick.py <out.png> <job.npz> <result.npz> [<result.npz> ...]"""
import os
import sys

import numpy as np
from PIL import Image

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from folds import folds

PX, H, W = 10.0, 1000, 660      # pixels per cm; 100 x 66 cm
LAMPS = np.array([[1.0, 2.6, 3.6], [-2.4, 1.6, 2.4]])      # x right, y up, z towards the camera
POWER, SKY = (0.75, 0.2), 0.3


def normals(P, F, sew=None):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    v = np.zeros_like(P)
    for i in range(3):
        np.add.at(v, F[:, i], n)
    if sew is not None:
        for a, b in sew:
            v[a] = v[b] = v[a] + v[b]
    return v / (np.linalg.norm(v, axis=1)[:, None] + 1e-12)


def picture(P, F, N, col, turn, top, k=9):
    """parallel rays; every triangle is sampled k(k+1)/2 times, the nearest sample is kept in each pixel"""
    c, s = np.cos(turn), np.sin(turn)
    R = np.array([[c, s, 0], [0, 0, 1], [s, -c, 0]])      # front of the figure is -y
    Q, M = P @ R.T, N @ R.T
    ij = np.array([(i, j) for i in range(k) for j in range(k - i)]) / (k - 1)
    w = np.c_[1 - ij.sum(1), ij]
    q, m = (np.einsum("sk,fkd->fsd", w, X[F]).reshape(-1, 3) for X in (Q, M))
    m /= np.linalg.norm(m, axis=1)[:, None] + 1e-12
    m[m[:, 2] < 0] *= -1
    L = LAMPS / np.linalg.norm(LAMPS, axis=1)[:, None]
    light = SKY * (0.8 + 0.2 * m[:, 1]) + np.clip(m @ L.T, 0, None) @ np.array(POWER)
    x, y = (q[:, 0] * 100 * PX + W / 2).astype(int), ((top - q[:, 1]) * 100 * PX).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    at = (y * W + x)[ok]
    o = np.lexsort((-q[ok, 2], at))
    a, first = np.unique(at[o], return_index=True)
    im = np.full((H * W, 3), 245.0)
    linear = light[ok][o][first][:, None] * np.repeat(col, len(w), 0)[ok][o][first]
    im[a] = 255 * np.clip(linear, 0, 1) ** (1 / 2.2)
    return Image.fromarray(im.reshape(H, W, 3).astype(np.uint8))


def views(job, V, body, turns=(0, np.pi / 2, np.pi)):
    F = job["F"].copy()
    back = job["V"][F][:, :, 1].mean(1) > 0
    F[back] = F[back][:, [0, 2, 1]]
    P, T = np.r_[V, body], np.r_[F, job["BF"] + len(V)]
    N = np.r_[normals(V, F, job["sew"]), normals(body, job["BF"])]
    col = np.r_[np.tile([0.36, 0.66, 0.46], (len(F), 1)), np.tile([0.5, 0.36, 0.3], (len(job["BF"]), 1))]
    top = V[:, 2].max() + 0.04
    return [picture(P, T, N, col, a, top) for a in turns]


if __name__ == "__main__":
    out, job = sys.argv[1], np.load(sys.argv[2])
    rows = []
    for r in sys.argv[3:]:
        d = np.load(r)
        ims = views(job, d["V"].astype(float), (d["body"] if "body" in d else job["body"][-1]).astype(float))
        cx = W // 2
        for name, im, box in (("chest", ims[0], (cx - 110, 180, cx + 110, 330)), ("belly", ims[0], (cx - 110, 400, cx + 110, 600)),
                              ("back", ims[2], (cx - 110, 160, cx + 110, 560))):
            print(os.path.basename(r), name, *[f"{v:.2f}" for v in folds(im, PX, box)])
        rows.append(np.hstack([np.asarray(i)[:860] for i in ims]))
    Image.fromarray(np.vstack(rows)).save(out)
