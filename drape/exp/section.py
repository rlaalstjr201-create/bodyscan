"""Level cuts through the arm hole, sleeve and trunk panels in their own colours, to see which cloth makes the tongue behind the arm.
python drape/exp/section.py <job.npz> <worn.npz> <out.png>      seen from above, the front below; heights in cm from the under-arm point"""
import sys

import numpy as np
from PIL import Image, ImageDraw

J, W = np.load(sys.argv[1]), np.load(sys.argv[2])
V, F, pid, B, BF = W["V"], J["F"], J["pid"], W["body"], J["BF"]
SCALE = 2200      # points of the picture for a metre
COLOURS = [(200, 40, 40), (30, 90, 220), (20, 150, 60), (230, 140, 0), (150, 40, 180), (0, 160, 170), (120, 80, 20), (90, 90, 90)]


def cut(X, T, z):
    """(pieces of line, their triangles) where the triangles cross height z"""
    h = X[T][:, :, 2] - z
    t = np.flatnonzero((h.min(1) < 0) & (h.max(1) > 0))
    out = []
    for k in t:
        ends = [X[T[k, i]] + (X[T[k, j]] - X[T[k, i]]) * h[k, i] / (h[k, i] - h[k, j]) for i, j in ((0, 1), (1, 2), (2, 0)) if h[k, i] * h[k, j] < 0]
        out.append((ends[0], ends[-1], k))
    return out


sew = J["sew"]
sides = pid[np.unique(sew)]
trunk = sorted(set(pid), key=lambda p: -np.ptp(J["UV"][pid == p][:, 1]))[:2]
low = {s: V[(~np.isin(pid, trunk)) & (V[:, 0] * s > 0)] for s in (1, -1)}
near = np.unique(sew)[~np.isin(sides, trunk)]
under = float(np.median([V[near][V[near][:, 0] * s > 0][np.abs(V[near][V[near][:, 0] * s > 0][:, 0]).argsort()[:6], 2].mean() for s in (1, -1)]))
if len(sys.argv) > 4:
    under = float(sys.argv[4]) / 100
rows = (8, 4, 1, -1, -3, -5)
im = Image.new("RGB", (3 * 700, 2 * 760), "white")
d = ImageDraw.Draw(im)
for n, up in enumerate(rows):
    ox, oy = (n % 3) * 700 - 100, (n // 3) * 760 + 380
    d.text((ox + 120, oy - 370), f"{up:+d} cm", fill="black")
    to = lambda p: (ox + p[0] * SCALE, oy - p[1] * SCALE)
    for X, T, colour in ((B, BF, None), (V, F, pid)):
        for a, b, k in cut(X, T, under + up / 100):
            if min(a[0], b[0]) > 0.06 and max(a[0], b[0]) < 0.36:
                d.line([to(a), to(b)], fill=(225, 185, 165) if colour is None else COLOURS[int(pid[F[k, 0]]) % 8], width=5 if colour is None else 3)
im.save(sys.argv[3])
print("under-arm height", under, {int(p): (np.ptp(J["UV"][pid == p], 0) * 100).round(1).tolist() for p in set(pid)})
