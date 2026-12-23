"""How dark a seam is in a picture: python drape/exp/seam_dark.py <picture> <points a cm> <x0 y0 x1 y1> [...]      a box with one nearly upright seam in it
The rows are laid with their darkest thin place under one another; printed: how much darker than the cloth 2-4 mm beside it (%), and how wide (mm) at half depth."""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

A = sys.argv[1:]
for k in range(0, len(A), 6):
    ppc = float(A[k + 1])
    im = Image.open(A[k]).convert("RGB").crop([int(v) for v in A[k + 2:k + 6]])
    to = 12.0
    im = im.resize([round(n * to / ppc) for n in im.size], Image.LANCZOS)      # all at the pictures' own scale
    L = np.asarray(im, float) @ [0.2126, 0.7152, 0.0722]
    L = L / gaussian_filter1d(L, 6, axis=1)
    path = np.zeros(len(L), int)
    cost = L.copy()      # the darkest way down, a step aside at most
    for y in range(1, len(L)):
        cost[y] += np.min([np.r_[np.inf, cost[y - 1][:-1]], cost[y - 1], np.r_[cost[y - 1][1:], np.inf]], 0)
    path[-1] = cost[-1].argmin()
    for y in range(len(L) - 2, -1, -1):
        a = max(path[y + 1] - 1, 0)
        path[y] = a + cost[y][a:path[y + 1] + 2].argmin()
    w = np.arange(-6, 7)
    p = np.mean([np.interp(x + w, np.arange(L.shape[1]), r) for x, r in zip(path, L)], 0)
    beside = np.mean(p[[1, 2, 3, 9, 10, 11]])
    p = 1 - p / beside
    print(f"{A[k][-38:]:40} {100 * p[6]:5.1f} % darker, {np.sum(p > p[6] / 2) / to * 10:.1f} mm wide")
