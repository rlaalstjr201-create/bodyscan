"""Heights in a front or back picture of a green tee as shares of the tee's own length, so no scale is needed:
python drape/exp/parts.py <picture> ...   outer sleeve end, widths, and the dark print's marks; % of top-to-hem"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

for f in sys.argv[1:]:
    a = np.asarray(Image.open(f).convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    tee = (g - r > 18) & (g >= b - 6)
    lab, _ = label(tee)
    tee = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    ys, xs = np.nonzero(tee)
    top, mid = ys.min(), (xs.min() + xs.max()) / 2
    hem = np.median([np.nonzero(tee[:, int(mid + d)])[0].max() for d in range(-20, 21, 5)])
    n = hem - top
    tips = [np.median(ys[xs <= xs.min() + 2]), np.median(ys[xs >= xs.max() - 2])]
    neck = np.nonzero(tee[:, int(mid)])[0].min()
    at = lambda s: np.ptp(np.nonzero(tee[int(top + s * n)])[0]) / n * 100
    print(f"{f[-40:]:40} length {n:.0f} px | sleeve ends {[round(float((t - top) / n * 100), 1) for t in tips]} | span {np.ptp(xs) / n * 100:.1f} | "
          f"width at 80 % {at(0.8):.1f} | neckline {(neck - top) / n * 100:.1f}")
    dark = (g < 0.62 * np.median(g[tee])) & (np.abs(np.arange(a.shape[1]) - mid) < 0.24 * n)
    dark[:int(top + 0.15 * n)] = dark[int(top + 0.95 * n):] = False
    lab, _ = label(dark)
    marks = [(s, (lab[s] > 0).sum()) for s in find_objects(lab)]
    big = sorted((m for m in marks if m[1] > (0.006 * n) ** 2 * 3), key=lambda m: m[0][0].start)
    print("   marks (down, across from the middle):", " ".join(f"{((s[0].start + s[0].stop) / 2 - top) / n * 100:.1f},{((s[1].start + s[1].stop) / 2 - mid) / n * 100:+.1f}" for s, _ in big[:16]))
