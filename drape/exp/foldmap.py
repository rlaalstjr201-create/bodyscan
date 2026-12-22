"""Fold strength over the whole torso in 6 cm squares, the median of each third: one box can sit on a lucky place.
Print is given by hand (PRINT) and its points are left out of the blurs and the sums, the same way for photo and render.
(Leaving out squares with something dark in them left out the photo's deepest folds, and the blur carried print into the
squares beside it: code review, 2026-12-22.)   python drape/exp/foldmap.py <look name> ...      m6120599 only"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path[:0] = ["drape/exp"]
from folds import BANDS

PX, W, PAD = 6.8, 40, 4
b = "products/m6120599/scenes/04_202604081340016853881472069d5dc21a7559_s0"
# the torso between the armholes, collar to hem, pixels at 6.8 a cm
PHOTO = {"front": (0, (405, 285, 565, 665)), "back": (2, (400, 280, 570, 665))}
OURS = {"front": (1, (140, 65, 310, 455)), "back": (3, (140, 60, 310, 455))}
PRINT = {"photo": [(413, 336, 427, 350), (438, 358, 455, 370), (545, 392, 574, 420), (458, 436, 471, 451), (378, 473, 443, 593), (541, 620, 556, 636)],
         "ours": [(151, 128, 163, 142), (176, 150, 192, 160), (289, 190, 327, 227), (199, 228, 211, 243), (126, 272, 191, 398), (268, 427, 280, 441)]}


def bands(lum, plain):
    """the light and shade of each width, from the plain cloth's points only"""
    blur = {s: gaussian_filter(lum * plain, s * PX / 4) / np.maximum(gaussian_filter(plain, s * PX / 4), 1e-6) for ab in BANDS[:2] for s in ab}
    return [blur[a] - blur[c] for a, c in BANDS[:2]]


def thirds(im, box, prints):
    """{0 top, 1 middle, 2 bottom: (the medians of the widths, squares)}"""
    lum = np.asarray(im.convert("RGB"), float) @ [0.2126, 0.7152, 0.0722]
    plain = np.ones(lum.shape)
    for x0, y0, x1, y1 in prints:
        plain[y0 - PAD:y1 + PAD, x0 - PAD:x1 + PAD] = 0
    D, rows = bands(lum, plain), {}
    x0, y0, x1, y1 = box
    for y in range(y0, y1 - W, W // 2):
        for x in range(x0, x1 - W + 1, W // 2):
            at = np.s_[y:y + W, x:x + W]
            use = plain[at] > 0
            if use.mean() >= 0.5:
                rows.setdefault(int(3 * (y - y0) / (y1 - W - y0)), []).append([100 * d[at][use].std() / lum[at][use].mean() for d in D])
    return {k: (np.median(rows[k], 0), len(rows[k])) for k in sorted(rows)}


def table(tag, where, load, prints, photo=None):
    got = {}
    for side, (i, box) in where.items():
        for k, (m, n) in thirds(load(i), box, prints if side == "front" else []).items():
            got[side, k] = m
            of = "".join(f"  {100 * a / p:4.0f} %" for a, p in zip(m, photo[side, k])) if photo else ""
            print(f"{tag:8}{side:6}{('top', 'middle', 'bottom')[k]:7} 0.8-1.6: {m[0]:.2f}   1.6-3.2: {m[1]:.2f}   ({n} squares){of}")
    return got


if __name__ == "__main__":
    real = table("photo", PHOTO, lambda i: Image.open(b + f"{i}.png"), PRINT["photo"])
    for n in sys.argv[1:]:
        table(n, OURS, lambda i: Image.open(f"drape/out_exp/look_{n}/view_{i}.png").convert("RGB").resize((447, 546), Image.LANCZOS), PRINT["ours"], real)
