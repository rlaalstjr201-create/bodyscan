"""How strong the light and shade of folds is, by their width, on a patch of plain cloth: the spread of brightness
divided by its mean, in bands of fold width (cm). The same ruler for a photo and for a render.
  python folds.py <image> <pixels per cm> <x0,y0,x1,y1> [...]"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

BANDS = [(0.8, 1.6), (1.6, 3.2), (3.2, 6.4), (6.4, 12.8)]


def folds(img, px, box):
    """% for each band; a fold and its shade together are one width, so a band is the difference of two blurs"""
    g = np.asarray(img.convert("RGB"), float) @ [0.2126, 0.7152, 0.0722]
    x0, y0, x1, y1 = box
    out = []
    for a, b in BANDS:
        d = gaussian_filter(g, a * px / 4) - gaussian_filter(g, b * px / 4)
        out.append(100 * d[y0:y1, x0:x1].std() / g[y0:y1, x0:x1].mean())
    return out


if __name__ == "__main__":
    im, px = Image.open(sys.argv[1]), float(sys.argv[2])
    for a in sys.argv[3:]:
        print(a, *[f"{v:.2f}" for v in folds(im, px, tuple(map(int, a.split(","))))])
