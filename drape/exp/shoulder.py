"""How the shoulder falls from the side of the neck, seen from the front: the cloth's outline, cm below the collar's side
point at each cm outward from it (mean of both sides). In a photo and in our worn tees; the scale is the garment's own.
python drape/exp/shoulder.py photo <picture> <px per cm> <x of the middle, px> <y0> <y1: rows looked at> <dark|colour limit>
python drape/exp/shoulder.py ours <worn.npz> ...      half: the collar's half width, cm, where the count begins"""
import sys

import numpy as np
from PIL import Image

AT, HALF = np.arange(0, 15, 2), 9.0


def fall(top):
    """top(cm from the middle, side) -> height of the outline, cm"""
    h = np.array([[top(s * (HALF + a)) for a in AT] for s in (-1, 1)])
    return h[:, :1] - h


def show(tag, d):
    m = d.mean(0)
    print(f"{tag:22}", " ".join(f"{x:5.1f}" for x in m), f"  sides differ by up to {np.abs(d[0] - d[1]).max():.1f}   slope {np.degrees(np.arctan2(m[-3], AT[-3])):.0f} deg over {AT[-3]} cm")


if __name__ == "__main__":
    print("cm outward from the collar", " ".join(f"{a:5d}" for a in AT))
    if sys.argv[1] == "photo":
        f, px, mid, y0, y1, lim = sys.argv[2], *map(float, sys.argv[3:8])
        a = np.asarray(Image.open(f).convert("RGB")).astype(float)
        wall = np.median(a[int(y0):int(y0) + 40, :60], (0, 1))
        d = np.abs(a - wall).sum(2)

        def top(cm):
            c = int(mid + cm * px)
            on = d[int(y0):int(y1), c - 1:c + 2].mean(1) > lim
            run = np.convolve(on, np.ones(8), "valid") == 8      # eight rows of it: not a speck
            return -np.argmax(run) / px
        show(f.split("/")[-1][-22:], fall(top))
    else:
        for f in sys.argv[2:]:
            V = np.load(f)["V"].astype(float) * 100
            V[:, 0] -= (V[:, 0].min() + V[:, 0].max()) / 2
            show(f.split("/")[-1][:22], fall(lambda cm: V[np.abs(V[:, 0] - cm) < 0.35, 2].max()))
