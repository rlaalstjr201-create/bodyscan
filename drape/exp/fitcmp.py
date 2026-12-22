"""Where a worn tee lies, in cm, in the shop's worn photo and in ours: success measure 3 (within 2 cm).
  python fitcmp.py <out.png> <photo> <person's height in the photo, cm, hair and shoes with it> <job.npz> <result.npz> ...
The photo's scale is the person from hair to sole. Both are measured on the outline of the cloth, seen from the front;
z is counted down from the neckband's top at the back of the neck / the highest cloth."""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, label

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import quick


def biggest(m):
    l, n = label(m)
    return l == 1 + np.argmax([(l == i + 1).sum() for i in range(n)])


def measure(m, px):
    """m: the cloth's mask"""
    ys = np.nonzero(m.sum(1) > 3)[0]
    top, hem = ys.min(), np.nonzero(m.sum(1) > 12 * px)[0].max()
    lo, hi = (np.array([np.nonzero(r)[0][k] if r.any() else np.nan for r in m]) for k in (0, -1))
    span = hi - lo
    tip = int(np.nanargmax(np.where(np.arange(len(m)) < top + 45 * px, span, 0)))
    at = lambda cm: float(span[int(top + cm * px)]) / px      # width at cm below the top
    out = {"length": (hem - top) / px, "sleeve tips down": (tip - top) / px, "sleeve span": span[tip] / px}
    out |= {f"width {c} down": at(c) for c in (5, 10, 15, 45, 55)}
    return {k: round(float(v), 1) for k, v in out.items()}


def photo(path, tall):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    person = np.abs(a - a[:, :20].mean((0, 1))).sum(2) > 70
    y = np.nonzero(person.sum(1) > 5)[0]
    px = (y.max() - y.min()) / tall
    cloth = (a[..., 1] - a[..., 0] > 22) & (a[..., 1] > 60)      # green cloth
    return biggest(binary_closing(binary_opening(cloth, iterations=1), iterations=4)), px, a.astype(np.uint8)


if __name__ == "__main__":
    out, p, tall, job = sys.argv[1], sys.argv[2], float(sys.argv[3]), np.load(sys.argv[4])
    m, px, img = photo(p, tall)
    want = measure(m, px)
    print("photo", want)
    y0, x0 = np.nonzero(m)[0].min(), int(np.nonzero(m)[1].mean())
    tiles = []
    for r in sys.argv[5:]:
        d = np.load(r)
        V = d["V"].astype(float)
        im = quick.views(job, V, (d["body"] if "body" in d else job["body"][-1]).astype(float))[0]
        a = np.asarray(im).astype(int)
        mm = biggest(a[..., 1] - a[..., 0] > 12)
        got = measure(mm, quick.PX)
        print(os.path.basename(r), got, "| off by", {k: round(got[k] - want[k], 1) for k in want})
        s = px / quick.PX
        small = im.resize((int(im.width * s), int(im.height * s)))
        y1, x1 = np.nonzero(mm)[0].min() * s, np.nonzero(mm)[1].mean() * s
        base = img.copy()
        e = np.zeros(base.shape[:2], bool)
        k = np.asarray(Image.fromarray(mm).resize(small.size))
        yy, xx = np.nonzero(k & ~(np.roll(k, 1, 0) & np.roll(k, -1, 0) & np.roll(k, 1, 1) & np.roll(k, -1, 1)))
        yy, xx = (yy - y1 + y0).astype(int), (xx - x1 + x0).astype(int)
        base[yy.clip(0, base.shape[0] - 1), xx.clip(0, base.shape[1] - 1)] = (255, 0, 0)
        w = int(38 * px)
        tiles.append(np.asarray(Image.fromarray(base[y0 - 60:y0 + int(80 * px), x0 - w:x0 + w]).resize((2 * w * 2, (60 + int(80 * px)) * 2))))
    Image.fromarray(np.hstack(tiles)).save(out)
