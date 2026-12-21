"""back_place.py on drawn flat photos:
  (1) property: a place on the front lands at the same distance from the body's middle on the back (mirrored) and as far down, within 0.3 cm, at the back photo's own scale,
      however differently the sleeves are split between left and right in the two photos
  (2) property: the middle found low on the body is the body's middle, also with a cuff lying against one side
  (3) property: a back photo of another size is brought to the front's px a cm, one of the same size is left alone (FAULT=ownscale)
Run: PYTHONPATH=".pylib;drape" python drape/test_back_place.py [seed]      FAULT=box plants the old whole-box mapping, FAULT=scale one that ignores the back photo's scale
"""
import os
import sys

import numpy as np

from back_place import back_map, body_middle, larger, resized

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
H, W = 1600, 2600


def garment(r, mid, ppc, half, length, reach, top=60):
    """a tee laid flat: body, collar on top in the middle, two sleeves each at its own reach and drop"""
    m = np.zeros((H, W), bool)
    hem = top + length * ppc
    half = half * ppc
    m[int(top + 2 * ppc):int(hem), int(mid - half):int(mid + half)] = True
    m[top:int(top + 2 * ppc) + 1, int(mid - 9 * ppc):int(mid + 9 * ppc)] = True
    for side, far in zip((-1, 1), reach):
        drop = r.uniform(0, 12) * ppc
        y0 = int(top + 4 * ppc + drop)
        x0, x1 = sorted((mid + side * half, mid + side * (half + far * ppc)))
        m[y0:int(y0 + 14 * ppc), int(x0):int(x1)] = True
    if r.random() < 0.5:      # a long sleeve's cuff laid against the side, low on the body
        side, y0 = r.choice((-1, 1)), int(hem - r.uniform(4, 10) * ppc)
        x0, x1 = sorted((mid + side * half, mid + side * (half + 3 * ppc)))      # within the sleeves' reach: the box stays the same
        m[y0:int(y0 + 3 * ppc), int(x0) - 1:int(x1)] = True
    return outline(m)


def outline(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), m


def scales(r):
    """(3) the worst miss of a length on the back, read at the front's px a cm, as a share of it"""
    worst = 0.0
    for _ in range(20):
        ppc, half, length = r.uniform(10, 16), r.uniform(22, 30), r.uniform(60, 72)
        fbox, _m = garment(r, 1300, ppc, half, length, (10, 10))
        k = r.choice([1.0, r.uniform(0.6, 0.9), r.uniform(1.1, 1.3)])
        bbox, bm = garment(r, 1300, ppc * k, half, length, (10, 10))
        by = larger(fbox, bbox) if FAULT != "ownscale" else 1
        got = outline(resized(bm * 255.0, by) > 127)[0] if by != 1 else bbox
        assert k != 1 or by == 1, "(3) two photos of one size, yet the back is resized"
        worst = max(worst, abs((got[3] - got[1]) / ((length) * ppc) - 1))
    return worst


def main():
    r = np.random.default_rng(SEED)
    worst = [0.0, 0.0]
    for _ in range(120):
        ppc = r.uniform(10, 20)      # as the product photos are
        fmid, bmid = r.uniform(1240, 1360), r.uniform(1240, 1360)
        half, length = r.uniform(22, 30), r.uniform(60, 72)      # one garment: the same body in both photos
        both = r.uniform(8, 32)      # the two sleeves reach as far in all, split differently in each photo
        fbox, fm = garment(r, fmid, ppc, half, length, (lambda a: (a, both - a))(r.uniform(4, both - 4)))
        bpc = ppc * r.uniform(0.94, 1.06)      # the back photo at its own scale
        btop = int(r.uniform(40, 80))      # the back photo's garment starts on its own row (m6238769: 13 px lower)
        bbox, bm = garment(r, bmid, bpc, half, length, (lambda a: (a, both - a))(r.uniform(4, both - 4)), btop)
        kx = r.uniform(0.97, 1.03)      # the boxes' width and height ratios differ (m6238769: 1.0015 and 0.98)
        bm = bm[:, np.clip((np.arange(W) / kx).astype(int), 0, W - 1)]
        bbox, bmid = outline(bm)[0], bmid * kx
        worst[1] = max(worst[1], abs(body_middle(fm) - fmid) / ppc, abs(body_middle(bm) - bmid) / bpc)
        to_back = back_map(fbox, bbox, fm, bm)
        if FAULT == "scale":
            def to_back(p):
                return np.array([body_middle(bm) - (p[0] - body_middle(fm)), p[1]])
        if FAULT == "box":
            def to_back(p):
                return np.array([bbox[0] + (1 - (p[0] - fbox[0]) / (fbox[2] - fbox[0])) * (bbox[2] - bbox[0]), bbox[1] + (p[1] - fbox[1]) * (bbox[3] - bbox[1]) / (fbox[3] - fbox[1])])
        d = r.uniform(-15, 15)
        down = r.uniform(5, 55)
        got = to_back((fmid + d * ppc, 60 + down * ppc))
        worst[0] = max(worst[0], abs((bmid - d * bpc * kx) - got[0]) / bpc, abs(btop + down * bpc - got[1]) / bpc)
    print(f"seed {SEED}: worst miss {worst[0]:.2f} cm, worst middle {worst[1]:.2f} cm")
    assert worst[0] < 0.3, f"(1) a front place landed {worst[0]:.2f} cm off on the back"
    assert worst[1] < 0.3, f"(2) the collar's middle was {worst[1]:.2f} cm off the body's"
    off = scales(r)
    assert off < 0.03, f"(3) a length on the back came out {100 * off:.0f} % off"
    print("ok")


if __name__ == "__main__":
    main()
