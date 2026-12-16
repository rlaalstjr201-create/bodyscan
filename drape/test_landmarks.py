"""landmarks.outline_points on a drawn tee, and the list of points the session's Claude is asked for:
  (1) property: a shoulder-neck point or hem middle read up to 0.8 cm off the edge, in or out, is put back on the edge
  (2) property: one read 1.5 cm or more inside the cloth sends the build to review
  (3) the top of the hem's rib is asked for, never taken from the automatic reading: a hem's stitching looks like one
Run: PYTHONPATH=".pylib;drape" python drape/test_landmarks.py
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

import landmarks

SEED = int(os.environ.get("SEED", 0))
PPC = 12
BODY = [(-8, 0), (0, 8), (8, 0), (25, 5), (42, 18), (34, 30), (28, 24), (28, 70), (-28, 70), (-28, 24), (-34, 30), (-42, 18), (-25, 5)]


class Rep:
    def __init__(self):
        self.ok = True

    def check(self, name, ok, detail):
        self.ok &= bool(ok)
        return bool(ok)


def at(x, y):
    return [(x + 50) * PPC, (y + 8) * PPC]


def tee():
    im = Image.new("RGB", (100 * PPC, 86 * PPC), (236, 238, 240))
    ImageDraw.Draw(im).polygon([tuple(at(*p)) for p in BODY], fill=(120, 20, 45))
    return np.asarray(im)


def read(name, off):
    """outline_points with one point off cm further down (into the cloth at the neck, out of it at the hem)"""
    true = {"hps_left": at(-9.5, 0.44), "hps_right": at(9.5, 0.44), "hem_bottom_center": at(0, 70)}
    P = {k: list(v) for k, v in true.items()}
    P[name][1] += off * PPC
    rep = Rep()
    landmarks.outline_points(tee(), P, {"총장": 70}, rep)
    return rep.ok, abs(P[name][1] - true[name][1]) / PPC


def main():
    bad = []
    for case in range(12):
        r = np.random.default_rng([SEED, case])
        name = ("hps_left", "hps_right", "hem_bottom_center")[case % 3]
        into = -1 if name.startswith("hem") else 1
        ok, left = read(name, r.uniform(-0.8, 0.8))
        if not ok or left > 0.3:
            bad.append(f"(1) case {case} {name}: ok {ok}, {left:.2f} cm off the edge")
        ok, left = read(name, into * r.uniform(1.5, 4))
        if ok:
            bad.append(f"(2) case {case} {name}: {left:.2f} cm inside the cloth and called good")
    if "hem_rib_top_center" not in landmarks.CLAUDE_PTS:
        bad.append("(3) the hem rib's top is not asked for")
    for b in bad[:3]:
        print("FAIL", b)
    print("PASS" if not bad else f"{len(bad)} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
