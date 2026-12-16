"""photo_sizes.measure on drawn garments' points:
  (1) property: a sleeve with no cuff rib has the cuff width drawn, whichever way the sleeve lies on the floor
  (2) property: a sleeve with a cuff rib has its width across the sleeve, also where the cuff lies at a slant to it
Run: PYTHONPATH=".pylib;drape" python drape/test_photo_sizes.py
"""
import os
import sys

import numpy as np

import photo_sizes

SEED = int(os.environ.get("SEED", 0))


class Rep:
    def check(self, name, ok, detail):
        return bool(ok)


def garment(r, ppc, cuff, rib=None, slant=0.0):
    """(points, chart): a body hanging down, its sleeves turned any way between straight down and straight out"""
    sleeve, total = r.uniform(18, 30), r.uniform(60, 75)
    P = {"hps_left": [-8, 0], "hps_right": [8, 0], "hem_bottom_center": [0, total], "hem_corner_left": [-27, total],
         "hem_corner_right": [27, total], "hem_rib_top_center": None, "neck_in_left": [-8, 0], "neck_in_right": [8, 0],
         "neck_in_bottom": [0, 8], "neck_out_bottom": [0, 10]}
    for side, sg in (("left", -1), ("right", 1)):
        a = np.radians(r.uniform(0, 80))
        down = np.array([sg * np.sin(a), np.cos(a)])
        out = np.array([sg * np.cos(a), -np.sin(a)])
        tip = np.array([sg * 24.0, 5.0])
        end = tip + sleeve * down
        P[f"shoulder_{side}"] = tip
        P[f"cuff_outer_{side}"] = end + out * cuff / 2 + down * slant / 2
        P[f"cuff_inner_{side}"] = end - out * cuff / 2 - down * slant / 2
        P[f"cuff_rib_outer_{side}"] = end - down * rib + out * cuff / 2 if rib else None
        P[f"cuff_rib_inner_{side}"] = end - down * rib - out * cuff / 2 if rib else None
    return {k: None if p is None else [float(x) * ppc for x in p] for k, p in P.items()}, {"총장": total, "어깨너비": 48, "소매길이": sleeve}


def main():
    bad = []
    for case in range(200):
        r = np.random.default_rng([SEED, case])
        ppc = r.uniform(8, 30)
        cuff = r.uniform(12, 20)
        m = photo_sizes.measure(*garment(r, ppc, cuff), Rep())
        if abs(m["cuff_w"] - cuff) > 0.01 or "소매립h" in m:
            bad.append(f"(1) case {case}: cuff {cuff:.1f} cm wide measured {m['cuff_w']:.1f}")
            break
    for case in range(200):
        r = np.random.default_rng([SEED, 1000 + case])
        cuff, rib = r.uniform(7, 12), r.uniform(3, 8)
        m = photo_sizes.measure(*garment(r, r.uniform(8, 30), cuff, rib, slant=r.uniform(-3, 3)), Rep())
        if max(abs(m["cuff_w"] - cuff), abs(m["소매립h"] - rib), abs(m["sleeve_end_w"] - cuff)) > 0.01:
            bad.append(f"(2) case {case}: cuff {cuff:.1f}, rib {rib:.1f} measured {m['cuff_w']:.1f}, {m['소매립h']:.1f}")
            break
    for b in bad:
        print("FAIL", b)
    print("PASS" if not bad else f"{len(bad)} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
