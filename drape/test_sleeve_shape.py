"""sleeve_shape.read on drawn photos of random sweaters, their sleeves laid over the body (the width under the arm is known):
(1) the width is read to 1 cm, whatever the size, colour, noise, scale and the slant of the sleeves;
(2) it is not read (None) where the sleeve's edge over the body does not show, and where the two sleeves differ by 3 cm.
Run: PYTHONPATH=".pylib;drape" python drape/test_sleeve_shape.py [seed]     FAULT=cuff|line|blind|one plants a fault"""
import os
import sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sleeve_shape as ss

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
real_bow, real_one = ss.bow, ss.one
if FAULT == "line":       # measured from the straight line, not from the outline
    ss.bow = lambda *a: 0.0
if FAULT == "blind":      # an edge that does not show is taken
    ss.CLEAR = ss.BEND_CM = -9.0
    ss.ALIKE_CM = 99.0
if FAULT == "cuff":       # the cuff's width for the sleeve's
    def narrow(*a):
        got = real_one(*a)
        return (got[0] and 0.65 * got[0], got[1])
    ss.one = narrow
if FAULT == "one":        # the two sleeves are not held against each other
    ss.ALIKE_CM = 99.0


def sleeve(side, r, d):
    """the outline of one sleeve, cm from the neck's height at the middle: shoulder, the bowed outer edge, cuff, under-arm"""
    S = np.array([side * d["shoulder"], 14.0])
    u = np.array([side * np.sin(d["slant"]), np.cos(d["slant"])])
    n = np.array([-side * u[1], side * u[0]])      # towards the body
    n = n if n[0] * side < 0 else -n
    t = np.linspace(0, 1, 40)[:, None]
    outer = S + t * d["long"] * u - 4 * d["bow"] * t * (1 - t) * n
    out_cm = lambda at: 4 * d["bow"] * at * (1 - at)
    cap = d["cap"] / d["long"]
    under = S + d["cap"] * u + (d["wide"] - out_cm(cap)) * n
    cuff = S + d["long"] * u + d["cuff"] * n
    top = S + 3 * u + (d["wide"] - 5) * n
    return np.r_[outer, [cuff, under, top]]


def photo(r, d, apart=0.0, contrast=1.0):
    """a sweater seen from the back, as a picture; the second sleeve `apart` cm narrower"""
    ppc = d["ppc"]
    h, w = int(d["tall"] * ppc + 14 * ppc + 120), int(110 * ppc)
    px = lambda P: np.round((np.asarray(P) * ppc + [w / 2, 60])).astype(np.int32)
    back = np.full((h, w, 3), d["ground"], np.float32)
    b, s, L = d["hem"], d["shoulder"], d["tall"]
    body = [[-9, 0], [-7, 1], [7, 1], [9, 0], [s, 14], [b, 36], [b - 2, L], [2 - b, L], [-b, 36], [-s, 14]]
    cv2.fillPoly(back, [px(body)], d["colour"])
    for side in (-1, 1):
        k = dict(d, wide=d["wide"] - (apart if side > 0 else 0))
        P = px(sleeve(side, r, k))
        shade = np.zeros((h, w), np.float32)
        cv2.fillPoly(shade, [P], 1.0)
        on = shade > 0
        shade = cv2.GaussianBlur(shade, (0, 0), 0.6 * ppc) * d["shade"] * contrast
        cloth = np.zeros((h, w), np.uint8)
        cv2.fillPoly(cloth, [px(body)], 1)
        dark = (cloth > 0) & ~on
        back[dark] *= (1 - shade[dark])[:, None]
        back[on] = d["colour"]
    back = cv2.GaussianBlur(back, (0, 0), 1.0) + r.normal(0, d["noise"], back.shape)
    return np.clip(back, 0, 255).astype(np.uint8)


def draw(r):
    """the sizes and colours of a random sweater"""
    wide = r.uniform(14, 21)
    return {"ppc": r.uniform(10, 17), "tall": r.uniform(56, 72), "hem": r.uniform(22, 27), "shoulder": r.uniform(21, 24),
            "long": r.uniform(46, 56), "slant": np.radians(r.uniform(7, 14)), "bow": r.uniform(0, 1.5), "cap": r.uniform(13, 18),
            "wide": wide, "cuff": r.uniform(8, 10), "shade": r.uniform(0.4, 0.7), "noise": r.uniform(0.5, 2),
            "ground": (240, 240, 240), "colour": [(80, 8, 25), (150, 110, 60), (30, 60, 130), (40, 110, 70)][r.integers(4)]}


bad = []
for case in range(10):
    r = np.random.default_rng(1000 * seed + case)
    d = draw(r)
    got, why = ss.read(photo(r, d), d["tall"], d["long"])
    if got is None or abs(got - d["wide"]) > 1.0:
        bad.append(f"(1) seed {seed} case {case}: {d['wide']:.1f} cm wide, read {got} ({why}); "
                   + str({k: np.round(v, 2) for k, v in d.items()}))
    got, why = ss.read(photo(r, d, contrast=0.0), d["tall"], d["long"])
    if got is not None:
        bad.append(f"(2) seed {seed} case {case}: no edge to be seen, read {got} ({why})")
    got, why = ss.read(photo(r, d, apart=3.0), d["tall"], d["long"])
    if got is not None:
        bad.append(f"(2) seed {seed} case {case}: sleeves 3 cm apart, read {got} ({why})")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:6]))
sys.exit(1 if bad else 0)
