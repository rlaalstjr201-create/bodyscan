"""armhole_seam.read on drawn photos of random sweaters whose under-arm lies hidden under the fold (its place is known):
(1) the sleeve's width there is read to 1.2 cm and its cap to 2 cm, wherever the sleeve folds;
(3) so is it from a photo on which the sleeves lie pulled 12 % wider or narrower, where the cuff's own width is given;
(2) nothing is read where the seam does not show, or where the two seams differ by 12 degrees.
Run: PYTHONPATH=".pylib;drape" python drape/test_armhole_seam.py [seed]     FAULT=fold|blind|one|asitlies plants a fault"""
import os
import sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import armhole_seam as hs

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
if FAULT == "fold":       # the widest place that shows is taken for the under-arm, as until 2026-12-16
    def widest(widths, angle, sleeve_cm):
        h = max(widths, key=lambda k: widths[k])
        return widths[h], sleeve_cm - float(h) - 2, 9.0, 0.0
    hs.meet = widest
if FAULT == "blind":
    hs.CLEAR = -9.0
    real = hs.seam
    hs.seam = lambda *a: (*real(*a)[:2], -9.0)
if FAULT == "asitlies":   # the widths as they lie on the photo, as until 2026-12-16
    hs.ruler = lambda *a: 1.0
if FAULT == "one":
    hs.ALIKE_DEG = 99.0


def draw(r):
    """a random sweater: the sleeve `long` from tip to cuff, its seam at `angle`, `cuff` wide and growing by `grow` a cm"""
    angle, long_, cuff, grow = r.uniform(58, 82), r.uniform(45, 56), r.uniform(9, 10.5), r.uniform(0.18, 0.28)
    s, k = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    hole = (cuff + grow * long_) / (s + grow * k)
    return {"ppc": r.uniform(12, 17), "tall": r.uniform(56, 70), "hem": r.uniform(22, 26), "shoulder": r.uniform(21, 24),
            "angle": angle, "long": long_, "cuff": cuff, "grow": grow, "wide": hole * s, "cap": hole * k,
            "fold": r.uniform(27, 31), "slant": np.radians(r.uniform(8, 14)), "dark": r.uniform(0.35, 0.6),
            "noise": r.uniform(0.5, 1.5), "colour": [(80, 20, 35), (150, 110, 60), (40, 70, 130), (50, 110, 70)][r.integers(4)]}


def sleeve(side, d, turn=0.0):
    """(outline of what shows of one sleeve, its seam's two ends), cm: above `fold` the inner edge runs back under the body"""
    S = np.array([side * d["shoulder"], 14.0])
    u = np.array([side * np.sin(d["slant"]), np.cos(d["slant"])])
    n = np.array([-side * u[1], side * u[0]])
    n = n if n[0] * side < 0 else -n
    at = lambda h, w: S + (d["long"] - h) * u + w * n
    a = np.radians(d["angle"] + turn)
    end = S + 11 * (np.cos(a) * u + np.sin(a) * n)
    rib = [at(5, d["cuff"]), at(7, d["cuff"] + 7 * d["grow"])] if d.get("rib") else []      # a column, as on the photos
    return np.array([S, at(0, 0), at(0, d["cuff"]), *rib, at(d["fold"], d["cuff"] + d["grow"] * d["fold"]), end]), np.array([S, end])


def photo(r, d, turn=0.0, seen=1.0):
    """the sweater from the back, as a picture; the second seam turned by `turn` degrees, the seams `seen` as dark"""
    ppc = d["ppc"]
    h, w = int(d["tall"] * ppc + 14 * ppc + 120), int(112 * ppc)
    px = lambda P: np.round(np.asarray(P) * ppc + [w / 2, 60]).astype(np.int32)
    b, s, L = d["hem"], d["shoulder"], d["tall"]
    side = [[b, 36], [b - 2, L]]
    if d.get("rib"):      # the body's own rib draws it in beside the cuffs, which lie on the floor
        y = 14 + (d["long"] - 6) * np.cos(d["slant"])
        side = [[b, 36], [b, y - 2], [16, y], [16, max(L, y + 1)]]
    body = [[-9, 0], [-7, 1], [7, 1], [9, 0], [s, 14], *side, *[[-x, y] for x, y in side[::-1]], [-s, 14]]
    back = np.full((h, w, 3), 240.0, np.float32)
    cv2.fillPoly(back, [px(body)], d["colour"])
    cloth = np.zeros((h, w), np.uint8)
    cv2.fillPoly(cloth, [px(body)], 1)
    for side in (-1, 1):
        P, line = sleeve(side, d, turn if side > 0 else 0.0)
        on = np.zeros((h, w), np.float32)
        cv2.fillPoly(on, [px(P)], 1.0)
        shade = cv2.GaussianBlur(on, (0, 0), 0.6 * ppc) * 0.55
        (x0, y0), (x1, y1) = px(line)
        gy, gx = np.mgrid[:h, :w]
        below = ((x1 - x0) * (gy - y0) - (y1 - y0) * (gx - x0)) * -side > 0      # the sleeve's shadow falls beside it, not over the seam
        dark = (cloth > 0) & (on == 0) & below
        back[dark] *= (1 - shade[dark])[:, None]
        back[on > 0] = d["colour"]
        thin = np.zeros((h, w), np.float32)
        cv2.line(thin, *[tuple(int(v) for v in q) for q in px(line)], 1.0, max(2, int(0.2 * ppc)))
        back *= (1 - d["dark"] * seen * thin)[..., None]
    back = cv2.GaussianBlur(back, (0, 0), 1.0) + r.normal(0, d["noise"], back.shape)
    return np.clip(back, 0, 255).astype(np.uint8)


bad = []
for case in range(8):
    r = np.random.default_rng(1000 * seed + case)
    d = draw(r)
    got, why = hs.read(photo(r, d), d["tall"], d["long"])
    if got is None or abs(got["width"] - d["wide"]) > 1.2 or abs(got["cap"] - d["cap"]) > 2:
        bad.append(f"(1) seed {seed} case {case}: {d['wide']:.1f} wide, cap {d['cap']:.1f}, seam {d['angle']:.0f} deg; read {got} ({why})")
    by = [0.88, 1.12][case % 2]
    pulled = dict(d, rib=True, cuff=d["cuff"] * by, grow=d["grow"] * by)
    got, why = hs.read(photo(r, pulled), d["tall"], d["long"], d["cuff"])
    if got is None or abs(got["width"] - d["wide"]) > 1.2 or abs(got["open"] - d["cuff"]) > 0.8:
        bad.append(f"(3) seed {seed} case {case}: pulled x {by}: {d['wide']:.1f} wide, cuff {d['cuff']:.1f}; read {got} ({why})")
    got, why = hs.read(photo(r, d, seen=0.0), d["tall"], d["long"])
    if got is not None:
        bad.append(f"(2) seed {seed} case {case}: no seam to be seen, read {got} ({why})")
    got, why = hs.read(photo(r, d, turn=12.0 if d["angle"] < 70 else -12.0), d["tall"], d["long"])
    if got is not None:
        bad.append(f"(2) seed {seed} case {case}: the two seams 12 deg apart, read {got} ({why})")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:6]))
sys.exit(1 if bad else 0)
