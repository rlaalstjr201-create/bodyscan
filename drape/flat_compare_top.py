"""A top's pattern drawn as a flat lay over the product's flat-lay photo, same scale: front torso panel (both halves)
and sleeves, as cut. Check the outline (shoulder, neckline, armhole, sleeve, hem) before dressing anything.
Usage: python drape/flat_compare_top.py <pattern.json> <chart.json> <size> <photo_front> <out.png>
  photo: the product on a plain light background, scaled by the chart's 총장 (top of the shoulder to the hem).
  Red: our front panel; blue: our sleeves laid down from the shoulder tip at the photo's sleeve angle."""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
patf, chart, size, pf, out = sys.argv[1:6]
C = json.load(open(chart, encoding="utf-8"))["sizes"][size]
pat = json.load(open(patf, encoding="utf-8"))
pat = pat.get("pattern", pat)
im = Image.open(pf).convert("RGB"); a = np.asarray(im).astype(int)
m = np.abs(a - a[5, 5]).sum(2) > 60                       # garment: differs from the background corner
rows = np.nonzero(m.sum(1) > 3)[0]; top, bot = rows.min(), rows.max()
# 총장 is measured at the body, not the sleeves: the hem is the lowest row where the garment is wide in the middle
# (the top row alone can be one shoulder peak of a V-neck: take the top 2 % of the height, both peaks and the slopes)
band = np.nonzero(m[top:top + max(3, int(0.02 * (rows.max() - top)))].any(0))[0]
cx = (band.min() + band.max()) / 2
mid = [y for y in rows if m[y, int(cx) - 5:int(cx) + 5].all()]; hem = max(mid)
ppc = (hem - top) / C["총장"]
print(f"photo: top {top}, body hem {hem}, {ppc:.2f} px/cm, centre x {cx:.0f}")


def outline(p):
    V = np.array(p["vertices"], float); pts = []
    for e in p["edges"]:
        s, t = V[e["endpoints"][0]], V[e["endpoints"][1]]
        if "curvature" in e and isinstance(e["curvature"], (list, tuple)) and len(e["curvature"]) == 2 and not isinstance(e["curvature"][0], (list, tuple)):
            d = t - s; n = np.array([-d[1], d[0]]); c = s + e["curvature"][0] * d + e["curvature"][1] * n
            u = np.linspace(0, 1, 12)[:, None]; pts += list((1 - u) ** 2 * s + 2 * u * (1 - u) * c + u ** 2 * t)
        else:
            pts += [s, t]
    return np.array(pts)


dr = ImageDraw.Draw(im)
# torso panels: front red, back blue (a flat lay shows the front; its width is about (front + back) / 2 where the side
# seams roll). x from the centre line, y down from the panel's top (the shoulder-neck point).
for n, q in pat["panels"].items():
    if "torso" not in n:
        continue
    P = outline(q); Y = top + (P[:, 1].max() - P[:, 1]) * ppc; X = cx + P[:, 0] * ppc
    dr.line(list(zip(X, Y)) + [(X[0], Y[0])], fill=(255, 0, 0) if "ftorso" in n else (0, 90, 255), width=2)
# the photo's own width at heights down the body, against the pattern's (front + back) / 2
F = np.concatenate([outline(q) for n, q in pat["panels"].items() if "ftorso" in n]); Bk = np.concatenate([outline(q) for n, q in pat["panels"].items() if "btorso" in n])
for d in (5, 10, 20, 30, 40, 50, 55):
    y = int(top + d * ppc); c = np.nonzero(m[y])[0]
    def w(Q):
        yy = Q[:, 1].max() - d; r = Q[np.abs(Q[:, 1] - yy) < 3, 0]
        return np.ptp(r) if len(r) > 1 else np.nan
    print(f"{d:3d} cm below the top: photo {np.ptp(c) / ppc:5.1f} cm wide (sleeves included where they touch), pattern front {w(F):5.1f}, back {w(Bk):5.1f}")
im.save(out); print("wrote", out)
