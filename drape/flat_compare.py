"""Our pattern and its jeans details drawn as a flat lay, over the product's own flat-lay photos, same scale.
The garment is built from these photos (outline, rise, pockets, patch, stitching); the fitting photos only tell the
cloth's stiffness and drape. Check this before dressing anything.
Usage: python drape/flat_compare.py <box_mesh.npz> <chart.json> <photo_front> <photo_back> <out.png> [length_cm]
  photos: the product on white, scaled by the garment's length (top of the band to the hem = length_cm, default the
  chart's 총장 of size 1). Red: panel outlines; orange: stitching; blue: patches (pockets, label); green: studs.
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
import details

mesh, chart, pf, pb, out = sys.argv[1:6]
C = json.load(open(chart, encoding="utf-8")); spec = C["details"]["jeans"]
L = float(sys.argv[6]) if len(sys.argv) > 6 else float(C["sizes"]["1"]["총장"])
M = dict(np.load(mesh))


def photo(path):
    im = Image.open(path).convert("RGB"); a = np.asarray(im).astype(int)
    m = np.abs(a - a[5, 5]).sum(2) > 60
    rows = np.nonzero(m.sum(1) > 20)[0]; top, bot = rows.min(), rows.max(); ppc = (bot - top) / L
    c = np.nonzero(m[top + 3])[0]; cx = (c.min() + c.max()) / 2
    return im, ppc, top, cx


def panel_frame(k, inw, viewer_sign):
    """pattern uv (m) of panel k -> flat-lay cm: x from the centre seam at the top (viewer_sign: which way outward
    goes on the picture), y down from the top of the panel."""
    uv = M["UV"][M["pid"] == k]; top = uv[:, 1].max()
    row = uv[np.abs(uv[:, 1] - top) < 0.004]
    xc = row[:, 0].max() if inw > 0 else row[:, 0].min()          # the inward end of the top row = centre seam
    return lambda Q: np.c_[(np.asarray(Q)[:, 0] - xc) * -inw * viewer_sign * 100, (top - np.asarray(Q)[:, 1]) * 100]


def draw(view, path, ax):
    im, ppc, top, cx = photo(path)
    d = ImageDraw.Draw(im, "RGBA")
    P = lambda XY: [(cx + x * ppc, top + y * ppc) for x, y in XY]
    want_front = view == "front"
    for k, fr, sd, inw in details.panel_info(M):
        if fr != want_front:
            continue
        # seen from the front the wearer's right is on the left of the picture; from the back, on the right
        vs = (-1 if sd == "right" else 1) * (1 if want_front else -1)
        T = panel_frame(k, inw, vs)
        F = M["F"][(M["pid"][M["F"]] == k).all(1)]
        E = {}
        for f in F:                                   # boundary edges of the panel's triangles = its outline
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                e = (min(a, b), max(a, b)); E[e] = E.get(e, 0) + 1
        for (a, b), n in E.items():
            if n == 1:
                d.line(P(T(M["UV"][[a, b]])), fill=(255, 0, 0, 230), width=2)
        for p in spec.get("parts", []):
            if (k, inw) not in details.panels_for(M, p["on"]):
                continue
            ref = p.get("ref", "side")
            if p["type"] == "stitch":
                Q = details.to_uv(M, k, inw, details.resample(p["pts"], 0.4), ref)
                d.line(P(T(Q)), fill=(255, 140, 0, 255), width=2)
            elif p["type"] == "patch":
                Q = details.to_uv(M, k, inw, details.resample(p["poly"], 0.4, closed=True), ref)
                d.polygon(P(T(Q)), outline=(0, 90, 255, 255), fill=(0, 90, 255, 50))
            elif p["type"] in ("stud", "dots"):
                pts = p["at"] if p["type"] == "stud" else details.resample(p["pts"], p.get("step", 1.2))
                for x, y in P(T(details.to_uv(M, k, inw, pts, ref))):
                    r = 4 if p["type"] == "stud" else 2
                    d.ellipse([x - r, y - r, x + r, y + r], outline=(0, 200, 0, 255), width=2)
    for cm in range(0, int(L) + 1, 10):              # a cm ruler down the left
        y = top + cm * ppc; d.line([(4, y), (18, y)], fill=(255, 0, 0, 255)); d.text((20, y - 6), str(cm), fill=(255, 0, 0, 255))
    return im


ims = [draw("front", pf, 0), draw("back", pb, 1)]
H = 1000; ims = [i.resize((int(i.width * H / i.height), H)) for i in ims]
x = Image.new("RGB", (sum(i.width + 8 for i in ims), H), "white"); k = 0
for i in ims:
    x.paste(i, (k, 0)); k += i.width + 8
x.save(out); print("wrote", out)
