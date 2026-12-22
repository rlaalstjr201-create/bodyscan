"""A short sleeve's under-arm on a flat photo: the corner of the outline where sleeve meets body.   python drape/exp/under_corner.py"""
import json
import sys

import numpy as np
from PIL import Image

sys.path[:0] = ["drape", ".pylib"]
import cloth_mask
import flat_auto
import sleeve_shape

for name in sys.argv[1:] or ("m6192530", "m7331028", "m6120599"):
    pts = json.load(open(f"products/{name}/flat_points.json", encoding="utf-8"))
    C = next(iter(json.load(open(f"products/{name}/chart.json", encoding="utf-8"))["sizes"].values()))
    for face in ("front", "back"):
        rgb = np.asarray(Image.open(f"products/{name}/" + pts[face].replace("\\", "/")).convert("RGB"))
        cloth, _, ok = cloth_mask.cloth_mask(rgb)
        c = sleeve_shape.outline(cloth)
        ppc, mid = sleeve_shape.scale(c, C["총장"])
        for side in (-1, 1):
            outer = sleeve_shape.cuff(c, mid, side)
            if outer is None:
                print(name, face, side, "no cuff corner")
                continue
            T = sleeve_shape.shoulder(c, outer, C["소매길이"] * ppc)
            down, n = sleeve_shape.frame(outer, T, side)
            turn = flat_auto.turning(c, 10)
            below = (c[:, 1] > outer[1]) & ((c[:, 0] - mid) * side > 0) & (np.abs(c[:, 0] - outer[0]) < 30 * ppc)
            sign = np.sign(turn[np.argmin(np.linalg.norm(c - outer, axis=1))])
            hollow = np.where(below, -sign * turn, -999)
            U = c[int(hollow.argmax())]
            low = c[int(np.where(below & (np.linalg.norm(c - U, axis=1) < 15 * ppc), sign * turn, -999).argmax())]
            w = lambda p: [round(float(v), 1) for v in ((p - T) @ n / ppc, (p - T) @ down / ppc)]
            print(name, face, "left " if side < 0 else "right", f"mask {ok} ppc {ppc:.1f} tilt {np.degrees(np.arctan2(down[1], abs(down[0]))):.0f} deg; under-arm (width, cap) {w(U)}"
                  f" turn {hollow.max():.0f}; cuff's lower corner {w(low)}; depth below the tip {(U - T)[1] / ppc:.1f}")
            level = [np.ptp(np.nonzero(cloth[int(U[1] + d * ppc)])[0]) / ppc for d in (1, 3, 6, 12, 20)]
            print("      body's width 1, 3, 6, 12, 20 cm below:", np.round(level, 1), "chart", C["가슴단면"], "| from the middle to the corner", round(abs(U[0] - mid) / ppc, 1))
