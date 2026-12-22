"""short_sleeve.read on every tee kept here: PYTHONPATH=".pylib;drape" python drape/exp/short_sleeves.py"""
import glob
import json
import pathlib

import numpy as np
from PIL import Image

import short_sleeve

for f in sorted(glob.glob("products/*/flat_points.json")):
    d = pathlib.Path(f).parent
    if not (d / "chart.json").exists():
        continue
    C = next(iter(json.loads((d / "chart.json").read_text(encoding="utf-8"))["sizes"].values()))
    if not {"총장", "소매길이", "가슴단면"} <= set(C) or C["소매길이"] > 35:
        continue
    p = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    photos = {k: np.asarray(Image.open(d / p[k].replace("\\", "/")).convert("RGB")) for k in ("front", "back") if p.get(k)}
    got, why = short_sleeve.read(photos, C["총장"], C["소매길이"], C["가슴단면"])
    if got:
        ah = np.hypot(got["width"], got["cap"])
        got = f"width {got['width']} cap {got['cap']} arm hole {ah:.1f} share {got['cap'] / ah:.2f}"
    print(d.name, C["소매길이"], got or "not read", "|", why[:330])
