"""Every truth-point file is checked against the photo before it may judge anything: points that belong on the
garment's outline (shoulder-neck, shoulder, hem bottom and corners, cuff corners, the cuff rib's outer end) must be
within EDGE_CM of the edge of the cloth WITHOUT its shadow (drape/cloth_mask.py). Five of my own truth points were
read on the shadow or inside the knit, 0.5-1.0 cm out, and failed a model that was right (2026-12-11).
Run: PYTHONPATH=".pylib;drape" python drape/test_truth_points.py      (exit 1 and the list on failure)
"""
import sys, os, json, glob
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_mask as cm

EDGE_CM = 0.3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# names on the outline, in both naming schemes (bench files: left_cuff_outer; product points: cuff_outer_left)
EDGE = {"hps_left", "hps_right", "shoulder_left", "shoulder_right", "hem_bottom_center", "hem_corner_left",
        "hem_corner_right", "cuff_outer_left", "cuff_inner_left", "cuff_outer_right", "cuff_inner_right",
        "cuff_rib_outer_left", "cuff_rib_outer_right", "left_cuff_outer", "left_cuff_inner", "right_cuff_outer",
        "right_cuff_inner"}

CORNER = {"hem_corner_left", "hem_corner_right", "cuff_outer_left", "cuff_inner_left", "cuff_outer_right", "cuff_inner_right", "left_cuff_outer", "left_cuff_inner",
          "right_cuff_outer", "right_cuff_inner"}


def load(f):
    """(image path, {name: xy}, ppc) from a bench truth file or a product points file"""
    J = json.load(open(f, encoding="utf-8")); base = os.path.dirname(f)
    if "points" in J:
        return os.path.join(base, J["image"]), {k: v["xy"] for k, v in J["points"].items()}, J["ppc"]
    P = {k: v for k, v in J.items() if not k.startswith("_")}
    img = os.path.join(base, J.get("_image", "src/00_7779210_17944718763996_big.jpg"))
    ppc = (P["hem_bottom_center"][1] - 0.5 * (P["hps_left"][1] + P["hps_right"][1])) / J.get("_total_cm", 58.0)
    return img, P, ppc


def problems(img, P, ppc):
    a = np.asarray(Image.open(img).convert("RGB")); cloth, shadow, ok = cm.cloth_mask(a)
    if not ok:
        return ["garment colour too close to the background: shadow not separable, outline points unchecked"]
    r = cm.edge_check({k: v for k, v in P.items() if k in EDGE}, cloth, shadow, ppc)
    out = [f"{k} {d:.2f} cm from the cloth's edge" + (" (on shadow)" if s else "") for k, (d, s) in r.items() if d > EDGE_CM]
    # a cuff corner can slide along the edge and stay near it: it must also be at the outline's sharp corner
    for k in CORNER & set(P):
        if P[k] is None:
            continue
        c = cm.corner_near(P[k], cloth, ppc)
        dc = np.linalg.norm(np.subtract(c[0], P[k])) / ppc if c else None
        if dc is None or dc > EDGE_CM:
            out.append(f"{k} " + (f"{dc:.2f} cm from the outline's corner" if c else "no sharp corner within 1 cm"))
    return out


def files():
    return sorted(glob.glob(os.path.join(ROOT, "products", "*", "landmarks_truth.json")) +
                  glob.glob(os.path.join(ROOT, "products", "*", "points_truth.json")))


if __name__ == "__main__":
    bad = 0
    for f in files():
        pr = problems(*load(f))
        print(("FAIL " if pr else "ok   ") + os.path.relpath(f, ROOT), "; ".join(pr))
        bad += bool(pr)
    # mutant: the old shadow readings must be caught
    img, P, ppc = load(os.path.join(ROOT, "products", "m7779210", "points_truth.json"))
    old = dict(P, cuff_inner_left=[427, 1402], cuff_inner_right=[1105, 1408], hem_corner_right=[1077, 1328])
    caught = problems(img, old, ppc); miss = [k for k in ("cuff_inner_left", "cuff_inner_right", "hem_corner_right")
                                              if not any(c.startswith(k) for c in caught)]
    print(("ok   " if not miss else "FAIL ") + "old shadow readings caught:", "; ".join(caught), ("missed " + ", ".join(miss)) if miss else "")
    bad += bool(miss)
    sys.exit(1 if bad else 0)
