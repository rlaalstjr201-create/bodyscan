"""Checks of product_build's measuring on the hand-verified points of the Marie Claire knit (products/m7779210):
  (1) parse_sizes: a header-length row is FREE, a row one longer is named by its first cell, '-' is dropped
  (2) the truth points pass every check, and give the hand values (rib heights, cuff, neck) within 1 cm
  (3) property: a wrong scale (the hem point moved down or up 8..25 % of the length, as on a shadow or the rib top)
      never passes silently: the report goes to review
  (4) property: a misplaced neck point (moved 6..20 cm) never passes silently
  (5) property: a corner read up to 1 cm off is put back within 0.4 cm, or the report says review
Run: PYTHONPATH=".pylib;drape" python drape/test_product_build.py
"""
import sys, os, json, pathlib, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import product_build as pb

D = pathlib.Path(pb.ROOT) / "products" / "m7779210"


class Rep:
    def __init__(self):
        self.r = {"status": "ok"}; self.fails = []

    def check(self, name, ok, detail):
        if not ok:
            self.r["status"] = "review"; self.fails.append(name)
        return ok


def run(P, C):
    r = Rep(); m = pb.measure(copy.deepcopy(P), C, r)
    return m, r


page = json.load(open(D / "page.json", encoding="utf-8"))
S = pb.parse_sizes(page); C = S["FREE"]
P0 = {k: v for k, v in json.load(open(D / "points_truth.json", encoding="utf-8")).items() if not k.startswith("_")}
bad = []

# (1)
t = {"tables": [[["사이즈", "총장", "어깨너비"], ["M", "70", "50"], ["L", "72", "-"]], [["총장", "가슴단면"], ["58", "52 cm"]]]}
s = pb.parse_sizes(t)
if s != {"M": {"총장": 70.0, "어깨너비": 50.0}, "L": {"총장": 72.0}, "FREE": {"총장": 58.0, "가슴단면": 52.0}}:
    bad.append(f"(1) parse_sizes {s}")
# (1b) rows of numbers named by the page's size list (DIMITRI BLACK tee, 2026-12-11); a list of another length: FREE
t = {"size_names": ["1 (M)", "2 (L)"], "tables": [[["총장", "어깨너비"], ["사이즈를 직접 입력해주세요"], ["64", "48"], ["66", "49.5"]]]}
if pb.parse_sizes(t) != {"1 (M)": {"총장": 64.0, "어깨너비": 48.0}, "2 (L)": {"총장": 66.0, "어깨너비": 49.5}}:
    bad.append(f"(1b) parse_sizes named rows {pb.parse_sizes(t)}")
t["size_names"] = ["1 (M)"]
if list(pb.parse_sizes(t)) != ["FREE"]:
    bad.append(f"(1b) parse_sizes with a short size list {pb.parse_sizes(t)}")

# (2)
m, r = run(P0, C)
if r.fails:
    bad.append(f"(2) truth points fail: {r.fails}")
hand = {"밑단립h": 8, "소매립h": 7, "cuff_w": 9.2,   # cuff: corrected truth corners, both sides 9.2 (the 8 of the hand chart was a guess)
        "neck_depth": 16.4, "neck_width": 17.2, "neck_rib": 3}   # width: 14.8 was read off wrong points; 17.2 lies on the
        # rib's inner edge in flat_compare_top (2026-12-11), 14.8 cut through the band
for k, v in hand.items():
    if abs(m[k] - v) > 1.0:
        bad.append(f"(2) {k} {m[k]:.1f} vs hand {v}")

# (3), (4)
rng = np.random.default_rng(int(os.environ.get("SEED", 0)))
L = P0["hem_bottom_center"][1] - 0.5 * (P0["hps_left"][1] + P0["hps_right"][1])
for i in range(200):
    P = copy.deepcopy(P0); f = rng.uniform(0.08, 0.25) * rng.choice([-1, 1])
    P["hem_bottom_center"][1] += f * L
    if run(P, C)[1].r["status"] == "ok":
        bad.append(f"(3) hem moved {f * 100:+.0f} % passed"); break
ppc = m["ppc"]
for i in range(200):
    P = copy.deepcopy(P0); k = rng.choice(["neck_in_bottom", "neck_in_left", "neck_in_right", "neck_out_bottom"])
    ang = rng.uniform(0, 2 * np.pi); dcm = rng.uniform(6, 20)
    P[k] = [P[k][0] + np.cos(ang) * dcm * ppc, P[k][1] + np.sin(ang) * dcm * ppc]
    if run(P, C)[1].r["status"] == "ok":
        bad.append(f"(4) {k} moved {dcm:.1f} cm at {np.degrees(ang):.0f} deg passed"); break

# (5) property: a cuff or hem corner read up to 1 cm off in any direction (on the shadow, inside the knit) is put back
#     within 0.4 cm of the truth by outline_points, or the build goes to review; never kept wrong with "ok"
from PIL import Image
a_ = np.asarray(Image.open(D / "src" / "00_7779210_17944718763996_big.jpg").convert("RGB"))
for i in range(60):
    P = copy.deepcopy(P0); k = rng.choice(list(pb.CORNER_PTS)); ang = rng.uniform(0, 2 * np.pi); dcm = rng.uniform(0.3, 1.0)
    P[k] = [P[k][0] + np.cos(ang) * dcm * ppc, P[k][1] + np.sin(ang) * dcm * ppc]
    r = Rep(); pb.outline_points(a_, P, C, r)
    e = np.linalg.norm(np.subtract(P[k], P0[k])) / ppc
    if r.r["status"] == "ok" and e > 0.4:
        bad.append(f"(5) {k} moved {dcm:.1f} cm at {np.degrees(ang):.0f} deg ended {e:.2f} cm off with ok"); break

for b in bad:
    print("FAIL", b)
print("PASS" if not bad else f"{len(bad)} failed")
sys.exit(1 if bad else 0)
