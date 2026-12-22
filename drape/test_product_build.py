"""Checks of product_build's measuring on the hand-verified points of the Marie Claire knit (products/m7779210):
  (1) parse_sizes: a header-length row is FREE, a row one longer is named by its first cell, '-' is dropped
  (2) the truth points pass every check, and give the hand values (rib heights, cuff, neck) within 1 cm
  (3) property: a wrong scale (the hem point moved down or up 8..25 % of the length, as on a shadow or the rib top)
      never passes silently: the report goes to review
  (4) property: a misplaced neck point (moved 6..20 cm) never passes silently
  (5) property: a corner read up to 1 cm off is put back within 0.4 cm, or the report says review
  (6) property: however often a GPU result is taken over, the report holds the first half's checks and the last result's, no more
  (8) property: the neck rib is as high as drawn: straight down at a crew neck's lowest place, across its slanting side at a V's point
  (9) property: front and back are taken from the pick file only when both are there, different, and read off this very sheet; else the report says so
  (10) a page with no photo of a garment laid flat is said to have none; the run does not break off
  (11) sleeves: a long sleeve is read off the back photo alone, a short one off front and back, each by its own reader with the chart's
      own numbers; width and cap come into the chart, its file, what is
      compared with the cut pattern (pattern_outline.py) and the hidden under-arm's place; what is not read leaves them as they were
  (7) property: neck_bow and neck_point read the bow of a V neckline off a drawn garment (dark inside, rib with lines across, light uneven) within 0.25 cm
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

for case in range(50):      # (6) finish() puts the second half's checks onto first_half() of what the report holds
    r6 = np.random.default_rng(case); first = [{"name": f"a{i}", "ok": True} for i in range(r6.integers(1, 9))]; held = list(first)
    for run6 in range(int(r6.integers(1, 5))):
        kept = pb.first_half(held); last = [{"name": pb.SECOND, "ok": True}] + [{"name": "gate", "ok": bool(r6.random() < 0.5)} for _ in range(r6.integers(0, 4))]; kept += last; held = kept
    if held != first + last:
        bad.append(f"(6) case {case}: {len(held)} checks held, {len(first) + len(last)} made"); break

for case in range(48):      # the last 32: narrow ribs, or the inside of the garment as bright as the outside: read right, or refused
    hard = case >= 16; r7 = np.random.default_rng(case); ppc7 = r7.uniform(12, 24); w7, d7, b7 = r7.uniform(7, 10), r7.uniform(12, 20), r7.uniform(0, 2.5); hh, ww = int((d7 + 8) * ppc7), int(40 * ppc7); yy, xx = np.mgrid[:hh, :ww]; x7, y7 = (xx - ww / 2) / ppc7, yy / ppc7 - 2.0
    L7 = np.hypot(w7, d7); u7 = (np.abs(x7) * w7 + (d7 - y7) * d7) / L7 ** 2; off7 = (np.abs(x7) * d7 - (d7 - y7) * w7) / L7 - b7 * 4 * u7 * (1 - u7); body7 = off7 > 0; rib7 = body7 & (off7 < 2.8)      # off: cm outside the neckline
    pic = np.where(body7, 1.0, r7.uniform(0.75, 1.3) if hard and case % 2 else 0.55) * np.where(rib7, 1 + 0.15 * np.sin(2 * np.pi * u7 * L7 / (r7.uniform(0.15, 0.3) if hard else 0.5)), 1) * (1 + 0.15 * np.sin(x7 / 9 + y7 / 7)) * np.where(body7 & (off7 > 2.8) & (off7 < 3.0), 0.8, 1); pic = (pic[..., None] * r7.uniform(60, 190, 3) + r7.normal(0, 4, (hh, ww, 3))).clip(0, 255)
    P7 = {"neck_in_left": [ww / 2 - w7 * ppc7, 2 * ppc7], "neck_in_right": [ww / 2 + w7 * ppc7, 2 * ppc7], "neck_in_bottom": [ww / 2, (2 + d7) * ppc7]}; got = pb.neck_bow(pic, P7, ppc7)
    pt7, rough7 = pb.neck_point(pic, P7, ppc7); want7 = 2 * np.degrees(np.arctan2(w7, d7) + np.arctan(4 * b7 / L7)); cut7 = 2 * np.degrees(np.arctan2(w7, d7) + np.arctan(4 * np.mean(got) / L7)); ok7 = abs(got[0] - got[1]) <= 1 and min(got) > -0.5 and max(got) < 4 and abs(pt7 - cut7) <= 15 and rough7 <= 0.15
    if (np.abs(np.array(got) - b7).max() > 0.25 or abs(pt7 - want7) > 12) and (ok7 or not hard):
        bad.append(f"(7) case {case}{' (hard)' if hard else ''}: bow {got[0]:.2f} / {got[1]:.2f} cm, drawn {b7:.2f}; point {pt7:.0f} deg, drawn {want7:.0f}, edge scatters {rough7:.2f}"); break
    if not hard and not ok7:
        bad.append(f"(7) case {case}: a clear neckline refused, point {pt7:.0f} against {cut7:.0f}, scatter {rough7:.2f}"); break

hps = 0.5 * (P0["hps_left"][1] + P0["hps_right"][1]); mid = 0.5 * (P0["neck_in_left"][0] + P0["neck_in_right"][0])
for case in range(80):
    r8 = np.random.default_rng([int(os.environ.get("SEED", 0)), 8, case]); w8, v8, h8 = r8.uniform(7, 11), bool(case % 2), r8.uniform(1, 4); d8 = w8 * 2 * (r8.uniform(0.75, 1.2) if v8 else r8.uniform(0.25, 0.5)); P = copy.deepcopy(P0); down = h8 / np.sin(np.arctan2(w8, d8)) if v8 else h8
    P["neck_in_left"], P["neck_in_right"] = [mid - w8 * ppc, hps], [mid + w8 * ppc, hps]; P["neck_in_bottom"] = [mid, hps + d8 * ppc]; P["neck_out_bottom"] = [mid, hps + (d8 + down) * ppc]; got = run(P, C)[0]["neck_rib"]
    if abs(got - h8) > 0.02:
        bad.append(f"(8) case {case}: {'V' if v8 else 'crew'} {d8:.1f} deep, {2 * w8:.1f} wide: rib {got:.2f} cm, drawn {h8:.2f}"); break
import tempfile
for case in range(60):
    r9 = np.random.default_rng([int(os.environ.get("SEED", 0)), 9, case]); n9 = int(r9.integers(2, 12)); d9 = pathlib.Path(tempfile.mkdtemp()); cands = [(pathlib.Path(f"p{i}.jpg"), 0.5, 1.0) for i in range(n9)]; f9, b9 = (int(x) for x in r9.permutation(n9)[:2]); how = ["right", "no back", "same", "beyond", "true for 1", "another sheet", "back missing"][case % 7]
    Q = {"front": f9, "back": {"right": b9, "no back": None, "same": f9, "beyond": n9 + 2, "true for 1": True}.get(how, b9), "_candidates": [f"p{i}.jpg" for i in range(n9)]}
    if how == "another sheet":
        Q["_candidates"] = Q["_candidates"][::-1]
    if how == "back missing":
        Q.pop("back")
    (d9 / "pick_claude.json").write_text(json.dumps(Q), encoding="utf-8"); rep9 = Rep(); F9 = pb.pick_front_back_claude(cands, d9, rep9)
    if (how == "right") != (not rep9.fails) or how == "right" and [pathlib.Path(x).name for x in F9] != [f"p{f9}.jpg", f"p{b9}.jpg"] or how != "right" and F9[0] is not None and F9[1] == F9[0] and not rep9.fails:
        bad.append(f"(9) case {case}, {how}: gave {F9}, checks failed: {rep9.fails}"); break

rep10 = Rep()      # (10) a page without any flat photo
if pb.pick_front_back_claude([], pathlib.Path(tempfile.mkdtemp()), rep10) != (None, None) or not rep10.fails:
    bad.append(f"(10) no candidates: checks failed {rep10.fails}")

def sleeves_wrong(r, folder):
    """(11)"""
    files, tone = {}, {"front": 40, "back": 200}
    for k, v in tone.items():
        files[k] = folder / f"{k}.png"
        pb.Image.new("RGB", (8, 8), (v, v, v)).save(files[k])
    C = {"총장": r.uniform(60, 80), "가슴단면": r.uniform(48, 60), "소매길이": r.uniform(36, 60) if r.random() < 0.5 else r.uniform(12, 35)}
    long_, cuff, asked = C["소매길이"] > 35, r.uniform(8, 12), []
    back = files["back"] if r.random() < 0.7 else None
    found = {"width": r.uniform(18, 24), "cap": r.uniform(5, 15), "open": r.uniform(8, 18), "widths": {"4": 10.0}, "seam": 60.0} if r.random() < 0.7 else None
    def reader(name):
        def read(photo, *numbers):
            seen = {k: int(p[0, 0, 0]) for k, p in photo.items()} if isinstance(photo, dict) else int(photo[0, 0, 0])
            asked.append((name, seen, numbers))
            return found, "why"
        return read
    keep = pb.armhole_seam.read, pb.short_sleeve.read
    pb.armhole_seam.read, pb.short_sleeve.read = reader("long"), reader("short")
    try:
        rgb, P = np.zeros((8, 8, 3), np.uint8), {}
        m = {"ppc": 10.0, "cuff_w": cuff}
        new, chart_file, seen = pb.charted(folder, {"title": "t", "id": 1}, "M", C, m, "tee", Rep(), rgb, P, front=files["front"], back=back)
    finally:
        pb.armhole_seam.read, pb.short_sleeve.read = keep
    if long_:
        want = [("long", 200, (C["총장"], C["소매길이"], cuff))] if back else []
    else:
        want = [("short", {k: tone[k] for k in ("front", "back") if k == "front" or back}, (C["총장"], C["소매길이"], C["가슴단면"]))]
    read = found if want else None
    chart = dict(C) if not read else dict(C, 소매폭=read["width"], 소매산=read["cap"], **({"소매통단면": read["open"]} if long_ else {}))
    if asked != want or new != chart:
        return f"asked {asked}, wanted {want}; chart {new}, wanted {chart}"
    filed = json.loads(chart_file.read_text(encoding="utf-8"))
    want = {} if not read else {"sleeve": {"widths": read["widths"], "seam": read["seam"]}} if long_ else {"short sleeve": [read["width"], read["cap"]]}
    if seen != want or filed["photo"] != want or any(filed["sizes"]["M"].get(k) != new.get(k) for k in ("소매폭", "소매산")):
        return f"to compare {seen}, wanted {want}; the file {filed}"
    x, y = 100.0, 60.0
    P = {**{f"{k}_{s}": [x + sg * w, y] for s, sg in (("left", -1), ("right", 1)) for k, w in (("hem_corner", 250), ("shoulder", 240), ("hps", 80))},
         "underarm_left": None, "underarm_right": None, "hem_bottom_center": [x, 700.0], "hem_rib_top_center": None}
    try:
        pb.flat_points(folder, files["front"], back, P, m, dict(new, 암홀=30.0))
    except KeyError:      # it goes on to points this test has none of
        pass
    down = (P["underarm_right"][1] - y) / m["ppc"]
    hole = np.hypot(down, C["가슴단면"] / 2 - 24)
    if abs(hole - (np.hypot(read["width"], read["cap"]) if read else 30.0)) > 1e-6:
        return f"the hidden under-arm lies {hole:.2f} cm from the shoulder, read {read}"
    return None


for case in range(60):
    said = sleeves_wrong(np.random.default_rng([int(os.environ.get("SEED", 0)), 11, case]), pathlib.Path(tempfile.mkdtemp()))
    if said:
        bad.append(f"(11) case {case}: {said}")
        break

for b in bad:
    print("FAIL", b)
print("PASS" if not bad else f"{len(bad)} failed")
sys.exit(1 if bad else 0)
