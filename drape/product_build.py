"""From a product page to a garment in the 3D viewer, in three stages (user, 2026-12-14):

    1 make      python drape/product_build.py products/m<id> <size> [--body runs/model160a_s]
    2 compute   on the free GPU: the file and the line to run there are printed by stage 1 (Colab first, Kaggle when Colab's hours are used up)
    3 judge     python drape/product_build.py products/m<id> <size> --result <result.npz>

Each half ends in one line, ANSWER: "broken at <pattern|upload|cloth|texture>" with what failed and the command that makes that
stage and those after it again, or (pair.py) first version / same or worse / better than the version we keep.

Input: products/m<id>/page.json, read from the product page by drape/musinsa_read.js (the user's Chrome; Musinsa
refuses scripts outside the browser). Everything after that is automatic:
  photos  download the page's images, cut long detail images into scenes, keep full flat-lays of the garment,
          the vision model tells front from back (and from worn / detail shots)
  points  landmarks on the front (and back) flat-lay, asked twice at two image sizes; a point the two answers do
          not agree on to 0.5 cm is dropped, never averaged in (drape/vision.py, models in drape/vision_models.json)
  chart   the size table, with what it leaves out (rib heights, cuff width, neck depth and width) measured on the
          photo with the chart's total length as the scale; the armhole from the pattern's own body armhole
  check   the panels against the chart (1 cm), notches in the pattern, the fabric in the measured table: quality_gate.before,
          with the gate's own limits, before anything goes to the GPU
  job     the panels stood round the body, packed for the GPU host with all it needs: drape/gpu/_up/m<id>.zip. This PC has no GPU
  --result goes on from the same report: flat_texture.py, quality_gate.py, export_viewer.py, gates.py, pair.py
Every check lands in products/m<id>/report.json: "ok" only if all pass; any failure marks the item "review" and
says which value and why. Nothing is guessed past a failed check.
"""
import sys, os, json, re, subprocess, time, pathlib, argparse, shlex
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from flat_photos import flat_candidates, garment_mask
from landmarks import AGREE_CM, CORNER_PTS, FRONT, agreed_points, hybrid_points, outline_points
import photo_sizes
from photo_sizes import measure
import vision, armhole_seam, short_sleeve, back_neck, pair, pattern_outline, remarks
import quality_gate as qg
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu"))
import creased
import gate_stamp

ROOT = pathlib.Path(__file__).resolve().parents[1]
GATE = "quality gate (drape/quality_gate.py): do not show the garment until this passes"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
GIT_BASH = os.environ.get("GIT_BASH", r"C:\Program Files\Git\bin\bash.exe")   # not WSL bash


NEXT = {"pattern": "mend the pattern or its points, then stage 1 again (product_build.py without --result), the GPU and --result",
        "cloth": "the cloth again on the GPU, from drape/gpu/_up/{name}.zip, then --result. If the GPU's programs are mended first: this --result once more makes that file anew",
        "upload": "what it says, then stage 1 again: the pattern is not to blame",
        "texture": "--result again with the same file: pattern and cloth stay"}
TOLD = "the job says how creased the garment is and how its edges end"
HELD = "what the judges keep saying has a measured cause"
LIT = "the cloth on the page as bright as in the product's photos"
MADE = {HELD: "upload", "worn cloth taken over": "cloth", "texture made": "texture", LIT: "texture", "3D viewer written": "texture", "the file for the GPU host made": "upload"}      # checks by the stage they are of; every other one is the pattern's


def broken(checks, quality):
    """(stage, what failed) of the earliest stage with a failed check, None if none failed. quality: the gate's own checks, {name: {value, limit, where}}"""
    of = lambda n: "upload" if re.match(r"before the GPU.*: fabric", n) else MADE.get(n, "pattern")
    bad = [(of(c["name"]), f"{c['name']}: {c['detail']}") for c in checks if not c["ok"] and c["name"] != GATE]; order = ["pattern", "upload", "cloth", "texture"]
    for k, v in quality.items():
        low = k in qg.AT_LEAST
        if k not in qg.LOOK and (v["value"] < v["limit"] if low else v["value"] > v["limit"]):
            bad.append((qg.STAGE.get(k, "cloth"), f"{k} {v['value']} (limit {v['limit']}) {v['where']}"))
    if not bad and any(not c["ok"] for c in checks):
        bad = [("cloth", next(c["name"] + ": " + c["detail"] for c in checks if not c["ok"]))]
    first = min((order.index(s) for s, _ in bad), default=None); return None if first is None else (order[first], "; ".join(w for s, w in bad if s == order[first])[:600])


class Report:
    """report.json, and the garment's inventory entry kept in step with it: a run that stops early or crashes leaves
    "review"/"error" there, never an older run's "ok" (review finding, 2026-12-11)"""
    def __init__(self, d):
        self.p = d / "report.json"; self.r = {"checks": [], "status": "ok", "started": time.strftime("%Y-%m-%d %H:%M")}
        self.name = d.name; self.entry = {}; self.quality = {}
        self.save(status_now="running")

    def inventory(self, status):
        inv = ROOT / "inventory.json"; I = json.loads(inv.read_text(encoding="utf-8")) if inv.exists() else {}
        e = dict(I.get(self.name, {}), **self.entry, status=status, built=time.strftime("%Y-%m-%d %H:%M"))
        if status != "ok":
            e.pop("viewer", None)                     # an old viewer must not stand for this run
        I[self.name] = e; inv.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf-8")

    def check(self, name, ok, detail):
        self.r["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(("  ok  " if ok else "  FAIL") + f" {name}: {detail}", flush=True)
        if not ok:
            self.r["status"] = "review"
        return ok

    def save(self, status_now=None, **kw):
        self.r.update(kw); st = status_now or self.r["status"]
        self.p.write_text(json.dumps(dict(self.r, status=st), ensure_ascii=False, indent=1), encoding="utf-8")
        self.inventory("review" if st == "ok" else st)
        if st == "review" and (b := broken(self.r["checks"], self.quality)):
            print(f"ANSWER {self.name}: broken at {b[0]}: {b[1]}\n  next: {NEXT[b[0]].format(name=self.name)}")
        if st == "ok":                                # the build's own checks are not enough: an outside judge decides (gates.py)
            import gates
            gates.release(self.name)


# ---------------------------------------------------------------- size table
def parse_sizes(page):
    """Musinsa's actual-size table: a header row of measure names, then one row per size (first cell the size name
    when the row is one longer than the header; a single row without a name is FREE). '-' = not given."""
    out = {}
    for t in page["tables"]:
        if not t or not any("총장" in c for c in t[0]):
            continue
        head = [re.sub(r"\s+", "", c) for c in t[0]]
        # rows of numbers only: their names are the page's size list (musinsa_read.js size_names), in order
        bare = [i for i, r in enumerate(t[1:]) if len(r) == len(head)]
        names = page.get("size_names") or []
        named = len(names) == len(bare) > 1
        for ri, row in enumerate(t[1:]):
            def num(c):
                try:
                    float(c.replace("cm", "").strip()); return True
                except ValueError:
                    return c.strip() in ("-", "")
            if len(row) == len(head) + 1:
                name, vals, hd = row[0], row[1:], head
            elif len(row) == len(head) and row and not num(row[0]):
                # a size column in the header ("사이즈"): the first cell names the size (read as FREE before: test (1))
                name, vals, hd = row[0].strip(), row[1:], head[1:]
            elif len(row) == len(head):
                name, vals, hd = (names[bare.index(ri)] if named else "FREE"), row, head
            else:
                continue
            m = {}
            for h, v in zip(hd, vals):
                try:
                    m[h] = float(v.replace("cm", "").strip())
                except ValueError:
                    pass
            if m:
                out[name] = m
    return out


# ---------------------------------------------------------------- photos
def download(page, d):
    import requests
    src = d / "src"; src.mkdir(exist_ok=True); files = []
    for i, (u, w, h) in enumerate(page["images"]):
        f = src / f"{i:02d}_{os.path.basename(u.split('?')[0])}"
        if not f.exists():
            r = requests.get(u, headers={"User-Agent": UA, "Referer": page["url"]}, timeout=60)
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
                print(f"  skip {u}: {r.status_code}"); continue
            f.write_bytes(r.content)
        files.append(f)
    return files


def pick_front_back_claude(cands, d, rep):
    """hybrid: the session's Claude picks from a numbered contact sheet (claude/pick.png) and writes
    pick_claude.json {"front": <number>, "back": <number or null>}. Returns (front, back) paths or (None, None)."""
    from PIL import ImageDraw
    if not cands:
        rep.check("the page has a photo of the garment laid flat", False, "none found among its pictures")
        return None, None
    ans = d / "pick_claude.json"
    if ans.exists():
        Q = json.load(open(ans, encoding="utf-8")); P = [c[0] for c in cands]
        names = [pathlib.Path(p).name for p in P]
        ok = (type(Q.get("front")) is int and 0 <= Q["front"] < len(P) and Q.get("back") != Q["front"]
              and Q.get("_candidates", names) == names)                  # the sheet it was read on is this one
        rep.check("front flat-lay picked by Claude on the contact sheet", ok, str(Q))
        if not ok:
            return None, None
        b = Q.get("back")
        if not rep.check("back flat-lay picked too", type(b) is int and 0 <= b < len(P), str(b)):      # without one the front was used as the back (outside review, 2026-12-13)
            return None, None
        return P[Q["front"]], P[b]
    td = d / "claude"; td.mkdir(exist_ok=True); n = len(cands); cols = 6; W = 220; H = 264
    sheet = Image.new("RGB", (cols * W, ((n + cols - 1) // cols) * H), "white"); dr = ImageDraw.Draw(sheet)
    for i, (p, frac, asp) in enumerate(cands):
        im = Image.open(p).convert("RGB"); im.thumbnail((W - 8, H - 24))
        x, y = (i % cols) * W, (i // cols) * H; sheet.paste(im, (x + 4, y + 20)); dr.text((x + 4, y + 4), f"{i}: {pathlib.Path(p).name[:26]}", fill=(200, 0, 0))
    sheet.save(td / "pick.png")
    json.dump({"_how": "pick the front and back flat lay of ONE colour (same shoot) on claude/pick.png; write pick_claude.json"
                       " {front: n, back: n or null, _candidates: <this list>}",
               "candidates": [pathlib.Path(c[0]).name for c in cands]}, open(td / "pick.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rep.check("front flat-lay picked by Claude on the contact sheet", False, f"to do: {(td / 'pick.png').relative_to(ROOT).as_posix()}")
    return None, None


def pick_front_back(cands, rep):
    """the vision model labels each candidate; keep the largest front and back, preferring a pair from one shoot
    (same outline aspect within 3 %)"""
    lab = {}
    for p, frac, asp in cands:
        try:
            js, _ = vision.ask_json_vetted(p, prompt="Is this photo a single garment laid flat, seen whole? Answer JSON "
                                       '{"view": "front" | "back" | "worn" | "detail" | "other", "garment": short description}. '
                                       "front = the side with the front neckline (V or deeper scoop), placket or chest print.")
        except Exception as e:
            print("  vision failed on", p.name, str(e)[:100]); continue
        if not isinstance(js, dict):
            print("  vision gave no object for", p.name); continue
        lab[p] = (js.get("view"), js.get("garment"), asp, Image.open(p).size[0])
        print(f"  {p.name}: {lab[p][0]} ({lab[p][1]})")
    fr = [p for p, v in lab.items() if v[0] == "front"]; bk = [p for p, v in lab.items() if v[0] == "back"]
    if not rep.check("front flat-lay found", fr, f"{len(fr)} front, {len(bk)} back of {len(cands)} candidates"):
        return None, None
    best = None
    for f in fr:
        for b in bk:
            if abs(lab[f][2] - lab[b][2]) / lab[f][2] < 0.03:
                s = min(lab[f][3], lab[b][3])
                if best is None or s > best[0]:
                    best = (s, f, b)
    if best:
        return best[1], best[2]
    f = max(fr, key=lambda p: lab[p][3])
    rep.check("back flat-lay from the same shoot", False, "none: the back is mirrored from the front" if not bk else "back photo from another shoot")
    return f, (max(bk, key=lambda p: lab[p][3]) if bk else None)


def write_chart(d, page, size, C, m, kind, rep):
    s = dict(C)
    s.pop("소매부리단면", None)
    knit = kind == "knit"
    if "밑단립h" in m and m["밑단립h"] > 1.0:
        s["밑단립"] = [round(m["밑단립h"], 1), C.get("밑단단면", C["가슴단면"])]
        s["밑단단면"] = C["가슴단면"]                                   # body width above the rib (pipeline rule)
    if "소매립h" in m and m["소매립h"] > 1.0:
        s["소매립"] = [round(m["소매립h"], 1), round(m["cuff_w"], 1)]
        # as wide as the sleeve would be there without its rib, where the photo shows how it widens; else a tenth more than
        # the cuff, a guess
        s["소매통단면"] = C.get("소매통단면") or round(max(m["sleeve_end_w"], m["cuff_w"] * 1.1), 1)
    elif "cuff_w" in m:
        s["소매통단면"] = round(C.get("소매부리단면", m["cuff_w"]), 1)
    s.setdefault("암홀", 24.0)                                         # replaced by the pattern's own (two-pass)
    chart = {"name": f"{page['title']} (무신사 {page['id']}, {time.strftime('%Y-%m-%d')} 자동)", "category": "top",
             "stretch": "knit" if knit else "none",
             "note": "product_build.py: 사이즈표 + 평면 사진(총장으로 축척)에서 잰 값: " + json.dumps({k: round(float(v), 1) for k, v in m.items()}, ensure_ascii=False),
             "sizes": {size: s}}
    if "neck_depth" in m and "neck_width" in m:
        chart["neck"] = {"shape": "VNeckHalf" if m["neck_depth"] > 0.6 * m["neck_width"] and not m.get("neck_round") else "CircleNeckHalf",
                         "front_depth_cm": round(m["neck_depth"], 1), "width_cm": round(m["neck_width"], 1),
                         "rib_cm": round(float(m.get("neck_rib", 0)), 1), **({"bow_cm": round(m["neck_bow"], 1)} if "neck_bow" in m else {}), **({"point_deg": round(m["neck_point"])} if "neck_point" in m else {}),
                         **({"back_depth_cm": round(m["back_depth"], 1)} if "back_depth" in m else {})}
    p = d / "chart.json"; p.write_text(json.dumps(chart, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def neck_bow(a, P, ppc):
    """how far each side of a V neckline bows out from the straight line between its ends (cm, at its middle), from the photo a: at places along it, the
    distance from that line to where the dark inside of the garment gives way to the lit rib. [left, right]"""
    return [float(np.median(off / (4 * x * (1 - x)))) for x, off, _ in neck_sides(a, P, ppc, np.linspace(0.2, 0.8, 25))]


def neck_sides(a, P, ppc, places):
    """per side of a V neckline: (places along the straight line from its top to its point, 0..1; how far outside that line the edge lies there, cm; the line's length, cm)"""
    import cloth_pieces as cp
    out = []; B = np.array(P["neck_in_bottom"], float)
    for s, sg in (("left", -1), ("right", 1)):
        A = np.array(P[f"neck_in_{s}"], float); z = cp.straighten(np.asarray(a, float), np.linspace(A, B, 300), (A + B) / 2 + [sg * 200, 100], int(4 * ppc), -int(ppc)); n = z.shape[1]; w = max(int(0.6 * ppc), 2)
        out.append((places, np.array([(cp.band_start(z[:, max(int(x * n) - w, 0):int(x * n) + w], int(3.5 * ppc)) - int(ppc)) / ppc for x in places]), float(np.linalg.norm(B - A) / ppc)))
    return out


def neck_point(a, P, ppc):
    """(the angle of a V neckline's point, deg; how far the edge's points scatter about a smooth line, cm) from the photo alone: on each side a smooth curve through
    the edge between 5 and 45 % of the way up from the point, its slope there against the line to the neckline's top. The quality gate holds the worn cloth against it"""
    deg = 0.0; rough = []; B = np.array(P["neck_in_bottom"], float)
    for (x, off, L), s in zip(neck_sides(a, P, ppc, np.linspace(0.55, 0.95, 33)), ("left", "right")):
        u = (1 - x) * L; c = np.polyfit(u, off, 2); rough.append(np.median(np.abs(off - np.polyval(c, u)))); d = np.abs(np.array(P[f"neck_in_{s}"], float) - B); deg += np.degrees(np.arctan2(d[0], d[1]) + np.arctan(c[1]))
    return float(deg), float(max(rough))


def flat_points(d, front, back, P, m, C):
    """the photo points flat_texture.py maps the panels with. An underarm the photo hides (sleeve over the body) is
    placed where the pattern has it: on the body's side line (half the chest from the centre), the armhole's
    straight length below the shoulder point."""
    C = arm_hole(C); ppc = m["ppc"]; cx = 0.5 * (P["hem_corner_left"][0] + P["hem_corner_right"][0])
    for s, sg in (("left", -1), ("right", 1)):
        if P[f"underarm_{s}"] is None:
            S = P[f"shoulder_{s}"]; ux = cx + sg * C["가슴단면"] / 2 * ppc
            dy = np.sqrt(max(C["암홀"] ** 2 - ((S[0] - ux) / ppc) ** 2, 1.0)) * ppc
            P[f"underarm_{s}"] = [ux, S[1] + dy]
    hps_y = 0.5 * (P["hps_left"][1] + P["hps_right"][1])
    fp = {"_note": "written by product_build.py from vision points that two runs agreed on", "front": os.path.relpath(front, d),
          "back": os.path.relpath(back, d) if back else os.path.relpath(front, d),
          "neck_y": round(hps_y), "hem_y": round(P["hem_bottom_center"][1]),
          "rib_top_y": round(P["hem_rib_top_center"][1]) if P["hem_rib_top_center"] else round(P["hem_bottom_center"][1]),
          "hem_x": [round(P["hem_corner_left"][0]), round(P["hem_corner_right"][0])]}
    for s in ("left", "right"):
        S = P[f"shoulder_{s}"]; U = P[f"underarm_{s}"]
        fp[f"sleeve_image_{s}"] = {"S": [round(v) for v in S], "U": [round(v) for v in U],
                                   "Co": [round(v) for v in P[f"cuff_outer_{s}"]], "Ci": [round(v) for v in P[f"cuff_inner_{s}"]]}
    (d / "flat_points.json").write_text(json.dumps(fp, ensure_ascii=False, indent=1), encoding="utf-8")
    return fp


def sh(cmd, log):
    print("  $", cmd if len(cmd) < 200 else cmd[:200] + " ...", flush=True)
    t0 = time.time()
    r = subprocess.run([GIT_BASH, "-c", cmd], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"    {time.time() - t0:.0f} s  {cmd[:400].split('python ')[-1].split(' ')[0]}", flush=True)
    pathlib.Path(log).write_text(r.stdout + r.stderr, encoding="utf-8")
    return r.returncode, r.stdout + r.stderr


PRESETS = {   # per garment kind: how the pattern and its mesh are made (drape/LOG.md)
    "knit": "ARMHOLE_STRAIGHT=keep RIB_CM=0 CUFF_HOLD=0",
    "tee": "ARMHOLE_STRAIGHT=keep RIB_CM=0",
}
# the fabric, by kind, from fabrics.json (measured). Chosen before the cloth run from what the product page says; never from how the result looks.
FABRIC = {"knit": "WOOL-MILANO", "tee": "SED-1044"}
# how thick the folded edges of neck, cuffs and hem are drawn (mm; two layers: a tee's rib, a sweater's). The look of the viewer only, no product's measure: nothing is computed from it.
EDGE_MM = {"WOOL-MILANO": 4.0, "SED-1044": 2.0}
# the fine mesh (cm). 0.75 until 2026-12-13: 5.6 % of the knit sleeves' edges were bent over 45 deg, some flat on themselves: the folds were smaller than the triangles and came out as corners.
FINE_CM = "0.5"
END_POSE = "_down"  # the pose shown: arms hanging, as on the product page's photos


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("size")
    ap.add_argument("--body", default="runs/model160a_s")      # h: the arms hang, elbows 15 deg (pose_body.py ELBOW); t_s held its forearms out in front
    # testing only: skip the vision model with given photos and points (the report says so)
    ap.add_argument("--front"); ap.add_argument("--back"); ap.add_argument("--points")
    ap.add_argument("--hybrid", action="store_true", help="DeepFashion2 + rib texture + Claude-read tiles even if a vision API passed")
    ap.add_argument("--result", help="the GPU host's result for this garment's job: go on from there")
    A = ap.parse_args(); d = (ROOT / A.dir).resolve(); pair.seed(d.name)
    if A.result:
        return finish(d, A)
    rep = Report(d)
    page = json.load(open(d / "page.json", encoding="utf-8"))
    sizes = parse_sizes(page)
    if not rep.check("size table read", A.size in sizes, f"sizes {list(sizes)}"):
        return rep.save()
    C = sizes[A.size]
    rep.entry = {"title": page["title"], "url": page["url"], "size": A.size, "body": A.body}
    if not all([rep.check(f"chart has {k}", k in C, str(C.get(k))) for k in ("총장", "어깨너비", "가슴단면", "소매길이")]):
        return rep.save()
    kind = "knit" if re.search(r"니트|knit|스웨터|sweater|가디건", page["title"], re.I) else "tee"
    print(f"{page['title']}: {kind}, size {A.size} {C}")
    files = download(page, d)
    if A.front:
        front, back = d / A.front, (d / A.back if A.back else None)
        rep.check("photos given by hand (test run)", True, f"{A.front}, {A.back}")
    else:
        cands = flat_candidates(files, d)
        front, back = pick_front_back_claude(cands, d, rep) if (A.hybrid or not vision.allowed()) else pick_front_back(cands, rep)
    if not front:
        return rep.save()
    a = np.asarray(Image.open(front).convert("RGB")); g = garment_mask(a); ys, xs = np.nonzero(g)
    ppc_guess = (ys.max() - ys.min()) / (C["총장"] * 1.1)
    ctx = f"Product flat-lay photo of a {'knit sweater' if kind == 'knit' else 'top'}, front side, sleeves laid down."
    if A.points:
        P = {k: v for k, v in json.load(open(d / A.points, encoding="utf-8")).items() if not k.startswith("_")}
        rep.check("points given by hand (test run)", set(FRONT) <= set(P), A.points); spread = {}
    elif A.hybrid or not vision.allowed():
        # no vision API passed the bench (or asked for): DeepFashion2 + rib texture + the session's Claude
        P = hybrid_points(front, a, C, kind, d, rep); spread = {}
        if P is None:
            return rep.save()
    else:
        try:
            P, spread = agreed_points(front, FRONT, ctx, ppc_guess, rep, "front")
        except Exception as e:
            rep.check("vision points", False, str(e)[:300]); return rep.save()
    if not outline_points(a, P, C, rep):
        return rep.save()
    json.dump(P, open(d / "points_front.json", "w"), indent=1)
    m = measure(P, C, rep)
    if m is None:
        return rep.save()
    if spread:      # the agreement was judged with a guessed scale: judge it again with the real one
        worst = max(spread, key=spread.get)
        rep.check(f"points agree within {AGREE_CM} cm at the measured scale", spread[worst] / m["ppc"] <= AGREE_CM,
                  f"worst {worst} {spread[worst] / m['ppc']:.2f} cm (guessed scale {ppc_guess:.1f}, measured {m['ppc']:.1f} px/cm)")
    for k in ("hem_corner_left", "hem_corner_right", "shoulder_left", "shoulder_right", "cuff_outer_left", "cuff_inner_left",
              "cuff_outer_right", "cuff_inner_right"):
        rep.check(f"texture point {k}", P[k] is not None, "agreed" if P[k] else "missing: texture map cannot be placed")
    # the chart's size key goes through fit.sh's shell words: "1 (M)" -> "M"
    mk = re.search(r"\(([^)]+)\)", A.size); skey = re.sub(r"[^\w]", "_", mk.group(1) if mk else A.size)
    if m.get("neck_depth", 0) > 0.6 * m.get("neck_width", 99):
        bow = neck_bow(a, P, m["ppc"])
        point, rough = neck_point(a, P, m["ppc"])
        as_cut = photo_sizes.cut_angle(m["neck_width"], m["neck_depth"], np.mean(bow))
        m["neck_round"] = photo_sizes.round_neck(point, as_cut)
        if m["neck_round"] and "neck_rib" in m:
            m["neck_rib"] = photo_sizes.neck_rib(P, m, True)
        rep.check("a deep neck: round or V", True, f"{'round' if m['neck_round'] else 'V'}: {point:.0f} deg at its lowest point, {as_cut:.0f} from its bow")
    if m.get("neck_round") is False:
        if rep.check("V neckline's two sides bow alike (1 cm), by -0.5..4 cm", abs(bow[0] - bow[1]) <= 1 and min(bow) > -0.5 and max(bow) < 4,
                     f"{bow[0]:.1f} / {bow[1]:.1f} cm"):
            m["neck_bow"] = float(np.mean(bow))
        if rep.check("V's point read off the photo is the one its bow makes (15 deg), its edge clear (0.15 cm)", abs(point - as_cut) <= 15 and rough <= 0.15,
                     f"{point:.0f} deg read, {as_cut:.0f} from the bow, edge scatters {rough:.2f} cm"):
            m["neck_point"] = point
    if back and "neck_width" in m:
        m["back_depth"] = back_neck.read(front, back, m["ppc"], m["neck_width"])
        rep.check("back neck depth from the back photo, 0.5..6 cm", 0.5 <= m["back_depth"] <= 6, f"{m['back_depth']:.1f} cm")
    C, chart, seen = charted(d, page, skey, C, m, kind, rep, a, P, front=front, back=back)
    if rep.r["status"] != "ok":
        print("review: stopping before the sim (see report.json)")
        return rep.save(chart=str(chart))
    name = d.name; B = A.body; out = f"drape/out_{name}"
    q = shlex.quote
    chart_r = q(chart.relative_to(ROOT).as_posix()); dir_r = q(d.relative_to(ROOT).as_posix()); size_q = q(skey)
    label = re.sub(r"[^\w\s()\-]", "", page["title"])[:20].strip() or name      # ':' ';' split the viewer spec
    env = PRESETS[kind]
    # pass 1: the torso's straight armhole decides the sleeve's (real garments: one seam, one length)
    rc, log = sh(f"export PYTHONPATH=.pylib; {env} SLEEVE_OPEN=10 python drape/make_tee.py std {chart_r} {size_q} {name}", d / "pattern1.log")
    rep.r["pattern_off"] = [l[8:] for l in log.splitlines() if l.startswith("WARNING") and "the pattern has" in l]; [print("  pattern:", l) for l in rep.r["pattern_off"]]      # a size that is not the chart's is said (code review, 2026-12-13)
    L = [float(x) for x in re.findall(r"armhole [\d.]+ cm curve made straight ([\d.]+) cm", log)]
    if kind == "tee" and not L and rc == 0 and "shoulder points moved out" not in log:
        # a tee is built at the chart's shoulder: make_tee keeps GarmentCode's armhole and the chart's 암홀 (no pass 2)
        rep.check("pattern made (armhole kept: shoulder at the chart's)", True, "tee")
        C = dict(C, 암홀=json.load(open(chart, encoding="utf-8"))["sizes"][skey]["암홀"])
    elif rep.check("body armhole from the pattern", L, f"{L}"):
        cj = json.load(open(chart, encoding="utf-8")); cj["sizes"][skey]["암홀"] = round(float(np.mean(L)), 1)
        chart.write_text(json.dumps(cj, ensure_ascii=False, indent=1), encoding="utf-8"); C = dict(C, 암홀=cj["sizes"][skey]["암홀"])
    else:
        return rep.save(chart=str(chart))
    flat_points(d, front, back, P, m, C)
    mesh = ROOT / out / "box_mesh.npz"; made = []
    for cm, f in (("1.5", "box_mesh_c.npz"), (FINE_CM, "box_mesh.npz")):      # coarse to sew and dress, fine for the finish
        rc, log = sh(f"export PYTHONPATH=.pylib; env FORCE=1 {env} SP_CM={cm} bash drape/fit.sh {chart_r} {size_q} {name} BODY={B}_am30 BODY_MID={B} BODY_DOWN={B}_down", d / f"fit_{cm}.log")
        if not rep.check(f"panels stood round the body, {cm} cm mesh", rc == 0 and mesh.exists(), log.strip()[-200:]):
            return rep.save(chart=str(chart))
        for k, (v, w) in qg.before(np.load(mesh), json.loads(chart.read_text(encoding="utf-8")), FABRIC[kind], json.loads((ROOT / "drape/fabrics.json").read_text(encoding="utf-8"))).items():
            if k == "notch" and cm != FINE_CM:      # a round neck's own curve turns 13 deg a point at 1.5 cm: asked of the fine mesh
                continue
            rep.check(f"before the GPU, {cm} cm mesh: {k} within {qg.LIMITS[k]}", v <= qg.LIMITS[k], f"{v}  {w}")
        like_photo(rep, np.load(mesh), seen, cm)
        if rep.r["status"] != "ok":
            return rep.save(chart=str(chart))
        made.append(mesh.read_bytes()); mesh.unlink()
        (ROOT / out / f).write_bytes(made[-1])
    job = f"drape/gpu/jobs/{name}.npz"; (ROOT / job).parent.mkdir(exist_ok=True)
    rc, log = sh(f"export PYTHONPATH=.pylib; python -W ignore drape/gpu/pack_job.py {out}/box_mesh.npz {out}/box_mesh_c.npz '{B}_am30/fitted.npz;{B}/fitted.npz;{B}{END_POSE}/fitted.npz' {job} {shlex.quote(str(d / 'worn.json'))} {kind}", d / "job.log")
    if not rep.check("job packed for the GPU host", rc == 0, log.strip()[-300:]):
        return rep.save(chart=str(chart))
    late = creased.old(ROOT / job, d / "worn.json", kind)
    if not rep.check(TOLD, not late, late):
        return rep.save(chart=str(chart))
    held = remarks.before_gpu(name)
    if not rep.check(HELD, not held, held or "none, or what is mended now has been measured"):
        return rep.save(chart=str(chart))
    up = bundle(name, B)
    rep.check("the file for the GPU host made", up, f"{up}" if up else f"{B} may come from a real person, or solver_rest_from_uv.tgz is missing: nothing is uploaded")
    rep.save(status_now="waiting for the GPU" if rep.r["status"] == "ok" else None, chart=str(chart), label=label, fabric=FABRIC[kind], kind=kind, body=B, mesh=file_hash(mesh))
    if up:
        run = f"cd /content/j && bash host.sh setup && bash host.sh garment {name} {FABRIC[kind]}"
        print(f"next, on the free GPU, {up.relative_to(ROOT).as_posix()}:\n  Colab first (file to /content): !rm -rf /content/j && unzip -qo /content/{name}.zip -d /content/j && {run}"
              f"\n  Kaggle if Colab has no hours left (file as a private dataset): !rm -rf /content/j && mkdir -p /content && cp -r /kaggle/input/datasets/*/{name} /content/j && {run}\nthen python drape/gpu/fetch_result.py {name}: exit 0 and the path for --result, or 1 and what is wrong")


def sleeves(C, front, back, cuff_w, rep):
    """(the chart with the sleeve's width and cap under the arm, no chart says them; what was read of a long sleeve; of a short one)"""
    look = lambda f: np.asarray(Image.open(f).convert("RGB"))
    if C["소매길이"] > short_sleeve.LONGEST:
        if not back:
            return C, None, None
        under, why = armhole_seam.read(look(back), C["총장"], C["소매길이"], cuff_w)
        rep.check("the sleeve under the arm, from the back photo", True, why if under else f"not read, the usual cap is cut: {why}")
        return (dict(C, 소매폭=under["width"], 소매산=under["cap"], 소매통단면=under["open"]) if under else C), under, None
    if "가슴단면" not in C:
        return C, None, None
    photos = {k: look(f) for k, f in (("front", front), ("back", back)) if f}
    short, why = short_sleeve.read(photos, C["총장"], C["소매길이"], C["가슴단면"])
    rep.check("the short sleeve under the arm, from the flat photos", True, why if short else f"not read, the cap of other tees is cut: {why}")
    return (dict(C, 소매폭=short["width"], 소매산=short["cap"]) if short else C), None, short


def charted(d, page, size, C, m, kind, rep, rgb, P, front, back):
    """(the chart's sizes with the sleeve read off the photos, the chart's file, what the photos show of the outline: it lies in the file too)"""
    C, under, short = sleeves(C, front, back, m.get("cuff_w"), rep)
    chart = write_chart(d, page, size, C, m, kind, rep)
    done = json.loads(chart.read_text(encoding="utf-8"))
    done["photo"] = pattern_outline.photo(rgb, P, m["ppc"], under, done["sizes"][size].get("소매립"), short)
    chart.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    return C, chart, done["photo"]


def arm_hole(C):
    """the chart with the arm hole the photo's sleeve takes, straight across"""
    return dict(C, 암홀=float(np.hypot(C["소매폭"], C["소매산"]))) if "소매산" in C else C


def like_photo(rep, Z, seen, cm):
    """the cut pattern against the outline the photos show (pattern_outline.py)"""
    rows = pattern_outline.off(Z["UV"], Z["pid"], Z["sew"], [str(x) for x in Z["names"]], seen, Z["shrink"])
    wrong = pattern_outline.wrong(rows)
    unseen = [k for k in ("shoulder", "sleeve") if k not in seen and not (k == "sleeve" and "short sleeve" in seen)]
    rep.check(f"before the GPU, {cm} cm mesh: the pattern's outline is the photo's", not wrong,
              "; ".join(wrong) or f"{len(rows)} measures" + (f"; not read off the photos: {', '.join(unseen)}" if unseen else ""))


def bundle(name, body):
    """everything the GPU host needs in one file, drape/gpu/_up/<name>.zip. It leaves this computer: only with a body made up by make_proxy_body (runs/model*, runs/proxy*),
    never one measured off a person"""
    import zipfile
    g = ROOT / "drape/gpu"; solver = g / "results/solver_rest_from_uv.tgz"
    if not re.fullmatch(r"runs/(model|proxy)\w*", body) or not solver.exists():
        return None
    up = g / f"_up/{name}.zip"; up.parent.mkdir(exist_ok=True); new = up.with_suffix(".new")      # in its place only when whole
    with zipfile.ZipFile(new, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [*sorted(g.glob("*.py")), g / "host.sh", g / "seddi_other_jerseys.json", ROOT / "drape/quality_gate.py", ROOT / "drape/fabrics.json", solver, g / f"jobs/{name}.npz"]:
            z.write(f, f.name)
    os.replace(new, up); return up


def pack_again(rep, name, body, kind):
    """the answer sends this file to the GPU again: with the GPU's programs as they are now, or its result is refused again.
    What holds up a first job holds up this one too (code review, 2026-12-16): then no file is left to send"""
    held = remarks.before_gpu(name)
    if held:
        rep.check(HELD, False, held)
        (ROOT / f"drape/gpu/_up/{name}.zip").unlink(missing_ok=True)
        return None
    job = ROOT / f"drape/gpu/jobs/{name}.npz"
    late = gate_stamp.old(job) or creased.old(job, ROOT / f"products/{name}/worn.json", kind)
    if late:
        rep.check("the file for the GPU host made", False, late)
        return None
    return bundle(name, body)


def file_hash(p):
    import hashlib
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


SECOND = "the result is of this garment's mesh"      # the second half's first check


def first_half(checks):
    """the checks up to the GPU job: a second --result replaces all of the first one's checks. (They were marked by place in a list that was the
    report's own and grew with it, so none was marked: a failure since mended stayed in the report, 2026-12-12.)"""
    names = [c["name"] for c in checks]; return list(checks[:names.index(SECOND)] if SECOND in names else checks)


def kind_of(report):
    """tee or knit; reports from before 2026-12-23 name only the fabric, one for each kind then"""
    return report.get("kind") or {"WOOL-MILANO": "knit", "SED-1044": "tee"}[report["fabric"]]


def finish(d, A):
    """the second half: the worn cloth from the GPU host -> texture, gate, viewer, and the status gates.py gives it"""
    old = json.loads((d / "report.json").read_text(encoding="utf-8")); name = d.name; out = f"drape/out_{name}"; q = shlex.quote
    if "mesh" not in old:
        sys.exit("the first half (pattern, job) has not been run for this garment")
    half = first_half(old["checks"])
    inv = json.loads((ROOT / "inventory.json").read_text(encoding="utf-8")).get(name, {}); rep = Report(d)
    rep.entry = {k: inv[k] for k in ("title", "url", "size", "body") if k in inv}; rep.r.update({k: old[k] for k in ("chart", "label", "fabric", "kind", "body", "mesh") if k in old}); rep.r["checks"] = half
    if not all(c["ok"] for c in half):
        rep.r["status"] = "review"
    shown = f"{old['body']}{END_POSE}/fitted.npz"; dir_r = q(d.relative_to(ROOT).as_posix())
    try:
        steps(rep, name, out, shown, dir_r, A.result, old)
        if (b := broken(rep.r["checks"], rep.quality)) and b[0] == "cloth":
            pack_again(rep, name, old["body"], kind_of(old))
    finally:
        rep.save()
    print("status:", rep.r["status"])
    if rep.r["status"] == "ok":
        pair.compare(name)


def steps(rep, name, out, shown, dir_r, result, old):
    q = shlex.quote; d = rep.p.parent
    for p in [ROOT / f"viewer/{name}.html", ROOT / out / "draped.npz", *(ROOT / out / "flat").glob("tex*")]:      # an older build's files must not pass for this one's
        p.unlink(missing_ok=True)
    if not rep.check(SECOND, file_hash(ROOT / out / "box_mesh.npz") == old["mesh"], out + "/box_mesh.npz unchanged since the job was packed"):
        return
    late = creased.old(ROOT / f"drape/gpu/jobs/{name}.npz", d / "worn.json", kind_of(old))
    if not rep.check(TOLD, not late, late):
        return
    rc, log = sh(f"export PYTHONPATH='.pylib;drape'; python -W ignore drape/gpu/import_result.py {q(pathlib.Path(result).resolve().as_posix())} {out}/box_mesh.npz {out} {old['fabric']} {shown} drape/gpu/jobs/{name}.npz", d / "result.log")
    if not rep.check("worn cloth taken over", rc == 0, log.strip()[-300:]):
        return
    rc2, log2 = sh(f"export PYTHONPATH='.pylib;drape'; mkdir -p {out}/flat; python drape/flat_texture.py {out}/draped.npz drape/{name}.json {dir_r} {out}/flat/tex", d / "texture.log")
    if not rep.check("texture made", rc2 == 0, log2.strip().splitlines()[-1] if log2.strip() else ""):
        return
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1); gate = pool.submit(sh, f"export PYTHONPATH='.pylib;drape'; python gates.py quality {name} {shown}", d / "gate.log")      # neither the gate nor the viewer needs the other
    rc3, log3 = sh(f"export PYTHONPATH='.pylib;drape'; SEAM_RELAX=0 SMOOTH=1 EDGE_MM={EDGE_MM[old['fabric']]} python drape/export_viewer.py viewer/{name}.html {shown} "
                   + q(f"{out}/draped.npz:{old['label']}:tex={out}/flat/tex.png;{out}/flat/tex_uv.npz"), d / "viewer.log")
    rcg, logg = gate.result()
    rep.quality = json.loads(f.read_text(encoding="utf-8"))["checks"] if (f := ROOT / f"evidence/quality_{name}.json").exists() else {}
    rep.check(GATE, rcg == 0,
              "; ".join(l.strip()[:60] for l in logg.splitlines() if "FAIL" in l) or "all checks pass")
    if rc3 == 0:
        rc4, log4 = sh(f"export PYTHONPATH='.pylib;drape'; python drape/exposure.py viewer/{name}.html", d / "exposure.log")
        if not rep.check(LIT, rc4 == 0, log4.strip().splitlines()[-1] if log4.strip() else ""):
            return
    if not rep.check("3D viewer written", rc3 == 0 and sh(f"python gates.py page {name}", d / "page.log")[0] == 0, f"viewer/{name}.html"):
        return
    rep.entry.update(viewer=f"viewer/{name}.html", draped=f"{out}/draped.npz")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc()
        d_ = (ROOT / sys.argv[1]).resolve()
        if (d_ / "report.json").exists():       # a crash is never left looking like a finished build
            r_ = json.loads((d_ / "report.json").read_text(encoding="utf-8")); r_["status"] = "error"
            r_["error"] = traceback.format_exc()[-800:]; (d_ / "report.json").write_text(json.dumps(r_, ensure_ascii=False, indent=1), encoding="utf-8")
            inv = ROOT / "inventory.json"
            if inv.exists():
                I = json.loads(inv.read_text(encoding="utf-8"))
                if d_.name in I:
                    I[d_.name]["status"] = "error"; I[d_.name].pop("viewer", None)
                    inv.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.exit(1)
