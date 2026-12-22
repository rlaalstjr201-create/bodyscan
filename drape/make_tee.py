"""T-shirt sewing pattern from GarmentCode's Shirt, shaped by our body + a shop size chart.
Body params are the BODY's, except shoulder_w = the chart's shoulder (a dropped shoulder moves the seam down the arm).
Chest, length and sleeve length are matched to the chart by rescaling the design parameters (2 passes).
Usage: python drape/make_tee.py <run_dir|std> <chart.json> <size> <out_name>   (std: body-independent garment)
"""
import sys, os, json, types, copy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
GC = os.path.join(ROOT, "third_party", "GarmentCode-main")
sys.path[:0] = [GC, os.path.join(ROOT, ".pylib_gc"), ROOT, HERE]
sys.modules.setdefault("cairosvg", types.ModuleType("cairosvg"))
import yaml
import garment_fit as GF
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.bodice import Shirt
from prep_panels_lib import panel_outline, sample_edge

run, chart, size, out = sys.argv[1:5]
C = json.load(open(chart, encoding="utf-8"))["sizes"][size]
cm = lambda m: float(m) * 100

body = BodyParameters(os.path.join(GC, "assets", "bodies", "mean_female.yaml"))
mf = dict(body.params)
STD = run == "std"      # garment made on GarmentCode's mean body: the pattern depends on the chart only, not on who wears it
if STD:
    P = dict(mf) | {"shoulder_w": C["어깨너비"]}
else:
    d = np.load(os.path.join(run, "fitted.npz"))
    B = GF.body_dims(d["V"], d["F"], d["lab"])
    H = cm(B["height"]); sc = H / mf["height"]
    L = np.load(os.path.join(ROOT, "model", "landmarks_fit.npz")); Lv = {str(n): d["V"][i] for n, i in zip(L["names"], L["ids"])}
    arm = Lv["wrist_L"] - Lv["acromion_L"]
    arm_angle = float(np.degrees(np.arccos(-arm[2] / np.linalg.norm(arm))))
    P = {"height": H, "bust": cm(B["bust"]), "waist": cm(B["waist"]), "hips": cm(B["hip"]),
         "back_width": mf["back_width"] * cm(B["bust"]) / mf["bust"], "shoulder_w": C["어깨너비"],
         "head_l": mf["head_l"] * sc, "arm_length": cm(B["arm"]), "arm_pose_angle": arm_angle,
         "neck_w": mf["neck_w"] * sc, "armscye_depth": mf["armscye_depth"] * sc}
    P["waist_line"] = H - P["head_l"] - cm(B["waist_z"])
P["armscye_depth"] += float(os.environ.get("ARMHOLE_ADD", 5))   # deeper armhole (drop-shoulder tees list 암홀)
# GarmentCode cuts the back as wide as the body's back and the front as the rest, as for a fitted bodice. A tee laid flat
# has its side seam in the middle: the back came out 53 cm and the front 59 on m7870287, against one width in its photos,
# and the back print looked too big (blind judges, 2026-12-20)
P["back_width"] = P["bust"] / 2
for k, v in P.items():
    body.params[k] = v
body.eval_dependencies()

des = yaml.safe_load(open(os.path.join(GC, "assets", "design_params", "t-shirt.yaml")))["design"]
des["sleeve"]["sleeve_angle"]["v"] = 10
des["shirt"]["width"]["v"] = 2 * C["가슴단면"] / P["bust"]   # garment chest / body bust
# crew neck (a logo tee): opening just wider than the neck, ~8 cm deep at the front, ~2 cm at the back
NECK = dict(width=float(os.environ.get("NECK_W", 0.05)), fc_depth=float(os.environ.get("NECK_F", 0.05)),
            bc_depth=float(os.environ.get("NECK_B", -0.18)))   # -0.18 -> back neck about 2 cm below the shoulder-neck point (0.08 gave 8 cm)
NK = json.load(open(chart, encoding="utf-8")).get("neck", {})          # the chart's neck shape (e.g. a V-neck), else a crew neck
if NK.get("shape"):
    des["collar"]["f_collar"]["v"] = NK["shape"]
if "front_depth_cm" in NK:     # GarmentCode's depth is a fraction of the bust line (shoulder to bust), its width a fraction
    NECK["fc_depth"] = NK["front_depth_cm"] / body["_bust_line"]          # between the neck's width and the shoulder's


def build():
    # the width fraction runs from neck_w to GarmentCode's max_w = _base_sleeve_balance - 2 = shoulder_w - 4
    # (bodice.py); recomputed here because the loop below may narrow the shoulder
    if "width_cm" in NK:
        if NK["width_cm"] >= body["neck_w"]:
            NECK["width"] = float(min((NK["width_cm"] - body["neck_w"]) / (P["shoulder_w"] - 4 - body["neck_w"]), 1))
        else:                   # narrower than the body's neck: GarmentCode takes v in [-1, 0] as lerp(0, neck_w, 1 + v)
            NECK["width"] = float(max(NK["width_cm"] / body["neck_w"] - 1, -1))
    for k, v in NECK.items():
        des["collar"][k]["v"] = v
    g = Shirt(body, des)
    return g.assembly().pattern


# GarmentCode's Shirt cannot make a shoulder as wide as the chest panel (a boxy drop-shoulder knit: shoulder 53, chest
# 52 flat) and fails with a zero-length edge. Narrow the shoulder 0.5 cm at a time until it builds, and say so.
while True:
    try:
        build(); break
    except AssertionError:
        if P["shoulder_w"] < C["어깨너비"] - 6:
            raise
        P["shoulder_w"] -= 0.5; body.params["shoulder_w"] = P["shoulder_w"]; body.eval_dependencies()
if P["shoulder_w"] < C["어깨너비"]:
    print(f"WARNING shoulder {C['어깨너비']} cm does not build (wider than the chest panel): made {P['shoulder_w']} cm")


def measure(pat):
    """Flat measurements as a shop takes them (cm)."""
    ol = {n: panel_outline(p) for n, p in pat["panels"].items()}
    out = {}
    tor = [n for n in pat["panels"] if "sleeve" not in n and "collar" not in n.lower()]
    # chest: total torso panel width just under the armhole (2 x 단면)
    widths, lengths, hems = 0, [], 0
    for n in tor:
        X = np.concatenate(ol[n]); y0, y1 = X[:, 1].min(), X[:, 1].max()
        lengths.append(y1 - y0)
        ya = y1 - (P["armscye_depth"] + 4)
        row = X[np.abs(X[:, 1] - ya) < 1.5, 0]
        widths += np.ptp(row) if len(row) else 0
        rowh = X[X[:, 1] < y0 + 1.0, 0]; hems += np.ptp(rowh)
    out["chest"] = widths; out["length"] = max(lengths); out["hem"] = hems
    sl = [n for n in pat["panels"] if "sleeve" in n]
    if sl:
        X = np.concatenate(ol[sl[0]]); out["sleeve"] = float(np.ptp(X @ np.array([1.0, 0.0]))) if False else None
    # neck opening (flat) and armhole: straight line from the shoulder point to the underarm, as shops measure 암홀
    for n in tor:
        if n.startswith("right_ftorso"):
            p = pat["panels"][n]; V = np.array(p["vertices"])
            top = V[V[:, 1] > V[:, 1].max() - 8]
            out["neck_half_w"] = float(np.abs(top[:, 0]).min()) if len(top) else None
            out["front_neck_drop"] = float(V[:, 1].max() - V[np.abs(V[:, 0]) < 0.5, 1].max())
            sh = V[np.argmin(V[:, 0])] if V[:, 0].min() < 0 else V[np.argmax(V[:, 0])]
            out["verts"] = np.round(V, 1).tolist()
    return out


pat = build()
m0 = measure(pat)
if "front_depth_cm" in NK:     # GarmentCode adds the shoulder's slope to the depth: scale to the chart's depth (as built)
    for _ in range(3):
        if abs(m0["front_neck_drop"] - NK["front_depth_cm"]) < 0.5:
            break
        des["collar"]["fc_depth"]["v"] = NECK["fc_depth"] = NECK["fc_depth"] * NK["front_depth_cm"] / m0["front_neck_drop"]
        pat = build(); m0 = measure(pat)
    print(f"neck front depth {m0['front_neck_drop']:.1f} cm (chart {NK['front_depth_cm']}), half width {m0['neck_half_w']:.1f}")
des["shirt"]["length"]["v"] *= C["총장"] / m0["length"]          # torso panel height = 총장 (HPS to hem)
des["sleeve"]["length"]["v"] = C["소매길이"] / P["arm_length"]
# sleeve: over-arm seam = 소매길이; opening (flat) = SLEEVE_OPEN cm (not on the chart: read off the product photo)
SLEEVE_OPEN = float(os.environ.get("SLEEVE_OPEN", 19.5))
# GarmentCode's build takes seconds (it optimises the sleeve cap curve), so every loop stops as soon as it is within TOL
TOL = 0.2
for _ in range(3):
    pat = build(); sv = np.array(pat["panels"]["right_sleeve_f"]["vertices"]); fresh = True
    over = sv[:, 0].max() - sv[:, 0].min(); opening = np.ptp(sv[np.abs(sv[:, 0]) < 0.5, 1])
    ew = des["sleeve"]["end_width"]["v"]; ew2 = min(1.0, ew * SLEEVE_OPEN / opening)
    if abs(over - C["소매길이"]) < TOL and (abs(opening - SLEEVE_OPEN) < TOL or ew2 == ew):
        break
    des["sleeve"]["length"]["v"] *= C["소매길이"] / over; des["sleeve"]["end_width"]["v"] = ew2; fresh = False
if STD:          # hem width from the chart (flare) where it gives one, and the length again: one step of it came out 70.5 cm for 74 (m7870287)
    for _ in range(3):
        if not fresh:
            pat = build(); fresh = True
        m1 = measure(pat)
        hem = 2 * C["밑단단면"] if "밑단단면" in C else m1["hem"]
        if abs(m1["hem"] - hem) < TOL and abs(m1["length"] - C["총장"]) < TOL:
            break
        des["shirt"]["flare"]["v"] *= hem / m1["hem"]
        des["shirt"]["length"]["v"] *= C["총장"] / m1["length"]; fresh = False
if not fresh:
    pat = build()
sv = np.array(pat["panels"]["right_sleeve_f"]["vertices"])
print("sleeve over-arm", round(float(np.ptp(sv[:, 0])), 1), "opening", round(float(np.ptp(sv[np.abs(sv[:, 0]) < 0.5, 1])), 1),
      "vertices", np.round(sv, 1).tolist())
# Sleeve cap: how much shorter the sleeve is under the arm than over it. Without one (a rectangle, until 2026-12-12) an arm
# hanging down has a hand's width of cloth too much in the arm pit: it crumpled there into a lump that looked melted (user).
# A drop shoulder in knitted cloth has a cap of 5-9 cm on an armhole 25-28 cm deep (musearkstudio.com, a garment factory's
# table of drop-shoulder against set-in sleeves, read 2026-12-12): the middle of both is taken, not what looks best.
# Only where the photo does not show the sleeve: else width and cap are the photo's (소매폭, 소매산: armhole_seam.py).
CAP_SHARE = 7.0 / 26.5
# A tee's short sleeve is another: 0.50, 0.52 and 0.58 on the three whose photos show it (short_sleeve.py, 2026-12-23). Cut with
# the share above, 25 cm wide for 21 to 22, it left a flap of cloth behind the hanging arm on every one of them
SHORT_SHARE, SHORT_CM = 0.53, 35      # short_sleeve.LONGEST
# The under-arm seam is no shorter than this share of the sleeve: 0.35 to 0.46 on the same three. A sleeve 13 cm long would
# else be cut to its cuff
SEAM_SHARE = 0.35


def cap_share(C, ah):
    """the usual cap over the arm hole's length ah, where the photo shows none"""
    if C["소매길이"] > SHORT_CM:
        return CAP_SHARE
    return min(SHORT_SHARE, (1 - SEAM_SHARE) * C["소매길이"] / ah)


def cut_cap(Vs, end, und, ah, width=None, share=CAP_SHARE):
    """the sleeve's armhole edge from the over-arm fold to the under-arm corner: as long as the body's armhole (ah), the corner
    `share` of it nearer the cuff, or where the sleeve is `width` wide"""
    assert width is None or width < ah, f"a sleeve {width} cm wide does not fit an armhole of {ah:.1f}"
    cap = share * ah if width is None else np.sqrt(ah ** 2 - width ** 2)
    Vs[und] = [Vs[end, 0] - np.sign(Vs[end, 0]) * cap, -np.sqrt(ah ** 2 - cap ** 2)]


def sleeve_edge(C, ah):
    """how long the sleeve's edge at the arm hole is cut: as the photo's width and cap take, where it shows them; the body's
    arm hole is moved to that later (raise_armhole). Cut to GarmentCode's own (ah, 23.5 cm for the knit), a sleeve
    wider than that could not be made at all (code review, 2026-12-16)"""
    return float(np.hypot(C["소매폭"], C["소매산"])) if "소매산" in C else ah


def join_armhole(pat):
    """an armhole that GarmentCode cut in two made one again. Where the front and back armhole differ in length (a 2XL: shoulder 52.5, chest 60.5) it sews the
    last millimetres of the longer one to the other half of the sleeve: a seam no tee has, and the program stopped for want of an armhole (code review, 2026-12-13)"""
    P_ = pat["panels"]; drop = set(); whole = {}
    for n, pn in P_.items():
        es = sorted({x["edge"] for st in pat["stitches"] if len({("sleeve" in y["panel"]) for y in st[:2]}) == 2 for x in st[:2] if x["panel"] == n})
        if len(es) < 2:
            continue
        V = np.array(pn["vertices"], float); E = pn["edges"]; m = set(E[es[0]]["endpoints"]) & set(E[es[1]]["endpoints"]); assert len(es) == 2 and len(m) == 1, f"{n}: the armhole is in {len(es)} pieces that do not meet"; m = m.pop()
        long_, short = sorted(es, key=lambda k: -np.linalg.norm(np.subtract(*V[E[k]["endpoints"]]))); far = next(k for k in E[short]["endpoints"] if k != m); E[long_]["endpoints"] = [far if k == m else k for k in E[long_]["endpoints"]]; drop.add((n, short)); whole[n] = [k for k in range(len(E)) if k != short]
        pn["vertices"] = np.delete(V, m, 0).tolist(); pn["edges"] = [E[k] for k in whole[n]]
        for e in pn["edges"]:
            e["endpoints"] = [k - (k > m) for k in e["endpoints"]]
    gone = [st for st in pat["stitches"] if any((x["panel"], x["edge"]) in drop for x in st[:2])]; assert all((x["panel"], x["edge"]) in drop for st in gone for x in st[:2]), "a short piece of the armhole is sewn to a long one"
    pat["stitches"] = [st for st in pat["stitches"] if st not in gone]
    for st in pat["stitches"]:
        for x in st[:2]:
            if x["panel"] in whole:
                x["edge"] = whole[x["panel"]].index(x["edge"])
            if "torso" in x["panel"] and "sleeve" in st[1 - st.index(x)]["panel"]:
                P_[x["panel"]]["edges"][x["edge"]]["label"] = x["panel"].split("_")[0] + "_armhole"
    return len(drop) // 2


if STD:
    k_ = join_armhole(pat)
    if k_:
        print(f"{k_} armhole(s) that GarmentCode had cut in two joined")
if STD and "암홀" in C and os.environ.get("TEE_SLEEVE", "1") == "1":   # TEE_SLEEVE=0 keeps GarmentCode's curved shirt sleeve
    # A drop-shoulder tee's sleeve: straight armhole edge, as long as the chart's 암홀, with a low cap. GarmentCode's shirt sleeve has a slanted, curved cap and a short under-arm seam (17 cm against
    # 25.8 on top): cut for a raised arm, so with the arm down the cuff tips outward and the sleeve stands off the arm.
    for n, pn in pat["panels"].items():
        if "sleeve" not in n:
            continue
        Vs = np.array(pn["vertices"], float); far = np.abs(Vs[:, 0]) > 1
        end = int(np.nonzero(far & (np.abs(Vs[:, 1]) < 1))[0][0]); und = int(np.nonzero(far & (Vs[:, 1] < -1))[0][0])
        cuff = int(np.nonzero(~far & (Vs[:, 1] < -1))[0][0])
        # lengths straight from the chart (GarmentCode's sleeve length stops at 1.15 x arm; a sweatshirt's is longer)
        Vs[end, 0] = np.sign(Vs[end, 0]) * C["소매길이"]
        cut_cap(Vs, end, und, sleeve_edge(C, C["암홀"]), C.get("소매폭"), cap_share(C, C["암홀"])); Vs[cuff, 1] = -SLEEVE_OPEN
        pn["vertices"] = Vs.tolist()
        for e in pn["edges"]:
            e.pop("curvature", None)
def crew_depth(pat, depth):
    """the front neckline of a crew neck as deep as the chart's: GarmentCode's curve came out 9.4 cm deep for 7.0 and the neck rib's
    front fell off the pattern. The same kind of curve, a circle level at the centre, through the neck's corner"""
    for n, pn in pat["panels"].items():
        for e in pn["edges"] if n.endswith("ftorso") else []:
            if (e.get("curvature") or {}).get("type") == "circle" and "collar" in (e.get("label") or ""):
                V = np.array(pn["vertices"], float); i = min(e["endpoints"], key=lambda k: abs(V[k, 0])); j = next(k for k in e["endpoints"] if k != i)
                assert abs(V[i, 0]) < 1e-6, "the neckline does not end at the centre"; w = abs(V[j, 0]); V[i, 1] = V[j, 1] - depth; pn["vertices"] = V.tolist(); e["curvature"]["params"][0] = (w ** 2 + depth ** 2) / (2 * depth)


def back_neck_depth(pat, depth):
    """the back neckline's middle `depth` cm below the neck's corner, as the back photo shows it (back_neck.py). GarmentCode's came out
    3.15 cm for the photo's 2.35 and the back's print sat 1.3 cm nearer the neck than on the garment (blind judges, 2026-12-16)"""
    for n, pn in pat["panels"].items():
        for e in pn["edges"] if n.endswith("btorso") else []:
            if "collar" in (e.get("label") or ""):
                V = np.array(pn["vertices"], float)
                i = min(e["endpoints"], key=lambda k: abs(V[k, 0]))
                j = next(k for k in e["endpoints"] if k != i)
                assert abs(V[i, 0]) < 1e-6, "the back neckline does not end at the centre"
                V[i, 1] = V[j, 1] - depth
                pn["vertices"] = V.tolist()


def bow_neck(pat, b):
    """the sides of a V neckline bowed out by b cm at their middle, as the photo shows them (product_build.neck_bow). Cut straight, they met the back
    neckline at the shoulder in a corner and all the bend lay in the back (blind judges, 2026-12-12)"""
    for n, pn in pat["panels"].items():
        for e in pn["edges"] if n.endswith("ftorso") else []:
            if "collar" in (e.get("label") or ""):
                V = np.array(pn["vertices"], float); p, q = (V[k] for k in e["endpoints"]); d = q - p; L = np.linalg.norm(d); h = 4 * b / (3 * L) * np.sign(-d[1] * (p[0] + q[0])); e["curvature"] = {"type": "cubic", "params": [[1 / 3, float(h)], [2 / 3, float(h)]]}


def smooth_neck(pat):
    """the back neckline turned at the neck's corner so that front and back neckline run on in one line over the shoulder seam (their angles with it make
    180 degrees). The knit's made 228: the corner stood up in a peak on both shoulders (blind judges, 2026-12-12). Depth and width stay."""
    P_ = pat["panels"]; unit = lambda v: v / np.linalg.norm(v)
    def at(n):      # the corner, the way down the shoulder, the neckline's way from the corner, the neckline edge, its centre end
        V = np.array(P_[n]["vertices"], float); e = next(e for e in P_[n]["edges"] if "collar" in (e.get("label") or "")); i = min(e["endpoints"], key=lambda k: abs(V[k, 0])); j = next(k for k in e["endpoints"] if k != i)
        o = next(x for x in P_[n]["edges"] if j in x["endpoints"] and x is not e); far = V[next(k for k in o["endpoints"] if k != j)]; q = sample_edge(V, e, 400); q = q if np.allclose(q[0], V[j]) else q[::-1]; return V, e, i, j, unit(far - V[j]), unit(q[2] - q[0])
    for n in [n for n in P_ if n.endswith("btorso")]:
        _, _, _, _, sh, d = at(n.replace("btorso", "ftorso")); front = np.arccos(np.clip(sh @ d, -1, 1)); V, e, i, j, sh, _ = at(n); turn = np.pi - front; c, s = np.cos(turn), np.sin(turn)
        d = min((np.array([c * sh[0] - k * s * sh[1], k * s * sh[0] + c * sh[1]]) for k in (1, -1)), key=lambda v: v[1]); w, h = abs(V[j, 0] - V[i, 0]), V[j, 1] - V[i, 1]      # the way that goes down, into the neck hole's back
        c1 = V[i] + [np.sign(V[j, 0]) * 0.6 * w, 0]; c2 = V[j] + d * min(0.9 * h / max(-d[1], 1e-6), 0.5 * w); a, b = V[e["endpoints"][0]], V[e["endpoints"][1]]; ab = b - a; nr = np.array([-ab[1], ab[0]]); rel = lambda p: [float((p - a) @ ab / (ab @ ab)), float((p - a) @ nr / (ab @ ab))]
        e["curvature"] = {"type": "cubic", "params": [rel(c1), rel(c2)] if e["endpoints"][0] == i else [rel(c2), rel(c1)]}


def true_armhole(pat, width=None):
    """armhole and sleeve cap trued, as a pattern cutter does it: where pieces meet, their corners make 180 degrees in pairs. The armhole leaves the shoulder seam at a right
    angle and runs out to the side seam at a right angle, the cap does the same from the over-arm fold to the under-arm seam; cap and armhole are one length (the sleeve
    is made as wide as that takes, its cap stays as high; with `width` the sleeve is that wide and the cap as high as it takes). Cut straight, the four corners under the arm made 512 degrees: half as much cloth again as lies flat, and it
    was pinched there into a lump on every garment; 384 at the shoulder's end gave it a step (blind judges, 2026-12-13)"""
    unit = lambda v: v / np.linalg.norm(v); P_ = pat["panels"]; size = lambda V, e: np.linalg.norm(np.diff(sample_edge(V, e, 600), axis=0), axis=1).sum(); long_ = []
    def curve(V, e, i, ti, tj, hi, hj):      # the edge e from its corner i: leaves along ti, arrives from the way tj points, with handles hi, hj
        j = next(k for k in e["endpoints"] if k != i); c = {i: V[i] + hi * ti, j: V[j] + hj * tj}; a, b = (V[k] for k in e["endpoints"]); ab = b - a; nr = np.array([-ab[1], ab[0]]); e["curvature"] = {"type": "cubic", "params": [[float((c[k] - V[e["endpoints"][0]]) @ q / (ab @ ab)) for q in (ab, nr)] for k in e["endpoints"]]}
    def square(V, e, i, inward):      # from corner i at a right angle to the panel's other edge there, towards `inward`
        o = next(x for x in edges if i in x["endpoints"] and x is not e); d = unit(V[next(k for k in o["endpoints"] if k != i)] - V[i]); n = np.array([-d[1], d[0]]); return n * np.sign(n @ (inward - V[i]))
    for n, pn in P_.items():
        if n.endswith("torso"):
            V, edges = np.array(pn["vertices"], float), pn["edges"]; e = next(e for e in edges if "armhole" in (e.get("label") or "")); up, un = sorted(e["endpoints"], key=lambda k: -V[k, 1]); h = V[up, 1] - V[un, 1]; mid = V.mean(0); curve(V, e, up, square(V, e, up, V[un]), square(V, e, un, np.array([0, V[un, 1]])), h / 3, h / 4); long_.append(size(V, e))
    want = float(np.mean(long_))
    for n, pn in P_.items():
        if "sleeve" in n:
            V, edges = np.array(pn["vertices"], float), pn["edges"]; far = np.abs(V[:, 0]) > 1; top, un = int(np.nonzero(far & (np.abs(V[:, 1]) < 1))[0][0]), int(np.nonzero(far & (V[:, 1] < -1))[0][0]); e = next(e for e in edges if set(e["endpoints"]) == {top, un}); lo, hi = 0.6 * want, want
            if width is not None:
                V[un, 1] = -width
                side = np.sign(V[top, 0])
                low, high = 0.0, min(want, abs(V[top, 0]) - 1)      # the cap's height: it ends before the cuff
                for _ in range(40):
                    V[un, 0] = V[top, 0] - side * (low + high) / 2
                    curve(V, e, top, np.array([0.0, -1.0]), square(V, e, un, V[top]), width / 3, width / 4)
                    low, high = (low, (low + high) / 2) if size(V, e) > want else ((low + high) / 2, high)
                pn["vertices"] = V.tolist()
                continue
            for _ in range(40):
                V[un, 1] = -(lo + hi) / 2; curve(V, e, top, np.array([0.0, -1.0]), square(V, e, un, V[top]), -V[un, 1] / 3, -V[un, 1] / 4); lo, hi = (lo, -V[un, 1]) if size(V, e) > want else (-V[un, 1], hi)
            pn["vertices"] = V.tolist()
    return want


def raise_armhole(pat, width, cap):
    """the body's under-arm corners moved up or down the side seams, front and back alike, until the arm hole is as long as
    a sleeve `width` wide with a cap `cap` high takes (true_armhole). GarmentCode's arm hole is only a default: the knit
    m7779210's was 25.5 cm where its photo gives about 21, and its sleeve got a cap three times too high for it
    (2026-12-16). Returns the move, cm"""
    ends = {}
    for n, pn in pat["panels"].items():
        if n.endswith("torso"):
            e = next(e for e in pn["edges"] if "armhole" in (e.get("label") or ""))
            ends[n] = min(e["endpoints"], key=lambda k: pn["vertices"][k][1])
    def moved(up):
        new = copy.deepcopy(pat)
        for n, k in ends.items():
            new["panels"][n]["vertices"][k][1] += up
        return new
    def height(up):
        new = moved(up)
        true_armhole(new, width)
        V = np.array(new["panels"][next(n for n in new["panels"] if "sleeve" in n)]["vertices"], float)
        far = np.abs(V[np.abs(V[:, 0]) > 1, 0])
        return float(np.ptp(far))
    low, high = -8.0, 12.0
    assert height(high) < cap < height(low), f"no arm hole gives a sleeve {width} cm wide a cap of {cap} cm"
    for _ in range(24):
        mid = (low + high) / 2
        low, high = (mid, high) if height(mid) > cap else (low, mid)
    pat["panels"] = moved(low)["panels"]
    return low


if NK.get("shape") == "CircleNeckHalf" and "front_depth_cm" in NK:
    crew_depth(pat, NK["front_depth_cm"]); print(f"neck front depth made the chart's {NK['front_depth_cm']} cm")
if NK.get("shape") == "VNeckHalf" and NK.get("bow_cm"):
    bow_neck(pat, NK["bow_cm"]); print(f"V neckline bowed out by the photo's {NK['bow_cm']} cm")
if NK.get("back_depth_cm"):
    back_neck_depth(pat, NK["back_depth_cm"]); print(f"neck back depth made the photo's {NK['back_depth_cm']} cm")
smooth_neck(pat)
SLEEVE_CUT = STD and "암홀" in C and os.environ.get("TEE_SLEEVE", "1") == "1"
if P["shoulder_w"] < C["어깨너비"] and not SLEEVE_CUT:
    print(f"WARNING shoulder points not moved: GarmentCode's sleeve cap was fitted to the {P['shoulder_w']} cm armhole")
if P["shoulder_w"] < C["어깨너비"] and SLEEVE_CUT:
    # built narrower (above): now move each torso panel's shoulder point out along its shoulder line to half the chart's
    # shoulder, as a boxy knit is cut. The shoulder point is the panel's widest corner in its top 12 cm (the neck point
    # is the highest). The armhole edge gets a little shorter; the sleeve is cut from the chart and does not move.
    for n, pn in pat["panels"].items():
        if "torso" not in n:
            continue
        Vt = np.array(pn["vertices"], float); top = Vt[:, 1] > Vt[:, 1].max() - 12
        cand = np.nonzero(top)[0]; sp = cand[np.argmax(np.abs(Vt[cand, 0]))]
        hp = cand[np.argmax(Vt[cand, 1])]                  # the shoulder-neck point: the highest corner
        d = Vt[sp] - Vt[hp]; x_new = np.sign(Vt[sp, 0]) * C["어깨너비"] / 2
        Vt[sp] = Vt[hp] + d * (x_new - Vt[hp, 0]) / d[0]
        pn["vertices"] = Vt.tolist()
    print(f"shoulder points moved out to the chart's {C['어깨너비']} cm")
AS_ = os.environ.get("ARMHOLE_STRAIGHT", "0")   # 1: straight and as long as 암홀 (raises the underarm: tore the sleeve
# seams open, 8 cm, 2026-12-11). keep: straight, underarm where it is (the curve bulged out at the moved shoulder point
# and the corner stood off as a flap); give the chart's 암홀 the straight length so the sleeve matches.
# keep runs for tees too (2026-12-12): a tee kept GarmentCode's curved armhole (27.1 cm) against the sleeve's 24 and the
# seam gathered the 3 cm into a fold under the arm, at the back (user, DIMITRI BLACK tee).
chords = []
if SLEEVE_CUT and (AS_ == "keep" or (AS_ == "1" and P["shoulder_w"] < C["어깨너비"])):
    # the sleeve's armhole edge is the chart's 암홀, straight; the torso's comes from GarmentCode's body-based curve.
    # Where they differ by over 1.5 cm (the knit: 26.2 against 22) the seam gathers the torso's extra into folds under
    # the arm. There make the torso's armhole straight and as long as the chart's, moving the underarm point up the
    # side seam. Tees come here with ARMHOLE_STRAIGHT=keep too.
    def arc_len(V, e):
        a_, b_ = V[e["endpoints"][0]], V[e["endpoints"][1]]; c = e.get("curvature")
        if not c or c.get("type") != "cubic":
            return float(np.linalg.norm(b_ - a_))
        d = b_ - a_; nrm = np.array([-d[1], d[0]]); P1, P2 = (a_ + k[0] * d + k[1] * nrm for k in c["params"])
        u = np.linspace(0, 1, 200)[:, None]; B = (1 - u) ** 3 * a_ + 3 * u * (1 - u) ** 2 * P1 + 3 * u ** 2 * (1 - u) * P2 + u ** 3 * b_
        return float(np.linalg.norm(np.diff(B, axis=0), axis=1).sum())
    for n, pn in pat["panels"].items():
        if "torso" not in n:
            continue
        Vt = np.array(pn["vertices"], float)
        for e in pn["edges"]:
            c = e.get("curvature")
            if not c or c.get("type") != "cubic":
                continue
            i0, i1 = e["endpoints"]; sp, ua = (i0, i1) if Vt[i0, 1] > Vt[i1, 1] else (i1, i0)   # shoulder, underarm
            if sp != np.argmax(np.abs(Vt[:, 0]) * (Vt[:, 1] > Vt[:, 1].max() - 12)):   # the armhole starts at the
                continue                                                               # shoulder point
            L = arc_len(Vt, e)
            if AS_ == "keep":
                ch = float(np.linalg.norm(Vt[ua] - Vt[sp])); e.pop("curvature"); chords.append(ch)
                print(f"{n}: armhole {L:.1f} cm curve made straight {ch:.1f} cm")
                if abs(ch - C["암홀"]) > 0.5:      # the sleeve was cut to the chart's 암홀: the seam would gather
                    print(f"WARNING {n}: straight armhole {ch:.1f} cm but the sleeve's is the chart's {C['암홀']} cm: set 암홀 to {ch:.1f}")
                continue
            if abs(L - C["암홀"]) <= 1.5 or abs(Vt[ua, 0] - Vt[sp, 0]) >= C["암홀"]:
                continue
            Vt[ua, 1] = Vt[sp, 1] - np.sqrt(C["암홀"] ** 2 - (Vt[ua, 0] - Vt[sp, 0]) ** 2); e.pop("curvature")
            print(f"{n}: armhole {L:.1f} cm made straight {C['암홀']} cm (underarm point up to {Vt[ua, 1]:.1f})")
        pn["vertices"] = Vt.tolist()
if chords and abs(np.mean(chords) - C["암홀"]) <= 1.5:
    # the sleeve's armhole edge as long as the torso's straight one, so the seam neither gathers nor stretches (the
    # chart's 암홀 is a flat-lay reading, good to about a centimetre)
    ch = float(np.mean(chords))
    for n, pn in pat["panels"].items():
        if "sleeve" in n:
            Vs = np.array(pn["vertices"], float); far = np.abs(Vs[:, 0]) > 1
            und = int(np.nonzero(far & (Vs[:, 1] < -1))[0][0]); cut_cap(Vs, int(np.nonzero(far & (np.abs(Vs[:, 1]) < 1))[0][0]), und, sleeve_edge(C, ch), C.get("소매폭"), cap_share(C, ch)); pn["vertices"] = Vs.tolist()
    print(f"sleeve armhole edge {C['암홀']} -> {ch:.1f} cm (the torso's straight armhole)")
def as_cut(pat):
    """the sizes a shop would measure on the pattern as it leaves here, cm: shoulder, tip to tip; chest, the body laid flat at its widest under the arm; hem; length"""
    tors = {n: np.concatenate(panel_outline(p)) for n, p in pat["panels"].items() if "torso" in n}; V = {n: np.array(pat["panels"][n]["vertices"], float) for n in tors}; y0 = min(x[:, 1].min() for x in tors.values())
    arm = [min((V[n][i] for i in e["endpoints"]), key=lambda v: v[1]) for n in tors for e in pat["panels"][n]["edges"] if "armhole" in (e.get("label") or "")]; low = [x[x[:, 1] < y0 + 1, 0] for x in tors.values()]
    return {"어깨너비": 2 * float(np.mean([np.abs(v[v[:, 1] > v[:, 1].max() - 12, 0]).max() for v in V.values()])), "가슴단면": float(sum(abs(v[0]) for v in arm)) / 2, "밑단단면": float(sum(np.abs(x).max() for x in low)) / 2, "총장": float(max(x[:, 1].max() for x in tors.values()) - y0)}


def to_chart(pat, C):
    """the body pieces as wide as the chart says: the shoulder's tip moved along its shoulder line, the under-arm corner straight out, each by the same on both sides (GarmentCode
    leaves ease of its own: 1.9 cm too narrow a shoulder and 1.4 cm too narrow a chest were cut, code review, 2026-12-13). Nothing else moves; the armhole is drawn anew after it"""
    cut = as_cut(pat); out = {k: (C[k] - cut[k]) / 2 for k in ("어깨너비", "가슴단면") if k in C and abs(C[k] - cut[k]) > 0.2}
    for n, pn in pat["panels"].items() if out else []:
        e = next((e for e in pn["edges"] if "armhole" in (e.get("label") or "")), None) if "torso" in n else None
        if e is None:
            continue
        V = np.array(pn["vertices"], float); tip, arm = sorted(e["endpoints"], key=lambda k: -V[k, 1]); o = next(x for x in pn["edges"] if tip in x["endpoints"] and x is not e); neck = V[next(k for k in o["endpoints"] if k != tip)]; side = np.sign(V[tip, 0])
        V[tip] += (V[tip] - neck) * side * out.get("어깨너비", 0) / (V[tip, 0] - neck[0]); V[arm, 0] += side * out.get("가슴단면", 0); pn["vertices"] = V.tolist()
    return out

if SLEEVE_CUT:
    print("moved out to the chart, each side, cm:", to_chart(pat, C))
    if "소매산" in C:      # read off the photo (armhole_seam.py)
        print(f"under-arm moved up {raise_armhole(pat, C['소매폭'], C['소매산']):.1f} cm for a cap {C['소매산']} cm high")
    print(f"armhole and sleeve cap trued: both {true_armhole(pat, C.get('소매폭')):.1f} cm long")
print("panels", {n: (np.round(p["translation"], 1).tolist(), np.round(p["rotation"], 1).tolist()) for n, p in pat["panels"].items()})
print("measure", measure(pat), "chart", C)


if STD:
    off = False
    for k, v in as_cut(pat).items():      # 1.9 cm too narrow a shoulder and 1.4 cm too narrow a chest were cut without a word (code review, 2026-12-13)
        if k in C and abs(v - C[k]) > 1:
            print(f"WARNING {k}: the pattern has {v:.1f} cm, the chart {C[k]}"); off = True
    if off:      # nothing is written: the quality gate would refuse the garment, after twenty minutes of work (code review, 2026-12-14)
        sys.exit("Error: the pattern is not the size of the chart")
pat["panels"] = {n: pat["panels"][n] for n in sorted(pat["panels"])}; pat["stitches"] = sorted([sorted(x, key=lambda q: (q["panel"], q["edge"])) for x in pat["stitches"]], key=lambda x: [(q["panel"], q["edge"]) for q in x])      # GarmentCode's order changes from run to run (sets): the same garment got another mesh and its GPU result no longer fitted (2026-12-13)
if "panel_order" in pat.get("properties", {}) or "panel_order" in pat:
    (pat if "panel_order" in pat else pat["properties"])["panel_order"] = list(pat["panels"])
json.dump(pat | {"_meta": {"body_params": {k: float(v) for k, v in body.params.items() if isinstance(v, (int, float))}}},
          open(os.path.join(HERE, out + ".json"), "w"), indent=1)
