"""T-shirt sewing pattern from GarmentCode's Shirt, shaped by our body + a shop size chart.
Body params are the BODY's, except shoulder_w = the chart's shoulder (a dropped shoulder moves the seam down the arm).
Chest, length and sleeve length are matched to the chart by rescaling the design parameters (2 passes).
Usage: python drape/make_tee.py <run_dir|std> <chart.json> <size> <out_name>   (std: body-independent garment)
"""
import sys, os, json, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
GC = os.path.join(ROOT, "third_party", "GarmentCode-main")
sys.path[:0] = [GC, os.path.join(ROOT, ".pylib_gc"), ROOT, HERE]
sys.modules.setdefault("cairosvg", types.ModuleType("cairosvg"))
import yaml
import garment_fit as GF
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.bodice import Shirt
from prep_panels_lib import panel_outline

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
if STD and "밑단단면" in C:          # hem width from the chart (flare), then length again
    for _ in range(3):
        if not fresh:
            pat = build(); fresh = True
        m1 = measure(pat)
        if abs(m1["hem"] - 2 * C["밑단단면"]) < TOL and abs(m1["length"] - C["총장"]) < TOL:
            break
        des["shirt"]["flare"]["v"] *= 2 * C["밑단단면"] / m1["hem"]
        des["shirt"]["length"]["v"] *= C["총장"] / m1["length"]; fresh = False
if not fresh:
    pat = build()
sv = np.array(pat["panels"]["right_sleeve_f"]["vertices"])
print("sleeve over-arm", round(float(np.ptp(sv[:, 0])), 1), "opening", round(float(np.ptp(sv[np.abs(sv[:, 0]) < 0.5, 1])), 1),
      "vertices", np.round(sv, 1).tolist())
if STD and "암홀" in C and os.environ.get("TEE_SLEEVE", "1") == "1":   # TEE_SLEEVE=0 keeps GarmentCode's curved shirt sleeve
    # A drop-shoulder tee's sleeve is a trapezoid: straight armhole edge, as deep as the chart's 암홀, square to the
    # over-arm seam. GarmentCode's shirt sleeve has a slanted, curved cap and a short under-arm seam (17 cm against
    # 25.8 on top): cut for a raised arm, so with the arm down the cuff tips outward and the sleeve stands off the arm.
    for n, pn in pat["panels"].items():
        if "sleeve" not in n:
            continue
        Vs = np.array(pn["vertices"], float); far = np.abs(Vs[:, 0]) > 1
        end = int(np.nonzero(far & (np.abs(Vs[:, 1]) < 1))[0][0]); und = int(np.nonzero(far & (Vs[:, 1] < -1))[0][0])
        cuff = int(np.nonzero(~far & (Vs[:, 1] < -1))[0][0])
        # lengths straight from the chart (GarmentCode's sleeve length stops at 1.15 x arm; a sweatshirt's is longer)
        Vs[end, 0] = np.sign(Vs[end, 0]) * C["소매길이"]
        Vs[und] = [Vs[end, 0], -C["암홀"]]; Vs[cuff, 1] = -SLEEVE_OPEN
        pn["vertices"] = Vs.tolist()
        for e in pn["edges"]:
            e.pop("curvature", None)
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
            und = int(np.nonzero(far & (Vs[:, 1] < -1))[0][0]); Vs[und, 1] = -ch; pn["vertices"] = Vs.tolist()
    print(f"sleeve armhole edge {C['암홀']} -> {ch:.1f} cm (the torso's straight armhole)")
print("panels", {n: (np.round(p["translation"], 1).tolist(), np.round(p["rotation"], 1).tolist()) for n, p in pat["panels"].items()})
print("measure", measure(pat), "chart", C)
json.dump(pat | {"_meta": {"body_params": {k: float(v) for k, v in body.params.items() if isinstance(v, (int, float))}}},
          open(os.path.join(HERE, out + ".json"), "w"), indent=1)
