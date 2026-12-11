"""Pants sewing pattern from GarmentCode (MIT, third_party/GarmentCode-main), shaped by our body + a shop size chart.
Writes drape/<out>.json: GarmentCode's pattern spec (panels: 2D edges + 3D placement in cm, y up; stitches).
Usage: python drape/make_pants.py <run_dir|std> <chart.json> <size> <out_name> [width flare length rise]
  std: the garment is drafted on GarmentCode's mean woman (heights, rise) with the chart's girths, and its length (총장)
       and hem (밑단단면) are matched to the chart: the pattern depends on the chart only, not on who wears it, as in
       make_tee.py. A body run dir instead drafts it to that body (the earlier way).
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
GC = os.path.join(ROOT, "third_party", "GarmentCode-main")
sys.path[:0] = [GC, os.path.join(ROOT, ".pylib_gc"), ROOT]
import types
sys.modules.setdefault("cairosvg", types.ModuleType("cairosvg"))   # only used for PNG export
import yaml
import garment_fit as GF
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.pants import Pants

run, chart, size, out = sys.argv[1:5]
STD = run == "std"
if not STD:
    d = np.load(os.path.join(run, "fitted.npz"))
    B = GF.body_dims(d["V"], d["F"], d["lab"])
CH = json.load(open(chart, encoding="utf-8")); C = CH["sizes"][size]
if "밑단단면_실측" in C:      # the hem read off the product's flat-lay photo, when the chart's number does not match it
    C = dict(C, 밑단단면=C["밑단단면_실측"])
FIXED = CH.get("waist") == "fixed"       # a fixed waistband (jeans): cut to 허리단면, no elastic (only when the chart says so)

# GarmentCode body parameters (cm). Start from its mean woman, overwrite what our body measures.
body = BodyParameters(os.path.join(GC, "assets", "bodies", "mean_female.yaml"))
mf = dict(body.params)
cm = lambda m: float(m) * 100
hips = 2 * C["엉덩이단면"]
# Banding wide pants (2026-12-10, measured on the OHESHIO flat-lay photo, scaled by 총장): the cloth under the band is
# cut 1.2x the relaxed elastic (40 cm flat vs 허리단면 33), the side runs nearly straight down from the band, and each leg
# is ~28 cm flat from the crotch to the hem; both legs flat side by side at the crotch = 56.8 = the chart's 엉덩이단면.
# So 엉덩이단면 is read as the leg's girth just below the crotch (not a hip girth), and the top is cut from the elastic.
# GarmentCode cuts the panel top as wide as its "hips", so hips = the top cut; the leg width comes from "width".
# Chart keys that override: 허리재단단면 (flat width of the cloth under the band).
# 2026-12-10, second look: the flat-lay width under the band (40) is the cloth already gathered by the band, not
# its cut. The user's own oversized sweatpants (photos, drawstring untied and tied): the band hugs the waist and the
# cloth below it stands out wider than the waist at once and falls straight. Dressed with the top cut 92 / 104 / 114,
# 114 looked like that; 79 (1.2 x the elastic) clung to the hips. So the top is cut as wide as 2 x 엉덩이단면 again.
WAIST_CUT = float(os.environ.get("WAIST_CUT_CM") or 2 * C.get("허리재단단면", C["엉덩이단면"]))
LEG_TARGET = C["엉덩이단면"]          # leg girth just below the crotch (cm)
if STD and FIXED:
    # Jeans (2026-12-10, OHESHIO denim): the waist is cut to the chart's waist (2 x 허리단면), the hip to 2 x 엉덩이단면.
    # The leg below the crotch is left at GarmentCode's least (half the hip + the crotch extension) unless the chart
    # gives 허벅지단면. The front rise (밑위: from the top of the waistband down to the crotch point on the front panel)
    # is matched through the design's rise.
    # 엉덩이단면_실측: the hip read off the product's own flat-lay photo when the chart's number does not match it
    # (OHESHIO denim: chart 52, flat lay 45-46; a 104 hip hung 15 cm too wide and the whole front stood out).
    hips = 2 * C.get("엉덩이단면_실측", C["엉덩이단면"]); waist = 2 * C["허리단면"]
    LEG_TARGET = 2 * C["허벅지단면"] if C.get("허벅지단면") else 0
    P = {"leg_circ": max(LEG_TARGET - 5, hips / 2 + 0.12 * hips - 5), "hips": hips, "waist": waist,
         "hip_back_width": hips * mf["hip_back_width"] / mf["hips"],
         "waist_back_width": waist * mf["waist_back_width"] / mf["waist"]}
    waist_body = float(mf["waist"])
elif STD:
    hips = WAIST_CUT / 0.98
    # GarmentCode's leg below the crotch = leg_circ + 5 cm ease at width 1 (min_ext = leg_circ - hips/2 + 5): so the
    # leg is set through leg_circ, and width stays 1. (Searching on width instead moved the hem and never settled.)
    # a leg cannot be narrower than half the hip plus the front crotch extension: widen it then
    P = {"leg_circ": max(LEG_TARGET - 5, hips / 2 + 0.12 * hips - 5), "hips": hips, "waist": hips * 0.98, "hip_back_width": hips * mf["hip_back_width"] / mf["hips"],
         "waist_back_width": hips * 0.98 * mf["hip_back_width"] / mf["hips"]}
    waist_body = float(mf["waist"])
else:
    H = cm(B["height"])
    # The pattern is drafted for the GARMENT's girths: a hip of 2 x 엉덩이단면 (ease included), the waist cut as wide as
    # the hip for a banding waist (gathered by the elastic in the simulation).
    waist_body = cm(B["torso_girth"](B["waist_z"]))
    P = {"height": H, "hips": hips, "waist": hips * 0.98,
         "hip_back_width": hips * mf["hip_back_width"] / mf["hips"],
         "waist_back_width": hips * 0.98 * mf["hip_back_width"] / mf["hips"],
         "hips_line": cm(B["waist_z"] - B["hip_z"]), "crotch_hip_diff": cm(B["hip_z"] - B["crotch_z"]),
         "leg_circ": cm(B["thigh"]), "head_l": mf["head_l"] * H / mf["height"]}
    P["waist_line"] = H - P["head_l"] - cm(B["waist_z"])
for k, v in P.items():
    body.params[k] = v
body.eval_dependencies()

des = yaml.safe_load(open(os.path.join(GC, "assets", "design_params", "default.yaml")))["design"]
w, fl, ln, rs = (float(x) for x in sys.argv[5:9]) if len(sys.argv) > 8 else (1.0, 0.9, 0.95, 1.0)
des["pants"]["width"]["v"], des["pants"]["flare"]["v"], des["pants"]["length"]["v"], des["pants"]["rise"]["v"] = w, fl, ln, rs
des["pants"]["cuff"]["type"]["v"] = None
pat = Pants(body, des).assembly().pattern


def panel_poly(p):
    """2D outline (cm) of a panel, curves sampled; plus each edge's sample range."""
    V = np.array(p["vertices"], float); pts, spans = [], []
    for e in p["edges"]:
        a, b = V[e["endpoints"][0]], V[e["endpoints"][1]]
        n = 24 if "curvature" in e else 2
        if "curvature" in e and e["curvature"].get("type") == "cubic":
            c = [np.asarray(x, float) for x in e["curvature"]["params"]]
            ab = b - a; nrm = np.array([-ab[1], ab[0]])
            c = [a + ab * x[0] + nrm * x[1] for x in c]
            t = np.linspace(0, 1, n)[:, None]
            s = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c[0] + 3 * (1 - t) * t ** 2 * c[1] + t ** 3 * b
        elif "curvature" in e and e["curvature"].get("type") == "quadratic":
            x = np.asarray(e["curvature"]["params"][0], float); ab = b - a; nrm = np.array([-ab[1], ab[0]])
            c = a + ab * x[0] + nrm * x[1]; t = np.linspace(0, 1, n)[:, None]
            s = (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b
        else:
            s = np.stack([a, b])
        spans.append(s)
    return spans


# measure the drafted garment (as a shop would lay it flat)
def edge_len(s):
    return float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)))
meas = {}
for name, p in pat["panels"].items():
    sp = panel_poly(p)
    meas[name] = {"bottom": edge_len(sp[-1]) if False else None}
pf = pat["panels"]["pant_f_r"]; pb = pat["panels"]["pant_b_r"]
def bottom_len(p):
    sp = panel_poly(p)
    # bottom edge = the one with both ends at the lowest y
    lows = [edge_len(s) for s in sp if np.allclose(s[:, 1], s[:, 1].min(), atol=0.5) and abs(s[0, 1] - min(x[:, 1].min() for x in sp)) < 0.5]
    return max(lows) if lows else np.nan
def front_rise(p):
    """top of the front panel down to its crotch point (cm)."""
    V = np.array(p["vertices"], float)
    band = np.nonzero((V[:, 1] > 0.5 * V[:, 1].max()) & (V[:, 1] < 0.8 * V[:, 1].max()))[0]
    k = band[np.argmax(np.abs(V[band, 0] - V[0, 0]))]
    return float(np.concatenate(panel_poly(p))[:, 1].max() - V[k, 1])


def leg_girth(pf, pb):
    """leg girth at the crotch line: front + back panel width across the crotch point (GarmentCode: hips/2 + extension)."""
    g = 0.0
    for p in (pf, pb):
        V = np.array(p["vertices"], float)
        band = np.nonzero((V[:, 1] > 0.5 * V[:, 1].max()) & (V[:, 1] < 0.8 * V[:, 1].max()))[0]
        k = band[np.argmax(np.abs(V[band, 0] - V[0, 0]))]          # crotch point: farthest from the hem's side corner
        cy = V[k, 1]; O = np.concatenate(panel_poly(p))
        A_, B_ = O, np.roll(O, -1, 0); c = (A_[:, 1] - cy + 0.01) * (B_[:, 1] - cy + 0.01) <= 0
        t = (cy - 0.01 - A_[c, 1]) / np.where(np.abs(B_[c, 1] - A_[c, 1]) < 1e-9, 1, B_[c, 1] - A_[c, 1])
        xs = A_[c, 0] + t * (B_[c, 0] - A_[c, 0])
        g += (xs.max() - xs.min()) if len(xs) else np.nan
    return g


if STD:
    # 총장 = the side seam from the waist down (the panel's height); 밑단단면 = half the hem of one leg (front + back
    # bottom edges). GarmentCode's build is quick here, so just iterate.
    f_prev = hm_prev = None; w_prev = lg_prev = None; r_prev = fr_prev = None
    for it in range(12):
        pf, pb = pat["panels"]["pant_f_r"], pat["panels"]["pant_b_r"]
        ht = np.ptp(np.concatenate(panel_poly(pf))[:, 1]); hm = bottom_len(pf) + bottom_len(pb)
        lg = leg_girth(pf, pb)
        ok_h = abs(ht - C["총장"]) < 0.3; ok_m = "밑단단면" not in C or abs(hm - 2 * C["밑단단면"]) < 0.3
        ok_w = True       # leg set through leg_circ (above); printed to check
        fr = front_rise(pf); ok_r = not (FIXED and "밑위" in C) or abs(fr - C["밑위"]) < 0.3
        print(f"fit {it}: length {ht:.1f} (chart {C['총장']}), hem of a leg {hm:.1f} (chart {2 * C.get('밑단단면', 0)}), leg below crotch {lg:.1f} (target {LEG_TARGET}), front rise {fr:.1f} (chart {C.get('밑위', '-')}) rise v {des['pants']['rise']['v']:.3f}, length v {des['pants']['length']['v']:.3f} flare v {des['pants']['flare']['v']:.3f} width v {des['pants']['width']['v']:.3f}")
        if ok_h and ok_m and ok_w and ok_r:
            break
        if not ok_r:      # secant on the front rise
            r0 = des["pants"]["rise"]["v"]
            sr = (fr - fr_prev) / (r0 - r_prev) if it and r_prev is not None and abs(r0 - r_prev) > 1e-4 else 30.0
            r_prev, fr_prev = r0, fr
            des["pants"]["rise"]["v"] = float(np.clip(r0 + (C["밑위"] - fr) / sr, 0.5, 1.0))
        if not ok_w:      # secant on the leg girth below the crotch
            w0 = des["pants"]["width"]["v"]
            sl = (lg - lg_prev) / (w0 - w_prev) if it and w_prev is not None and abs(w0 - w_prev) > 1e-4 else 20.0
            w_prev, lg_prev = w0, lg
            des["pants"]["width"]["v"] = float(np.clip(w0 + (LEG_TARGET - lg) / sl, 0.2, 3.0))
        des["pants"]["length"]["v"] *= 1 + (C["총장"] - ht) / max(ht * des["pants"]["length"]["v"] / (des["pants"]["length"]["v"] + 0.25), 1)
        if not ok_m:      # secant on the measured hem (the first step's slope guess, leg_circ / 2 per unit, was 2x off)
            f0 = des["pants"]["flare"]["v"]; slope = (hm - hm_prev) / (f0 - f_prev) if it and abs(f0 - f_prev) > 1e-4 else body.params["leg_circ"]
            f_prev, hm_prev = f0, hm
            des["pants"]["flare"]["v"] = f0 + (2 * C["밑단단면"] - hm) / slope
        pat = Pants(body, des).assembly().pattern
    pf, pb = pat["panels"]["pant_f_r"], pat["panels"]["pant_b_r"]
    if not (ok_h and ok_m and ok_r):
        print(f"WARNING: the pattern does not match the chart (length ok {ok_h}, hem ok {ok_m}, front rise ok {ok_r}: {fr:.1f} vs {C.get('밑위')}); rise is held in [0.5, 1]")
# leg_shape = "straight" (chart top level; jeans, from the flat lay): the leg runs at about the hem's width up to the thigh and widens into
# the crotch only near the top, as a straight-leg jean does. GarmentCode draws the inseam and outseam as near-straight
# lines from the crotch to the hem, a cone 10-12 cm too wide at the knee (58 vs 46 round). Each seam from a hem corner
# is redrawn as a quadratic whose control point stands over the hem corner at LEG_BEND of the seam's height.
if CH.get("leg_shape") == "straight":
    LEG_BEND = float(os.environ.get("LEG_BEND") or CH.get("leg_bend", 0.85))   # fitted to the flat lay with pattern_girths.py
    for name, p in pat["panels"].items():
        if not name.startswith("pant_"):
            continue
        V = np.array(p["vertices"], float); y0 = V[:, 1].min(); hem_v = set(np.nonzero(np.abs(V[:, 1] - y0) < 1e-6)[0].tolist())
        for e in p["edges"]:
            i, j = e["endpoints"]
            if (i in hem_v) == (j in hem_v):
                continue
            a_, b_ = V[i], V[j]; h_, o_ = (a_, b_) if i in hem_v else (b_, a_)
            c_ = np.array([h_[0], h_[1] + LEG_BEND * (o_[1] - h_[1])])
            ab = b_ - a_; M2 = np.array([[ab[0], -ab[1]], [ab[1], ab[0]]])
            u, v = np.linalg.solve(M2, c_ - a_)
            e["curvature"] = {"type": "quadratic", "params": [[float(u), float(v)]]}
# yoke_cm (chart details.jeans, measured on the back flat-lay photo): jeans shape the back above a yoke seam, not with
# darts. GarmentCode's back darts ran 16-18 cm down, through the back pockets; their tips are raised to the yoke
# line, so the same width is taken in above the yoke (as the yoke's angled seam does) and nothing below it.
YOKE = CH.get("details", {}).get("jeans", {}).get("yoke_cm")
if YOKE:
    for name, p in pat["panels"].items():
        if not name.startswith("pant_b"):
            continue
        V = p["vertices"]; top = max(v[1] for v in V); xs = [v[0] for v in V if abs(v[1] - top) < 1e-6]
        # the centre seam's end of the top: on the side of the crotch extension (the point standing furthest past the
        # top's x range, between hip and crotch); the panels are mirrored, so it is not always the low x end
        ext = max((v for v in V if top - 45 < v[1] < top - 10), key=lambda v: max(min(xs) - v[0], v[0] - max(xs)))
        xc, xsd = (max(xs), min(xs)) if ext[0] > max(xs) else (min(xs), max(xs))
        for v in V:
            if top - 20 < v[1] < top - 1 and min(xs) < v[0] < max(xs):          # a dart tip, between two top corners
                f = (v[0] - xc) / (xsd - xc)
                v[1] = top - (YOKE["centre"] + (YOKE["side"] - YOKE["centre"]) * f)
hem = 2 * (bottom_len(pf) + bottom_len(pb))       # full hem circumference of one leg... per leg = front + back
side = max(np.ptp(np.concatenate(panel_poly(pf))[:, 1]), 0)
print(json.dumps({"hem_circ_leg_cm": round(hem / 2, 1), "chart_hem_circ": 2 * C.get("밑단단면", 0),
                  "panel_height_cm": round(side, 1), "chart_length": C["총장"], "hips_pattern": hips,
                  "body_waist": round(waist_body, 1)}, ensure_ascii=False))
pat["_meta"] = {"body_params": {k: float(v) for k, v in body.params.items() if isinstance(v, (int, float))},
                "design": {k_: des["pants"][k_]["v"] for k_ in ("width", "flare", "length", "rise")}, "elastic_waist_body_cm": waist_body,
                "elastic_waist_relaxed_cm": 2 * C["허리단면"]}
json.dump(pat, open(os.path.join(HERE, out + ".json"), "w"), indent=1)
print("panels", list(pat["panels"]), "stitches", len(pat["stitches"]))
