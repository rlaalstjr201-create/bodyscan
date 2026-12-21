"""The sizes the shop's chart leaves out, measured on the flat-lay photo between its points (landmarks.py), the chart's total
length as the scale."""
import numpy as np


def dist(p, q):
    return float(np.linalg.norm(np.subtract(p, q)))


FLAT = 140      # deg at the neck's lowest point: over it the line is round. Two V-necks read 92 and 51, a deep round neck 172


def cut_angle(width, depth, bow):
    """deg at the point of a V neckline of that width and depth whose sides are bowed out by bow cm at their middle"""
    half = width / 2
    return 2 * float(np.degrees(np.arctan2(half, depth) + np.arctan(4 * bow / np.hypot(half, depth))))


def round_neck(point, cut):
    """a deep neck that is round, not a V: both the angle read at its lowest point and the one its bow makes are flat. Depth alone
    (over 0.6 of the width) took a round neck 0.61 deep for a V (m7331028, 2026-12-21). Where the two differ, or a round
    neck is over 0.75 of its width deep: a V, whose own checks then stop the garment"""
    return min(point, cut) > FLAT


def neck_rib(P, m, level):
    """the neck rib's width (cm) from its two apexes: as read where the neck's lowest place runs level (a round neck), across the side
    of a V (outside review, 2026-12-13)"""
    down = (P["neck_out_bottom"][1] - P["neck_in_bottom"][1]) / m["ppc"]
    return down if level else down * np.sin(np.arctan2(m["neck_width"] / 2, m["neck_depth"]))


def measure(P, C, rep):
    """chart values from the photo points; scale from the chart's total length"""
    need = ["hps_left", "hps_right", "hem_bottom_center"]
    if not rep.check("scale points present", all(P[k] for k in need), ", ".join(k for k in need if not P[k]) or "hps, hem"):
        return None
    hps_y = 0.5 * (P["hps_left"][1] + P["hps_right"][1])
    ppc = (P["hem_bottom_center"][1] - hps_y) / C["총장"]
    m = {"ppc": ppc}
    if P["shoulder_left"] and P["shoulder_right"]:
        sw = dist(P["shoulder_left"], P["shoulder_right"]) / ppc
        # sleeves laid over the body hide the real seam: the photo can only show less than the chart, never more
        # and not far under it: a wrong scale (hps too high, hem on the shadow) makes every width small
        rep.check("shoulder width on the photo within chart -25 % .. +2.5 cm", 0.75 * C["어깨너비"] <= sw <= C["어깨너비"] + 2.5,
                  f"{sw:.1f} vs {C['어깨너비']} cm")
    if P["hem_corner_left"] and P["hem_corner_right"] and "밑단단면" in C:
        hw = dist(P["hem_corner_left"], P["hem_corner_right"]) / ppc
        rep.check("hem width on the photo within chart -25 % .. +2.5 cm", 0.75 * C["밑단단면"] <= hw <= C["밑단단면"] + 2.5,
                  f"{hw:.1f} vs {C['밑단단면']} cm")
    # the scale's own check: sleeve length (shoulder point to cuff middle) against the chart's 소매길이. Shoulder and
    # hem widths only bound it from one side (the photo hides part of them); a hem point on the shadow or the rib top
    # (scale 8 % off) passed those (test (3), 2026-12-11).
    sl = [dist(P[f"shoulder_{s}"], np.mean([P[f"cuff_outer_{s}"], P[f"cuff_inner_{s}"]], 0)) / ppc
          for s in ("left", "right") if P[f"shoulder_{s}"] and P[f"cuff_outer_{s}"] and P[f"cuff_inner_{s}"]]
    if rep.check("sleeve length on the photo vs the chart (3 cm): checks the scale", sl and abs(np.mean(sl) - C["소매길이"]) <= 3,
                 (" / ".join(f"{v:.1f}" for v in sl) + f" vs {C['소매길이']} cm") if sl else "no shoulder/cuff points"):
        pass
    if P["hem_rib_top_center"]:
        m["밑단립h"] = (P["hem_bottom_center"][1] - P["hem_rib_top_center"][1]) / ppc
    cw, ch, sw_ = [], [], []
    for s in ("left", "right"):
        co, ci = P[f"cuff_outer_{s}"], P[f"cuff_inner_{s}"]
        ro, ri = P[f"cuff_rib_outer_{s}"], P[f"cuff_rib_inner_{s}"]
        if co and ci:
            # widths across the sleeve (square to its axis, cuff middle to rib-top middle): a cuff laid at a slant
            # is not wider. Without a rib the cuff's edge is its width, whichever way the sleeve lies (taken as hanging
            # straight down, a tee's sleeves laid out sideways were 8 cm wide at the cuff, not 19: m7870287, 2026-12-16)
            if not (ro and ri):
                cw.append(dist(co, ci) / ppc)
                continue
            ax = np.subtract(np.mean([co, ci], 0), np.mean([ro, ri], 0))
            ax = ax / np.linalg.norm(ax); nrm = np.array([-ax[1], ax[0]])
            cw.append(abs(np.subtract(co, ci) @ nrm) / ppc)
            ch.append(abs(np.subtract(np.mean([co, ci], 0), np.mean([ro, ri], 0)) @ ax) / ppc)
            sw_.append(abs(np.subtract(ro, ri) @ nrm) / ppc)
    if cw:
        # a rib laid flat can only be stretched, not shrunk: the narrower cuff is the relaxed width
        m["cuff_w"] = float(min(cw))
        rep.check("cuff width left vs right", np.ptp(cw) <= 2.5 if len(cw) > 1 else True,
                  " / ".join(f"{v:.1f}" for v in cw) + " cm (narrower one used: a laid rib is only ever stretched)")
    if ch:
        m["소매립h"] = float(np.mean(ch)); m["sleeve_end_w"] = float(min(sw_))
    if P["neck_in_bottom"]:
        m["neck_depth"] = (P["neck_in_bottom"][1] - hps_y) / ppc
    if P["neck_in_left"] and P["neck_in_right"]:
        m["neck_width"] = dist(P["neck_in_left"], P["neck_in_right"]) / ppc
        # the two sides of the opening sit level, at the shoulder-neck height, either side of the apex
        L_, R_ = P["neck_in_left"], P["neck_in_right"]
        rep.check("neck sides level and at the shoulder-neck height (2 cm)",
                  abs(L_[1] - R_[1]) / ppc <= 2 and abs(0.5 * (L_[1] + R_[1]) - hps_y) / ppc <= 2,
                  f"left {(L_[1] - hps_y) / ppc:+.1f}, right {(R_[1] - hps_y) / ppc:+.1f} cm from the hps line")
        if P["neck_in_bottom"]:
            rep.check("neck apex centred between the sides (1.5 cm)", abs(P["neck_in_bottom"][0] - 0.5 * (L_[0] + R_[0])) / ppc <= 1.5,
                      f"{(P['neck_in_bottom'][0] - 0.5 * (L_[0] + R_[0])) / ppc:+.1f} cm")
    if P["neck_in_bottom"] and P["neck_out_bottom"] and "neck_width" in m and "neck_depth" in m:
        o_, i_ = P["neck_out_bottom"], P["neck_in_bottom"]
        rep.check("neck rib's outer apex straight below the inner one (1.5 cm)", abs(o_[0] - i_[0]) / ppc <= 1.5 and o_[1] > i_[1],
                  f"{(o_[0] - i_[0]) / ppc:+.1f} cm across, {(o_[1] - i_[1]) / ppc:+.1f} cm down")
        m["neck_rib"] = neck_rib(P, m, m["neck_depth"] <= 0.6 * m["neck_width"])      # product_build.py asks again once a deep neck is known round
    rep.check("neck measured (depth and width)", "neck_depth" in m and "neck_width" in m,
              ", ".join(f"{k} {m[k]:.1f}" for k in ("neck_depth", "neck_width") if k in m) or "no neck points")
    # plausible ranges (cm): a value outside is a misplaced point, not a design
    R_ = {"neck_depth": (3, 35), "neck_width": (8, 32), "neck_rib": (0.5, 4.5), "밑단립h": (1, 15), "소매립h": (1, 15),
          "cuff_w": (4, 20) if "소매립h" in m else (4, 26), "sleeve_end_w": (4, 25)}
    for k, (lo, hi) in R_.items():
        if k in m:
            rep.check(f"{k} in {lo}..{hi} cm", lo <= m[k] <= hi, f"{m[k]:.1f}")
    if "cuff_w" in m and "소매부리단면" in C:
        # the chart's value is used (write_chart). A photo shows widths short, never long: laid knits pull in, and a
        # tee shot with its sleeves turned to the camera shows the cuff end-on (11.1 vs 17.5 on m6238769). Over the
        # chart means a wrong point or scale.
        rep.check("cuff width on the photo not over the chart's 소매부리단면 (+2.5 cm)", m["cuff_w"] <= C["소매부리단면"] + 2.5,
                  f"{m['cuff_w']:.1f} vs {C['소매부리단면']} (chart used)")
    return m
