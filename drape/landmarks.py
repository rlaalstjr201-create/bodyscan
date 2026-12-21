"""The points of a garment on its flat-lay photo: where they are read (a model, the session's Claude on zoomed tiles, or a
vision model asked twice) and how those on the outline are put on the cloth's edge. photo_sizes.py measures with them."""
import json
import pathlib

import numpy as np
from PIL import Image

import cloth_mask
import vision
from photo_sizes import dist

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGREE_CM = 0.5
FRONT = {
    "hps_left": "image-left shoulder-neck point: top of the neck rib where it meets the shoulder line",
    "hps_right": "image-right shoulder-neck point",
    "neck_in_left": "inner edge of the neck opening, image-left side, at the height of the shoulder-neck points",
    "neck_in_right": "inner edge of the neck opening, image-right side, at the height of the shoulder-neck points",
    "neck_in_bottom": "lowest point of the neck OPENING at the front (inner edge of the neck rib; the V's inner apex)",
    "neck_out_bottom": "lowest point of the OUTER edge of the front neck rib or band (where it meets the body)",
    "shoulder_left": "image-left shoulder point: where the shoulder seam meets the sleeve seam (armhole top)",
    "shoulder_right": "image-right shoulder point",
    "hem_bottom_center": "bottom edge of the body's hem at the centre (the garment, not its shadow)",
    "hem_rib_top_center": "top edge of the hem rib band at the centre (null if the hem has no rib band)",
    "hem_corner_left": "image-left bottom corner of the body (hem meets the side), not the sleeve",
    "hem_corner_right": "image-right bottom corner of the body",
    "cuff_outer_left": "image-left sleeve: outer corner of the cuff end",
    "cuff_inner_left": "image-left sleeve: inner corner of the cuff end",
    "cuff_rib_outer_left": "image-left sleeve: top edge of the cuff rib on the sleeve's outer edge (null if no cuff rib)",
    "cuff_rib_inner_left": "image-left sleeve: top edge of the cuff rib on the sleeve's inner edge (null if no cuff rib)",
    "cuff_outer_right": "image-right sleeve: outer corner of the cuff end",
    "cuff_inner_right": "image-right sleeve: inner corner of the cuff end",
    "cuff_rib_outer_right": "image-right sleeve: top edge of the cuff rib on the outer edge (null if no cuff rib)",
    "cuff_rib_inner_right": "image-right sleeve: top edge of the cuff rib on the inner edge (null if no cuff rib)",
    "underarm_left": "image-left underarm point: where the sleeve's inner seam meets the body's side (null if hidden)",
    "underarm_right": "image-right underarm point (null if hidden)",
}


def agreed_points(img, what, context, ppc_guess, rep, tag):
    """ask twice at two image sizes, keep points both runs place within AGREE_CM; others become None. The second size
    is at most 0.7 of the photo's (a small photo sent twice at full size would agree with itself). Returns the points
    and each kept point's pixel spread, re-checked with the real scale once it is known."""
    M = max(Image.open(img).size); runs = []
    for side in (min(1600, M), min(1100, int(0.7 * M))):
        runs.append(vision.ask_points(img, what, context, max_side=side))
    out, bad, spread = {}, [], {}
    for k in what:
        a, b = runs[0].get(k), runs[1].get(k)
        if a is None and b is None:
            out[k] = None
        elif a is None or b is None:
            out[k] = None; bad.append(f"{k} (one run only)")
        else:
            d = np.linalg.norm(np.subtract(a, b)) / ppc_guess
            if d <= AGREE_CM:
                out[k] = list(np.mean([a, b], 0)); spread[k] = float(np.linalg.norm(np.subtract(a, b)))
            else:
                out[k] = None; bad.append(f"{k} ({d:.1f} cm apart)")
    rep.check(f"{tag}: points agree between two runs", not bad, "all" if not bad else "dropped " + ", ".join(bad))
    return out, spread


EDGE_PTS = ("hps_left", "hps_right", "shoulder_left", "shoulder_right", "hem_bottom_center", "cuff_rib_outer_left",
            "cuff_rib_outer_right")
CORNER_PTS = ("hem_corner_left", "hem_corner_right", "cuff_outer_left", "cuff_inner_left", "cuff_outer_right", "cuff_inner_right")


def outline_points(a, P, C, rep):
    """Points on the garment's outline are put ON it, the floor shadow left out (cloth_mask). Corners go to the
    outline's sharp convex corner within 1 cm, other outline points to the nearest edge if they lie off the cloth
    (on shadow or background) or up to 1 cm inside it (the model's point was 0.5 cm in on m7870287). Readings on the shadow were 0.5-1.0 cm out, mine included (2026-12-11). Where no
    corner or edge is near, or the garment's colour cannot be told from its shadow, the build goes to review.
    The scale is guessed from the hps-hem line (총장) for the radii only."""
    cloth, shadow, ok = cloth_mask.cloth_mask(a)
    if not rep.check("garment told apart from its shadow", ok, "colour unlike the background" if ok else
                     "garment colour = background colour: outline points cannot be checked"):
        return False
    if not (P.get("hps_left") and P.get("hps_right") and P.get("hem_bottom_center")):
        return True                                   # measure() reports the missing scale points
    ppc = (P["hem_bottom_center"][1] - 0.5 * (P["hps_left"][1] + P["hps_right"][1])) / C["총장"]
    moved, bad = [], []
    for k in CORNER_PTS:
        if P.get(k) is None or k in P.get("_inside", ()):    # a sleeve's end lying on the body: no outline corner
            continue
        c = cloth_mask.corner_near(P[k], cloth, ppc)
        if c is None:
            bad.append(f"{k}: no sharp corner within 1 cm"); continue
        dcm = dist(c[0], P[k]) / ppc
        if dcm > 0.05:
            moved.append(f"{k} {dcm:.1f}")
        P[k] = c[0]
    for k in EDGE_PTS:
        if P.get(k) is None:
            continue
        x, y = int(round(P[k][0])), int(round(P[k][1]))
        inside = 0 <= y < cloth.shape[0] and 0 <= x < cloth.shape[1] and cloth[y, x]
        if not inside:
            e = cloth_mask.snap_to_edge(np.asarray(P[k], float), cloth, ppc)
            if e is None:
                bad.append(f"{k}: off the cloth by over 1.5 cm"); continue
            moved.append(f"{k} {dist(e, P[k]) / ppc:.1f}"); P[k] = e
        d_, _ = cloth_mask.edge_check({k: P[k]}, cloth, shadow, ppc)[k]
        if d_ > 1:
            at = cloth_mask.deep_point(k, P[k], cloth, ppc)
            if at is None:
                bad.append(f"{k}: {d_:.1f} cm inside the cloth's edge")
                continue
            moved.append(f"{k} {dist(at, P[k]) / ppc:.1f}")
            P[k] = at
        elif d_ > 0.3:
            moved.append(f"{k} {d_:.1f}")
            P[k] = cloth_mask.snap_to_edge(np.asarray(P[k], float), cloth, ppc)
    rep.check("outline points on the cloth's edge (shadow left out)", not bad,
              ("moved (cm): " + ", ".join(moved) if moved else "none moved") + ("; " + "; ".join(bad) if bad else ""))
    return True


# DeepFashion2 long-sleeved-shirt keypoints (1-based, image-left first) that are our outline points; checked on the
# Marie Claire knit: 0.1-0.9 cm before snapping to the outline (2026-12-11). Short sleeves: no mapping yet.
DF2_MAP = {"long_sleeved_shirt": {"hps_left": 2, "hps_right": 6, "neck_in_bottom": 4, "hem_corner_left": 19,
                                  "hem_bottom_center": 20, "hem_corner_right": 21, "cuff_outer_left": 11,
                                  "cuff_inner_left": 12, "cuff_inner_right": 28, "cuff_outer_right": 29},
           # read off the DIMITRI BLACK tee (m6238769, 2026-12-11): 4 is on the neck rib, 7/25 above the dropped seam
           "short_sleeved_shirt": {"hps_left": 2, "hps_right": 6, "neck_in_bottom": 4, "hem_corner_left": 15,
                                   "hem_bottom_center": 16, "hem_corner_right": 17, "cuff_outer_left": 9,
                                   "cuff_inner_left": 10, "cuff_inner_right": 22, "cuff_outer_right": 23}}
# points the session's Claude reads on zoomed tiles (no model has them, or not to 0.5 cm), with where to look
CLAUDE_PTS = ("neck_in_left", "neck_in_right", "neck_in_bottom", "neck_out_bottom", "shoulder_left", "shoulder_right",
              # the rib texture finds these heights to 0.1-0.9 cm, and where the sleeve touches the body the dark gap reads
              # as cloth (the corner slid 1.2 cm onto the body's edge): the automatic value is only the tile's guess
              "cuff_rib_outer_left", "cuff_rib_inner_left", "cuff_rib_outer_right", "cuff_rib_inner_right",
              # a tee's hem stitching 2 cm up was found as a rib's top (m7870287, 2026-12-16)
              "hem_rib_top_center")


def torn_ribs(read):
    """the ribs' points two readings did not agree on. They are null like those of a garment without the rib, so the garment would be
    made without it and nothing said (outside review, 2026-12-21)"""
    return [k for k in read.get("_open") or [] if "rib" in k or k == "neck_out_bottom"]


def hybrid_points(front, a, C, kind, d, rep):
    """Points without a vision API: DeepFashion2 for the outline points (snapped to the shadow-free outline later),
    rib tops from the rib texture (rib_detect), the rest read by the session's Claude on zoomed tiles: the tiles
    and a list go to <dir>/claude/, the answers come back in <dir>/points_claude.json ({name: [x, y] or null}).
    Returns P, or None when the reading is still to do (the report says so)."""
    import df2_points, flat_auto, rib_detect, zoom_tiles
    cat = "long_sleeved_shirt" if C.get("소매길이", 0) > 35 else "short_sleeved_shirt"   # by the chart, not the title
    if not rep.check("DeepFashion2 mapping for the garment", cat in DF2_MAP, cat):
        return None
    K = df2_points.predict(front, cat); M = DF2_MAP[cat]
    P = {k: None for k in FRONT}
    for k, i in M.items():
        P[k] = [float(K[i - 1, 0]), float(K[i - 1, 1])]
    if P["hps_left"][0] > P["hps_right"][0]:                       # the model's left is the image's right
        for a_, b_ in (("hps_left", "hps_right"), ("hem_corner_left", "hem_corner_right"), ("cuff_outer_left", "cuff_outer_right"),
                       ("cuff_inner_left", "cuff_inner_right")):
            P[a_], P[b_] = P[b_], P[a_]
    rep.check("DeepFashion2 scores", float(K[[i - 1 for i in M.values()], 2].min()) > 0.5,
              f"lowest {float(K[[i - 1 for i in M.values()], 2].min()):.2f}")
    # corners with no outline corner within 1 cm (a short sleeve's inner end lying over the body or against its side):
    # the session's Claude reads them on tiles, and the outline check leaves them out
    cl, _, okm = cloth_mask.cloth_mask(a)
    if not rep.check("garment told apart from its shadow", okm and cl.any(), "" if okm else "garment colour = background colour"):
        return None
    ppc0 = (P["hem_bottom_center"][1] - 0.5 * (P["hps_left"][1] + P["hps_right"][1])) / C["총장"]
    inside = [k for k in CORNER_PTS if P.get(k) and cloth_mask.corner_near(P[k], cl, ppc0) is None]
    if inside:
        P["_inside"] = inside
    # snap the outline points now, so the rib search starts from the real edges
    if not outline_points(a, P, C, rep):
        return None
    ppc = (P["hem_bottom_center"][1] - 0.5 * (P["hps_left"][1] + P["hps_right"][1])) / C["총장"]
    coh = flat_auto.coherence(a, cl)
    y, plain, rib = rib_detect.rib_top(coh, P["hem_bottom_center"][0], P["hem_bottom_center"][1], 2.5 * ppc, 20 * ppc)
    P["hem_rib_top_center"] = [P["hem_bottom_center"][0], y] if y else None
    for s_ in ("left", "right"):
        # the rib's top is slanted like the cuff: read it at 15..85% across (near the outer edge the plain knit's folds
        # can look ribbed: such readings fail), fit a line, carry it to both edges
        co, ci = np.array(P[f"cuff_outer_{s_}"]), np.array(P[f"cuff_inner_{s_}"]); ts, ys_ = [], []
        for t in (0.15, 0.3, 0.5, 0.7, 0.85):
            q = co + t * (ci - co); y, _, _ = rib_detect.rib_top(coh, q[0], q[1], 0.09 * np.linalg.norm(ci - co), 16 * ppc)
            if y is not None:
                ts.append(t); ys_.append(y)
        if len(ts) >= 3:
            k, y0 = np.polyfit(ts, ys_, 1)
            for nm, e, y in (("outer", co, y0), ("inner", ci, y0 + k)):
                # the sleeve's width changes: the rib's corner is on the sleeve's outline at that height, followed up
                # from the cuff corner (carried on straight where the sleeve touches the body)
                other = ci if nm == "outer" else co                       # the sleeve lies towards the other corner
                x, _ = cloth_mask.follow_edge_up(cl, e, y, ppc, 1 if other[0] > e[0] else -1)
                P[f"cuff_rib_{nm}_{s_}"] = [x if x is not None and abs(x - e[0]) < 2 * ppc else float(e[0]), float(y)]
    # the rest: from the session's Claude
    ans = d / "points_claude.json"
    if ans.exists():
        Q0 = json.load(open(ans, encoding="utf-8"))
        if not rep.check("Claude's readings are for this photo", Q0.get("_image") == pathlib.Path(front).name,
                         f"{Q0.get('_image')} vs {pathlib.Path(front).name}"):
            return None
        Q = {k: v for k, v in Q0.items() if not k.startswith("_")}
        bad_ = [k for k, v in Q.items() if v is not None and not (isinstance(v, list) and len(v) == 2
                                                                     and all(isinstance(t, (int, float)) for t in v))]
        if not rep.check("Claude's readings are [x, y] or null", not bad_, ", ".join(bad_) or "ok"):
            return None
        torn = torn_ribs(Q0)
        if not rep.check("two readings agree on each rib's points", not torn, ", ".join(torn) or "all"):
            return None
        want = list(CLAUDE_PTS) + P.get("_inside", [])
        for k in want:
            if k in Q:
                P[k] = Q[k]
        rep.check("points read by Claude on zoomed tiles", all(k in Q for k in want),
                  "all" if all(k in Q for k in want) else "missing " + ", ".join(k for k in want if k not in Q))
        return P
    td = d / "claude"; td.mkdir(exist_ok=True); g = {}
    hl, hr = P["hps_left"], P["hps_right"]; nb = P["neck_in_bottom"] or [0.5 * (hl[0] + hr[0]), hl[1] + 15 * ppc]
    g["neck_in_left"] = ([hl[0] + 1.5 * ppc, hl[1] + 1.5 * ppc], int(3 * ppc))
    g["neck_in_right"] = ([hr[0] - 1.5 * ppc, hr[1] + 1.5 * ppc], int(3 * ppc))
    g["neck_in_bottom"] = (nb, int(3 * ppc))
    g["neck_out_bottom"] = ([nb[0], nb[1] + 4 * ppc], int(4 * ppc))
    for s_, sg in (("left", -1), ("right", 1)):
        h = P[f"hps_{s_}"]; g[f"shoulder_{s_}"] = ([h[0] + sg * 14 * ppc, h[1] + 12 * ppc], int(9 * ppc))
        for nm in ("outer", "inner"):
            k = f"cuff_rib_{nm}_{s_}"; c = P[k] or [P[f"cuff_{nm}_{s_}"][0], P[f"cuff_{nm}_{s_}"][1] - 7 * ppc]
            g[k] = (c, int((1.5 if P[k] else 4) * ppc))
    hem = P["hem_rib_top_center"] or [P["hem_bottom_center"][0], P["hem_bottom_center"][1] - 4 * ppc]
    g["hem_rib_top_center"] = (hem, int(5 * ppc))
    for k in P.get("_inside", []):
        g[k] = (P[k], int(3 * ppc))
    todo = {}
    for k, (c, half) in g.items():
        z = max(2, int(700 / (2 * half)))
        zoom_tiles.tile(front, c, half, z, td / f"{k}.png", f"{k}: {FRONT[k]}", brighten=2.0 if np.median(a) < 90 else 1.0)
        todo[k] = {"tile": f"claude/{k}.png", "what": FRONT[k], "guess": [round(c[0]), round(c[1])]}
    json.dump({"_how": "read each point on its tile (x, y labels on the grid), write points_claude.json {name: [x, y] or null,"
                       " \"_image\": <front photo file name>}, run again", "_image": pathlib.Path(front).name,
               "points": todo, "auto": {k: (None if P[k] is None else [round(v, 1) for v in P[k]]) for k in P if not k.startswith("_")}},
              open(td / "todo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(P, open(d / "points_auto.json", "w"), indent=1)
    rep.check("points read by Claude on zoomed tiles", False, f"to do: {len(todo)} tiles in {td.relative_to(ROOT).as_posix()}")
    return None
