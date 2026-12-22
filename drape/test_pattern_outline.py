"""pattern_outline.py on random made-up garments, their photo points drawn from the same numbers:
(1) a pattern cut to the photo passes, its measures read to 0.8 cm;
(2) one thing cut otherwise than the photo (the shoulder too long, a sleeve too wide, its cap three times too high as the
    knit's was, by more than the limit and on one side only) is named, and nothing else is;
(4) a cuff's rib that widens by 0.8 cm or more from its edge to its top is named, a column is not;
(5) a short sleeve's width and cap are compared: cut as read it passes, one side 2.5 cm off or the two swapped is named;
(3) the shoulder is read as long on a photo where it hangs lower and bent; one whose two sides differ is not read, and
    what is not read is not judged.
Run: PYTHONPATH=".pylib;drape" python drape/test_pattern_outline.py [seed]     FAULT=mean|blind|lopsided|place|cap|cone plants a fault"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pattern_outline as po

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
NAMES = ["left_btorso", "left_ftorso", "left_sleeve_b", "left_sleeve_f", "right_btorso", "right_ftorso", "right_sleeve_b", "right_sleeve_f"]
real_wrong = po.wrong
if FAULT == "blind":
    po.wrong = lambda rows: []
if FAULT == "lopsided":
    real_shoulder = po.shoulder
    def both(*a):
        keep, po.LIMIT = po.LIMIT, 99.0
        got = real_shoulder(*a)
        po.LIMIT = keep
        return got
    po.shoulder = both
if FAULT == "place":      # how far out the tip lies, not how long the way there is
    po.along = lambda c, a, b: abs(a[0] - b[0])


if FAULT == "cap":        # how the arm hole's seam leaves the shoulder's tip is not looked at, as until 2026-12-16
    real_off = po.off
    po.off = lambda *a: [row for row in real_off(*a) if "seam" not in row[0]]


if FAULT == "cone":       # the rib's width is looked at as it is cut, not as it is drawn in
    blind_off = po.off
    po.off = lambda *a: blind_off(*a[:5])


def line(a, b, n=60):
    return np.linspace(a, b, n)


def torso(side, d):
    """a half body: (points, the arm hole's points among them), cm"""
    tip, under = [side * d["half"], d["tall"] - d["drop"]], [side * d["chest"], d["tall"] - d["deep"]]
    arm = line(tip, under)
    rest = np.r_[line([side * 8, d["tall"]], tip), line(under, [side * d["chest"], 0]), line([0, 0], [side * d["chest"], 0]), line([0, d["tall"] - 8], [0, 0])]
    return np.r_[arm, rest], np.arange(len(arm))


def sleeve(side, d):
    """a half sleeve lying along x: cuff at 0, the over-arm fold on y = 0"""
    top, under, cuff = [side * d["long"], 0], [side * d["high"], -d["wide"]], [0, -d["cuff"]]
    arm = line(top, under)
    return np.r_[arm, line(under, cuff, 400), line([0, 0], top, 400), line([0, 0], cuff)], np.arange(len(arm))


def mesh(d, other):
    """the eight panels, the right half cut to `other`"""
    UV, pid, sew, at = [], [], [], 0
    for side, k0, e in ((-1, 0, d), (1, 4, other)):
        half = [torso(side, e), torso(side, e), sleeve(side, e), sleeve(side, e)]
        start = at + np.r_[0, np.cumsum([len(h[0]) for h in half])]
        for j, (x, _) in enumerate(half):
            UV.append(x)
            pid += [k0 + j] * len(x)
        for t, s in ((0, 2), (1, 3)):
            sew.append(np.c_[start[t] + half[t][1], start[s] + half[s][1]])
        at = int(start[-1])
    return np.concatenate(UV) / 100, np.array(pid), np.concatenate(sew)


def points(d, r, apart=0.0):
    """the photo's points of the same garment"""
    ppc, x0, y0 = r.uniform(10, 22), r.uniform(500, 900), r.uniform(100, 400)
    P, c, down = {}, [], r.uniform(0.3, 0.9)
    for s, k in (("left", -1), ("right", 1)):
        long_ = np.hypot(d["half"] - 8, d["drop"]) + (apart if k > 0 else 0)      # the same length, bent and hanging lower
        turn = np.linspace(down - 0.3, down + 0.3, 50)
        way = [x0, y0] + np.c_[k * (8 + np.cumsum(np.cos(turn)) * long_ / 50), np.cumsum(np.sin(turn)) * long_ / 50] * ppc
        P[f"hps_{s}"], P[f"shoulder_{s}"] = [x0 + k * 8 * ppc, y0], way[-1].tolist()
        edge = np.r_[[P[f"hps_{s}"]], way, line(way[-1], [x0 + k * 40 * ppc, y0 + 60 * ppc])]
        c.append(edge[::-1] if k < 0 else edge)
    return P, ppc, np.concatenate(c)


def widths(d):
    w = lambda h: d["cuff"] + (d["wide"] - d["cuff"]) * h / d["high"]
    return {"seam": float(np.degrees(np.arctan2(d["wide"], d["long"] - d["high"]))), "widths": {str(h): w(h) for h in range(4, int(d["high"]) - 1, 4)}}


bad = []
for case in range(60):
    r = np.random.default_rng(1000 * seed + case)
    d = {"half": r.uniform(22, 28), "drop": r.uniform(4, 8), "chest": r.uniform(24, 32), "tall": r.uniform(55, 75), "deep": 0,
         "long": r.uniform(44, 56), "high": 0, "wide": r.uniform(16, 22), "cuff": r.uniform(8, 11)}
    d["high"] = d["long"] - r.uniform(5, 9)
    d["deep"] = d["drop"] + r.uniform(18, 24)
    P, ppc, c = points(d, r)
    seen = {"shoulder": po.shoulder(c, P, ppc) or -99.0, "sleeve": widths(d)}
    rows = po.off(*mesh(d, d), NAMES, seen)
    if po.wrong(rows) or any(abs(a - b) > 0.8 for _, a, b, _ in rows) or len(rows) < 8:
        far = max(abs(a - b) for _, a, b, _ in rows)
        bad.append(f"(1) seed {seed} case {case}: a pattern cut to the photo: {po.wrong(rows)}, {len(rows)} measures, worst {far:.1f} cm")
    k, what, size = [("half", "shoulder", 5.0), ("half", "shoulder", -5.0), ("wide", "sleeve", 6.0), ("high", "seam", -12.0)][case % 4]
    e = dict(d, **{k: d[k] + size})
    got = po.off(*(mesh(d, e) if case % 8 < 4 else mesh(e, d)), NAMES, seen)
    if FAULT == "mean":
        pairs = zip(got, rows)
        got = [(a[0], 0.5 * (a[1] + b[1]), a[2], a[3]) for a, b in pairs]
    said = po.wrong(got)
    if not said or not any(what in s for s in said) or k == "half" and len(said) > 1:
        bad.append(f"(2) seed {seed} case {case}: one side's {k} {size} cm off, said: {said}")
    tall, g = r.uniform(5, 8), mesh(d, d)
    high = np.abs(100 * g[0][:, 0]) * np.array(["sleeve" in NAMES[k] for k in g[1]]) + 99 * np.array(["torso" in NAMES[k] for k in g[1]])
    cut = d["cuff"] + (d["wide"] - d["cuff"]) * high / d["high"]
    for more in (0.0, r.uniform(0.8, 2.0)):
        share = np.where(high < tall, 1 - (d["cuff"] - 0.5 + more * high / (tall - 0.8)) / cut, 0.0)
        said = [s for s in po.wrong(po.off(*g, NAMES, {"cuff rib": [tall, d["cuff"] - 0.5]}, share)) if "rib" in s]
        if bool(said) != (more > 0):
            bad.append(f"(4) seed {seed} case {case}: a rib {more:.1f} cm wider at its top, said: {said}")
    short = {"width": d["wide"], "cap": d["long"] - d["high"]}
    seen = po.photo(np.zeros((40, 40, 3), np.uint8), P, ppc, short=short) if case == 0 else {"short sleeve": [short["width"], short["cap"]]}
    if seen.get("short sleeve") != [short["width"], short["cap"]] or po.wrong(po.off(*g, NAMES, seen)):
        bad.append(f"(5) seed {seed} case {case}: {short} cut as read: {seen}, {po.wrong(po.off(*g, NAMES, seen))}")
    k, what, by = [("wide", "width", 2.5), ("wide", "width", -2.5), ("high", "cap", 2.5), ("high", "cap", -2.5)][case % 4]
    e = dict(d, **{k: d[k] + by})
    said = po.wrong(po.off(*(mesh(d, e) if case % 8 < 4 else mesh(e, d)), NAMES, seen))
    turned = po.wrong(po.off(*g, NAMES, {"short sleeve": seen["short sleeve"][::-1]}))
    if len(said) != 1 or what not in said[0] or len(turned) != 2:
        bad.append(f"(5) seed {seed} case {case}: {k} {by} cm off on one side, said {said}; swapped, said {turned}")
    Q, ppc, c = points(d, r, apart=3.0)
    if po.shoulder(c, Q, ppc) or po.off(*mesh(d, d), NAMES, {}):
        bad.append(f"(3) seed {seed} case {case}: shoulders 3 cm apart on the photo, read as {po.shoulder(c, Q, ppc)}")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:6]))
sys.exit(1 if bad else 0)
