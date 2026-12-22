"""short_sleeve.read on drawn photos of random tees whose sides are rolled to the back, the under-arm with them (its place is known):
(1) the sleeve's width there and its cap are read to 1 and 1.3 cm, from both photos or one, however far the sides are rolled, tapered bodies and round hems too;
(2) nothing is read, and why is said, where the sleeve's lower edge does not show or runs down the body, where one sleeve cannot be
    read, where the sleeve runs into the body in one bow, where left and right or front and back are cut differently by 4 cm, where the under-arm would lie past the shoulder's tip,
    or where the garment cannot be told from the floor; a body as wide as the chart says or wider hides nothing;
(3) a picture mirrored left to right gives the same (0.3 cm);
(4) the body's edge at the corner's height is found to 0.2 cm on a body that tapers, a cuff hanging beside it;
(5) the way of a lower edge whose ends are rounded off is found to 1 degree.
Run: PYTHONPATH=".pylib;drape" python drape/test_short_sleeve.py [seed]     each of FAULTS planted in the file's own text must be caught"""
import concurrent.futures
import pathlib
import sys
import types

import cv2
import numpy as np

import cutout
import short_sleeve

cutout.photo_mask = lambda rgb: None      # the trained background remover takes minutes and is not what is tested

FAULTS = (("(chest_cm - body) / 2)", "(chest_cm - body) / 2) * 0"), ("(chest_cm - body) / 2)", "(chest_cm - body))"),
          ("arange(1.5, 4.5", "arange(9, 12"), ("np.polyfit(BELOW, far, 1), 0)", "np.polyfit(BELOW, far, 1), 4)"), ("d + slope *", "d + 0 *"), ("HOLLOW = 40", "HOLLOW = 5"), ("np.argmin(row > 0)", "np.nonzero(row)[0].max()"), ("max(0.0, (chest_cm - body) / 2)", "abs(chest_cm - body) / 2"),
          ("here + 2:", "here + 1:"), ("photos.items()", "list(photos.items())[:1]"), ("if not 0 < cap < sleeve_cm - 2:", "if False:"),
          ("EDGE_CM = 2.0", "EDGE_CM = 0.0"), ("< 0.5 * np.linalg.norm(way)", "< -9"),
          ("CUFF_CM = 8.0", "CUFF_CM = 0.0"), ("ALIKE_CM = 1.5", "ALIKE_CM = 99"), ("if not ok:", "if False:"),
          ('{"width": width, "cap": cap}', '{"width": cap, "cap": width}'), ("for side, hand in ((-1, \"left\"), (1, \"right\")):", "for side, hand in ((-1, \"left\"), (-1, \"right\")):"))
CASES = 6
SOURCE = pathlib.Path(short_sleeve.__file__).read_text(encoding="utf-8")


def tee(r):
    """a random tee whose lower sleeve edge shows by 2.5 cm or more"""
    while True:
        d = dict(tilt=np.radians(r.uniform(34, 60)), length=r.uniform(19, 26), cuff=r.uniform(16, 20), width=r.uniform(19.5, 24),
                 chest=r.uniform(50, 62), hidden=r.uniform(0, 6), total=r.uniform(40, 76), taper=r.uniform(0, 2), hem=r.uniform(0, 3), ppc=r.uniform(10, 13), drop=r.uniform(4, 7))
        d["cap"] = d["length"] * r.uniform(0.45, 0.7)
        p = points(d)
        d["shows"] = np.linalg.norm(p["meet"] - p["low"])
        inward = p["low"][0] - p["under"][0]
        if d["shows"] > 2.5 and inward > 0.55 * np.linalg.norm(p["low"] - p["under"]) and p["low"][0] > p["meet"][0] and d["width"] > d["cuff"] + 1:
            return d


def points(d):
    """the right half's corners, cm from the middle and the neck's height"""
    down, across = np.array([np.cos(d["tilt"]), np.sin(d["tilt"])]), np.array([-np.sin(d["tilt"]), np.cos(d["tilt"])])
    at = lambda along, over: along * down + over * across
    edge = d["chest"] / 2 - d["hidden"]      # what shows of the body; the rest is folded behind it, and the under-arm on its end
    tip = np.array([edge - d["hidden"] - at(d["cap"], d["width"])[0], d["drop"]])
    low, under = tip + at(d["length"], d["cuff"]), tip + at(d["cap"], d["width"])
    meet = low + (under - low) * (low[0] - edge) / (low[0] - under[0])
    return dict(tip=tip, outer=tip + at(d["length"], 0), low=low, under=under, meet=meet, edge=edge)


def side_and_hem(p, d):
    """the body's edge from the corner down, drawn in by `taper` cm over 15, to a hem round by `hem` cm"""
    foot = p["edge"] - d["taper"]
    u = np.linspace(1, 0, 12)
    return [[foot, min(p["meet"][1] + 15, d["total"] - d["hem"] - 0.1)], *np.c_[foot * u, d["total"] - d["hem"] * u ** 2]]


def photo(r, d, other=None, floor=None, covered=(False, False)):
    """front or back as a picture; `other`: the left half's tee; covered (right, left): the body lies over all but 12 cm of the cuff"""
    ppc, w = d["ppc"], int(110 * d["ppc"])
    halves = []
    for q, side, over in ((d, 1, covered[0]), (other or d, -1, covered[1])):
        p = points(q)
        half = np.array([[9, 0], p["tip"], p["outer"], p["low"], p["meet"], *side_and_hem(p, q)])
        if over:
            meet = p["outer"] + 12 * (p["low"] - p["outer"]) / q["cuff"] - [0, 3]      # and the cuff hangs askew
            half = np.array([[9, 0], p["tip"], p["outer"], meet, [meet[0], q["total"]]])
        if q.get("bat"):
            u = np.linspace(0, 1, 25)[1:, None]      # from the cuff in one bow down the side
            bow = (1 - u) ** 2 * p["low"] + 2 * u * (1 - u) * [p["edge"], p["low"][1]] + u ** 2 * [p["edge"], q["total"] - 4]
            half = np.r_[[[9, 0], p["tip"], p["outer"], p["low"]], bow, [[p["edge"], q["total"]]]]
        halves.append(half * [side, 1])
    outline = np.r_[halves[0], halves[1][::-1]]
    img = np.full((int((d["total"] + 14) * ppc), w, 3), 246.0)
    colour = np.array([(80, 140, 110), (35, 35, 45), (150, 60, 50), (40, 70, 130)][r.integers(4)], float) if floor is None else np.full(3, floor)
    cv2.fillPoly(img, [np.round(outline * ppc + [w / 2, 6 * ppc]).astype(np.int32)], colour.tolist())
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + r.normal(0, 1.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def edge_wrong(m, r):
    """(4) the body's edge at the corner's height, with a body that tapers and a cuff hanging beside it"""
    ppc, wide, taper, side = r.uniform(10, 20), r.uniform(18, 28), r.uniform(0.1, 0.25), r.choice([-1, 1])
    mid, top = int(40 * ppc), int(10 * ppc)
    y, x = np.mgrid[:int(30 * ppc), :2 * mid + 1]
    out, down = (x - mid) * side / ppc, (y - top) / ppc
    cloth = (out < wide - taper * down) & (out > -20) | (out > wide + 1) & (out < wide + 6) & (down < 8)
    got = m.edge(cloth.astype(np.uint8), np.array([mid + side * wide * ppc, top]), mid, side, ppc)
    if abs(got - wide) >= 0.2:
        return f"(4) the body's edge {wide:.2f} cm out, read {got:.2f}"
    turn, long_ = r.uniform(0, 2 * np.pi), r.uniform(5, 12)
    d, n = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
    line = np.linspace(0, long_, 300)[:, None] * d * ppc
    way = m.lie(line, line[0] - 0.35 * n * ppc, line[-1] + 0.35 * n * ppc, ppc)      # corners rounded off the line
    return None if way @ d > np.cos(np.radians(1)) else f"(5) the lower edge's way is {np.degrees(np.arccos(way @ d)):.1f} deg off"


def wrong(m, r):
    """what is wrong with the reading of one random tee by module m; None"""
    d = tee(r)
    C = (d["total"], d["length"], d["chest"])
    front = photo(r, d)
    both, why = m.read({"front": front, "back": photo(r, d)} if r.integers(2) else {"front": front}, *C)
    if both is None or abs(both["width"] - d["width"]) > 1 or abs(both["cap"] - d["cap"]) > 1.3:
        return f"(1) {d['width']:.1f} wide, cap {d['cap']:.1f}, {d['hidden']:.1f} hidden, read {both}: {why}"
    turned, _ = m.read({"front": front[:, ::-1]}, *C)
    if turned is None or max(abs(turned[k] - both[k]) for k in both) > 0.3:
        return f"(3) {both}, mirrored {turned}"
    steep = dict(d, tilt=np.radians(65))
    q = points(steep)
    shown = 2 * (q["outer"] + 12 * (q["low"] - q["outer"]) / d["cuff"])[0]
    cases = {"the lower edge does not show": {"front": photo(r, steep, covered=(True, True))}, "no garment": {"front": photo(r, d, floor=245.0)},
             "left and right differ": {"front": photo(r, d, dict(d, cap=d["cap"] - 4))}, "front and back differ": {"front": front, "back": photo(r, dict(d, cap=d["cap"] - 4))},
             "one sleeve only": {"front": photo(r, d, covered=(False, True))}, "past the tip": {"front": front},
             "an edge of 1 cm": {"front": photo(r, short_edge(d))},
             "a bat wing: no corner": {"front": photo(r, dict(d, bat=True))},
             "it runs down the body": {"front": photo(r, down_edge(d))}}
    for name, photos in cases.items():
        chest = shown + r.uniform(12, 18) if name == "the lower edge does not show" else d["chest"] + 45 * (name == "past the tip")      # the first: sides rolled far back, as on m7331028
        got, why = m.read(photos, *C[:2], chest)
        if got is not None or not why:
            return f"(2) {name}: read {got}, {why}"
    flat = dict(d, hidden=0.0)
    got, why = m.read({"front": photo(r, flat)}, *C[:2], d["chest"] - r.uniform(3, 6))
    if got is None or abs(got["width"] - d["width"]) > 1 or abs(got["cap"] - d["cap"]) > 1.3:
        return f"(2) a body wider than the chart: {d['width']:.1f} wide, cap {d['cap']:.1f}, read {got}: {why}"
    return None


def short_edge(d):
    """the same tee, its body over all but 1 cm of the sleeve's lower edge"""
    p = points(d)
    whole = np.linalg.norm(p["low"] - p["under"])
    return dict(d, hidden=(p["low"][0] - p["under"][0]) * (whole - 1) / whole)


def down_edge(d):
    """the same tee, its sleeves hanging so that their lower edge goes towards the body by a third of its length"""
    along = np.arctan2(d["width"] - d["cuff"], d["length"] - d["cap"])
    return dict(d, tilt=np.arccos(1 / 3) + along, hidden=1.0)


def first(m, seed, n):
    for k in range(n):
        try:
            said = edge_wrong(m, np.random.default_rng([seed, k])) or wrong(m, np.random.default_rng(1000 * seed + k))
        except Exception as e:      # a planted fault may stop the program: that is seen too
            said = repr(e)
        if said:
            return f"case {k}: {said}"
    return None


def planted(job):
    """what the test says of the module with one fault in it"""
    (old, new), seed = job
    assert SOURCE.count(old) == 1, old
    m = types.ModuleType("planted")
    exec(SOURCE.replace(old, new), m.__dict__)
    return new, first(m, seed, CASES)


def clean(job):
    return "", first(short_sleeve, job[1], CASES)


def run(job):
    return clean(job) if job[0] is None else planted(job)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        got = list(pool.map(run, [(None, seed), *((f, seed) for f in FAULTS)]))
    if got[0][1]:
        sys.exit(f"seed {seed} {got[0][1]}")
    for new, said in got[1:]:
        print("caught:" if said else "NOT CAUGHT:", new[:60].replace("\n", " "), "|", (said or "")[:110])
    if not all(said for _, said in got[1:]):
        sys.exit(f"seed {seed}: a planted fault passed")
    print(f"seed {seed}: ok")
