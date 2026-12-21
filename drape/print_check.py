"""Is each print as big as the photo's, and in the same place? Measured afresh on the finished texture and on the flat-lay
photos, so that a slip in the code that placed it (to_back, the back neck, the hem anchor) shows (blind judges, 2026-12-16:
the back print sat 1.3 cm sideways and 1.5 cm towards the neck, and its size alone was checked).

On both sides the same reading: ink is cloth far from the garment's own colour (Lab distance over INK), opened by 0.3 cm,
in pieces of 2 cm2 or more, inside the body (3 cm in from its sides and hem, below the neck opening). A print is the box
round all ink on one side. Its place is measured from the middle line, from the shoulder-neck line and from the hem.
Limits (drape/JUDGING.md): width and height within max(5 %, 0.5 cm), the places within 1.0 cm; the photo's length scale
and its body's width (the chart's chest) within 5 % of each other, else the photo cannot be measured.
Across, the photo is read as shares of its body's width times the chart's chest: what is 4 % within the scale's limit
was 4 % of a 31 cm print (m7870287, user 2026-12-21).
"""
import os
import numpy as np
from scipy import ndimage as nd
import in_round
import prints
from laid_sleeves import SCALE_PCT, beside_body, laid_points, seller_value, sleeve_scale

INK, FAINT, OPEN_CM, LEAST_CM2, IN_CM, GROUP_CM = 25.0, 10.0, 0.3, 2.0, 3.0, 2.0
SIZE_PCT, SIZE_CM, PLACE_CM, SIDES_PCT = 5.0, 0.5, 1.0, 10.0
LOWER = 20.0      # read as well as INK, still over the photo's creases (Lab 10)
FOLD_CM = 3.0      # a fold's shade is narrower: 1.3 cm beside m7779210's sleeve, dark enough for LOWER
SHARE = True      # across, a print is its share of the body's width on the photo (photo_side)


def lab(rgb):
    """CIE Lab of sRGB 0..255, D65"""
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / [0.9505, 1.0, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ink_boxes(rgb, body, cm, far_lab=None):
    """[(x0, y0, x1, y1) px] a box round each print in `body` (bool) of an image at `cm` px a cm: ink pieces of LEAST_CM2
    or more, those within GROUP_CM of each other taken as one print (one box round all of a side's ink let a second print
    go missing or change sides: outside review, 2026-12-19)"""
    L = lab(rgb)
    far = np.linalg.norm(L - np.median(L[body], 0), axis=-1) > (far_lab or INK)
    ink = nd.binary_opening(far & body, np.ones((max(int(OPEN_CM * cm), 1),) * 2))
    lab_, n = nd.label(ink)
    big = np.nonzero(np.bincount(lab_.ravel(), minlength=n + 1)[1:] >= LEAST_CM2 * cm * cm)[0] + 1
    ink = np.isin(lab_, big)
    groups, n = nd.label(nd.binary_dilation(ink, iterations=max(int(GROUP_CM * cm / 2), 1)))
    boxes = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(ink & (groups == k))
        if len(xs):
            boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def places(box, cm, mid, top, hem, sign):
    """a box in px as cm: width, height, its middle's offset from the middle line (sign: +1 when x runs as the pattern's),
    its top below the shoulder-neck line, its bottom above the hem"""
    x0, y0, x1, y1 = box
    return {"width": (x1 - x0) / cm, "height": (y1 - y0) / cm, "middle": sign * ((x0 + x1) / 2 - mid) / cm,
            "from_neck": (y0 - top) / cm, "from_hem": (hem - y1) / cm}


def run_at(row, x):
    """the length in px of the run of cloth in `row` through column x"""
    a, b = x, x
    while a > 0 and row[a - 1]:
        a -= 1
    while b < len(row) - 1 and row[b + 1]:
        b += 1
    return b - a + 1


def body_width(m, mid, hem, cm, L):
    """(the body's width in cm, its middle line as x = a + b*y px): the median run of cloth through the middle, and a
    line fitted through the runs' middles, a tenth to four tenths of the length up from the hem (prints.body_runs; higher, a short sleeve
    joins it; low, a cuff laid by the hem widens it). A sleeve or cuff laid against the body only widens the run: then (None, None)"""
    runs = prints.body_runs(m, mid, hem, cm, L)
    widths = [b - a + 1 for a, b, _ in runs]
    if max(widths) / min(widths) - 1 > SIDES_PCT / 100:      # long sleeves laid along the body: the run widens all the way down
        return None, None                                     # and no row holds the body alone (outside review, 2026-12-19)
    c = np.array([((a + b) / 2, y) for a, b, y in runs])
    return np.median(widths) / cm, np.polyfit(c[:, 1], c[:, 0], 1)[::-1]      # the body's sides are read on many rows; the neck's
    # middle on a back photo is a dip of a few px, lopsided (it was 0.6 cm off the body's: outside review, 2026-12-19)


def mask_width(m, mid, hem, cm, L, hem_cm, hem_px):
    """(why not, body width cm, middle line) read from the mask alone, refused when sleeves may lie beside the body"""
    body_w, line = body_width(m, mid, hem, cm, L)
    near = run_at(m[int(hem - 0.03 * L * cm)], int(mid)) / cm
    hem_cm = hem_px / cm if hem_px else hem_cm          # the hem's two points read on the front photo, or the front's hem
    if not hem_cm:          # without it, sleeves laid beside the body to the hem would pass for the body (outside review)
        return "no hem width (flat_points hem_x, or the front photo's) to tell the body's sides from sleeves beside it", None, None
    if near / hem_cm - 1 > SIDES_PCT / 100:      # sleeves laid straight down beside the body to the hem widen every row alike
        return f"the cloth by the hem is {near:.1f} cm wide, the hem {hem_cm:.1f}: sleeves lie beside the body", None, None
    if body_w is None:
        return "the body's sides cannot be told from the sleeves laid along them: its scale cannot be checked", None, None
    return None, body_w, line


def neck_top(m, L, nw):
    """(the shoulder-neck line's y, the neck opening's middle x) in px, or (None, why)"""
    cols = np.nonzero(m.any(0))[0]
    top_of = np.full(m.shape[1], np.inf)
    top_of[cols] = m[:, cols].argmax(0)
    guess = (np.nonzero(m.any(1))[0][-1] - top_of.min()) / L
    x1 = int(np.argmin(top_of))
    far = np.abs(np.arange(m.shape[1]) - x1)
    other = np.where((far > 0.6 * nw * guess) & (far < 1.6 * nw * guess), top_of, np.inf)
    x2 = int(np.argmin(other))
    if not np.isfinite(other[x2]):
        return None, "no second shoulder-neck point: the neck cannot be read"
    a_, b_ = sorted((x1, x2))
    top = (top_of[x1] + top_of[x2]) / 2
    dip = np.nonzero(top_of[a_:b_ + 1] > top + 0.5 * (top_of[a_:b_ + 1].max() - top))[0] + a_
    return top, (dip[0] + dip[-1]) / 2          # the neck opening's middle at half its depth: the shoulder-neck points lie
    # on flat tops, where the highest column is any of a dozen


def photo_side(rgb, m, size, neck, sign, front, hem_cm=None, hem_px=None, laid=None, turned=None, ink=None):
    """(the print's places in a flat-lay photo, px a cm) or (None, why). m: the garment's mask; size the chart's size
    (총장, 가슴단면), neck the chart's neck. The shoulder-neck line is the highest cloth either side of the neck; the
    middle line the body's (body_width); the scale is the length's (shoulder-neck to hem), checked against the chart's
    chest by the median width through the middle line (the widest run at one height took in sleeves laid against the body:
    outside review, 2026-12-19), or, with sleeves laid along the body, by the seller's sleeve length (sleeve_scale), or, where the
    body is narrower than the chart's and turned(body's width cm, px a cm) says it is seen in the round (in_round.py), by that"""
    L, nw = size["총장"], neck.get("width_cm", 16.0)
    top, mid = neck_top(m, L, nw)
    if top is None:
        return None, mid
    hem = np.nonzero(m[:, int(mid)])[0][-1] + 1
    cm, want = (hem - top) / L, size["가슴단면"]
    why, body_w, line = mask_width(m, mid, hem, cm, L, hem_cm, hem_px)
    sides = None
    bare = run_at(m[int(hem - 0.03 * L * cm)], int(mid)) / cm      # below the cuffs of sleeves that end above the hem
    if laid:
        beside = beside_body(prints.body_runs(m, mid, hem, cm, L), laid["sleeves"], cm)
        laid["beside"] = beside      # for the back, which has no points
    else:      # whatever the sum: a narrow body and its sleeves may come to the chart's; only a long sleeve reaches the hem
        beside = not why and size.get("소매길이", L) > 0.5 * L and body_w / bare - 1 > SIDES_PCT / 100
    round_ = bool(not why and turned and body_w < want and abs(body_w / want - 1) * 100 > SCALE_PCT and turned(body_w, cm))
    if not why and not round_ and abs(body_w / want - 1) * 100 > SCALE_PCT:
        why = f"the photo's body is {body_w:.1f} cm wide at its length's scale, the chart's chest {want}: scales {SCALE_PCT:.0f} % apart"
    if not why and beside and not laid:
        why = f"the body is {body_w:.1f} cm wide, {bare:.1f} by the hem: sleeves may lie beside it, and no sleeve length tells the scale"
    if laid and (body_w is None or beside):      # a body off the chart's chest is refused, unless it is sleeves straight down
        body_w = None      # beside it that widen every row alike, the bare body under their cuffs (outside review, 2026-12-21)
        why, line, sides = sleeve_scale(m, cm, mid, top, laid)
    if why:
        return None, why
    y, x = np.mgrid[:m.shape[0], :m.shape[1]]
    deep = (neck.get("front_depth_cm", 9.0) if front else neck.get("back_depth_cm", 3.0)) + (neck.get("rib_cm") or 2.0) + 1.5
    opening = (np.abs(x - mid) < (nw / 2 + 2) * cm) & (y < top + deep * cm)          # the neck and what shows through it (a label)
    if sides:
        inside = (x > sides[0][0] + sides[0][1] * y + IN_CM * cm) & (x < sides[1][0] + sides[1][1] * y - IN_CM * cm)
    else:
        inside = np.abs(x - mid) < ((body_w if round_ else want) / 2 - IN_CM) * cm
    body = nd.binary_erosion(m, iterations=int(IN_CM * cm)) & inside & (y < hem - IN_CM * cm) & ~opening
    found = ink_boxes(rgb, body, cm, ink)
    # not read at FAINT here: a photo's creases and shade reach Lab 10 (a 1 x 5 cm crease on m7870287's front)
    at = lambda b: line[0] + line[1] * (b[1] + b[3]) / 2          # the middle line at the print's height: a garment laid askew
    k = want / body_w if body_w and SHARE and not round_ else 1.0      # across, a print is the share of the body's width it is on the photo: m7870287's
    # back is 57.8 cm wide at its length's scale, the chart's chest 56, and its print came out 4 % wide (user 2026-12-21)
    return [dict(p, width=p["width"] * k, middle=p["middle"] * k) for p in (places(b, cm, at(b), top, hem, sign) for b in found)], cm


def made_side(tex, uv, UV, pid, names, front, step=0.1, ink=None):
    """the print's places on the finished texture, read on a grid of `step` cm over the pattern's torso panels of one side
    (pattern cm: x from the middle, y up from the hem). The texture is found from the mesh's own texture coordinates"""
    H, W = tex.shape[:2]
    mine = [k for k, n in enumerate(names) if n.endswith("ftorso" if front else "btorso")]
    top = max(UV[pid == k, 1].max() for k in mine)
    half = max(np.abs(UV[pid == k, 0]).max() for k in mine)
    gy, gx = np.mgrid[top:0:-step, -half:half:step]
    rgb = np.zeros(gx.shape + (3,))
    inside = np.zeros(gx.shape, bool)
    for k in mine:
        s = pid == k
        A = np.linalg.lstsq(np.c_[UV[s], np.ones(s.sum())], uv[s], rcond=None)[0]      # the panel's place in the texture
        P = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)] @ A
        side = (gx > 0) == (UV[s, 0].mean() > 0)
        px = np.clip((P[:, 0] * W).astype(int), 0, W - 1).reshape(gx.shape)
        py = np.clip(((1 - P[:, 1]) * H).astype(int), 0, H - 1).reshape(gx.shape)
        rgb[side] = tex[py[side], px[side]]
        inside |= side & panel_inside(UV[s], gx, gy)
    cm = 1 / step
    body = nd.binary_erosion(inside, iterations=int(IN_CM * cm)) & (gy > IN_CM)
    # grid rows run down from the top: px row r is y = top - r*step, column c is x = -half + c*step
    found = [places(b, cm, half * cm, 0, top * cm, 1) for b in ink_boxes(rgb, body, cm, ink)]
    faint = len(ink_boxes(rgb, body, cm, FAINT)) > len(found)      # the texture's light is even: a print nearer the cloth's colour
    return found, faint                                            # than INK shows here (one on the photo would not be seen)


def panel_inside(pts, gx, gy, step=0.5):
    """the grid points covered by a panel's mesh vertices (pts, pattern cm): every point within step of one"""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(np.c_[gx.ravel(), gy.ravel()], distance_upper_bound=step)
    return np.isfinite(d).reshape(gx.shape)


def settled(made_at, photo_at):
    """the two sides' prints, read at INK and at LOWER both. They must agree at INK, and what is FOLD_CM wide or more at LOWER
    must be on both sides: a panel in the cloth's own hue behind a word went missing while the word agreed (outside review, 2026-12-21). Where they agree at LOWER only, that stands if one side showed the same
    extent at INK: then the ink lies about there, whole on one side and in parts on the other (a stroke of m6120599's letters). If not,
    fainter ink round a print hides where in it the print is"""
    high, low = [(made_at(k), photo_at(k)) for k in (INK, LOWER)]
    agree = [all(r[5] for r in compare(*q)) for q in (high, low)]
    if agree[0]:
        return high if agree[1] or not alone(*low) and not alone(*low[::-1]) else low
    if agree[1] and any(q and np.abs(extent(q) - extent(low[0])).max() <= PLACE_CM for q in high):
        return low
    return high


def alone(some, others):
    """is one of these prints, wider than a fold's shade both ways, on the one side only?"""
    return any(min(p["width"], p["height"]) >= FOLD_CM and not any(all(r[5] for r in compare([p], [q])) for q in others) for p in some)


def extent(prints_):
    """the box round all of a side's prints: left, right, below the shoulder-neck line, above the hem (cm)"""
    q = np.array([(p["middle"] - p["width"] / 2, -p["middle"] - p["width"] / 2, p["from_neck"], p["from_hem"]) for p in prints_])
    return q.min(0)


def compare(made, photo):
    """[(what, made, photo, difference, limit, ok)] for one side's prints, each paired with the photo's nearest; a different
    number of prints fails"""
    if len(made) != len(photo):
        return [("prints", len(made), len(photo), None, None, False)]
    out, left = [], list(photo)
    for i, m in enumerate(made):
        ph = min(left, key=lambda q: np.hypot(q["middle"] - m["middle"], q["from_neck"] - m["from_neck"]))
        left.remove(ph)
        for k in m:
            d = m[k] - ph[k]
            lim = max(SIZE_PCT / 100 * ph[k], SIZE_CM) if k in ("width", "height") else PLACE_CM
            out.append((f"print {i + 1} {k}", m[k], ph[k], d, lim, abs(d) <= lim))
    return out


def check(name, root="."):
    """{"pass", "sides": {side: [(what, made, photo, difference, limit, ok)] or a reason}} for products/<name> and
    drape/out_<name>. A side whose photo cannot be measured passes only when the finished texture has no print there; a print too near
    the cloth's colour to be read on the photo fails (it could be anywhere)"""
    import json
    from PIL import Image
    from cloth_mask import cloth_mask
    d, o = f"{root}/products/{name}", f"{root}/drape/out_{name}"
    P = json.load(open(f"{d}/flat_points.json", encoding="utf-8"))
    chart = json.load(open(f"{d}/chart.json", encoding="utf-8"))
    page = json.load(open(f"{d}/page.json", encoding="utf-8")) if os.path.exists(f"{d}/page.json") else {}
    size = next(iter(chart["sizes"].values()))
    pat = json.load(open(f"{root}/drape/{name}.json", encoding="utf-8"))
    names = list(pat.get("pattern", pat)["panels"])
    tex = np.asarray(Image.open(f"{o}/flat/tex.png").convert("RGB"), float)
    uv, UV, pid = np.load(f"{o}/flat/tex_uv.npz")["uv"], np.load(f"{o}/draped.npz")["UV"] * 100, np.load(f"{o}/box_mesh.npz")["pid"]
    out, ok, hem_cm, front_body, joined = {}, True, None, None, False
    for side, front in (("front", True), ("back", False)):
        made, faint = made_side(tex, uv, UV, pid, names, front)
        if faint:
            out[side], ok = "a print nearer the cloth's colour than the photo can be read at (Lab 10 to 25): it cannot be checked", False
            continue
        if side == "back" and P.get("back") == P.get("front"):      # no back photo: the back was mirrored from the front
            out[side], ok = "no back photo", ok and not made
            continue
        a = np.asarray(Image.open(f"{d}/{P[side]}").convert("RGB")).astype(int)
        hem_px = (P["hem_x"][1] - P["hem_x"][0]) if front and P.get("hem_x") else None
        laid = laid_points(P, page, size["총장"]) if front else None
        seen = {}

        def turned(body_w, cm):
            seen["body"] = body_w if front and in_round.shoulders(P, size, cm) else None
            return bool(seen["body"]) if front else in_round.same_body(body_w, front_body)
        m = cloth_mask(a)[0]
        look = lambda ink: photo_side(a, m, size, chart.get("neck", {}), 1 if front else -1, front, hem_cm, hem_px, laid, turned, ink)
        photo, why = look(INK) if front or not joined else (None, "sleeves lie beside the body on the front photo, and no point tells where on the back")
        if photo is not None:
            made, photo = settled(lambda ink: made_side(tex, uv, UV, pid, names, front, ink=ink)[0], lambda ink: look(ink)[0])
        front_body = seen.get("body") if front else front_body
        joined = bool(laid and laid.get("beside"))
        hem_cm = hem_px / why if front and hem_px and photo is not None else hem_cm
        if photo is None:
            out[side] = why + ("" if not made else f"; the garment has {len(made)} print(s) here that cannot be checked")
            ok = ok and not made
            continue
        rows = compare(made, photo)
        out[side] = [[r[0]] + [None if v is None else round(float(v), 2) for v in r[1:5]] + [bool(r[5])] for r in rows] or "no print on either"
        ok = ok and all(r[5] for r in rows)
    return {"pass": bool(ok), "sides": out}


if __name__ == "__main__":
    import json, sys
    r = check(sys.argv[1])
    for side, rows in r["sides"].items():
        for row in (rows if isinstance(rows, list) else [[rows]]):
            print(side, *row)
    if len(sys.argv) > 3 and sys.argv[2] == "--json":
        json.dump(r, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("print check:", "pass" if r["pass"] else "FAIL")
    sys.exit(0 if r["pass"] else 1)
