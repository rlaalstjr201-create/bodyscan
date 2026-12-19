"""Is each print as big as the photo's, and in the same place? Measured afresh on the finished texture and on the flat-lay
photos, so that a slip in the code that placed it (to_back, the back neck, the hem anchor) shows (blind judges, 2026-12-16:
the back print sat 1.3 cm sideways and 1.5 cm towards the neck, and its size alone was checked).

On both sides the same reading: ink is cloth far from the garment's own colour (Lab distance over INK), opened by 0.3 cm,
in pieces of 2 cm2 or more, inside the body (3 cm in from its sides and hem, below the neck opening). A print is the box
round all ink on one side. Its place is measured from the middle line, from the shoulder-neck line and from the hem.
Limits (drape/JUDGING.md): width and height within max(5 %, 0.5 cm), the places within 1.0 cm; the photo's length scale
and its body's width (the chart's chest) within 5 % of each other, else the photo cannot be measured.
"""
import os
import numpy as np
from scipy import ndimage as nd

INK, FAINT, OPEN_CM, LEAST_CM2, IN_CM, GROUP_CM = 25.0, 10.0, 0.3, 2.0, 3.0, 2.0
SIZE_PCT, SIZE_CM, PLACE_CM, SCALE_PCT, SIDES_PCT = 5.0, 0.5, 1.0, 5.0, 10.0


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
    """(the body's width in cm, its middle line as x = a + b*y px): the narrowest run of cloth through the middle, and a
    line fitted through the runs' middles, a tenth to four tenths of the length up from the hem (higher, a short sleeve
    joins it; low, a cuff laid by the hem widens it). A sleeve or cuff laid against the body only widens the run: then (None, None)"""
    widths, centres = [], []
    for up in np.arange(0.03, 0.41, 0.025) * L:
        row = m[int(hem - up * cm)]
        a, b = int(mid), int(mid)
        while a > 0 and row[a - 1]:
            a -= 1
        while b < len(row) - 1 and row[b + 1]:
            b += 1
        widths.append((b - a + 1) / cm)
        centres.append(((a + b) / 2, hem - up * cm))
    if max(widths) / min(widths) - 1 > SIDES_PCT / 100:      # long sleeves laid along the body: the run widens all the way down
        return None, None                                     # and no row holds the body alone (outside review, 2026-12-19)
    c = np.array(centres)
    return min(widths), np.polyfit(c[:, 1], c[:, 0], 1)[::-1]      # the body's sides are read on many rows; the neck's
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


def sleeve_scale(m, cm, mid, top, laid):
    """(why not, middle line x = a + b*y, the body's visible half width cm) for a photo whose long sleeves lie down beside
    the body and hide its sides (m7779210, user 2026-12-20): the length's scale is checked by each sleeve's length, its
    shoulder point S to its outer cuff corner Co (flat_points, both on the outline), against the seller's 소매길이 (page.json,
    not the chart: the chart's cuff was measured on this photo at this scale, outside review 2026-12-20)"""
    for S, Co in laid["sleeves"]:
        for p in (S, Co):
            row = np.nonzero(m[int(p[1])])[0]
            edge = (row.min() if p[0] < mid else row.max()) if row.size else -1e9
            if abs(p[0] - edge) > cm:
                return f"the sleeve point {p} is not on the outline (its edge at x {edge}): the sleeve cannot be measured", None, None
        got = np.hypot(S[0] - Co[0], S[1] - Co[1]) / cm
        if abs(got / laid["seller"] - 1) * 100 > SCALE_PCT:
            return f"a sleeve is {got:.1f} cm long at the length's scale, the seller's {laid['seller']}: scales {SCALE_PCT:.0f} % apart", None, None
    (h0, hy), (h1, _) = laid["hem"]
    b = ((h0 + h1) / 2 - mid) / (hy - top)
    sides = [np.array([S[0] - (Ci[0] - S[0]) / (Ci[1] - S[1]) * S[1], (Ci[0] - S[0]) / (Ci[1] - S[1])]) for S, Ci in laid["inner"]]
    return None, np.array([mid - b * top, b]), sides          # the body's sides: the sleeves' inner edges, shoulder to inner
    # cuff corner (the rib hem is narrower than the body: cut to its width, a print 17-21 cm out was never read, outside review)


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


def photo_side(rgb, m, size, neck, sign, front, hem_cm=None, hem_px=None, laid=None):
    """(the print's places in a flat-lay photo, px a cm) or (None, why). m: the garment's mask; size the chart's size
    (총장, 가슴단면), neck the chart's neck. The shoulder-neck line is the highest cloth either side of the neck; the
    middle line the body's (body_width); the scale is the length's (shoulder-neck to hem), checked against the chart's
    chest by the narrowest width through the middle line (the widest run at one height took in sleeves laid against the body:
    outside review, 2026-12-19), or, with sleeves laid along the body, by the seller's sleeve length (sleeve_scale)"""
    L, nw = size["총장"], neck.get("width_cm", 16.0)
    top, mid = neck_top(m, L, nw)
    if top is None:
        return None, mid
    hem = np.nonzero(m[:, int(mid)])[0][-1] + 1
    cm, want = (hem - top) / L, size["가슴단면"]
    why, body_w, line = mask_width(m, mid, hem, cm, L, hem_cm, hem_px)
    sides = None
    if why and laid:
        why, line, sides = sleeve_scale(m, cm, mid, top, laid)
    elif not why and abs(body_w / want - 1) * 100 > SCALE_PCT:
        why = f"the photo's body is {body_w:.1f} cm wide at its length's scale, the chart's chest {want}: scales {SCALE_PCT:.0f} % apart"
    if why:
        return None, why
    y, x = np.mgrid[:m.shape[0], :m.shape[1]]
    deep = (neck.get("front_depth_cm", 9.0) if front else neck.get("back_depth_cm", 3.0)) + (neck.get("rib_cm") or 2.0) + 1.5
    opening = (np.abs(x - mid) < (nw / 2 + 2) * cm) & (y < top + deep * cm)          # the neck and what shows through it (a label)
    if sides:
        inside = (x > sides[0][0] + sides[0][1] * y + IN_CM * cm) & (x < sides[1][0] + sides[1][1] * y - IN_CM * cm)
    else:
        inside = np.abs(x - mid) < (want / 2 - IN_CM) * cm
    body = nd.binary_erosion(m, iterations=int(IN_CM * cm)) & inside & (y < hem - IN_CM * cm) & ~opening
    found = ink_boxes(rgb, body, cm)
    # not read at FAINT here: a photo's creases and shade reach Lab 10 (a 1 x 5 cm crease on m7870287's front)
    at = lambda b: line[0] + line[1] * (b[1] + b[3]) / 2          # the middle line at the print's height: a garment laid askew
    return [places(b, cm, at(b), top, hem, sign) for b in found], cm


def made_side(tex, uv, UV, pid, names, front, step=0.1):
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
    found = [places(b, cm, half * cm, 0, top * cm, 1) for b in ink_boxes(rgb, body, cm)]
    faint = len(ink_boxes(rgb, body, cm, FAINT)) > len(found)      # the texture's light is even: a print nearer the cloth's colour
    return found, faint                                            # than INK shows here (one on the photo would not be seen)


def panel_inside(pts, gx, gy, step=0.5):
    """the grid points covered by a panel's mesh vertices (pts, pattern cm): every point within step of one"""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(np.c_[gx.ravel(), gy.ravel()], distance_upper_bound=step)
    return np.isfinite(d).reshape(gx.shape)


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


def seller_value(page, key, idx, L):
    """the seller's `key` for the idx-th size of the page's size table (page.json), its row checked by 총장 == L, or None"""
    for t in page.get("tables", []):
        head = t[0] if t else []
        rows = [r for r in t[1:] if len(r) == len(head)]
        if key not in head or "총장" not in head or idx >= len(rows):
            continue
        r = dict(zip(head, rows[idx]))
        try:
            if abs(float(r["총장"]) - L) <= 0.5:
                return float(r[key])
        except ValueError:
            continue
    return None


def laid_points(P, page, L):
    """the front photo's sleeves (S, Co each), hem ends and the seller's sleeve length, or None"""
    sl = [P.get(f"sleeve_image_{s}", {}) for s in ("left", "right")]
    seller = seller_value(page, "소매길이", 0, L)
    if seller is None or not all(q.get("S") and q.get("Co") and q.get("Ci") for q in sl) or not (P.get("hem_x") and P.get("hem_y")):
        return None
    return {"sleeves": [(q["S"], q["Co"]) for q in sl], "inner": [(q["S"], q["Ci"]) for q in sl],
            "hem": [(P["hem_x"][0], P["hem_y"]), (P["hem_x"][1], P["hem_y"])], "seller": seller}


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
    out, ok, hem_cm = {}, True, None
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
        photo, why = photo_side(a, cloth_mask(a)[0], size, chart.get("neck", {}), 1 if front else -1, front, hem_cm, hem_px, laid)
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
