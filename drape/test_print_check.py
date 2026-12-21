"""print_check.py on drawn tees: a flat-lay photo (a tee's outline on a light floor, its prints boxes of another colour, the
photo at its own scale and a little off the middle) and the finished garment drawn the same (two torso panels as a mesh
of pattern points, their texture placed as flat_texture.py places it, at a random place and scale in the texture).
  (1) property: prints drawn where the photo has them pass, front and back, on random tees, prints and scales
  (2) property: a print made 1.2 times as big, or moved 2 cm (sideways, up or down), fails
  (3) property: a photo whose body is not the chart's chest wide at its length's scale, or whose sleeves lie along the body
      or down beside it to the hem (FAULT=together: their length taken for right; FAULT=slim: 1.2 cm of them, no points; FAULT=bow) (wider there than the hem's points), so that its width cannot be read, is not measured
  (4) property: with two prints on a side, the chest logo on the other side or missing fails (outside review, 2026-12-19)
  (5) property: a print too near the cloth's colour to be read on the photo is reported (it could be anywhere)
  (6) property: with long sleeves laid down beside the body, each sleeve's length (shoulder point to outer cuff corner, on
      the outline) checks the scale against the seller's sleeve length: the same print passes, moved 2 cm fails; a seller's
      sleeve 12 % longer or a point off the outline is refused (m7779210's knit, user 2026-12-20)
  (7) property: a photo whose body is up to 4.5 % wider or narrower than the chart's chest at its length's scale is read
      across as shares of its width: a print's width and its middle's offset come out times chest / that width (user 2026-12-21)
  (8) property: a body 0.65 to 0.9 of the chart's with the shoulders of the chart (a garment photographed in the round) is measured at
      the length's scale: the same print passes, 1.2 times as big or moved 2 cm fails; with shoulders 8 % or more off, or a back
      8 % wider than such a front, it is refused. FAULT=anyround takes every narrow body for one in the round
  (9) property: a print a hair under the ink's limit on the photo and a hair over it on the garment passes, a missing one fails; FAULT=once
      compares at the one limit; a word on a panel fainter than that must agree, the panel too (FAULT=lower)
Planted faults that must fail: FAULT=mirror (the photo's sides taken the wrong way round), FAULT=loose (the place limit
3 cm), FAULT=onebox (one box round all of a side's ink), FAULT=cm (the photo read across at its length's scale). Run: python drape/test_print_check.py <seed>"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import in_round as ir
import print_check as pc

FAULT = os.environ.get("FAULT", "")
if FAULT == "loose":
    pc.PLACE_CM = 3.0
if FAULT == "onebox":
    pc.GROUP_CM = 200.0
if FAULT == "cm":
    pc.SHARE = False
CLOTH, INK, FLOOR, TONE = np.array([120, 20, 45]), np.array([30, 30, 30]), np.array([236, 237, 239]), np.array([80, 10, 30])


def photo(r, L, chest, neck, boxes, cm, flip=1, chest_photo=None, long=False, straight=False, up=0.0, show=5.0, bow=0.0):
    """(rgb, mask): a tee laid flat, L cm long (shoulder-neck to hem), its body chest cm wide; boxes (x0, y0, x1, y1) in cm,
    x from the middle as the pattern's (the photo's x is flip times it), y down from the shoulder-neck line"""
    chest_photo = chest_photo or chest
    H, W = int((L + 30) * cm), int((chest_photo + 60) * cm)
    mid, top = W / 2 + r.uniform(-4, 4) * cm, 12 * cm
    y, x = np.mgrid[:H, :W].astype(float)
    X, Y = (x - mid) / cm, (y - top) / cm
    dip = np.where(np.abs(X) < neck / 2, 2.4 * np.sqrt(np.clip(1 - (2 * X / neck) ** 2, 0, 1)), (np.abs(X) - neck / 2) * 0.25)
    body = (Y >= dip) & (np.abs(X) <= chest_photo / 2) & (Y <= L)
    sleeves = (Y >= dip) & (np.abs(X) > chest_photo / 2) & (np.abs(X) < chest_photo / 2 + 20) & (Y < 6 + (np.abs(X) - chest_photo / 2) * 0.6)
    if long:      # long sleeves laid down along the body, a cuff by the hem
        sleeves = (Y >= dip) & (np.abs(X) > chest_photo / 2) & (np.abs(X) < chest_photo / 2 + 3 + 0.2 * Y) & (Y < L - 3)
    if straight:      # long sleeves 5 cm wide laid straight down beside the body to the hem (outside review, 2026-12-19)
        sleeves = (Y >= dip) & (np.abs(X) > chest_photo / 2) & (np.abs(X) < chest_photo / 2 + show + bow * np.sin(np.pi * np.clip(Y / L, 0, 1))) & (Y <= L - up)      # cuffs `up` cm above the hem
    m = body | sleeves
    rgb = np.where(m[..., None], CLOTH, FLOOR).astype(float)
    for x0, y0, x1, y1 in boxes:
        rgb[(flip * X >= x0) & (flip * X < x1) & (Y >= y0) & (Y < y1) & m] = INK
    return rgb.astype(int), m


def made(r, L, chest, boxes, front=True, ink=INK, step=0.5):
    """(tex, uv, UV, pid, names): two torso panels as a grid of pattern points (cm, x from the middle, y up from the hem),
    the texture of each in its own place"""
    SC = r.uniform(18, 30)
    k_ = "ftorso" if front else "btorso"
    names, UVs, pids = [f"left_{k_}", f"right_{k_}"], [], []
    for k, s in enumerate((1, -1)):
        gx, gy = np.mgrid[0:chest / 2 + 1e-9:step, 0:L + 1e-9:step]
        UVs.append(np.c_[s * gx.ravel(), gy.ravel()])
        pids.append(np.full(gx.size, k))
    UV, pid = np.concatenate(UVs), np.concatenate(pids)
    H, W = int((L + 10) * SC), int((chest + 20) * SC)
    tex = np.tile(CLOTH, (H, W, 1)).astype(float)
    places = [(r.uniform(1, 4), r.uniform(1, 4)), (chest / 2 + r.uniform(6, 9), r.uniform(1, 4))]     # each panel's corner in the texture (cm)
    uv = np.zeros((len(UV), 2))
    for k, (cx, cy) in enumerate(places):
        s = pid == k
        lx = UV[s, 0] if k == 0 else UV[s, 0] + chest / 2      # the panel's own frame, its left edge at 0
        uv[s] = np.c_[(cx + lx) * SC / W, 1 - (cy + (L - UV[s, 1])) * SC / H]
    ty, tx = np.mgrid[:H, :W].astype(float)
    for k, (cx, cy) in enumerate(places):
        X = tx / SC - cx - (0 if k == 0 else chest / 2)
        Y = ty / SC - cy                                         # down from the shoulder-neck line
        own = (X >= (0 if k == 0 else -chest / 2)) & (X < (chest / 2 if k == 0 else 0)) & (Y >= 0) & (Y < L)
        for x0, y0, x1, y1 in boxes:
            tex[own & (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)] = ink
    return tex, uv, UV, pid, names


def passes(r, L, chest, boxes, ph, front=True):
    found, faint = pc.made_side(*made(r, L, chest, boxes, front), front)
    return all(x[5] for x in pc.compare(found, ph))


def one(r, case):
    L, chest, neck, cm = r.uniform(62, 76), r.uniform(48, 60), r.uniform(14, 19), r.uniform(8, 14)
    size, nk, front = {"총장": L, "가슴단면": chest}, {"width_cm": neck}, case % 2 == 0
    w, h = r.uniform(5, 30), r.uniform(4, 30)
    x0 = r.uniform(-chest / 2 + 4, chest / 2 - 4 - w)
    y0 = r.uniform(14, max(14.1, L - 5 - h))
    box = (x0, y0, x0 + w, min(y0 + h, L - 4))
    flip = 1 if front else -1
    a, m = photo(r, L, chest, neck, [box], cm, flip)
    ph, why = pc.photo_side(a, m, size, nk, -flip if FAULT == "mirror" else flip, front, chest)
    assert ph is not None, f"case {case}: {why}"
    assert passes(r, L, chest, [box], ph, front), f"(1) case {case} ({'front' if front else 'back'}): the same print fails"
    bx, by, bh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]
    wrong = {"1.2 times": (bx - 0.6 * w, by - 0.6 * bh, bx + 0.6 * w, by + 0.6 * bh),
             "2 cm sideways": (box[0] + 2, box[1], box[2] + 2, box[3]), "2 cm down": (box[0], box[1] + 2, box[2], box[3] + 2)}
    for what, b in wrong.items():
        if b[3] > L - pc.IN_CM - 0.5 or max(abs(b[0]), abs(b[2])) > chest / 2 - pc.IN_CM - 0.5:
            continue      # would run out of the body that is looked at
        assert not passes(r, L, chest, [b], ph, front), f"(2) case {case}: the print {what} passed"
    a, m = photo(r, L, chest, neck, [box], cm, flip, chest * 0.85)
    assert pc.photo_side(a, m, size, nk, flip, front, chest * 0.85)[0] is None, f"(3) case {case}: a body 15 % narrower was measured"
    a, m = photo(r, L, chest, neck, [box], cm, flip, long=True)
    assert pc.photo_side(a, m, size, nk, flip, front, chest)[0] is None, f"(3) case {case}: sleeves along the body were measured"
    a, m = photo(r, L, chest - 10, neck, [box], cm, flip, straight=True)
    for hem in (chest - 10, None):      # the hem's width given, or none at all: both refuse
        assert pc.photo_side(a, m, size, nk, flip, front, hem)[0] is None, f"(3) case {case}: sleeves beside the body (hem {hem}) were measured"
    laid_sleeves(r, L, chest, neck, cm, size, nk, box, flip, front, case)
    shares(r, L, chest, neck, cm, size, nk, box, flip, front, case)
    return L, chest, neck, cm, size, nk


def shares(r, L, chest, neck, cm, size, nk, box, flip, front, case):
    """(7) the photo's body u wider than the chart's chest (|u| 1.5 to 4.5 %): its print read as its share of that width"""
    u = r.choice([-1, 1]) * r.uniform(0.015, 0.045)
    wide = chest * (1 + u)
    a, m = photo(r, L, chest, neck, [box], cm, flip, wide)
    ph, why = pc.photo_side(a, m, size, nk, flip, front, wide)
    assert ph is not None and len(ph) == 1, f"(7) case {case}: a body {100 * u:+.1f} % wide was not read: {ph or why}"
    want = {"width": (box[2] - box[0]) * chest / wide, "middle": (box[0] + box[2]) / 2 * chest / wide}
    for k, v in want.items():
        assert abs(ph[0][k] - v) < 2.5 / cm, f"(7) case {case}: body {100 * u:+.1f} %: the print's {k} read {ph[0][k]:.2f}, its share {v:.2f}"


def laid_of(m, cm, L, show=5):
    """the straight-sleeve photo's points as flat_points gives them: shoulder points 8 cm below the shoulder-neck line, cuff
    corners at the hem, the sleeves' inner edges 5 cm in, a rib hem 4 cm narrower than the body each side; the seller's sleeve"""
    y_s, y_h = int(12 * cm + 8 * cm), int(12 * cm + L * cm) - 1          # photo(): the shoulder-neck line at 12 cm
    (s0, s1), (c0, c1) = [(np.nonzero(m[y])[0].min(), np.nonzero(m[y])[0].max()) for y in (y_s, y_h)]
    inner = [((s0 + show * cm, y_s), (c0 + show * cm, y_h)), ((s1 - show * cm, y_s), (c1 - show * cm, y_h))]
    return {"sleeves": [((s0, y_s), (c0, y_h)), ((s1, y_s), (c1, y_h))], "inner": inner,
            "hem": [(c0 + 9 * cm, y_h), (c1 - 9 * cm, y_h)], "seller": L - 8}


def laid_sleeves(r, L, chest, neck, cm, size, nk, box, flip, front, case):
    """(6) the straight-sleeve photo with its sleeves' points and the seller's sleeve length (shoulder point 6 cm below the
    shoulder-neck line, outer cuff corner at the hem): the same print passes, moved 2 cm fails; a seller's sleeve 12 % longer
    or a shoulder point 3 cm off the outline is refused"""
    a, m = photo(r, L, chest, neck, [box], cm, flip, straight=True)
    laid = laid_of(m, cm, L)
    ph, why = pc.photo_side(a, m, size, nk, flip, front, None, None, laid)
    assert ph is not None, f"(6) case {case}: sleeves beside the body with the seller's sleeve length were not measured: {why}"
    assert passes(r, L, chest, [box], ph, front), f"(6) case {case}: the same print fails, the scale checked by the sleeves"
    b = (box[0] + 2, box[1], box[2] + 2, box[3])
    if max(abs(b[0]), abs(b[2])) < chest / 2 - pc.IN_CM - 0.5:
        assert not passes(r, L, chest, [b], ph, front), f"(6) case {case}: the print 2 cm sideways passed, the scale checked by the sleeves"
    up = r.uniform(3, 6)      # the cuffs above the hem, whose width is then the bare body's: measured too (outside review, 2026-12-21)
    a3, m3 = photo(r, L, chest, neck, [box], cm, flip, straight=True, up=up)
    ph3, why = pc.photo_side(a3, m3, size, nk, flip, front, chest, None, laid_of(m3, cm, L - up))
    assert ph3 is not None and passes(r, L, chest, [box], ph3, front), f"(6) case {case}: cuffs {up:.1f} cm above the hem: {why or 'the same print fails'}"
    for u in (0.75, 0.85, 1.15):      # the sleeves' points and length are right, the body is not the chart's: refused (outside review, 2026-12-21)
        a4, m4 = photo(r, L, chest, neck, [box], cm, flip, chest * u)
        y, w = int(20 * cm), np.nonzero(m4[int(20 * cm)])[0]
        S = [(w.min(), y), (w.max(), y)]
        ends = [(np.nonzero(m4[y + int(4 * cm)])[0].min(), y + int(4 * cm)), (np.nonzero(m4[y + int(4 * cm)])[0].max(), y + int(4 * cm))]
        own = {"sleeves": list(zip(S, ends)), "inner": list(zip(S, ends)), "hem": laid["hem"], "seller": np.hypot(S[0][0] - ends[0][0], 4 * cm) / cm}
        assert pc.photo_side(a4, m4, size, nk, flip, front, chest * u, None, own)[0] is None, f"(6) case {case}: a body {u} of the chart's was measured"
    for u in (47 / 56, 44 / 56):      # sleeves and a narrower body come to the chart's chest together (outside review, 2026-12-21)
        a5, m5 = photo(r, L, chest, neck, [(-6, 20, 6, 30)], cm, flip, chest * u, straight=True, up=up)
        own = laid_of(m5, cm, L - up)
        for what, bad in (("no sleeve length", None), ("a seller's sleeve 20 % longer", dict(own, seller=own["seller"] * 1.2))):
            if FAULT == "together":
                bad = own
            assert pc.photo_side(a5, m5, size, nk, flip, front, chest * u, None, bad)[0] is None, f"(6) case {case}: body {u:.2f} and {what}: measured"
    bent, mb = photo(r, L, chest, neck, [(-6, 20, 6, 30)], cm, flip, chest * 44 / 56, straight=True, up=up, bow=3.0)      # bowed at the elbow
    own = laid_of(mb, cm, L - up)
    bad = dict(own, seller=own["seller"] * (1.2 if FAULT != "bow" else 1))
    assert pc.photo_side(bent, mb, size, nk, flip, front, chest, None, bad)[0] is None, f"(6) case {case}: bowed sleeves of another length: measured"
    slim = dict(size, 가슴단면=chest)      # 1.2 cm of each sleeve beside the body: a print is measured at its own size, not 4 % narrow
    a6, m6 = photo(r, L, chest, neck, [box], cm, flip, straight=True, up=up, show=1.2)
    ph6, why = pc.photo_side(a6, m6, slim, nk, flip, front, chest, None, laid_of(m6, cm, L - up, 1.2) if FAULT != "slim" else None)
    assert ph6 is not None and abs(ph6[0]["width"] / (box[2] - box[0]) - 1) < 0.02, f"(6) case {case}: 1.2 cm of sleeves: {why or ph6}"
    a7, m7 = photo(r, L, chest, neck, [box], cm, flip, chest * 1.15)      # a body 15 % over the chart, its rib hem narrower, arms out
    y7 = int((12 + L - 6) * cm)
    m7[y7:, :int(m7.shape[1] / 2 - chest * 0.5 * cm)] = m7[y7:, int(m7.shape[1] / 2 + chest * 0.5 * cm):] = False
    y, w = int(20 * cm), np.nonzero(m7[int(20 * cm)])[0]
    arms = [((w.min(), y), (w.min() - 12 * cm, y + 45 * cm)), ((w.max(), y), (w.max() + 12 * cm, y + 45 * cm))]
    own = {"sleeves": arms, "inner": arms, "hem": laid["hem"], "seller": np.hypot(12, 45)}
    assert pc.photo_side(a7, m7, size, nk, flip, front, chest, None, own)[0] is None, f"(6) case {case}: a body 15 % over the chart was measured"
    side = (chest / 2 - 7.5, L / 2, chest / 2 - 4.0, L / 2 + 3)          # a mark 3.5 to 7.5 cm in from the body's side, wider than the rib hem
    if box[0] + box[2] > 0:      # on the print's other side: it lay on the print itself, one box with it
        side = (-side[2], side[1], -side[0], side[3])
    a2, m2 = photo(r, L, chest, neck, [box, side], cm, flip, straight=True)
    ph2, why = pc.photo_side(a2, m2, size, nk, flip, front, None, None, laid_of(m2, cm, L))
    assert ph2 is not None and not passes(r, L, chest, [box], ph2, front), f"(6) case {case}: a print near the body's side only on the photo passed"
    (S, Co), (S1, Co1) = laid["sleeves"]
    off = dict(laid, sleeves=[((S[0] + 3 * cm, S[1]), Co), (S1, Co1)])
    for what, bad in (("a seller's sleeve 12 % longer", dict(laid, seller=(L - 8) * 1.12)), ("a shoulder point 3 cm off the outline", off)):
        assert pc.photo_side(a, m, size, nk, flip, front, None, None, bad)[0] is None, f"(6) case {case}: {what} was measured"


def in_the_round(r):
    """(8)"""
    L, chest, neck, cm = r.uniform(64, 74), r.uniform(50, 58), r.uniform(15, 18), r.uniform(9, 13)
    size, nk = {"총장": L, "가슴단면": chest, "어깨너비": chest - 6}, {"width_cm": neck}
    u = r.uniform(0.65, 0.9)
    half = chest * u / 2 - pc.IN_CM - 1
    w, x, y = r.uniform(5, 2 * half - 3), 0.0, r.uniform(17, 25)
    box = (x - w / 2, y, x + w / 2, y + r.uniform(6, 15))
    a, m = photo(r, L, chest, neck, [box], cm, 1, chest * u)

    def points(scale):
        half_px = size["어깨너비"] * scale * cm / 2
        return {f"sleeve_image_{s}": {"S": (300 + k * half_px, 80)} for s, k in (("left", -1), ("right", 1))}
    look = lambda P: pc.photo_side(a, m, size, nk, 1, True, chest * u, None, None, lambda b, c: FAULT == "anyround" or ir.shoulders(P, size, c))
    ph, why = look(points(r.uniform(0.965, 1.035)))
    assert ph is not None and passes(r, L, chest, [box], ph), f"(8) a body {u:.2f} of the chart's, its shoulders right: {why or 'the same print fails'}"
    big = (x - 0.6 * w, y, x + 0.6 * w, y + 1.2 * (box[3] - y))
    for what, b in (("1.2 times as big", big), ("2 cm down", (box[0], y + 2, box[2], box[3] + 2))):
        assert not passes(r, L, chest, [b], ph), f"(8) the print {what} passed"
    off = 1 + r.choice([-1, 1]) * r.uniform(0.08, 0.25)
    assert look(points(off))[0] is None, f"(8) a body {u:.2f} of the chart's with shoulders {off:.2f} was measured"
    assert ir.same_body(40.0, 41.0) and not ir.same_body(43.5, 40.0) and not ir.same_body(40.0, None), "(8) the back's body is not held to the front's"


def near_ink(r):
    """(9)"""
    L, chest, neck, cm = r.uniform(64, 74), r.uniform(50, 58), r.uniform(15, 18), r.uniform(9, 13)
    size, nk = {"총장": L, "가슴단면": chest}, {"width_cm": neck}
    logo, low = (4.0, 16.0, 11.0, 20.0), (-10.0, L - 22, 10.0, L - 10)
    a, m = photo(r, L, chest, neck, [logo], cm)
    dist = lambda c: np.linalg.norm(pc.lab(c[None, None].astype(float)) - pc.lab(CLOTH[None, None].astype(float)))
    way = lambda want: CLOTH * next(k for k in np.arange(1, 0.2, -0.005) if dist(CLOTH * k) >= want)
    b, mb = photo(r, L, chest, neck, [low], cm)
    b[(b == INK).all(-1)] = way(24.0)      # the photo's print a hair under INK, the garment's a hair over
    M = made(r, L, chest, [low], ink=way(26.0))
    for what, (img, mask), want in (("the same print", (b, mb), True), ("another one, elsewhere", (a, m), False)):
        x, y = settle(M, img, mask, size, nk, chest)
        assert all(row[5] for row in pc.compare(x, y)) == want, f"(9) {what}: {len(x)} on the garment, {len(y)} on the photo"
    x, y = settle(made(r, L, chest, [(low[0] + 2.5, low[1], low[2] + 2.5, low[3])], ink=way(26.0)), b, mb, size, nk, chest)
    assert not all(row[5] for row in pc.compare(x, y)), "(9) a print 2.5 cm sideways passed"
    x, y = settle(made(r, L, chest, []), b, mb, size, nk, chest)
    assert not all(row[5] for row in pc.compare(x, y)), "(9) a missing print passed"
    panel, word = (-10.0, 18.0, 10.0, 34.0), (-6.0, 22.0, 3.0, 26.0)      # a word on a panel fainter than INK (outside review, 2026-12-21)
    seed = int(r.integers(1 << 30))      # both at one place in the photo; a dark fold low beside the sleeve, on the photo only
    fold = (chest / 2 - 6.0, 40.0, chest / 2 - 4.5, 47.0)
    for folds in ([], [fold]):
        c, mc = photo(np.random.default_rng(seed), L, chest, neck, [word], cm)
        d, _ = photo(np.random.default_rng(seed), L, chest, neck, [panel, *folds], cm)
        c[(d == INK).all(-1) & ~(c == INK).all(-1)] = way(22.0)
        for what, p, w, want in (("as it is", [panel], word, True), ("the panel lost", [], word, False),
                                 ("the word 3 cm sideways", [panel], (-3.0, 22.0, 6.0, 26.0), False), ("the word 5 cm lower", [panel], (-6.0, 27.0, 3.0, 31.0), False)):
            x, y = settle(layered(r, L, chest, p, w, way(22.0)), c, mc, size, nk, chest)
            assert all(row[5] for row in pc.compare(x, y)) == want, f"(9) a word on a faint panel, {what}: {'fails' if want else 'passed'}"


def layered(r, L, chest, panel, word, faint):
    """made() with a black word over a fainter panel: the word's own drawing laid on the panel's, both at one place in the texture"""
    seed = int(r.integers(1 << 30))
    under, over = [made(np.random.default_rng(seed), L, chest, q, ink=k) for q, k in ((panel, faint), ([word], INK))]
    tex = np.where((np.abs(over[0] - INK).max(-1) < 1)[..., None], over[0], under[0])
    return (tex, *under[1:])


def settle(M, img, mask, size, nk, chest):
    """both sides as check() reads them; FAULT=once at the one limit, FAULT=lower at the lower one whenever they agree there"""
    at = lambda ink: pc.made_side(*M, True, ink=ink)[0]
    ph = lambda ink: pc.photo_side(img, mask, size, nk, 1, True, chest, ink=ink)[0]
    if FAULT == "once":
        return at(pc.INK), ph(pc.INK)
    if FAULT == "lower" and all(row[5] for row in pc.compare(at(pc.LOWER), ph(pc.LOWER))):
        return at(pc.LOWER), ph(pc.LOWER)
    return pc.settled(at, ph)


def two_prints(r):
    """(4) and (5) on one drawn tee: a chest logo on the wearer's left and a wide print low down"""
    L, chest, neck, cm = r.uniform(64, 74), r.uniform(50, 58), r.uniform(15, 18), r.uniform(9, 13)
    size, nk = {"총장": L, "가슴단면": chest}, {"width_cm": neck}
    logo, low = (5.0, 16.0, 11.0, 20.0), (-10.0, L - 22, 10.0, L - 10)
    a, m = photo(r, L, chest, neck, [logo, low], cm)
    ph, why = pc.photo_side(a, m, size, nk, 1, True, chest)
    assert ph is not None and len(ph) == 2, f"(4) the photo's two prints read as {ph or why}"
    assert passes(r, L, chest, [logo, low], ph), "(4) the same two prints fail"
    assert not passes(r, L, chest, [(-11.0, 16.0, -5.0, 20.0), low], ph), "(4) the logo on the other side passed"
    assert not passes(r, L, chest, [low], ph), "(4) the logo missing passed"
    found, faint = pc.made_side(*made(r, L, chest, [logo], ink=TONE), True)
    assert faint and not found, f"(5) a print near the cloth's colour: found {found}, faint {faint}"


def main(seed):
    r = np.random.default_rng(seed)
    d = np.linalg.norm(pc.lab(TONE[None, None].astype(float)) - pc.lab(CLOTH[None, None].astype(float)))
    assert pc.FAINT < d < pc.INK, f"the faint print's colour is {d:.1f} from the cloth's"
    head = ["총장", "어깨너비", "소매길이"]
    page = {"tables": [[head, ["사이즈를 직접 입력해주세요"], ["64", "48", "60"], ["66", "50", "61"]]]}
    got = (pc.seller_value(page, "소매길이", 1, 66.0), pc.seller_value(page, "소매길이", 0, 66.0), pc.seller_value(page, "암홀", 0, 64.0))
    assert got == (61.0, None, None), f"(6) the seller's sleeve read as {got}: the size's row, checked by 총장, or nothing"
    for case in range(6):
        one(r, case)
    two_prints(r)
    for _ in range(4):
        in_the_round(r)
    for _ in range(4):
        near_ink(r)
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
