"""Prints on the body: where the flat-lay photo shows one, and its colours in even light, laid on the pattern as photographed.
A sewn-on label is small (up to 6 cm on the garments so far) and drawn by cloth_pieces.label_piece; what is larger is printed."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, find_objects, label, map_coordinates, maximum_filter, median_filter, minimum_filter, zoom

import cloth_pieces as cp
from cloth_pieces import gaussian_filter
from laid_sleeves import beside_body

LABEL_CM = 8.0      # no sewn-on label is longer
APART_CM = 1.5      # parts of one picture lie nearer than this
RIM_CM = 0.7        # plain cloth taken along round it, so that nothing of its edge is cut off
DARK = 25.0        # a channel of the cloth as dark as this tells the light's hue badly: white ink on burgundy turned lilac
HUE = 0.06          # this near the cloth's share of red, green and blue it is of the cloth's hue
PLAIN = 0.25        # this near the cloth's colour it is cloth, not ink
ROUND_CM = (2.5, 7.0, 15.0)      # the cloth's light at a place is the middle one this far round it: near for folds, far for wide strokes and panels
TONE, LEVELS = 0.12, 22      # ink of the cloth's own hue: darker or lighter than that by this share, and by this many of 255
SHARP = 0.8         # of such a piece's outline is a sharp step. A fold's shade fades on one side at least


def shade(a, body, colour, ppc):
    """(shade, unsure): where the cloth is only darker, its hue its own, over more than 4 mm. Shade, a fold or a soft stain, is
    neither drawn as a print nor left out by the quality gate (two code reviews, 2026-12-16). What is cut off sharply may be ink
    of the cloth's hue (a dark red logo on a red tee) or hard shade: no photo tells them apart, so a garment with it in its print
    is refused. Cloth near grey has no hue to tell black ink by: there what is sharp, or under half the cloth's light, is ink"""
    colour = np.asarray(colour, float)
    w = gaussian_filter(body.astype(float), 1.5) + 1e-6
    b = np.stack([gaussian_filter(a[..., c] * body, 1.5) / w for c in range(3)], 2)
    own = colour / colour.sum()
    off = b / np.maximum(b.sum(2, keepdims=True), 1) - own
    way = own - 1 / 3
    deep = np.linalg.norm(way)
    grey = deep < 0.12
    if not grey:      # shade deepens the cloth's colour
        off = off - np.maximum(off @ (way / deep), 0)[..., None] * way / deep
    L = b.mean(2) / colour.mean()
    z = body & (np.abs(off).max(2) < HUE) & (L < 1 - PLAIN / 2) & (L > (0.5 if grey else 0.35))
    size = max(int(0.4 * ppc), 2)
    z = binary_opening(z, np.ones((size, size)))
    sharp = sharp_pieces(z, L, body)
    return z & ~sharp, sharp & (not grey)


def sharp_pieces(z, L, body):
    """the pieces of z cut off sharply, most of the change within 5 px, where their outline lies against plain cloth and no other
    ink is near: a fold's shade ends at ink too, that tells nothing. Those with no such place, closed in by other ink, are with them"""
    step = maximum_filter(L, 5) - minimum_filter(L, 5)
    cloth = body & (np.abs(L - 1) < PLAIN / 2)
    ink = binary_dilation(binary_opening(body & ~cloth & ~z & ((L > 1) | (L < 0.35)), np.ones((2, 2))), iterations=5)
    beside = binary_dilation(cloth, iterations=4) & ~ink
    pieces, n = label(z)
    out = np.zeros_like(z)
    for k in range(1, n + 1):
        q = pieces == k
        rim = q & binary_dilation(~q) & beside
        if not rim.any() or np.mean(step[rim] > 0.6 * (1 - np.median(L[q]))) > 0.7:      # none to judge by: a panel with a line round it
            out |= q
    return out


def toned(a, body, colour, ppc):
    """ink of the cloth's own hue, only darker or lighter (dark green on green: m6120599's dots and letters were left out as shade,
    2026-12-21): pieces unlike the cloth round them and cut off sharply nearly all the way round. On cloth of a strong hue none: there
    shade() says what no photo tells apart"""
    out = np.zeros_like(body)
    own = np.asarray(colour, float) / np.sum(colour)
    if np.linalg.norm(own - 1 / 3) >= 0.12:
        return out
    L = np.where(body, a.mean(2), np.mean(colour))
    L = gaussian_filter(L, 1.0)
    inner = binary_erosion(body, iterations=max(int(ppc), 1))
    for far in ROUND_CM:
        more = unlike_round(L, body, inner, far, ppc)
        known = binary_dilation(out, iterations=4)
        pieces, _ = label(more, np.ones((3, 3)))
        for k, box in enumerate(find_objects(pieces), 1):
            q = pieces[box] == k
            if (q & ~known[box]).any():      # else found already: its edge is where the nearer light has it
                out[box] |= q
    return out & ~strokes(out, ppc)


def unlike_round(L, body, inner, far, ppc):
    """toned() for the cloth's light read `far` cm round: a letter's stroke wider than half of that is its own cloth (heavy capitals
    10 cm tall came out bleached in their middle, outside review 2026-12-21)"""
    rows, cols = L.shape
    thin = 4 if far < 4 else 8 if far < 10 else 16
    near = median_filter(L[::thin, ::thin], size=max(int(2 * far * ppc / thin), 5))
    near = zoom(near, thin, order=1)[:rows, :cols]
    near = np.pad(near, ((0, rows - near.shape[0]), (0, cols - near.shape[1])), mode="edge")
    off = L / np.maximum(near, 1) - 1
    step = maximum_filter(off, 5) - minimum_filter(off, 5)
    out = np.zeros_like(body)
    for z in (off < -TONE, off > TONE):
        pieces, _ = label(binary_opening(z & (np.abs(off) * near > LEVELS) & body, np.ones((3, 3))), np.ones((3, 3)))
        for k, box in enumerate(find_objects(pieces), 1):
            box = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in box)
            q = pieces[box] == k
            rim = q & ~binary_erosion(q)
            if q.sum() > 0.03 * ppc ** 2 and inner[box][q].all() and np.mean(step[box][rim] > 0.6 * abs(np.median(off[box][q]))) > SHARP:
                out[box] |= q
    return out


def whole(ink, room, band):
    """(the pieces of ink that lie in the room, those that reach out of it): none is drawn cut off at the room's edge (dots all over a
    tee ended in a row of half dots, outside review 2026-12-21). What is mostly in the neck's band is neither: band() looks at it"""
    pieces, _ = label(ink, np.ones((3, 3)))
    within, out = np.zeros_like(ink), np.zeros_like(ink)
    for k, box in enumerate(find_objects(pieces), 1):
        q = pieces[box] == k
        if room[box][q].all():
            within[box] |= q
        elif band[box][q].mean() < 0.5:
            out[box] |= q
    return within, out


def strokes(ink, ppc):
    """hair lines that stand alone, no other ink within APART_CM: the dark line beside a seam or down a crease, not lettering;
    and a speck alone, a bit of such a line (m6120599's back)"""
    grown = binary_dilation(ink, np.ones((3, 3)), iterations=max(int(APART_CM * ppc) // 2, 1))
    groups, _ = label(grown)
    out = np.zeros_like(ink)
    for k, box in enumerate(find_objects(groups), 1):
        q = ink[box] & (groups[box] == k)
        long = np.hypot(*(np.ptp(v) + 1 for v in np.nonzero(q)))
        if q.sum() / long < 0.25 * ppc and (long ** 2 > 5 * q.sum() or q.sum() < 0.1 * ppc ** 2):
            out[box] |= q
    return out


def find(cut, other, room, ppc):
    """(where prints are, the pieces of `cut` that are labels, what is larger than a label and cannot be drawn).
    cut: pieces cut off sharply; other: what else is not plain cloth; room: where on the body a print can be drawn"""
    near = int(APART_CM * ppc)
    grown = binary_dilation(cut | other, np.ones((3, 3)), iterations=max(near // 2, 1))
    groups, n = label(grown)
    area, labels, refused = np.zeros_like(cut), cut.copy(), np.zeros_like(cut)
    for k in range(1, n + 1):
        ink = (groups == k) & (cut | other)
        if not ink.any():
            continue
        ys, xs = np.nonzero(ink)
        large = max(np.ptp(ys), np.ptp(xs)) > LABEL_CM * ppc
        if not large and not (ink & other).any():
            continue
        if not room[ink].all():
            refused |= ink
            continue
        rim = int(RIM_CM * ppc)
        area[max(ys.min() - rim, 0):ys.max() + rim + 1, max(xs.min() - rim, 0):xs.max() + rim + 1] = True
        labels &= ~ink
    return area & room, labels, refused


def even(a, area, body, ink, colour, ppc, dark):
    """(the photo's colours over the print in even light, how far each place is ink). The light is read off the plain cloth round
    the print and between its lines, shaded or not: near by where there is enough of it, else from further off.
    dark: where shade() found shade"""
    colour = np.asarray(colour, float)
    plain = body & ~binary_dilation(ink & ~dark, iterations=max(int(0.2 * ppc), 1))
    plain &= (np.abs(a - colour).max(2) < PLAIN * 2 * colour.mean()) | dark
    light, sure = np.ones(a.shape) * colour, np.zeros(body.shape)
    for cm in (8, 3, 1.5, 0.5):
        w = gaussian_filter(plain.astype(float), cm * ppc)
        here = np.stack([gaussian_filter(a[..., c] * plain, cm * ppc) for c in range(3)], 2) / np.maximum(w, 1e-4)[..., None]
        sure = np.clip((w - 0.05) / 0.2, 0, 1)[..., None]
        light = light * (1 - sure) + here * sure
    gain, sure = colour / np.maximum(light, 1), light ** 2 / (light ** 2 + DARK ** 2)
    grey = (sure * gain).sum(2, keepdims=True) / np.maximum(sure.sum(2, keepdims=True), 1e-6)
    far = np.abs(a * grey - colour).max(2) / colour.mean()
    share = np.clip((far - PLAIN) / PLAIN, 0, 1) * area * ~dark
    gain = grey + (gain - grey) * sure * (1 - share[..., None])      # ink keeps the photo's hue: the cloth's dark green channel took 15 of 193 off white ink
    return np.clip(a * np.clip(gain, 0.6, 2), 0, 255), share


def drawn(o, ink, area, ppc):
    """how much of the photo is taken at each place, 0 to 1: the ink whole, and faint or fading ink as far as it stands out from the
    specks that the photo's compression left on the plain cloth. (All of the area until 2026-12-16: the specks stood out as a patch
    round the print, both blind judges of m7870287 saw it)"""
    near = gaussian_filter(binary_dilation(ink > 0, iterations=2).astype(float), 1)
    bare = area & ~binary_dilation(ink > 0, iterations=max(int(0.2 * ppc), 2))
    if bare.sum() < ppc ** 2:
        return area.astype(float)
    cloth = np.median(o[bare], 0)
    off = np.abs(np.stack([gaussian_filter(o[..., c] - cloth[c], 0.08 * ppc) for c in range(3)], 2)).max(2)
    specks = max(np.percentile(off[bare], 50) * 3, 1.0)
    return np.clip(np.maximum(2 * near, off / specks - 1), 0, 1)


def fine(o, x, y):
    """the photo's colours at x, y by cubic splines: straight lines between its points kept 0.85 of a logo's sharpness, these 0.99 (m7870287: "the print is
    blurry", judged 2026-12-23). A spline swings past a sharp edge: held to what the points round the place have, or a white line got a rim"""
    out = []
    for c in range(o.shape[2]):
        p = np.asarray(o[..., c], float)
        low, high = (map_coordinates(f(p, 3), [y, x], order=0, mode="nearest") for f in (minimum_filter, maximum_filter))
        out.append(np.clip(map_coordinates(p, [y, x], order=3, mode="nearest"), low, high))
    return np.stack(out, -1)


def lay(T, picture, x, y, ppc):
    """(T with the print over it, how far each place is ink), T's places being x, y in the photo. picture: (colours, ink, area).
    Between the lines T stays"""
    o, ink, area = picture
    at = lambda q: cp.sample(q[..., None], x, y)[..., 0]
    inside = (x > 0) & (y > 0) & (x < area.shape[1] - 1) & (y < area.shape[0] - 1)
    edge = np.clip(at(gaussian_filter(area.astype(float), 0.15 * ppc)) * 2 - 1, 0, 1) * inside
    w = edge * at(drawn(o, ink, area, ppc))
    return T * (1 - w[..., None]) + fine(o, x, y) * w[..., None], at(ink) * edge


def body_runs(m, mid, hem, ppc, L):
    """the runs of cloth through the middle x `mid`, as (first px, last px, row), 0.10 to 0.40 of the length L up from the hem row
    (from 0.03, a rib 7 % narrower than the body was read as its width: outside review, 2026-12-21)"""
    out = []
    for up in np.arange(0.10, 0.41, 0.025):
        y = hem - up * L * ppc
        row = m[int(y)]
        a, b = int(mid), int(mid)
        while a > 0 and row[a - 1]:
            a -= 1
        while b < len(row) - 1 and row[b + 1]:
            b += 1
        out.append((a, b, y))
    return out


def across(m, mid, hem, ppc, L, chest, sides=0.10, scale=0.05, sleeves=()):
    """px of the photo a pattern cm across one side, for its prints: the body's width there over the chart's chest, the same
    reading as print_check.body_width (body_runs; ppc px a cm). A print is then the share of the body's width it has on the photo, on front and back
    alike (m7870287's back: 57.8 cm at the length's scale, the chart's 56, its print came out 4 % wide: user 2026-12-21). When
    the runs differ by more than `sides` (a rib hem, sleeves laid along the body) the body cannot be told, and when it is more
    than `scale` off the chest at the length's scale the photo is not measured (photo_side), and where the sleeves (their points) lie
    beside the body its own width is not seen: ppc, as there"""
    runs = body_runs(m, mid, hem, ppc, L)
    wide = [b - a + 1 for a, b, _ in runs]
    off = beside_body(runs, sleeves, ppc) or max(wide) / min(wide) - 1 > sides or abs(np.median(wide) / ppc / chest - 1) > scale
    return ppc if off else np.median(wide) / chest      # the median: a tall rib is on a row or two of them


def places(ink, px):
    """the texture's ink as a small map, a place in four each way: what the quality gate leaves out when it looks for stains"""
    return gaussian_filter(ink, 0.1 * px)[::4, ::4].astype(np.float32)


def told(left, area, ppc):
    """"" or what a print that cannot be drawn is called in the message that stops the garment"""
    z = left & ~area
    if z.sum() <= 2 * ppc ** 2:
        return ""
    y, x = [int(np.mean(q)) for q in np.nonzero(z)]
    return f"{z.sum() / ppc ** 2:.0f} cm2 of a print or cloth of another colour round x {x}, y {y}"
