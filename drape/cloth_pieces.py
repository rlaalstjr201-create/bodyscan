"""The parts a garment's look is made of, each cut out of the product's flat photograph once: plain cloth, the bands sewn along its edges (neck rib,
hem, cuff), the line of a seam, the labels. flat_texture.py lays them on the pattern as a maker does, so a rib is as wide at the shoulder as at the
throat and runs on from front to back. (Until 2026-12-12 the photo was spread over the pattern whole and patched where sleeves or shade hid the cloth:
every blind judge saw broken ribs, missing seams and a collar that stopped at the shoulder.)"""
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter as plain_gaussian, gaussian_filter1d, grey_closing, map_coordinates, binary_opening, median_filter, label, distance_transform_edt as edt


def gaussian_filter(a, sigma, **other):
    """scipy's gaussian_filter, the same numbers, by OpenCV: 4 to 5 times as fast, and half the texture's time was spent in it (2026-12-13)"""
    a = np.asarray(a); r = int(4 * sigma + 0.5) if np.isscalar(sigma) and not other else 0
    if a.ndim != 2 or a.dtype not in (np.float32, np.float64) or not 0 < r < min(a.shape):
        return plain_gaussian(a, sigma, **other)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum(); return cv2.sepFilter2D(np.ascontiguousarray(a), -1, k, k, borderType=cv2.BORDER_REFLECT)


def nearest(q, X, Y, within):
    """(distance to the nearest of the points q, its number) at the places X, Y; farther off than `within` the distance is inf and the number the last one's: nothing is drawn there,
    and looking for it was a fifth of the texture's time"""
    d, i = cKDTree(q).query(np.c_[X.ravel(), Y.ravel()], distance_upper_bound=within, workers=-1); return d.reshape(X.shape), np.minimum(i, len(q) - 1).reshape(X.shape)


def sample(a, x, y):
    return np.stack([map_coordinates(a[..., c], [y, x], order=1, mode="nearest") for c in range(a.shape[2])], -1)


def least_cut(e):
    """for an error picture e (rows, across): the column of the cheapest way down through it, one step aside a row at most"""
    c = e.copy(); H, W = e.shape
    for y in range(1, H):
        p = np.pad(c[y - 1], 1, constant_values=np.inf); c[y] += np.minimum(np.minimum(p[:-2], p[1:-1]), p[2:])
    path = np.empty(H, int); path[-1] = c[-1].argmin()
    for y in range(H - 2, -1, -1):
        lo = max(path[y + 1] - 1, 0); path[y] = lo + c[y, lo:path[y + 1] + 2].argmin()
    return path


def even_grain(a, good, fine=2.0, wide=12):
    """the cloth's grain (finer than `fine` px) made as strong everywhere as it is in the middle of the photo (median): raking light brings it out in one place
    and washes it out in another, and the quilt, which joins the pieces that differ least, then took the smoothest cloth of the photo alone: a third of its grain (2026-12-13)"""
    w = lambda s: np.maximum(gaussian_filter(good.astype(float), s), 1e-3); soft = np.stack([gaussian_filter(a[..., c] * good, fine) / w(fine) for c in range(3)], 2); r = a - soft; own = np.maximum(soft.mean(2), 1)
    v = np.sqrt(gaussian_filter((r.mean(2) / own) ** 2 * good, wide) / w(wide)); return np.where(good[..., None], soft + r * np.clip(np.median(v[good]) / np.maximum(v, 1e-6), 0.3, 3)[..., None], a)


def quilt(src, good, H, W, size, lap, rng, tries=150):
    """an H x W sheet of the cloth in src (only where good), put together from pieces of size x size px that overlap by lap and are joined along
    the line where they differ least (image quilting, Efros and Freeman 2001). size may be (high, wide); a band is quilted in one row."""
    sh, sw = (size, size) if np.isscalar(size) else size; I = np.pad(good.astype(int), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ys, xs = np.nonzero(I[sh:, sw:] - I[:-sh, sw:] - I[sh:, :-sw] + I[:-sh, :-sw] == sh * sw); assert len(ys), "no whole piece of plain cloth in the photo"
    out = np.zeros((H + sh, W + sw, src.shape[2])); ly = lap if H > sh else 0
    for y in range(0, H, sh - ly if ly else H):
        for x in range(0, W, sw - lap):
            k = rng.integers(len(ys), size=min(tries, 4 * len(ys))); old = out[y:y + sh, x:x + sw]; err = np.zeros(len(k)); differ = lambda h, w: np.array([((src[a:a + h, b:b + w] - old[:h, :w]) ** 2).sum() for a, b in zip(ys[k], xs[k])])
            if x:
                err += differ(sh, lap)
            if y:
                err += differ(ly, sw)
            b_ = err.argmin(); p = src[ys[k][b_]:ys[k][b_] + sh, xs[k][b_]:xs[k][b_] + sw]; keep = np.zeros((sh, sw), bool)
            if x:
                keep |= np.arange(sw)[None] < least_cut(((p[:, :lap] - old[:, :lap]) ** 2).sum(2))[:, None]
            if y:
                keep |= np.arange(sh)[:, None] < least_cut(((p[:ly] - old[:ly]) ** 2).sum(2).T)[None]
            out[y:y + sh, x:x + sw] = np.where(keep[..., None], old, p)
    return out[:H, :W]


def straighten(a, path, inward, high, start=0.0):
    """the band along a line of the photo laid out straight: row v is v px from the line towards `inward` (a point on that side), one column per px of
    the line. Rows begin at `start` (px, may be negative)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; n = int(s[-1]); t = np.linspace(0, s[-1], n); p = np.c_[np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])]
    d = np.gradient(gaussian_filter1d(p, 6, axis=0, mode="nearest"), axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; nn = np.c_[-d[:, 1], d[:, 0]]; nn *= np.sign(((np.asarray(inward, float) - p) * nn).sum(1).sum())
    v = start + np.arange(int(high))[:, None]; return sample(a, p[None, :, 0] + v * nn[None, :, 0], p[None, :, 1] + v * nn[None, :, 1])


def level(s, reach, rounds=4):
    """the columns of a laid-out band moved up or down by at most `reach` px so that its lines (edge, seam, stitches) run straight: the points the line
    was drawn through are read off a photo to a few px. Returns (band, shift of each column)."""
    L = s.mean(2); L = L - gaussian_filter1d(L, 12, axis=0); wide = gaussian_filter1d(L, 8, axis=1); n = s.shape[1]; sh = np.zeros(n); q = np.arange(-reach, reach + 1); rows = np.arange(s.shape[0])
    for _ in range(rounds):
        ref = np.median(np.stack([np.interp(rows + sh[x], rows, wide[:, x]) for x in range(n)], 1), 1); core = slice(reach, s.shape[0] - reach)
        score = np.stack([[np.dot(np.interp(rows[core] + k, rows, wide[:, x]), ref[core]) for k in q] for x in range(0, n, 4)], 1)      # (shifts, columns)
        score = gaussian_filter1d(score, 4, axis=1, mode="nearest"); best = q[score.argmax(0)].astype(float); sh = gaussian_filter1d(np.interp(np.arange(n), np.arange(0, n, 4), median_filter(best, 9, mode="nearest")), 6, mode="nearest"); sh -= np.median(sh)
    yy = rows[:, None] + sh[None]; xx = np.broadcast_to(np.arange(n)[None], yy.shape); return sample(s, xx, yy), sh


def band_start(s, reach, garment=None):
    """the row of a laid-out band where its edge is, in the first `reach` rows: where the garment's outline (garment: the mask of it, shrunk by 4 px, laid out the same way, 0 to 1) begins,
    or, at an opening (None), where the shade inside gives way to the lit rim. (Read off the background's brightness, the hem of a beige tee began 0.8 cm out on the studio floor: code review, 2026-12-13)"""
    L = np.median(s.mean(2), 1)
    if garment is not None:
        on = np.flatnonzero(np.median(garment, 1)[:reach] > 0.5); return max(int(on[0]) - 2, 0) if len(on) else None
    return 3 + int(np.argmax([L[k:k + 3].mean() - L[k - 3:k].mean() for k in range(3, reach)]))


def same_cloth(s, near, colour):
    """is a laid-out band of the garment's own colour? Its median over the whole band against that of the cloth right beside it, in the same light (near): hue within 0.07 (shares of red, green, blue),
    0.75 to 1.35 times as light (the tee's and the knit's neck, hem and cuff: within 0.03, 0.87 to 1.2); and that cloth is the garment's (hue within 0.12, 0.4 to 1.8 times as light: shade).
    A rib of another colour was painted in the body's without a word, and one half as light still was (code reviews, 2026-12-13)"""
    mid = lambda z: np.median(np.asarray(z, float).reshape(-1, 3), 0); hue = lambda p, q: np.abs(p / max(p.sum(), 1) - q / max(q.sum(), 1)).max(); b, n, m = mid(s), mid(near), mid(colour)
    return bool(hue(b, n) < 0.07 and 0.75 < b.mean() / max(n.mean(), 1) < 1.35 and hue(n, m) < 0.12 and 0.4 < n.mean() / max(m.mean(), 1) < 1.8)


def band_depth(s, px):
    """how deep (px) the band sewn to an edge is, read off it laid out with its edge at row 0: to the first thin dark line along it (the seam's groove) with
    lighter cloth on both sides; None if there is none. (The tee's neck rib is 1.9 cm in its photo; the number read by eye was 1.4; 2026-12-13)"""
    L = np.median(s.mean(2), 1); n = int(0.25 * px)
    for k in range(int(0.8 * px), len(L) - n):
        if L[k] == L[k - n:k + n + 1].min() and L[k] < 0.85 * min(np.median(L[max(k - 3 * n, 0):k - 2]), L[k:k + n + 1].max()):
            return k + 0.5
    return None


def even_band(s, colour, along, across):
    """the light on a band evened out: the mean colour round every place (over `along` px of its length and `across` px of its width) is the garment's"""
    c = np.stack([gaussian_filter(s[..., k], (across, along), mode="nearest") for k in range(3)], 2); return s * np.asarray(colour) / np.maximum(c, 1)


def rib_run(s, high, total, px):
    """a ribbed band s (laid out straight, its edge at row 0, ribs down to row `high`) carried on to `total` columns, rib by rib. A rib knit has one rib
    beside the other at one distance; quilting cut through them, and the hem had wobbly, merged and broken ribs where the photo's are even (blind judges,
    2026-12-13). Where each rib stands is read off the photo in 8 strips, the ribs are set upright at their mean distance, and the piece is repeated after
    a whole number of ribs. px: pixels a cm. Returns (band, distance of the ribs in px)"""
    L = s[:int(high)].mean(2); L = L / np.maximum(gaussian_filter1d(L, 0.6 * px, axis=1, mode="nearest"), 1) - 1; n = L.shape[1]; u = np.arange(n)
    f = np.abs(np.fft.rfft(np.stack([(q.mean(0) - q.mean()) * np.hanning(n) for q in np.array_split(L, 8)]), 8 * n, axis=1)).sum(0)
    w = np.arange(len(f)) / (8 * n); f = np.where((w > 1 / (1.6 * px)) & (w < 1 / max(0.25 * px, 4)), f, 0); d = 1 / w[f.argmax()]
    strips = np.array_split(np.arange(len(L)), 8); at = np.array([q.mean() for q in strips]); k = np.tile(u / d, (8, 1)); ph = np.empty(k.shape); wide = lambda q, w: gaussian_filter1d(q, w * d, mode="nearest")
    for _ in range(3):      # k: how many ribs to the left of each place, bettered by what it leaves
        z = np.stack([wide(L[q].mean(0) * np.exp(-2j * np.pi * k[a]), 1.2) for a, q in enumerate(strips)]); ph[4] = np.unwrap(np.angle(z[4]))
        for a, b in [(4, 3), (3, 2), (2, 1), (1, 0), (4, 5), (5, 6), (6, 7)]:      # the ribs lean a little from strip to strip, never half their distance
            ph[b] = ph[a] + np.angle(wide(z[b] * np.conj(z[a]), 1.5))
        k = k + ph / (2 * np.pi)
    lo, hi = np.ceil(k[:, int(d)].max()), np.floor(k[:, -int(d) - 1].min()); count = int(hi - lo); assert count >= 3, "too few ribs in the photo"
    count -= 1; own = (n - 1 - 2 * d) / np.mean(k[:, -int(d) - 1] - k[:, int(d)]); t = np.arange(int(total)) / own; first = np.mod(t, count); rows = np.arange(len(s))      # t: place in the new band, in ribs
    back = lambda q: np.stack([np.interp(lo + q, np.maximum.accumulate(k[j]), u) for j in range(8)]); down = np.clip(np.interp(rows, at, np.arange(8)), 0, 7); j = np.minimum(down.astype(int), 6); g = (down - j)[:, None]
    take = lambda q: (lambda X: sample(s, X[j] * (1 - g) + X[j + 1] * g, np.broadcast_to(rows[:, None], (len(s), len(q)))))(back(q)); join = np.where(t >= count, np.clip(1 - first, 0, 1), 0)[None, :, None]      # the first rib after a join fades in from the rib that followed in the photo
    return take(first) * (1 - join) + take(first + np.where(join[0, :, 0] > 0, count, 0)) * join, own


def fine_rib(s, seam, pitch=2.4, deep=0.07):
    """a neckband s whose ribs are finer than the photo can show (1 mm a rib is 2 px of it: what it shows of them is the camera's moire, a rough smear on the
    3D collar; blind judges, 2026-12-13): above the row `seam` all of it in the band's colour, with upright ribs at the finest distance (px) a picture holds"""
    n = s.shape[1]; w = np.clip((seam - np.arange(len(s))) / 2, 0, 1)[:, None, None]; u = np.cos(2 * np.pi * np.round(n / pitch) / n * np.arange(n))[None, :, None]; return s * (1 - w) + np.median(s[:max(int(seam) - 3, 1)].mean(1), 0) * (1 + deep * u) * w


def rib_depth(s, seam, rows=5):
    """how far the fine ribs of a laid-out neckband go up and down round its brightness in the photo (the rows above `seam`), the light's slow changes left out.
    (Drawn 0.07 deep whatever the photo showed, the tee's rib could not be seen: "a smooth flat band", every judge, 2026-12-13)"""
    L = s[:max(int(seam), rows)].mean(2); z = []
    for k in range(0, len(L) - rows + 1, rows):
        x = L[k:k + rows].mean(0); z.append((x - gaussian_filter1d(x, 3, mode="nearest")).std() * 2 ** 0.5 / max(x.mean(), 1))
    return float(np.median(z))


def unlit(s, colour, seam, px):
    """a neckband without the light it was photographed in: a laid-out collar's rim and the ridge beside its seam shine, and it throws a shade on the cloth
    below. Copied, they were a pale frayed line and a dark fringe on the 3D collar (blind judges, 2026-12-12); the viewer's own light shades it. No row is
    brighter than the cloth, and only notches under 3 mm wide and over 15 % deep (the seam) stay darker; below the row `seam` the stitches stay, at 0.4 of their strength.
    The band is of one colour, the garment's (a shine is whiter than the cloth, a shade more deeply coloured): a collar of a second colour is not read."""
    L = s.mean(2); t = np.median(L, 1); t = t / np.median(t); c = np.minimum(t, 1.0); c = c / grey_closing(c, 2 * int(0.15 * px) + 1, mode="nearest"); c = 1 - (1 - c) * np.clip((1 - c - 0.15) / 0.1, 0, 1); r = L / np.maximum(np.median(L, 1), 1)[:, None]; r = np.minimum(r, 1.12); r = r / np.maximum(r.mean(1, keepdims=True), 1e-3)      # a ridge that wanders across the rows shines in some columns only
    k = 0.4 + 0.6 * np.clip((seam - np.arange(len(s))) / (0.1 * px) + 0.5, 0, 1)[:, None]; return np.asarray(colour, float) * (c[:, None] * (1 + k * (r - 1)))[..., None]


def quiet(s, colour, px, w):
    """(columns,) where a band (before its light is evened) lies smooth and neither in a fold's shade nor in glare: creases of the laid-out garment are not
    copied all round it. Loosened step by step until a stretch of w columns is left."""
    L = gaussian_filter(s.mean(2), 1.0); c = gaussian_filter1d(L.mean(0), 0.2 * px, mode="nearest") / np.mean(colour); r = gaussian_filter1d(np.abs(L / np.maximum(gaussian_filter1d(L, 1.0 * px, axis=1, mode="nearest"), 1) - 1).mean(0), 0.3 * px, mode="nearest"); off = np.abs(np.log(np.maximum(c, 1e-3)))
    for q in np.arange(0.3, 1.01, 0.05):
        ok = (r <= np.quantile(r, q)) & (off <= np.quantile(off, min(q + 0.2, 1)))
        if (np.convolve(ok, np.ones(w), "valid") >= w - 0.5).sum() > w // 3:
            return ok
    return np.ones(len(c), bool)


def stitch_row(s, px):
    """(row, pattern) of the line of stitches in a laid-out hem s: the row whose pattern along the band is finest and strongest, and every place's brightness
    against the cloth along its row. row is None when none is clearly stronger than the cloth's own grain"""
    L = s.mean(2); r = L / np.maximum(gaussian_filter1d(L, 0.12 * px, axis=1, mode="nearest"), 1) - 1; fine = gaussian_filter1d(np.median(np.abs(r), 1), 0.04 * px, mode="nearest"); k = np.arange(len(s)); inner = (k > 0.4 * px) & (k < len(s) - 0.3 * px)
    row = int(np.where(inner, fine, 0).argmax()); return (row if fine[row] > 1.4 * np.median(fine) else None), r


def firm(s, px):
    """how clearly the line of stitches of a finished hem s stands out, in shares of the cloth's brightness (0: none): its dark line and its dots"""
    row, r = stitch_row(s, px)
    if row is None:
        return 0.0
    L = np.median(s.mean(2), 1); n = int(0.1 * px); at = slice(max(row - n, 0), row + n + 1); return float(1 - L[at].min() / np.median(L) + np.abs(r[at]).mean(1).max())


def light_colour(a, plain, sigma=10):
    """how each channel of the cloth's colour follows the light on it: exponents e with colour = its own colour * light ** e, (1, 1, 1) for a cloth that only gets
    darker. Read off the photo of the garment (plain: where it shows plain cloth), in linear light. Lit cloth is paler and cloth in shade more deeply coloured
    than a lamp on a painted surface makes it: the 3D tee was "redder and flatter than the photo" for every judge (2026-12-13)."""
    w = np.maximum(gaussian_filter(plain.astype(float), sigma), 1e-3); lin = np.where(a <= 10.31, a / 3294.6, ((a / 255 + 0.055) / 1.055) ** 2.4); B = np.stack([gaussian_filter(lin[..., c] * plain, sigma) / w for c in range(3)], 2)[plain]
    l = np.log(np.maximum(B @ [0.2126, 0.7152, 0.0722], 1e-5)); lo, hi = np.quantile(l, [0.05, 0.95])
    if hi - lo < np.log(2):
        # the worn cloth's folds are twice as dark as its lit places: from a photo with less between light and dark the exponents are a guess carried on. Of light 1.4 times
        # apart one was read as 0.9, 1.5, 0.7 and the folds turned purple; in the photo of it worn all three were 1 (blind pair 6-0, 2026-12-23). Over 2.75 times they agreed (m6238769, exp/shade_hue.py)
        return np.ones(3)
    k = (l > lo) & (l < hi); return np.clip([np.polyfit(l[k], np.log(np.maximum(B[k, c], 1e-5)), 1)[0] for c in range(3)], 0.5, 1.5)


def lit(a, plain, e, sigma=10):
    """what the cloth's colour is multiplied by (linear light, a channel each) to go from the photo's middle brightness, half of it shade, to that of its lit part (the 80th
    percentile of plain cloth): a lamp in the viewer shades the cloth again, and cloth of the middle colour was nowhere as bright as in the photo (blind judges, 2026-12-13)"""
    w = np.maximum(gaussian_filter(plain.astype(float), sigma), 1e-3); lin = np.where(a <= 10.31, a / 3294.6, ((a / 255 + 0.055) / 1.055) ** 2.4); l = (gaussian_filter((lin @ [0.2126, 0.7152, 0.0722]) * plain, sigma) / w)[plain]
    return np.clip(np.quantile(l, 0.8) / max(np.median(l), 1e-5), 1, 2) ** np.asarray(e)


def brighter(tex, k):
    """an sRGB picture (0..255) times k (a channel each) in linear light"""
    lin = np.where(tex <= 10.31, tex / 3294.6, ((np.maximum(tex, 0) / 255 + 0.055) / 1.055) ** 2.4) * k; return 255 * np.clip(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - 0.055), 0, 1)


def one_dye(a, good, colour, px):
    """plain cloth of one dye (over 1.5 mm its hue differs by less than 0.05 in 9 places of 10): only its lightness varies. The red and blue waves on it are the camera's moire:
    they were copied on the 3D cloth as long reddish streaks (blind judges, 2026-12-13). Cloth of more than one colour stays as it is.
    The finest grain goes to 0.7: the studio's photo is sharpened, and seen from where a whole garment is seen the 3D tee was 1.35 times as grainy as the same tee photographed worn (2026-12-13)"""
    w = np.maximum(gaussian_filter(good.astype(float), 0.15 * px), 1e-3); b = np.stack([gaussian_filter(a[..., c] * good, 0.15 * px) / w for c in range(3)], 2)[good]; h = b / np.maximum(b.sum(1, keepdims=True), 1)
    if np.ptp(np.quantile(h, [0.05, 0.95], axis=0), axis=0).max() > 0.1:
        return a
    L = a.mean(2); w = lambda s: np.maximum(gaussian_filter(good.astype(float), s), 1e-3); g = lambda z, s: gaussian_filter(z * good, s) / w(s); soft = g(L, 0.2 * px); r = L - soft; v = np.sqrt(g(r * r, 0.08 * px))      # a mark of a few mm (a snag, a pressed-in line) stands out of the grain, and the quilt repeats it: down to the grain round it. What is left of the light over more than 2 mm is weakened too: cloth of one dye has no pale and dark stripes (nor its 2 to 6 mm unevenness at full strength: as strong as on the tee photographed worn, 1.3 %, it was scratches and stains on the 3D one, 0 of 6 views won, 2026-12-13)
    return np.where(good[..., None], np.asarray(colour, float) * ((0.4 * soft + 0.6 * np.median(soft[good]) + 0.7 * r * np.minimum(1, 1.15 * np.median(v[good]) / np.maximum(v, 1e-6))) / np.mean(colour))[..., None], a)


def grain(tex, px):
    """the height (cm) of the cloth's own face read off its picture in even light: yarn lies higher where it is lighter. Between its low and its high places (5 to 95 % of them)
    lie 0.1 mm (0.2 was a fleece: the worn tee photographed is half as rough, 2026-12-13), and nothing wider than 4 mm counts: a whole thickness of the cloth, over a centimetre, made a sweater into crepe (10 of 12 side-by-side views lost, 2026-12-13)"""
    L = tex.mean(2); r = gaussian_filter(L / np.maximum(gaussian_filter(L, 0.14 * px), 1) - 1, 0.025 * px); return 0.01 * np.clip(r / max(np.ptp(np.quantile(r, [0.05, 0.95])), 0.05), -1, 1)


def stiff_patch(X, Y, at, uv, xyz):
    """where on a sewn-on patch, centred at `at` (cm), the cloth's places X, Y lie. The cloth under it is pulled askew as it hangs (uv: its places there, cm, xyz: the same
    points worn, cm); a woven patch is not, so seen on the worn cloth it keeps its own shape and size. On the cloth's pattern it is askew the other way: the stretch of the
    cloth there, U of F = R U, undoes it. (Stuck to the knit it was a slanting diamond: blind judges, three rounds, 2026-12-13)"""
    a = np.c_[uv - at, np.ones(len(uv))]; A = np.linalg.lstsq(a, xyz, rcond=None)[0][:2].T; w, Q = np.linalg.eigh(A.T @ A); U = (Q * np.sqrt(w)) @ Q.T; x, y = X - at[0], Y - at[1]
    return at[0] + U[0, 0] * x + U[0, 1] * y, at[1] + U[1, 0] * x + U[1, 1] * y


def clean_rim(b, solid, rim):
    """(picture, how solid) of a label without the photo's blur round its edge: there (within `rim` px) it has the colour just inside, and it ends within a pixel. Mixed with the
    dark cloth of the photo the edge of a white label was a grey haze (blind judges, 2026-12-13)"""
    z = solid > 0.5; core = edt(np.pad(z, 1))[1:-1, 1:-1] > rim
    if not core.any():
        return b, solid
    i = edt(~core, return_distances=False, return_indices=True); out = b[i[0], i[1]]; out[core] = b[core]; return out, np.clip((gaussian_filter(z.astype(float), 0.7) - 0.5) * 2.5 + 0.5, 0, 1)


def bumps(h, px):
    """the normal map (0..255, three.js: x to the right, y up) of cloth whose surface stands h (cm) above the panel, at px pixels a cm"""
    gy, gx = np.gradient(h * px); n = np.stack([-gx, gy, np.ones(h.shape)], 2); return np.round((n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5) * 255).astype(np.uint8)


def stitched(s, plain, px):
    """a turned-up hem without the laid-out garment's creases: its cloth is `plain` (a piece of the garment's plain cloth, as large), with the brightness of
    each row of the hem s (the fold, the step over its raw edge; never brighter than the cloth: the sleeve hem's studio shine made it a separate strip) and,
    along its line of stitches, the stitches themselves. s in even light."""
    row, r = stitch_row(s, px); near = np.clip(1.5 - np.abs(np.arange(len(s)) - row) / (0.14 * px), 0, 1) if row is not None else np.zeros(len(s)); L = s.mean(2)
    tone = np.median(L, 1); tone = np.minimum(tone / np.median(tone), 1); return plain * (tone[:, None] * (1 + r * near[:, None]))[..., None]


def seam_look(views, px):
    """(how dark the groove of the arm-hole seam is, 0..1; how far from it a row of topstitching runs, cm, (on the sleeve, on the body), None where there is none) as the photos show it. Each side is judged alone: the tee's one row, on the
    body, was averaged with the noise of the sleeve and drawn on both (code review, 2026-12-13). views:
    (photo, its garment mask, the seam's shoulder end, the side of the photo it runs to: 1 right, -1 left). At every end the darkest thin straight line that
    has cloth on both sides is taken and followed (without that rule it was the garment's outline against the background, and every seam of the 3D garment
    a smeared black line; 2026-12-12). The folds beside a seam deepen it by place, so the least of the depths is the seam's own. One over 0.3 is the shade where the sleeve lies on the body, not the seam
    (tees and knit: seams 0.11 to 0.29, such shade 0.44 to 0.86; read alone, every seam of a beige tee was drawn 0.44 dark: code review, 2026-12-13). None, (None, None): no seam seen"""
    n, hh, e = int(3.5 * px), int(1.1 * px), int(0.25 * px); deep, fines = [], []
    for a, m, at, sg in views:
        at = np.asarray(at, float); L = gaussian_filter(a.mean(2), 0.5)[..., None]; M = m.astype(float)[..., None]; a0 = np.arctan2(8, sg * 3); best = None; r = np.arange(int(0.5 * px), n)[None]; v = np.arange(-hh, hh + 1)[:, None]
        for off in np.arange(-0.6, 0.61, 0.1) * px:
            for da in np.radians(np.arange(-20, 61, 2)) * -sg:
                d = np.array([np.cos(a0 + da), np.sin(a0 + da)]); nn = np.array([-d[1], d[0]]) * sg; x, y = at[0] + r * d[0] + (v + off) * nn[0], at[1] + r * d[1] + (v + off) * nn[1]
                if sample(M, x, y).min() < 0.99:
                    continue
                S = sample(L, x, y)[..., 0]; p = np.median(S / np.maximum(np.median(S, 0), 1), 1); q = p[hh - 1:hh + 2].min() - min(p[hh - e], p[hh + e])
                if best is None or q < best[0]:
                    best = (q, x, y)
        if best is None:
            continue
        S = sample(a, best[1], best[2]); z = gaussian_filter(S.mean(2), (1, 3)); z = z - gaussian_filter1d(z, e, axis=0); c = gaussian_filter1d(least_cut((z - z.min())[hh // 2:-(hh // 2)].T).astype(float) + hh // 2, 3)
        w = np.arange(-int(0.8 * px), int(0.8 * px) + 1)[:, None]; S = sample(S, np.broadcast_to(np.arange(S.shape[1])[None], (len(w), S.shape[1])), c[None] + w); fine = gaussian_filter1d(np.median(np.abs(S.mean(2) / np.maximum(gaussian_filter1d(S.mean(2), 0.12 * px, axis=1), 1) - 1), 1), 0.04 * px, mode="nearest"); p = np.median(S.mean(2), 1); o = len(w) // 2; dark = 1 - p[o - 1:o + 2].min() / max(min(p[o - e], p[o + e]), 1)
        if not 0.1 < dark < 0.3:
            continue
        deep.append(dark); fines.append(fine / max(np.median(fine), 1e-6))
    if not deep:
        return None, (None, None)
    f = np.mean(fines, 0); k = np.abs(w[:, 0]) / px; tops = [np.where((k > 0.27) & (k < 0.65) & (np.sign(w[:, 0]) == sg), f, 0) for sg in (1, -1)]; return float(min(deep)), tuple(float(k[t.argmax()]) if t.max() > 1.3 else None for t in tops)


def to_edge(a, z, px):
    """the label's shape z drawn in to where the photo's colour really changes from cloth to label: half way between the two, along its outline. Found by its colour
    it took in the blur round it, a strip wider than the line of stitches that runs along its edge (blind judges, 2026-12-13: larger than in the photo)"""
    t = np.where(z, edt(z), -edt(~z)); ring = lambda d: np.median(a[(t > d - 1) & (t <= d)], 0); inner = np.median(a[t > min(0.3 * px, 0.6 * t.max())], 0); out = ring(-0.15 * px)
    way = inner - out; far = [((ring(d) - out) @ way) / max(way @ way, 1e-6) for d in np.arange(1, 0.35 * px)]; k = next((i for i, f in enumerate(far) if f >= 0.5), 0); return t > k


def mitre_look(a, cx, y0, y1, ppc):
    """how much darker than the cloth beside it the seam down a V neck's point is (0: none seen): the darkest of the nearly upright lines within 0.5 cm of the centre,
    if none of those farther off is nearly as dark (a rib's groove slants away and is not followed by an upright line)"""
    y = np.arange(y0, y1); L = gaussian_filter(a.mean(2), 0.5); far = np.arange(-3.0, 3.0, 0.5 / ppc) * ppc; best = np.full(len(far), np.inf)
    for lean in np.linspace(-0.08, 0.08, 9):
        at = lambda dx: sample(L[..., None], cx + dx + far[:, None] + lean * (y - y.mean()), np.tile(y, (len(far), 1)))[..., 0]; best = np.minimum(best, (at(0) / np.maximum((at(-0.22 * ppc) + at(0.22 * ppc)) / 2, 1)).mean(1))
    near, off = np.abs(far) < 0.5 * ppc, np.abs(far) > 0.8 * ppc; d = 1 - best; return float(d[near].max()) if d[near].max() > max(1.3 * d[off].max(), 0.05) else 0.0


def closeup(a, z, others, least=0.5):
    """a printed label (z: where it is in the photo a, one piece) as a nearer photo of the same garment shows it: (picture, how solid it is there, scale, x0, y0), a place x, y
    of `a` being at (x - x0) * scale of the picture; None if no photo in `others` has it at least 1.3 times as large. Its colour is the one it has in `a`.
    (The knit's label of 86 px was a blur in the 3D view, for three judges; the product page also shows it at twice the size. 2026-12-13)"""
    ys, xs = np.nonzero(z); p = 6; y0, x0, y1, x1 = max(ys.min() - p, 0), max(xs.min() - p, 0), ys.max() + p + 1, xs.max() + p + 1; g = lambda q: cv2.cvtColor(np.clip(q, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY); t = g(a[y0:y1, x0:x1]); best = (least, None)
    if t[z[y0:y1, x0:x1]].std() < 0.15 * t[z[y0:y1, x0:x1]].mean():      # nothing printed on it: any dark patch would look like it
        return None
    z0 = z[y0:y1, x0:x1]; inner = edt(z0) > 0.12 * min(z0.any(1).sum(), z0.any(0).sum())      # what is printed on it: the light label on dark cloth is alike for every label
    def at(q, k):
        s = cv2.resize(q, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        if s.shape[0] < t.shape[0] or s.shape[1] < t.shape[1]:
            return (0, None)
        _, v, _, c = cv2.minMaxLoc(cv2.matchTemplate(s, t, cv2.TM_CCOEFF_NORMED)); d = s[c[1]:c[1] + t.shape[0], c[0]:c[0] + t.shape[1]][inner].astype(float); return (v, (k, c, np.corrcoef(d, t[inner])[0, 1] if d.std() > 0 else 0))
    for i, b in enumerate(others):
        q = g(b); v, r = max((at(q, k) for k in np.geomspace(1.3, 4, 17)), key=lambda e: e[0])
        if r:
            v, r = max((at(q, k) for k in r[0] * np.linspace(0.95, 1.05, 21)), key=lambda e: e[0])
        if r and r[2] > best[0]:
            best = (r[2], (i, *r[:2]))
    if best[1] is None:
        return None
    i, k, (cx, cy) = best[1]; m = 8 / k; x, y = cx * k, cy * k; w, h = (x1 - x0) * k, (y1 - y0) * k; M = np.float32([[1, 0, x], [0, 1, y]]); b = cv2.warpAffine(others[i].astype(np.float32), M, (int(np.ceil(w)), int(np.ceil(h))), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(float)
    zz = cv2.resize(z[y0:y1, x0:x1].astype(np.uint8), b.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0; far = edt(~zz) > 0.35 * p * k; cloth, own = np.median(b[far], 0), np.mean(b[zz], 0); way = own - cloth; solid = np.clip((((b - cloth) @ way) / max(way @ way, 1e-6) - 0.25) / 0.35, 0, 1)
    solid = np.where(edt(zz) > 0.08 * min(zz.sum(0).max(), zz.sum(1).max()), 1, solid) * (edt(~zz) < 0.5 * p * k); gain = np.mean(a[z], 0) / np.maximum(own, 1); print(f"label taken from a photo that shows it {k:.2f} times as large (likeness {best[0]:.2f})"); return b * gain, solid, k, x0, y0


def beside(a, z, cloth, colour, px):
    """how bright (linear light, one number) the label z is against the cloth right beside it (3 to 12 mm) in the photo a, times that cloth's own colour. Against the light
    read over several cm the tee's label, which lies in a fold's shade, came out a fifth too dark and looked pasted on (blind judges, 2026-12-13)"""
    lin = lambda c: np.where(c <= 10.31, c / 3294.6, ((c / 255 + 0.055) / 1.055) ** 2.4); d = edt(~z); ring = cloth & (d > 0.3 * px) & (d < 1.2 * px); inner = edt(z) > 0.2 * px
    return None if ring.sum() < 50 or not inner.any() else float(lin(np.median(a[inner], 0)).mean() / max(lin(np.median(a[ring], 0)).mean(), 1e-6) * lin(np.asarray(colour, float)).mean())


def over_black(R, sx):
    """how bright (linear, 0 to 1) cloth that is R in many layers looks with black right behind one layer of it that scatters sx: Kubelka and Munk's formula. Where it takes in much
    light nothing comes back from behind: a black label under white cotton shows, the same under dark red does not"""
    R = np.clip(np.asarray(R, float), 1e-4, 0.999); a = (1 / R + R) / 2; b = (1 / R - R) / 2; return 1 / (a + b / np.tanh(np.maximum(b * sx, 1e-9)))


def show_through(a, z, others, colour, alike=0.5):
    """what is left of the cloth's colour (linear, a channel each) at the label z of photo a, if it is a dark one sewn to the inside that shows through: None if that cannot be told. Told from
    the same picture in a paler colour among `others`: a shop photographs one garment and tints it. How far the label shows through the palest says how much the cloth lets through,
    and over_black what is left of that in this colour; the tint makes it far darker. (The tee's was at half its cloth's brightness, "a sticker" to nine judges; the one colour that
    was photographed by itself shows its stitches only. 2026-12-14.) What lies on the outside gives None: it is brighter than its cloth in `a`, or printed, or of another hue than the
    pale cloth, or it keeps its colour while the cloth's changes. A plain outside label that was tinted along with its cloth cannot be told from an inside one: the caller asks only
    about the place where a garment has its inside label (code review, 2026-12-14)"""
    lin = lambda c: np.where(c <= 10.31, c / 3294.6, ((c / 255 + 0.055) / 1.055) ** 2.4); ys, xs = np.nonzero(z); g = 12; at = np.s_[max(ys.min() - g, 0):ys.max() + g + 1, max(xs.min() - g, 0):xs.max() + g + 1]
    t = np.where(z, edt(z), -edt(~z))[at]; size = edt(z).max(); inner, ring = t > 0.35 * size, (t < -4) & (t > -g)
    def fine(b):
        L = b[at].mean(2); f = [gaussian_filter(L * q, 1.5) / np.maximum(gaussian_filter(q, 1.5), 1e-3) for q in (inner * 1.0, ring * 1.0)]; return (L / (f[0] + 1))[inner], (L / (f[1] + 1))[ring]      # the weave and the creases, not the label's outline: another garment's label has that too
    def like(p, q):      # on the label and beside it, each by itself: together the step between the two made any dark shape alike (code review, 2026-12-14)
        return min(np.corrcoef(u, v)[0, 1] if len(u) > 2 and min(u.std(), v.std()) > 1e-3 else 0 for u, v in zip(p, q))
    if not inner.any() or not ring.any():
        return None
    best = None; own = fine(a); bright = lin(np.median(a[at][ring], 0)).mean()
    if lin(np.median(a[at][inner], 0)).mean() >= bright:
        return None
    for b in others:
        if b.shape == a.shape and like(own, fine(b)) > alike:
            (c, l), (c0, l0) = ([np.median(q[at][m], 0) for m in (ring, inner)] for q in (b, a)); cloth, lab = float(lin(c).mean()), float(lin(l).mean())
            if cloth > max(bright, 0.5) and lab < cloth and (best is None or cloth > best[0]):
                hue = lin(l) / np.maximum(lin(c), 1e-4); ink = gaussian_filter(b[at].mean(2) * inner, 1.5)[inner] / np.maximum(gaussian_filter(inner * 1.0, 1.5)[inner], 1e-3)
                best = cloth, lab, hue.max() > 1.3 * hue.min() or ink.std() > 0.15 * ink.mean() or np.abs(l - l0).max() < 0.35 * np.abs(c - c0).max()
    if best is None or best[2]:
        return None
    s = np.geomspace(0.01, 100, 4000); sx = s[np.argmin(np.abs(over_black(best[0], s) - best[1]))]; R = lin(np.asarray(colour, float)); return over_black(R, sx) / np.maximum(R, 1e-4)


def sewn_behind(a, z, left, px):
    """(what the cloth's colour is multiplied by, how deep the stitches lie 0..1) where a label is sewn to the inside: `left` of its colour over the label (show_through), and along
    its outline the photo's own stitches, which go through. They are read up to 3 mm in from the outline and drawn 1 mm in: the row in the photo is never quite straight (read at
    1 mm only, the tee's was broken off where it bends)"""
    t = edt(z); L = a.mean(2); gy, gx = np.gradient(gaussian_filter(t, 1.0)); n = np.maximum(np.hypot(gy, gx), 1e-6); y, x = np.mgrid[:z.shape[0], :z.shape[1]].astype(float)
    across = lambda lo, hi: np.min([sample(L[..., None], x + (d - t) * gx / n, y + (d - t) * gy / n)[..., 0] for d in np.arange(lo * px, hi * px, 0.5)], 0)      # the darkest on the way in, straight across the outline
    row = (t > 0) & (t < 0.3 * px); L = np.clip(across(0.0, 0.3) / np.maximum(np.median(across(0.4, 0.7)[row]), 1), 0.3, 1)
    line = np.exp(-((t - 0.1 * px) / (0.07 * px)) ** 2) * z; return np.where(z[..., None], np.maximum(left, 0) ** (1 / 2.2), 1) * (1 - line * (1 - L))[..., None], line


def label_piece(a, cut, cloth, colour, px):
    """a sewn-on label as it would look in even light, and where it is (bool): its colours times what the light on the cloth round it lacks. Only its full
    shape, without dents: a smudge of the photo hanging on it (under half its width) is not part of it."""
    core = np.zeros_like(cut); lb, n = label(cut); tags = []
    for k in range(1, n + 1):
        q = lb == k; ys, xs = np.nonzero(q); b = int(max(min(np.ptp(ys), np.ptp(xs)) * 0.5, 3)); q = binary_opening(q, np.ones((b, b)))
        if q.any():
            ys, xs = np.nonzero(q); z = np.zeros(cut.shape, np.uint8); h = cv2.convexHull(np.c_[xs, ys].astype(np.int32)); box = cv2.minAreaRect(h)
            if cv2.contourArea(h) > 0.85 * box[1][0] * box[1][1]:      # nearly a rectangle: it was cut as one, its ragged outline is the photo's
                h = np.round(cv2.boxPoints(box)).astype(np.int32)
            cv2.fillConvexPoly(z, h, 1); tags.append(to_edge(a, z > 0, px)); core |= tags[-1]
    w = gaussian_filter((cloth & ~cut).astype(float), 1.2 * px); light = np.stack([gaussian_filter(a[..., c] * (cloth & ~cut), 1.2 * px) for c in range(3)], 2) / np.maximum(w, 1e-4)[..., None]
    k = np.asarray(colour, float) / np.maximum(light, 1); sure = light ** 2 / (light ** 2 + 25.0 ** 2); lit = (sure * k).sum(2, keepdims=True) / np.maximum(sure.sum(2, keepdims=True), 1e-6); k = lit + (k - lit) * sure      # how tinted the light is, a dark channel tells badly: one level off in a green of 10 made a white label lilac (2026-12-13)
    o = np.clip(a * np.clip(k, 0.5, 3), 0, 255)      # a channel each: the photo of the back may be bluer than the front's, and the label was then more purple than its cloth (blind judges, 2026-12-13)
    for z in tags:      # a plain one (nothing printed on it): the bright and dark patches on it are creases and the camera's moire. Its colour, and the line round it where it is sewn down
        ys, xs = np.nonzero(z); g = int(1.3 * px); at = np.s_[max(ys.min() - g, 0):ys.max() + g, max(xs.min() - g, 0):xs.max() + g]; z, b = z[at], o[at]; t = edt(z); w = max(0.12 * px, 2)
        near = beside(a[at], z, (cloth & ~cut)[at], colour, px); inner = t > 0.2 * px; f = np.stack([gaussian_filter(b[..., c] * z, 0.1 * px) / np.maximum(gaussian_filter(z.astype(float), 0.1 * px), 1e-3) for c in range(3)], 2)
        if inner.any() and f[inner].mean(1).std() < 0.2 * f[inner].mean():
            own = np.median(b[inner], 0); doubt = 0.6 * max(1 - own.min() / 50, 0); own = own ** (1 - doubt) * (np.asarray(colour, float) * own.mean() / np.mean(colour)) ** doubt; rim = min(np.median(b[z & (t <= w)].mean(1)) / own.mean(), 0.85); own = own if near is None else brighter(own, near / max(np.where(own <= 10.31, own / 3294.6, ((own / 255 + 0.055) / 1.055) ** 2.4).mean(), 1e-6)); edge = np.exp(-((t - 0.1 * px) / (0.1 * px)) ** 2); soft = np.where(z, np.clip(f.mean(2) / own.mean() - 1, -0.3, 0.3), 0) * np.clip(t / (0.3 * px), 0, 1)      # half of its unevenness stays (a flat rectangle looked pasted on, all of it blotched: blind judges, 2026-12-13), its stitches whole. Read off the dark of a photo (a channel under 50: the less, the more) its hue is doubtful and goes half way to the cloth's: left as read it was "more purple than the photograph" to seven judges, with the cloth's own it was brown
            fine = np.where(z, b.mean(2) / np.maximum(f.mean(2), 1), 1) - 1
            o[at] = np.where((edt(~z) < 0.2 * px)[..., None], own * ((1 + 0.45 * soft) * (1 + (0.8 + 0.2 * edge) * fine) * (1 - (1 - rim) * np.exp(-((t - 0.1 * px) / (0.05 * px)) ** 2)))[..., None], b)      # past its outline too, so that no pale rim of the photo is mixed in
    return o, core
