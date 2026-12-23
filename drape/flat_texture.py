"""The look of a top from the product's flat-lay photos, put together on the pattern as the garment is: plain cloth cut from the photo, the neck rib, hem
and cuff laid along their edges, the seams' line, the labels where they are sewn (cloth_pieces.py). The 3D viewer's light does the shading. No AI picture.
Usage: python drape/flat_texture.py <draped.npz> <pattern.json> <products dir with flat_points.json> <out prefix>
Writes <prefix>.png (the pattern: front body | back body | sleeves), <prefix>_n.png (the relief of its folded hems, neckband, seams and labels, as normals)
and <prefix>_uv.npz (uv per draped vertex, how the cloth's colour follows the light), for export_viewer tex=."""
import sys, json, os, glob
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
from prep_panels_lib import sample_edge
import cloth_pieces as cp
import prints
import back_place
import worn_colour
from back_place import back_map
from cloth_mask import cloth_mask
from cloth_pieces import gaussian_filter

draped, patf, pdir, out = sys.argv[1:5]
TH = json.load(open(draped.replace("draped.npz", "fabric_used.json"), encoding="utf-8"))["fabric"]["thick"] * 100      # cm: the measured cloth's
P = json.load(open(f"{pdir}/flat_points.json", encoding="utf-8"))
CHART = json.load(open(f"{pdir}/chart.json", encoding="utf-8")); NECK = CHART["neck"]; CUFF_CM = max([v["소매립"][0] for v in CHART.get("sizes", {}).values() if v.get("소매립")], default=0)
pat = json.load(open(patf, encoding="utf-8")); pat = pat.get("pattern", pat); names = list(pat["panels"])
D = np.load(draped); UV = D["UV"] * 100                                  # pattern cm, each panel's own frame
_G = np.load(draped.replace("draped.npz", "box_mesh.npz")); pid = _G["pid"]
if "names" in _G.files:        # the box mesh's own panel order: the pattern file's changes between builds (2026-12-12)
    names = [str(x) for x in _G["names"]]


def garment_box(a):
    """the garment: the largest dark connected region (the studio grey is uneven and a page may carry thumbnails),
    shrunk 4 px so anti-aliased and rim-lit edge pixels are not taken as cloth (2 px left a light spot on the back)"""
    from scipy.ndimage import label, binary_erosion, binary_fill_holes
    from cloth_mask import by_colour, cloth_mask
    if not by_colour(a, 0.02, 0.5)[2]:      # white on white: only the background remover tells it (2026-12-21)
        cut, _, ok = cloth_mask(a)
        if ok:
            ys, xs = np.nonzero(cut)
            return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), binary_erosion(cut, iterations=4)
    m = a.sum(2) < 400; lab, n = label(m); m = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]) if n else m; light = cloth_mask(a, dark=0.35)[0]; share = lambda z: np.median(z.reshape(-1, 3), 0) / max(np.median(z.reshape(-1, 3), 0).sum(), 1)
    told = light.any() and np.abs(share(a[light]) - share(np.r_[a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3)])).sum() > 0.06; grey = None if told else grey_garment(a)      # told by its colour
    if grey is not None:      # a grey garment: no colour tells it from its shadow, and half of it is lighter than any fixed limit. Black and charcoal too: kept only where it was the larger, their shadow was cut as cloth, 0.9 cm of it (code review, 2026-12-13)
        ys, xs = np.nonzero(grey); return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), binary_erosion(grey, iterations=4)
    if m.sum() < 0.6 * light.sum():      # a light garment (beige, sky blue): what is unlike the background, its shadow left out. Only its shade is that dark (outside review, 2026-12-13)
        light = binary_fill_holes(light); ys, xs = np.nonzero(light); return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), binary_erosion(light, iterations=4)
    from cloth_pieces import gaussian_filter
    g = np.stack([gaussian_filter(a[..., c], 2) for c in range(3)], 2)           # thread noise is not a colour
    sat = (g.max(2) - g.min(2)) / np.maximum(g.mean(2), 1); s0 = np.median(sat[m])
    if s0 > 0.3:                  # a coloured garment: the grey shadow it throws on the studio floor is not cloth.
        # A black or charcoal collar or hem is: a soft studio shadow leaves about half the floor's light, dark cloth far less.
        lum = g.mean(2); m2 = m & ((sat > 0.45 * s0) | (lum < 0.45 * np.median(lum[~m]))); lab, n = label(m2); m = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
    m = binary_fill_holes(m); ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), binary_erosion(m, iterations=4)


def grey_garment(a):
    """the mask of a garment without a colour of its own, or None if it has one: what is darker than half way from the floor to the cloth, its outline moved to where the photo changes most steeply
    (a garment's edge is sharp, its shadow's is soft), by a watershed between its inside and the floor, 3 % of the photo (2 cm) in and out from it. A shadow as dark as the cloth cannot be told from it: seen_whole stops that"""
    from scipy.ndimage import binary_fill_holes, binary_dilation, binary_erosion, label, sobel
    from cloth_pieces import gaussian_filter
    L = gaussian_filter(a.mean(2), 1.0); k = max(int(0.03 * max(L.shape)), 4); bg = np.median(np.r_[L[:6].ravel(), L[-6:].ravel(), L[:, :6].ravel(), L[:, -6:].ravel()]); m = L < bg - 24
    for _ in range(3):      # the cloth's own middle brightness and the floor's: first by a guess, then by what it gave
        lab, n = label(m)
        if not n:
            return None
        m = binary_fill_holes(lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])); own = np.median(a[m], 0); m = L < (own.mean() + bg) / 2
    lab, n = label(m); m = binary_fill_holes(lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])) if n else m
    if np.ptp(own) > 0.12 * own.mean() or bg - own.mean() < 24:
        return None
    G = np.hypot(sobel(L, 0), sobel(L, 1)); mark = np.zeros(L.shape, np.int32); mark[binary_erosion(m, iterations=k)] = 1; mark[~binary_dilation(m, iterations=k)] = 2; from skimage.segmentation import watershed
    return binary_fill_holes(watershed(G, mark) == 1)


def cut_patches(a, m, least=2000):
    """a label, print or patch of another darkness or lightness: a filled-in piece of cloth that differs from what lies round it and is cut off
    sharply all the way round (within 7 px), where shade fades on at least one side. The tee's sewn label on the back, 0.7 of
    the cloth's brightness and nearly its colour, in a fold's shade, was evened out in half as if it were shade (2026-12-12)."""
    import cv2
    from cloth_pieces import gaussian_filter
    from scipy.ndimage import binary_opening, binary_closing, binary_fill_holes, binary_erosion, binary_dilation, maximum_filter, minimum_filter, median_filter, label, distance_transform_edt as edt
    L = a.mean(2); mean = lambda s: gaussian_filter(L * m, s) / (gaussian_filter(m.astype(float), s) + 1e-3); f1, f2, f3 = mean(1), mean(1.5), np.where(m, mean(3), np.median(L[m])); out = np.zeros_like(m); found = []; inner = binary_erosion(m, iterations=8)
    line = lambda t: cv2.line(np.zeros((151, 151), np.uint8), tuple(int(round(75 - 75 * z)) for z in (np.cos(t), np.sin(t))), tuple(int(round(75 + 75 * z)) for z in (np.cos(t), np.sin(t))), 1)
    for dark in (True, False):      # what the cloth would be without the piece: its surroundings closed over it, in one direction or in the one that changes least (a fold's shade runs on one way)
        ways = [cv2.morphologyEx(f3.astype(np.float32), cv2.MORPH_CLOSE if dark else cv2.MORPH_OPEN, line(t)) for t in np.arange(8) * np.pi / 8]
        for over, lim in [(o, l) for o in [(np.min if dark else np.max)(ways, 0)] + ways[::2] for l in ((0.25, 0.32, 0.4, 0.47, 0.54, 0.6, 0.7, 0.8, 0.87, 0.91) if dark else (2.0, 1.5, 1.3, 1.2))]:
            ratio = f3 / np.maximum(over, 1)
            lab, n = label(binary_opening(inner & (ratio < lim if dark else ratio > lim), np.ones((9, 9)))); size = np.bincount(lab.ravel(), minlength=n + 1)
            for k in np.nonzero(size >= least)[0]:
                ys, xs = np.nonzero(lab == k)
                if k == 0:
                    continue
                if len(ys) < 0.5 * (np.ptp(ys) + 1) * (np.ptp(xs) + 1) or len(ys) > 0.1 * m.sum():      # a label is a full shape, a fold a thread
                    continue
                y0, y1, x0, x1 = max(ys.min() - 25, 0), ys.max() + 26, max(xs.min() - 25, 0), xs.max() + 26; w = (slice(y0, y1), slice(x0, x1)); f, M = f1[w], m[w]; q = binary_fill_holes(binary_closing(lab[w] == k, np.ones((9, 9))))
                g, h = median_filter(f, 9), f2[w]; edge = None
                for last in (False, True):      # its outline: first as the threshold drew it, then where the brightness is halfway between in and out
                    ring = binary_dilation(q, iterations=14) & ~binary_dilation(q, iterations=8) & M; core = binary_erosion(q, iterations=5)
                    if ring.sum() < 50 or core.sum() < least / 4:
                        break
                    oi, ii = (edt(~z, return_indices=True)[1] for z in (ring, core)); o_, i_ = g[oi[0], oi[1]], g[ii[0], ii[1]]
                    if last:
                        edge = q & ~binary_erosion(q)
                    else:
                        mid = (o_ + i_) / 2; q = binary_fill_holes(binary_opening(binary_closing((h < mid if dark else h > mid) & binary_dilation(q, iterations=10) & M, np.ones((5, 5))), np.ones((9, 9))))
                if edge is None:
                    continue
                d_ = ((o_ - i_) if dark else (i_ - o_))[edge]; jump = (maximum_filter(h, 7) - minimum_filter(h, 7))[edge]; step = (jump > 0.8 * d_) & (d_ > 0.12 * o_[edge])      # nearly all of the change within 7 px
                if step.mean() > 0.88:
                    found.append((step.mean(), w, binary_dilation(q, np.ones((3, 3)), iterations=4) & M))
    for _, w, q in sorted(found, key=lambda z: -z[0]):      # of several outlines of one piece the sharpest
        if not (out[w] & q).any():
            out[w] |= q
    return out


def left_out(a, m, cut, ppc, middle=None):
    """what of the photo is neither the garment's cloth, nor its shade, nor a patch that was found (cut): cut_patches finds what is under some 7 cm one way. Larger: cut off sharply (shade fades on
    one side) and wide both ways (the gap beside a sleeve is sharp in places, but narrow). Narrow ones (lettering, stripes, an outline) where no such gap is, in the middle of the body, or far lighter
    than light makes cloth. Any size: of a hue that shade does not give the cloth (shade only deepens the cloth's own). It was
    painted over with plain cloth without a word (code review, 2026-12-13). NOT told of: a print of the cloth's own hue less than about a fifth darker or a quarter lighter than it. Folds shade plain
    cloth as much: looking for it (0.91 and 1.12 of the cloth's light) told of plain cloth in 10 of 64 tries and found few of the prints. Nor, on a dark cloth of a strong colour, a print a
    little redder or bluer than it (dark purple on burgundy: letters found in part, a stripe not), and a washed charcoal is told of though it is plain (2026-12-14)"""
    import cv2
    from scipy.ndimage import binary_dilation, binary_erosion, maximum_filter, minimum_filter, label, distance_transform_edt, find_objects
    from cloth_pieces import gaussian_filter
    w = gaussian_filter(m.astype(float), 1.5) + 1e-6; B = np.stack([gaussian_filter(a[..., c] * m, 1.5) / w for c in range(3)], 2); L = B.mean(2); own = np.median(B[m], 0); r = L / own.mean()
    d = B / np.maximum(B.sum(2, keepdims=True), 1) - own / own.sum(); e = own / own.sum() - 1 / 3; e = e / np.linalg.norm(e) if np.linalg.norm(e) > 0.05 else 0 * e; hue = np.abs(d - np.maximum(d @ e, 0)[..., None] * e).max(2)
    jump = (maximum_filter(L, 9) - minimum_filter(L, 9)) / own.mean(); jump_h = maximum_filter(hue, 9) - minimum_filter(hue, 9); jump_h = jump_h - np.median(jump_h[m]); inner = binary_erosion(m, iterations=int(0.3 * ppc)) & ~binary_dilation(cut, iterations=int(0.3 * ppc)); deep = binary_erosion(m, iterations=int(0.5 * ppc)); out = np.zeros_like(m)
    # a print that a fold's shade or a lit place runs across or touches stands out only from the cloth beside it: the light of the cloth without it, in sixteen directions (in eight a fold's shade lay askew of all) (as cut_patches, at a fifth of the size, over 25 cm)
    few = max(int(ppc / 4), 1); small = cv2.resize(np.where(m, r, 1).astype(np.float32), None, fx=1 / few, fy=1 / few, interpolation=cv2.INTER_AREA); h = int(12.5 * ppc / few); line = lambda t: cv2.line(np.zeros((2 * h + 1,) * 2, np.uint8), (int(round(h - h * np.cos(t))), int(round(h - h * np.sin(t)))), (int(round(h + h * np.cos(t))), int(round(h + h * np.sin(t)))), 1)
    lines = [line(t) for t in np.arange(16) * np.pi / 16]; tries = [(True, r, (hue > 0.14) & (L > 12)), (None, 1 + hue, (hue > 0.05) & (L > 12))]      # None: a hue near the cloth's own, so its edge has to be sharp, in hue (code review, 2026-12-13)
    for dark, way, most, steps in ((True, cv2.MORPH_CLOSE, np.min, (0.2, 0.35, 0.5, 0.65, 0.8)), (False, cv2.MORPH_OPEN, np.max, (1.25, 1.35, 1.5, 1.65, 1.9, 2.5))):
        ways = [cv2.resize(cv2.morphologyEx(small, way, k, borderType=cv2.BORDER_REPLICATE), m.shape[::-1]) for k in lines]; tries += [(False, q, q < t if dark else q > t) for q in [r] + [r / np.maximum(z, 0.05) for z in [most(ways, 0)] + ways[::4]] for t in steps]
    gap_ = int(3 * ppc)
    for dyed, r, piece in tries:
        lab, n = label(cv2.morphologyEx((inner & piece).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))); size = np.bincount(lab.ravel(), minlength=n + 1); where = find_objects(lab)
        for k in np.flatnonzero(size[1:] > 0.5 * ppc ** 2) + 1:
            at = tuple(slice(max(q.start - 2, 0), q.stop + 2) for q in where[k - 1]); z = np.pad(lab[at] == k, 1); wide = 2 * distance_transform_edt(z).max() / ppc; z = z[1:-1, 1:-1]
            mid_ = np.median(r[at][z]); thin = dyed is None or dyed is False and (mid_ > 3.5 or middle is not None and middle[at][z].mean() > 0.9 and (mid_ < 0.6 or mid_ > 1.6))
            if not (dyed or thin or (wide > 3 and size[k] > 9 * ppc ** 2)):
                continue
            edge = lambda q: (lambda e: (jump_h[at][e] > 0.6 * (mid_ - 1) if dyed is None else jump[at][e] > 0.6 * abs(mid_ - 1) * L[at][e] / own.mean() / np.maximum(r[at][e], 0.05)).mean() if e.sum() > 20 else 0)((q & ~binary_erosion(q))[gap_:-gap_, gap_:-gap_] & deep[at])
            full = np.pad(z, gap_); sharp = 0 if dyed else edge(full)
            if sharp <= 0.85 and wide > 3:      # a bay where a fold's shade runs into a print is no edge of it
                sharp = edge(cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((gap_, gap_), np.uint8)) > 0)
            if dyed or (sharp > (0.95 if dyed is None else 0.85) and wide > 3) or (thin and sharp > 0.95):      # a fold of the real garments is sharp along 0.93 of its outline at most, a letter along all of it
                out[at] |= z
    return out


def on_sleeves(cut, seams, ppc):
    """cm2 of the found patches (cut) that lie on the sleeves: beyond the line from a sleeve's top (S) to its inner corner at the cuff (Ci), on either side (seams: [(S, Ci), (S, Ci)], px of the photo).
    They were left out without a word (code review, 2026-12-13)"""
    y, x = np.nonzero(cut); a, b = [np.interp(y, [p[1] for p in q], [p[0] for p in q]) for q in seams]; return float(((x < np.minimum(a, b)) | (x > np.maximum(a, b))).sum() / ppc ** 2)


def seen_whole(m, x0, x1, y0, y1, arms, ppc, inner=0.85):
    """does the mask hold the garment and end where it does? The body between its sides (x0, x1), from under the neck (y0) to the hem (y1), and each sleeve (arms: its top and the two corners of its
    cuff; inner: how much of it is looked at, its places on the back photo are only worked out) are in it, and what lies under the hem is not. A white tee on a light grey floor was neither; a white label at a sleeve's edge was cut out of the garment as floor (code review, 2026-12-13)"""
    from PIL import ImageDraw
    w = 0.1 * (x1 - x0); s = lambda a, b: m[max(int(a), 0):max(int(b), 1), int(x0 + w):int(x1 - w)]; under = s(y1 + 1.2 * ppc, y1 + 2 * ppc); ok = s(y0, y1 - ppc).mean() > 0.97 and (under.mean() if under.size else 0) < 0.05
    for q in arms:
        q = np.asarray(q, float); q = q.mean(0) + inner * (q - q.mean(0)); t = Image.new("1", m.shape[::-1]); ImageDraw.Draw(t).polygon([tuple(p) for p in q], fill=1); ok = ok and m[np.asarray(t)].mean() > 0.985
    return bool(ok)


def flatten_light(a, m, sigma=10, med=None, cut=None):
    """the flat lay's own light (lit fold edges, shade in the folds) would be painted onto the 3D cloth, where the 3D
    light shades it again. Cloth in shade is not only darker but another colour (the m6238769 burgundy turns a
    saturated red): evening the brightness alone left red stripes down the whole tee (user, 2026-12-12). So the
    garment's own colour at each brightness is read off the photo (median of each channel per brightness level of its
    blur) and every pixel is scaled, channel by channel, from the colour its shade has to the garment's median colour.
    A second, small pass takes out what coloured light is left. Threads and stitches (finer than the blur) stay.
    med: the colour to bring it to (the back photo takes the front's, so the side seams do not change colour).
    Labels and prints far off the cloth's brightness (over 1.8x, under 0.45x) are left as photographed."""
    from cloth_pieces import gaussian_filter
    cut = cut_patches(a, m) if cut is None else cut; w = gaussian_filter(m.astype(float), sigma) + 1e-6
    blur = lambda z: np.stack([gaussian_filter(z[..., c] * m, sigma) / w for c in range(3)], 2)
    B = blur(a); Lb = B.mean(2); own = np.median(B[m], 0); med = own if med is None else med; Lm = np.median(Lb[m])
    plain = m & (Lb < 1.8 * Lm) & (Lb > 0.45 * Lm)
    sat = lambda z: (z.max(-1) - z.min(-1)) / np.maximum(z.mean(-1), 1)
    if sat(own) > 0.3:            # on a coloured garment deep shade keeps the colour, a black label does not
        plain |= m & (Lb < Lm) & (Lb > 0.12 * Lm) & (sat(B) > 0.6 * sat(own))
        plain |= m & (Lb > Lm) & (sat(B) > 0.5 * sat(own)) & (np.abs(B / np.maximum(B.mean(2, keepdims=True), 1) - own / own.mean()).max(2) < 0.35)      # and cloth in strong light keeps its hue, a white
        # label does not: a lit shoulder of the knit stayed as a pink flake (2026-12-12)
    plain &= ~cut; keep = m & plain; w2 = gaussian_filter(keep.astype(float), sigma); has = w2 > 0.02      # the light on the cloth beside a label is read off the cloth alone: the label's own
    # brightness gave it a halo
    blur = lambda z: np.where(has[..., None], np.stack([gaussian_filter(z[..., c] * keep, sigma) for c in range(3)], 2) / np.maximum(w2, 0.02)[..., None], z); B = np.where(plain[..., None], blur(a), B); Lb = B.mean(2)
    q = np.unique(np.quantile(Lb[plain], np.linspace(0, 1, 41))); mid = (q[1:] + q[:-1]) / 2; lab = np.clip(np.searchsorted(q, Lb[plain]) - 1, 0, len(mid) - 1)
    curve = np.array([[np.median(B[plain][lab == k, c]) if (lab == k).any() else np.nan for c in range(3)] for k in range(len(mid))])
    good = np.isfinite(curve[:, 0]); k = np.ones(a.shape)
    for c in range(3):
        k[..., c] = np.where(plain, med[c] / np.maximum(np.interp(Lb, mid[good], curve[good, c]), 1), 1)
    out = np.where(plain[..., None], B * k + (a - B) * np.minimum(k, 1), a); left = np.clip(med / np.maximum(blur(out), 1), 0.8, 1.25)
    return np.clip(out * np.where(plain[..., None], left, 1), 0, 255)


def press(a, cloth, size=10):
    """the small creases of a garment laid out by hand (2 to 10 px wide: finer than the folds flatten_light evens, coarser than the thread) pressed
    down to what the garment's smoothest places have (a seventh of it; the smooth half's still read as scratches, 2026-12-13). They are light on creases the worn garment does not have: one sleeve looked like bark beside
    a smooth body (blind judges, 2026-12-12). cloth: plain cloth only; ribs, hems, stitches and labels stay as photographed."""
    from cloth_pieces import gaussian_filter
    w = lambda s: np.maximum(gaussian_filter(cloth.astype(float), s), 1e-3); g = lambda z, s: gaussian_filter(z * cloth, s) / w(s)
    soft = np.clip(gaussian_filter(cloth.astype(float), 3) * 2 - 1, 0, 1); want = None
    for _ in range(3):      # the band is cut with soft edges: one pass leaves a part
        band = np.stack([g(a[..., c], 1.5) - g(a[..., c], size) for c in range(3)], 2); rough = np.sqrt(g((band ** 2).mean(2), 2 * size)); want = (np.quantile(rough[cloth], 0.15) if cloth.any() else 0) if want is None else want
        a = np.clip(a - (soft * (1 - np.minimum(1, want / np.maximum(rough, 1e-6))))[..., None] * band, 0, 255)
    return a


def deep_shade(a, m):
    """where the photo shows a shadow and not cloth: the gap between sleeve and body, the dark side of a fold (under 0.55
    of the garment's brightness over 4 px, and wider than a seam line). Evening its light out only made it a saturated
    red band with a white rim: on the 3D sleeve it looked like a groove in the shoulder and a melted arm pit (user,
    2026-12-12). A print or a label is that dark too. Two things tell them apart: shade keeps the garment's
    colour (if it has one), and shade comes on gradually on at least one side, where a print is cut off sharply all round
    (from full brightness to dark within 7 px): the only sign there is on a grey or black garment."""
    from cloth_pieces import gaussian_filter
    from scipy.ndimage import binary_opening, binary_dilation, binary_erosion, maximum_filter, label
    L = a.mean(2); B = np.stack([gaussian_filter(a[..., c] * m, 4) / (gaussian_filter(m.astype(float), 4) + 1e-6) for c in range(3)], 2); Lb = B.mean(2); own = np.median(a[m], 0)
    d = m & (Lb < 0.55 * np.median(L[m])); sat = lambda z: (z.max(-1) - z.min(-1)) / np.maximum(z.mean(-1), 1)
    near_bright = maximum_filter(gaussian_filter(L, 1) * m, 15) > 0.85 * np.median(L[m])
    core = binary_opening(d, np.ones((7, 7))); lab, n = label(d); keep = np.unique(lab[core]); keep = keep[keep > 0]; size = np.maximum(np.bincount(lab.ravel(), minlength=n + 1), 1)
    rim_ = d & ~binary_erosion(d) & binary_erosion(m, iterations=8); all_ = np.bincount(lab[rim_], minlength=n + 1); sharp = np.bincount(lab[rim_ & near_bright], minlength=n + 1) / np.maximum(all_, 1)
    hued = np.bincount(lab[d & (sat(B) > 0.6 * sat(own))], minlength=n + 1) / size if sat(own) > 0.3 else np.ones(n + 1)      # judged by the whole
    # patch: the soft edge of a black print is dark and has the garment's colour, as shade has, but its middle has not
    d = np.isin(lab, [k for k in keep if hued[k] > 0.8 and not (all_[k] > 20 and sharp[k] > 0.85)])
    return binary_dilation(d, iterations=10) & m


def neck_half(down, w, deep, r, v):
    """half width of the neck's surroundings, r cm round a neckline of half width w and depth deep (an ellipse, or a V), `down` cm
    below its top; 0 under it. (It was a box under the neckline: the tape sewn along the tee's back neck was cut up, 2026-12-12)"""
    d = np.maximum(down, 0); return np.maximum(w * (1 - d / deep) + r * np.hypot(w, deep) / deep, 0) if v else (w + r) * np.sqrt(np.clip(1 - (d / (deep + r)) ** 2, 0, 1))


rng = np.random.default_rng(0); SC = 24.0      # px a cm of the pattern in the texture
photo = [np.asarray(Image.open(f"{pdir}/{P[k]}").convert("RGB"), float) for k in ("front", "back")]; boxes = list(ThreadPoolExecutor(2).map(garment_box, photo)); (fbox, fm), (bbox, bm) = boxes; fr, bk = photo
if (k_ := back_place.larger(fbox, bbox)) != 1:
    bk = back_place.resized(bk, k_)      # all below is measured at the front's px a cm
    bbox, bm = garment_box(bk)
panel = lambda n: np.array(pat["panels"][n]["vertices"], float); tors = [n for n in names if "torso" in n]; top = max(panel(n)[:, 1].max() for n in tors); ppc = (P["hem_y"] - P["neck_y"]) / top; cx = np.mean(P["hem_x"]); med = np.median(fr[fm], 0)
to_back = back_map(fbox, bbox, fm, bm)      # same place in the garment, seen from behind (back_place.py)
chest_ = next(iter(CHART["sizes"].values()))["가슴단면"]
long_ = (P["hem_y"] - P["neck_y"]) / ppc
hem_at = {"front": (cx, P["hem_y"]), "back": to_back((cx, P["hem_y"]))}
# px a pattern cm across, for prints, read on print_check's mask (garment_box's lost 12 px of m7870287's back: 2 % of its width)
laid_ = {k: [[at(np.array(P[f"sleeve_image_{w}"][q], float)) for q in ("S", "Co")] for w in ("left", "right")] for k, at in (("front", np.asarray), ("back", to_back))}
print_px = {k: prints.across(cloth_mask(ph_.astype(int))[0], *hem_at[k], ppc, long_, chest_, sleeves=laid_[k]) for k, ph_ in (("front", fr), ("back", bk))}
for k_, m_ in (("front", fm), ("back", bm)):
    (xa, ya), (xb, yb) = [p if k_ == "front" else to_back(p) for p in ((P["hem_x"][0], P["neck_y"] + (NECK["front_depth_cm"] + 4) * ppc), (P["hem_x"][1], P["hem_y"]))]
    if not seen_whole(m_, min(xa, xb), max(xa, xb), ya, yb, [[p if k_ == "front" else to_back(p) for p in (np.array(P[f"sleeve_image_{w_}"][q], float) for q in ("S", "Co", "Ci"))] for w_ in ("left", "right")], ppc, 0.85 if k_ == "front" else 0.75):
        sys.exit(f"{k_} photo: the garment cannot be told from the background (a white garment, or a white label at its edge, on a light floor?): flat_texture.py cannot draw it")
RIB = (P["hem_y"] - P["rib_top_y"]) / ppc; BACK_D = NECK.get("back_depth_cm", 3.0); NR = NECK.get("rib_cm") or 2.0; vneck = "V" in NECK["shape"]; resize = lambda s: np.asarray(Image.fromarray(np.clip(s, 0, 255).astype(np.uint8)).resize((max(round(s.shape[1] * SC / ppc), 1), max(round(s.shape[0] * SC / ppc), 1)), Image.LANCZOS), float)


def known_patches(a, m):
    """cut_patches, kept beside the photo between runs (30 s a photo): the name is made from the picture and the code that looks at it"""
    import hashlib, inspect, os
    f = f"{pdir}/patches_{hashlib.sha256(a.astype(np.uint8).tobytes() + m.tobytes() + inspect.getsource(cut_patches).encode()).hexdigest()[:12]}.npy"
    if not os.path.exists(f):
        np.save(f, cut_patches(a, m))
    return np.load(f)


def plain_cloth(a, m, back):
    """(the photo in even light, where it shows plain cloth of the body: no neck, hem, sleeve, label, or shade too deep to read)"""
    cut = known_patches(a, m); even = flatten_light(a, m, med=med, cut=cut); H, W = m.shape; B = np.stack([gaussian_filter(a[..., c], 4) for c in range(3)], 2); Lb = B.mean(2); Lm = np.median(Lb[m]); tint = np.abs(B / np.maximum(Lb[..., None], 1) - np.median((B / np.maximum(Lb[..., None], 1))[m], 0)).max(2)
    mid = to_back((cx, P["neck_y"])) if back else np.array([cx, P["neck_y"]]); down = (np.arange(H) - mid[1]) / ppc; wide = neck_half(down, NECK["width_cm"] / 2, BACK_D if back else NECK["front_depth_cm"], NR + 1.5, vneck and not back)
    far = np.abs(np.arange(W)[None] - mid[0]); half_ = (P["hem_x"][1] - P["hem_x"][0]) / 2; good = binary_erosion(m, iterations=int(0.6 * ppc)) & ~binary_dilation(cut | (tint > 0.35), iterations=int(0.5 * ppc)) & (Lb > 0.6 * Lm) & (Lb < 1.6 * Lm) & ~deep_shade(a, m) & (far > (wide * ppc)[:, None]) & (far < 0.75 * half_) & (np.arange(H)[:, None] < (to_back((cx, P["hem_y"]))[1] if back else P["hem_y"]) - (max(RIB, 2.5) + 1) * ppc) & (np.arange(H)[:, None] > mid[1] + 4 * ppc)
    return even, good, cut


side_by_side = ThreadPoolExecutor(4).map      # numpy, scipy and OpenCV let the other threads run
(feven, fgood, fcut), (beven, bgood, bcut) = side_by_side(plain_cloth, (fr, bk), (fm, bm), (False, True))
printed, inked = {}, {}
arms = [[np.array(P[f"sleeve_image_{k}"][q], float) for q in ("S", "Ci")] for k in ("left", "right")]
for k_, a_, m_, cut_, arms_ in (("front", fr, fm, fcut, arms), ("back", bk, bm, bcut, [[to_back(p) for p in q] for q in arms])):      # what cannot be drawn stops the garment: nothing is left out without a word
    bow_ = NECK.get("bow_cm") or 0.0; mid_ = to_back((cx, P["neck_y"])) if k_ == "back" else (cx, P["neck_y"]); hole = np.abs(np.arange(m_.shape[1])[None] - mid_[0]) < (neck_half((np.arange(m_.shape[0]) - mid_[1]) / ppc, NECK["width_cm"] / 2, BACK_D if k_ == "back" else NECK["front_depth_cm"], 0.3 + bow_, vneck and k_ == "front") * ppc)[:, None]      # through the neck one sees the inside of the other panel
    band_ = np.abs(np.arange(m_.shape[1])[None] - mid_[0]) < (neck_half((np.arange(m_.shape[0]) - mid_[1]) / ppc, NECK["width_cm"] / 2, BACK_D if k_ == "back" else NECK["front_depth_cm"], NR + 1.0 + bow_, vneck and k_ == "front") * ppc)[:, None]      # the neckband and the shade under it: looked at in band()
    middle = (np.abs(np.arange(m_.shape[1])[None] - mid_[0]) < 0.75 * (P["hem_x"][1] - P["hem_x"][0]) / 2) & (np.arange(m_.shape[0])[:, None] < (to_back((cx, P["hem_y"]))[1] if k_ == "back" else P["hem_y"]) - (max(RIB, 2.5) + 1) * ppc) & ~band_
    left_ = left_out(a_, m_, cut_ | hole & m_, ppc, middle)
    left_ = left_ if left_.sum() > 2 * ppc ** 2 else np.zeros_like(left_)
    dark_, unsure_ = prints.shade(a_, m_, med, ppc)
    near_ = np.abs(np.arange(m_.shape[1])[None] - mid_[0]) < 0.92 * (P["hem_x"][1] - P["hem_x"][0]) / 2      # nearly to the side seams: the ink is cut off sharply, no side fold
    tone_, out_ = prints.whole(prints.toned(a_, m_, med, ppc) & ~hole, near_ & middle.any(1)[:, None] & ~band_, band_)
    if z_ := prints.told(out_, cut_, ppc):      # a label found as one is no ink
        sys.exit(f"{k_} photo: {z_}, of the cloth's own hue, by a seam, the hem or on a sleeve: flat_texture.py cannot draw that yet")
    left_, dark_ = left_ | tone_ & ~cut_, dark_ & ~tone_
    good_ = fgood if k_ == "front" else bgood
    good_ &= ~binary_dilation(tone_, iterations=int(0.3 * ppc))      # no cloth is cut from there: its letters stood faintly all over
    area_, labels_, refused_ = prints.find(cut_ & ~hole, left_ & ~dark_, (middle | binary_dilation(tone_, iterations=int(prints.RIM_CM * ppc))) & m_, ppc)
    if z_ := prints.told(left_ | refused_, area_, ppc):
        sys.exit(f"{k_} photo: {z_}: flat_texture.py cannot draw that yet")
    if (z_ := (unsure_ & area_).sum() / ppc ** 2) > 2:
        sys.exit(f"{k_} photo: {z_:.0f} cm2 in the print are the cloth's own colour, darker: ink or hard shade? flat_texture.py cannot tell")
    if area_.any():
        printed[k_] = (*prints.even(a_, area_, m_, (cut_ | left_) & area_, med, ppc, dark_), area_)
        cut_ &= labels_ | hole      # the labels alone are sewn on
        print(f"{k_}: a print in {area_.sum() / ppc ** 2:.0f} cm2 of the photo")
    if (z_ := on_sleeves(cut_, arms_, ppc)) > 1:
        sys.exit(f"{k_} photo: {z_:.0f} cm2 of a label or print on a sleeve: flat_texture.py cannot draw that yet")
cloth = cp.one_dye(cp.even_grain(press(feven, fgood), fgood), fgood, med, ppc); nearer = [np.asarray(Image.open(q).convert("RGB"), float) for q in sorted(glob.glob(f"{pdir}/src/*.jpg")) if os.path.basename(q) not in [os.path.basename(P[k].replace("\\", "/")) for k in ("front", "back")]]      # the product page's other photos
sheet = resize(cp.quilt(cloth, fgood, int((top + 4) * ppc), int(62 * ppc), int(3 * ppc), int(0.8 * ppc), rng))


def band(a, path, inward, high, total, inside=False, ribbed=0):
    """a band sewn along an edge, from the photo: laid out straight, levelled, in even light, and quilted to `total` cm. It begins at the edge itself:
    where the studio's background ends, or (inside: a neckline, with the garment's inside beyond it) where the cloth turns brightest. ribbed: how deep its ribs are, cm (0: none)."""
    lead = int(0.8 * ppc); more = int(1.6 * ppc) if inside else 0; s = cp.straighten(a, np.asarray(path, float), inward, int(high * ppc) + 2 * lead + more, -lead); s, up_ = cp.level(s, int(0.5 * ppc)); on = None
    if not inside:
        on = cp.straighten(np.repeat(fm[..., None], 3, 2) * 1.0, np.asarray(path, float), inward, len(s), -lead); on = cp.sample(on, np.broadcast_to(np.arange(on.shape[1])[None], on.shape[:2]), np.arange(len(on))[:, None] + up_[None])[..., 0]
    k = cp.band_start(s, lead + more if inside else 2 * lead, on)
    if k is None:
        sys.exit("the hem or cuff is not where flat_points.json says")
    seam_ = k + int((max(ribbed, NR) if inside else ribbed or 1.2) * ppc); next_ = s[seam_ + int(0.2 * ppc):seam_ + int(1.0 * ppc)]; s = s[k:k + int(high * ppc)]; own_ = s[3:seam_ - k]; print("band's median colour", np.median(own_.reshape(-1, 3), 0).round(), "beside it", np.median(next_.reshape(-1, 3), 0).round(), "cloth's", np.round(med))
    if not cp.same_cloth(own_, next_, med):
        sys.exit("a neckband, hem or cuff of another colour than the body's cloth: flat_texture.py cannot draw that yet")
    n = s.shape[1]; s = s[:, int(0.08 * n):n - int(0.08 * n)]; w = min(int((3 if ribbed else 1.6) * ppc), s.shape[1] // 2); calm = None if ribbed else cp.quiet(s, med, ppc, w)      # the ends of a drawn line are the least sure
    deep = min(cp.rib_depth(s, (NR - 0.3) * ppc) / (0.7 * max(np.sinc(1 / max(0.1 * ppc, 2)), 0.6)), 0.3) if inside else 0.0      # a rib is 1 mm: what a pixel's width and the lens (0.7) take from lines that fine is given back
    s = cp.even_band(s, med, (1.0 if ribbed else 0.35) * ppc, 0.35 * ppc); s = cp.unlit(s, med, (NR + 0.1) * ppc, ppc) if inside else s
    if ribbed:
        return resize(cp.rib_run(s, ribbed * ppc, int(total * ppc) + w, ppc)[0])
    out_ = cp.quilt(s, np.tile(calm, (len(s), 1)), s.shape[0], int(total * ppc) + w, (s.shape[0], w), int(0.33 * w), rng)
    if inside:
        print(f"neck rib {deep:.2f} deep in the photo"); return cp.fine_rib(resize(out_), (NR - 0.06) * SC, deep=deep)
    return resize(cp.stitched(out_, cp.quilt(cloth, fgood, *out_.shape[:2], int(min(3 * ppc, len(out_))), int(0.8 * ppc), rng), ppc))


def collar(n):
    e = next(e for e in pat["panels"][n]["edges"] if "collar" in (e.get("label") or "")); q = sample_edge(panel(n), e, 800); return q if abs(q[0, 0]) < abs(q[-1, 0]) else q[::-1]      # from the centre out


def carried_on(q, far=6.0, step=0.05):
    """(points, cm along) of a neckline carried straight on past both ends: across the V's point the two bands meet in a mitre, and at the shoulder the
    rib is cut off by the seam, not turned round its corner"""
    t = np.arange(far, 0, -step)[:, None]; a, b = q[0] - q[4], q[-1] - q[-5]; a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); u = length(q); return np.vstack([q[0] + t * a, q, q[-1] + t[::-1] * b]), np.r_[-t[:, 0], u, u[-1] + t[::-1, 0]]


def low_curve(x, y):
    """the smooth line (a cubic) most of the points lie on. The outline's own steps of a pixel turned the band's across-direction and fanned the hem's ribs"""
    u = (x - x.mean()) / np.ptp(x); w = np.ones(len(x))
    for _ in range(8):
        c = np.polyval(np.polyfit(u, y, 3, w=w), u); e = np.abs(y - c); w = 1 / (1 + (e / (np.median(e) + 1)) ** 2)
    return c


def off_neck(q, X, Y):
    """(cm from the neckline q, cm along it) at X, Y, the two halves meeting at the centre: the one distance for the neckband's cloth, its seam and its relief. (The seam
    was drawn at the same distance from the line's last point, so it went round the V's point in an arc, across the ribs: blind judge, 2026-12-13)"""
    pts, along = carried_on(np.c_[np.abs(q[:, 0]), q[:, 1]]); d, i = cp.nearest(pts, np.abs(X), Y, 8); return d, along[i]


length = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
fc = collar(next(n for n in names if n.endswith("right_ftorso"))); bc = collar(next(n for n in names if n.endswith("right_btorso"))); ring = 2 * (length(fc)[-1] + length(bc)[-1]); legs = []
for sg in (1, -1):      # the neck rib, off the better seen part of the front's two sides
    q = np.c_[cx + sg * np.abs(fc[:, 0]) * ppc, P["hem_y"] - fc[:, 1] * ppc]; n_ = len(q); legs.append(q[int((0.12 if vneck else 0.0) * n_):int((0.85 if vneck else 0.7) * n_)])
path = legs[0] if vneck else np.vstack([legs[1][::-1], legs[0][1:]]); below = np.array([cx + (np.ptp(path[:, 0]) if vneck else 0) + (path[:, 0].mean() - cx if vneck else 0), path[:, 1].max() + 30 * ppc])
lead_ = int(1.6 * ppc); laid, _ = cp.level(cp.straighten(fr, path, below, int(5 * ppc) + 2 * lead_, -lead_ // 2), int(0.5 * ppc)); NR = round((cp.band_depth(laid[cp.band_start(laid, int(2.4 * ppc)):], ppc) or NR * ppc) / ppc, 2)      # the seam itself, not the width read by eye
tip = P["hem_y"] - fc[0, 1] * ppc; mitre = cp.mitre_look(fr, cx, tip + 0.4 * ppc, tip + 0.9 * NR / max(abs((fc[4] - fc[0])[0]) / np.linalg.norm(fc[4] - fc[0]), 0.3) * ppc, ppc) if vneck else 0.0; print(f"seam down the V's point: {100 * mitre:.0f} % darker than the cloth beside it")
neck = band(fr, path, below, NR + 1.4, ring, inside=True, ribbed=NR if RIB > 1.5 else 0)
BAND = 1 if RIB > 1.5 else 3      # thicknesses the neckband stands above the cloth: a sweater's is one more layer of it; a tee's is a strip of rib, twice as thick as the jersey, folded double, so four against one
# hem and cuff: the photo's own, all the way along
hemh = RIB + 0.6 if RIB > 1.5 else 3.2; hem_w = P["hem_x"][1] - P["hem_x"][0]; hx = np.linspace(P["hem_x"][0] + 0.04 * hem_w, P["hem_x"][1] - 0.04 * hem_w, 400); bot = np.array([np.nonzero(fm[:, int(x)])[0].max() + 4 if fm[:, int(x)].any() else P["hem_y"] for x in hx], float)
hem_cm = max(np.ptp(panel(n)[panel(n)[:, 1] < 1, 0]) for n in tors); hem = band(fr, np.c_[hx, low_curve(hx, np.where(np.abs(bot - P["hem_y"]) < 1.0 * ppc, bot, P["hem_y"]))], (cx, 0), hemh, 4 * hem_cm, ribbed=RIB if RIB > 1.5 else 0); cuffh = CUFF_CM + 0.6 if CUFF_CM else 3.2
sl = next(n for n in names if "sleeve" in n); cuff_cm = np.abs(panel(sl)[np.abs(panel(sl)[:, 0]) < 0.5, 1]).max(); side = P["sleeve_image_left"]; Co, Ci, S = (np.array(side[k], float) for k in ("Co", "Ci", "S")); t_ = np.linspace(0.08, 0.92, 200)[:, None]
cuff = band(fr, Co + (Ci - Co) * t_, S, cuffh, 4 * cuff_cm, ribbed=CUFF_CM); squeeze_h = min(hem_w / ppc / (2 * hem_cm), 1.0) if RIB > 1.5 else 1.0; squeeze_c = min(np.linalg.norm(Ci - Co) / ppc / cuff_cm, 1.0) if CUFF_CM else 1.0      # a rib gathered in has as many ribs as in the photo
groove, topst = cp.seam_look([(fr, fm, P["sleeve_image_left"]["S"], 1), (fr, fm, P["sleeve_image_right"]["S"], -1), (bk, bm, to_back(P["sleeve_image_right"]["S"]), 1), (bk, bm, to_back(P["sleeve_image_left"]["S"]), -1)], ppc)
if RIB <= 1.5 and not CUFF_CM:      # one machine sews both hems: the one the photo shows clearly stands for the other
    if cp.firm(hem, SC) < cp.firm(cuff, SC):
        hem = cuff
    else:
        cuff = hem
row_, pat_ = cp.stitch_row(cuff, SC) if not CUFF_CM else (None, None); topst = topst if row_ is not None else (None, None); print(f"plain cloth {100 * fgood.sum() / fm.sum():.0f} % of the front photo; neck rib {NR} cm, hem {hemh - 0.6 if RIB > 1.5 else 0:.1f}, cuff {CUFF_CM}; arm-hole seam " + (f"{100 * groove:.0f} % darker than the cloth, topstitched beside it, mm (sleeve, body): " + ", ".join("none" if t is None else f"{10 * t:.1f}" for t in topst) if any(topst) else f"{100 * groove:.0f} % darker than the cloth" if groove else "not seen"))


def put(T, S, v, u, high, fade=0.5):
    """band S along an edge over T, where v (cm from the edge) is within it, u cm along"""
    iv, iu = v * SC, np.mod(u * SC, S.shape[1] - 1); s = cp.sample(S, iu, np.clip(iv, 0, S.shape[0] - 1)); w = np.clip((high - v) / fade, 0, 1)[..., None]; return T * (1 - w) + s * w


def lay(kind, X, Y):
    """colours of the body (kind front, back) or of a sleeve at pattern places X, Y (cm)"""
    if kind in ("front", "back"):
        T = cp.sample(sheet, np.mod((X + 31) * SC, sheet.shape[1] - 1), np.mod((top + 2 - Y) * SC, sheet.shape[0] - 1)); T = T if kind == "front" else cp.sample(sheet, np.mod((31 - X) * SC, sheet.shape[1] - 1), np.mod((Y + 1) * SC, sheet.shape[0] - 1)); a, e, cut, m = (fr, feven, fcut, fm) if kind == "front" else (bk, beven, bcut, bm)
        lab, core = cp.label_piece(a, cut, m, med, ppc); mid, sg = ((cx, P["hem_y"]), 1) if kind == "front" else (to_back((cx, P["hem_y"])), -1); px_, py_ = mid[0] + sg * X * ppc, mid[1] - Y * ppc; d = (top - Y); core = core & (np.abs(np.arange(m.shape[1])[None] - mid[0]) > (neck_half((np.arange(m.shape[0]) - (mid[1] - top * ppc)) / ppc, NECK["width_cm"] / 2, 3.0 if kind == "back" else NECK["front_depth_cm"], 0.3, vneck and kind == "front") * ppc)[:, None])      # a label inside the neck is not on the cloth
        mine = np.isin(pid, [k for k, n in enumerate(names) if n.endswith("ftorso" if kind == "front" else "btorso")]); bits, nb = cp.label(core)
        for k_ in range(1, nb + 1):      # a patch keeps its shape on cloth that is pulled askew
            ys_, xs_ = np.nonzero(bits == k_); at = np.array([sg * (xs_.mean() - mid[0]), mid[1] - ys_.mean()]) / ppc; size = np.hypot(np.ptp(xs_), np.ptp(ys_)) / ppc / 2; by_it = mine & (np.linalg.norm(UV - at, axis=1) < size + 1); here = np.hypot(X - at[0], Y - at[1]) < 1.5 * size + 0.5
            if by_it.sum() > 12:
                Xp, Yp = cp.stiff_patch(X, Y, at, UV[by_it], D["V"][by_it] * 100); px_, py_ = np.where(here, mid[0] + sg * Xp * ppc, px_), np.where(here, mid[1] - Yp * ppc, py_)
        w = np.clip(cp.sample(gaussian_filter(core.astype(float), 0.7)[..., None], px_, py_) * 2 - 0.5, 0, 1); bare = T; T = T * (1 - w) + cp.sample(lab, px_, py_) * w; sewn_on[kind] = w[..., 0]; woven[kind] = w[..., 0]
        for k_ in range(1, (parts := cp.label(core))[1] + 1):      # a label that another photo of the garment shows nearer
            ys_, xs_ = np.nonzero(parts[0] == k_); at_neck = kind == "back" and abs(xs_.mean() - mid[0]) < 3 * ppc and 0 < ys_.mean() - (mid[1] - top * ppc) < 12 * ppc      # where the inside label is: at the middle of the back neck
            left = cp.show_through(a, parts[0] == k_, nearer, med) if at_neck else None
            if left is not None:      # it is sewn to the inside: the cloth runs on over it, with its stitches
                by_, line_ = cp.sewn_behind(a, parts[0] == k_, left, ppc); on_ = np.clip(cp.sample(gaussian_filter((parts[0] == k_).astype(float), 0.7)[..., None], px_, py_) * 2 - 0.5, 0, 1)
                T = np.where(on_ > 0, bare * (1 - on_) + bare * cp.sample(by_, px_, py_) * on_, T); sewn_on[kind] = sewn_on[kind] - 0.8 * cp.sample(line_[..., None], px_, py_)[..., 0]; print(f"{kind} label: sewn to the inside, {np.round(left, 2).tolist()} of the cloth's colour is left over it"); continue
            near = cp.closeup(a, parts[0] == k_, nearer)
            if near:
                b, solid, z_, x0_, y0_ = near; b, solid = cp.clean_rim(b, solid, 0.05 * ppc * z_); bx_, by_ = (px_ - x0_) * z_, (py_ - y0_) * z_; in_ = (bx_ > 0) & (by_ > 0) & (bx_ < b.shape[1] - 1) & (by_ < b.shape[0] - 1); s_ = cp.sample(solid[..., None], np.clip(bx_, 0, b.shape[1] - 1), np.clip(by_, 0, b.shape[0] - 1)); s_ = s_ * in_[..., None]; woven[kind] = np.where(in_, 0, woven[kind])      # this label's only: the cloth over another one lost its weave (code review, 2026-12-14)
                light_ = lab[parts[0] == k_].mean(0) / np.maximum(a[parts[0] == k_].mean(0), 1); T = np.where(in_[..., None], bare * (1 - s_) + cp.sample(b, np.clip(bx_, 0, b.shape[1] - 1), np.clip(by_, 0, b.shape[0] - 1)) * light_ * s_, T); sewn_on[kind] = np.where(in_, s_[..., 0], sewn_on[kind])
        if kind in printed:
            T, inked[kind] = prints.lay(T, printed[kind], mid[0] + sg * X * print_px[kind], mid[1] - Y * ppc, ppc)
        T = put(T, hem, Y, X * squeeze_h + (1 if kind == "front" else 3) * hem_cm, hemh);      # its two ends meet at a side seam (at the centre front a rib was cut off)
        q = fc if kind == "front" else bc; dist, u = off_neck(q, X, Y)
        u = u if kind == "front" else length(fc)[-1] + length(bc)[-1] - u; u = np.mod(np.where(X >= 0, u, ring - u) + length(fc)[-1], ring); T = put(T, neck, dist, u, NR + (1.3 if any(topst) else 0.2), 0.2)      # round the neck in one run: centre front, shoulder, centre back; its two ends meet at the right shoulder seam. Below the seam the photo's band is needed for rows of stitches only (without them it was a blurred strip under a sweater's collar: blind judge, 2026-12-13)
        if vneck and kind == "front":      # the seam where the two bands meet
            T = T * (1 - mitre * np.exp(-(X / 0.07) ** 2) * np.clip((NR - dist) / 0.1 + 0.5, 0, 1))[..., None]
    else:
        T = cp.sample(sheet, np.mod((Y + 30) * SC, sheet.shape[1] - 1), np.mod((np.abs(X) + 3) * SC, sheet.shape[0] - 1)); T = put(T, cuff, np.abs(X), (Y if kind.endswith("_f") else -Y) * squeeze_c + 2 * cuff_cm, cuffh)
    return T


def down_side(n, to, q):
    """the side seam is pressed open and no seam of the photo is it: half as deep as the arm hole's, which was measured (as deep, it was a line drawn with a ruler: blind judge, 2026-12-13)"""
    return 0.5 if "torso" in n and "torso" in to and np.ptp(q[:, 0]) < np.ptp(q[:, 1]) else 1.0


def seams(n, X, Y, T):
    """the seam's groove along the edges of panel n that are sewn in the real garment (not the pattern's centre lines nor the sleeve's over-arm fold), and
    beside the arm-hole and the shoulder seam the rows of topstitching, where the photo has them: the hem's own stitches"""
    if groove is None:
        return T
    V = panel(n); ed = pat["panels"][n]["edges"]; col_ = {k for e in ed if (e.get("label") or "").endswith("collar") for k in e["endpoints"]}
    on = np.clip((off_neck(collar(n), X, Y)[0] - NR) / 0.1, 0, 1) if col_ else 1.0      # the neckband is one piece: no shoulder seam in it
    for k, e in enumerate(ed):
        q = sample_edge(V, e, 600); to = next((b["panel"] for st in pat["stitches"] for a, b in (st, st[::-1]) if a["panel"] == n and a["edge"] == k), None)
        if to is None or (e.get("label") or "").endswith("collar") or (np.abs(q[:, 0]) < 0.05).all() or (np.abs(q[:, 1]) < 0.05).all():
            continue
        d, i = cp.nearest(q, X, Y, 3); T = T * (1 - on * groove * down_side(n, to, q) * np.exp(-(d / 0.1) ** 2))[..., None]
        topst_ = topst["sleeve" not in n]
        if topst_ and (("sleeve" in n) != ("sleeve" in to) or (n.endswith("torso") and set(e["endpoints"]) & col_)):
            u = length(q)[i]; s = cp.sample(pat_[..., None], np.mod(u * SC, pat_.shape[1] - 1), np.clip(row_ + (d - topst_) * SC, 0, len(pat_) - 1))[..., 0]; T = T * (1 + on * s * np.clip(1.5 - np.abs(d - topst_) / 0.14, 0, 1))[..., None]
    return T


def relief(n, X, Y):
    """how far (cm) the surface of panel n stands out at X, Y: one thickness of the cloth (TH, measured) for every layer that lies under it. A hem is folded up to its line of
    stitches, a neckband is sewn on double, seam allowances are folded to the body's side and stitched down, stitches draw the cloth in"""
    soft = lambda d, w=0.06: 1 / (1 + np.exp(-np.clip(d / w * 2, -30, 30))); V = panel(n); h = np.zeros(X.shape); ed = pat["panels"][n]["edges"]; off = lambda q: cp.nearest(q, X, Y, 3)[0]; ribs = any((e.get("label") or "").endswith("collar") for e in ed); dn = off_neck(collar(n), X, Y)[0] if ribs else np.full(X.shape, 99.0)
    end = Y if n.endswith("torso") else np.abs(X)
    if row_ is not None and (RIB <= 1.5 if n.endswith("torso") else not CUFF_CM):
        h += TH * (soft(row_ / SC - end) - 0.8 * np.exp(-((end - row_ / SC) / 0.06) ** 2))
    for k, e in enumerate(ed):
        q = sample_edge(V, e, 600); to = next((b["panel"] for st in pat["stitches"] for a, b in (st, st[::-1]) if a["panel"] == n and a["edge"] == k), None)
        if groove is None or to is None or (e.get("label") or "").endswith("collar") or (np.abs(q[:, 0]) < 0.05).all() or (np.abs(q[:, 1]) < 0.05).all():
            continue
        d = off(q); flat_ = topst[1] and n.endswith("torso") and ("sleeve" in to or not "torso" in to or np.ptp(q[:, 0]) > np.ptp(q[:, 1])); wide_to = topst[1] + 0.1 if flat_ else 0.6; h += soft(dn - NR) * TH * ((2 if flat_ else 1) * soft(wide_to - d, 0.06 if flat_ else 0.5) - 2 * down_side(n, to, q) * np.exp(-(d / 0.07) ** 2))
    if ribs:
        h += TH * (BAND * soft(NR - dn) + soft(0.25 - np.abs(dn - NR + 0.25), 0.08) - 2 * np.exp(-((dn - NR - 0.03) / 0.06) ** 2) + soft(0.45 - np.abs(dn - NR - 0.1)))
        if vneck and mitre and n.endswith("ftorso"):
            h -= 2 * TH * np.exp(-(X / 0.07) ** 2) * soft(NR - dn)
    return h


# the atlas: the front body, the back body, the sleeves below one another; every panel at its own place in it
sewn_on = {}; woven = {}; MARG = 1.0; place = {}; x0 = 0.0; hi = 0.0; blocks = []
for kind in ("front", "back"):
    w = max(np.abs(panel(n)[:, 0]).max() for n in tors if n.endswith("ftorso" if kind == "front" else "btorso")) + MARG; blocks.append((kind, x0, 0.0, -w, top + MARG, 2 * w, top + 2 * MARG)); hi = max(hi, top + 2 * MARG)
    for n in tors:
        if n.endswith("ftorso" if kind == "front" else "btorso"):
            place[n] = (x0 + w, top + MARG)
    x0 += 2 * w
y0 = 0.0
for n in names:
    if "sleeve" in n:
        V = panel(n); l, t, w, h = V[:, 0].min() - MARG, V[:, 1].max() + MARG, np.ptp(V[:, 0]) + 2 * MARG, np.ptp(V[:, 1]) + 2 * MARG; blocks.append((n, x0, y0, l, t, w, h)); place[n] = (x0 - l, y0 + t); y0 += h; hi = max(hi, y0)
wide_ = x0 + max(b[5] for b in blocks if "sleeve" in b[0]); tex = np.tile(med, (int(hi * SC) + 1, int(wide_ * SC) + 1, 1)).astype(float); tags = np.zeros(tex.shape[:2]); face = np.zeros(tex.shape[:2]); ink = np.zeros(tex.shape[:2]); high = np.zeros(tex.shape[:2])


def fill(block):
    kind, bx, by, l, t, w, h = block
    r0, c0 = int(round(by * SC)), int(round(bx * SC)); nr, nc = min(int(h * SC), tex.shape[0] - r0), min(int(w * SC), tex.shape[1] - c0); Y, X = np.mgrid[0:nr, 0:nc].astype(float); X = (c0 + X) / SC - bx + l; Y = t - ((r0 + Y) / SC - by); T = lay(kind, X, Y)
    for n in ([kind] if "sleeve" in kind else [n for n in tors if n.endswith("ftorso" if kind == "front" else "btorso")]):
        mine = np.ones(X.shape, bool) if "sleeve" in kind else (X >= 0) == (np.mean(panel(n)[:, 0]) > 0); Z = seams(n, X[mine][None], Y[mine][None], T[mine][None]); T[mine] = Z[0]; at_ = high[r0:r0 + nr, c0:c0 + nc]; at_[mine] = relief(n, X[mine][None], Y[mine][None])[0]
    tex[r0:r0 + nr, c0:c0 + nc] = T; tags[r0:r0 + nr, c0:c0 + nc] = sewn_on.get(kind, 0); face[r0:r0 + nr, c0:c0 + nc] = woven.get(kind, 0); ink[r0:r0 + nr, c0:c0 + nc] = inked.get(kind, 0)      # a label without print has a woven face like the cloth's (smooth as glass it looked like a sticker: blind judges, 2026-12-13); a print is not higher than its ground


list(side_by_side(fill, blocks))
high += TH * gaussian_filter(tags, 0.8); thick = gaussian_filter(high, 0.3 * SC)[::4, ::4].astype(np.float32); high += cp.grain(tex, SC) * (1 - np.clip(tags - face, 0, 1)) * (1 - ink); lightly = cp.light_colour(fr, fgood)
if (lightly == 1).all():      # lit too evenly to tell
    lightly = worn_colour.follows(pdir, np.median(fr[fgood], 0))
up = cp.lit(fr, fgood, lightly); tex = cp.brighter(tex, up) * (1 - ink[..., None]) + cp.brighter(tex, np.full(3, np.mean(up))) * ink[..., None] if printed else cp.brighter(tex, up); print(f"lit cloth {up.round(2).tolist()} times the middle colour")
tex = np.clip(tex, 0, 255); H, W = tex.shape[:2]; uv = np.zeros((len(UV), 2))
for k, n in enumerate(names):
    s_ = pid == k; uv[s_] = np.c_[(place[n][0] + UV[s_, 0]) * SC / W, 1 - (place[n][1] - UV[s_, 1]) * SC / H]
list(side_by_side(lambda z, f: Image.fromarray(z).save(out + f, compress_level=1), (tex.astype(np.uint8), cp.bumps(gaussian_filter(high, 0.7), SC)), (".png", "_n.png"))); np.savez(out + "_uv.npz", uv=uv.astype(np.float32), light=lightly, thick=thick, **({"ink": prints.places(ink, SC)} if printed else {})); print(f"its colour follows the light by {lightly.round(2).tolist()} (red, green, blue)"); print(f"wrote {out}.png ({W} x {H}), {out}_uv.npz")
