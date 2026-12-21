"""The photos of a product page that show the whole garment laid flat: long detail images are cut into their scenes,
and a scene counts if it holds one garment, clear of the frame. Which is the front and which the back is picked after this."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd

import cutout
from cloth_mask import by_colour, cloth_mask


LEAST = 400        # px: the shorter side of a photo worth reading
UNLIKE = 30        # the three colours' differences added up: from here on a pixel is not the ground
MARGIN = 0.05      # of the width: the plain space kept round what is cut out
CLEAR = 3          # px from the frame and no more: cut off by it. regions() closes the mask and so takes 3 px off at the frame
PANEL = 0.97       # a region that fills its own box this far is a photo lying on the page, not a garment
EVEN = 12          # the border's colours, added up, are this near one colour: a studio's ground, not a street
SECOND = 0.08      # of the photo: a region this large beside the largest is another garment, not a print or a label


def regions(a, ground=None):
    """(labels, the size of each label) of what is unlike the ground; a soft shadow is cut by requiring a clear colour
    difference (shadows are greyer versions of the ground). sizes[0], the ground, is put to 0. ground: the page's colour
    where it is known, else read off the photo's border (a garment or a photo lying in that border spoils it)."""
    a = a.astype(np.float32)
    limit = UNLIKE
    if ground is None:
        border = np.r_[a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]
        ground = np.median(border, 0)
        limit = max(UNLIKE, 3 * np.percentile(np.abs(border - ground).sum(1), 99))
    m = np.abs(a - ground).sum(2) > limit
    m = nd.binary_opening(nd.binary_closing(m, iterations=3), iterations=2)
    lab, _ = nd.label(m)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab, sizes


def garment_mask(a):
    """the largest region unlike the border colour, its holes filled; None if there is none. A garment of that colour is cut out
    by cloth_mask (its shadow and its print alone are unlike the ground)"""
    if not by_colour(np.asarray(a), 0.02, 0.5)[2]:
        cloth, _, ok = cloth_mask(a)
        if ok:
            return cloth
    lab, sizes = regions(a)
    return nd.binary_fill_holes(lab == sizes.argmax()) if sizes.any() else None


def beside(a):
    """the colour down the two sides of a picture"""
    return np.median(np.r_[a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)], 0)


GAP, LINES = 0.1, 0.2


def page_colour(a):
    """the page's colour in a tall detail image: that of its rows of one colour from side to side, the one with the
    most and longest gaps, none counted for more than GAP of the width (one tall banner is not the page; lines of
    writing on it, nearer than LINES of the width, do not make it several), the colour down
    the page's sides twice; without such rows
    the colour down its sides. (The sides alone gave a studio's blue where photos as wide as the page fill most of it: the white
    page between them was no gap, and m3182323's back was never cut out, 2026-12-21)"""
    even = np.abs(a - a[:, :1]).sum(2).max(1) < 12
    if even.mean() < 0.01:
        return beside(a)
    rows = a[even, 0]
    kinds, at = np.unique(rows // 8, axis=0, return_inverse=True)
    gaps = np.zeros(len(kinds))
    for k in range(len(kinds)):
        its = np.flatnonzero(even)[at.ravel() == k]
        blocks = np.split(its, np.flatnonzero(np.diff(its) > LINES * a.shape[1]) + 1)
        gaps[k] = sum(min(len(b), GAP * a.shape[1]) for b in blocks)
    gaps[np.abs(kinds * 8 + 4 - beside(a)).max(1) <= 8] *= 2
    return np.median(rows[at.ravel() == gaps.argmax()], 0)


def scenes(im):
    """a tall detail image cut into its scenes (rows of plain page between them), each with its margin of plain rows:
    [(scene, its ground, bare)]. The ground is the colour down the scene's sides: the page's, or that of a photo as wide as
    the page. bare: that photo without the page's rows, as its ground may be too uneven for one colour; else None"""
    W, H = im.size
    a = np.asarray(im).astype(int)
    page = page_colour(a)
    photo = (np.abs(a - page).sum(2) > UNLIKE)[:, [3, -4]].any(1)      # a photo, not the page, lies at the side
    busy = (np.abs(a - page).sum(2) > UNLIKE).mean(1) > 0.003
    turns = np.flatnonzero(np.diff(np.r_[False, busy, False]))
    starts, ends = turns[::2], turns[1::2]
    room = int(MARGIN * W)
    res = []
    for k, (s, e) in enumerate(zip(starts, ends)):
        if e - s > 0.25 * W:
            top = max(s - room, ends[k - 1] if k else 0)
            low = min(e + room, starts[k + 1] if k + 1 < len(starts) else H)
            bare = im.crop((0, s, W, e)) if photo[s:e].mean() > 0.5 else None
            res.append((im.crop((0, top, W, low)), beside(a[top:low]), bare))
    return res


def parts(im, lab, sizes):
    """the garments of a photo that shows several, each cut out with the plain space round it; where another reaches into
    its box, that other is painted over with the ground. [] if the photo shows one"""
    big = [k for k in np.flatnonzero(sizes > 0.5 * sizes.max()) if sizes[k] > SECOND * lab.size]
    if len(big) < 2:
        return []
    a = np.asarray(im)
    ground = np.median(a[lab == 0], 0).astype(np.uint8)
    every = nd.find_objects(lab)
    room = int(MARGIN * lab.shape[1])
    res = []
    for k in big:
        box = tuple(slice(max(0, s.start - room), s.stop + room) for s in every[k - 1])
        here, cut = lab[box], a[box].copy()
        others = np.isin(here, [j for j in big if j != k])
        rim = nd.binary_dilation(others, iterations=8) & ~nd.binary_dilation(here == k, iterations=4)
        cut[others | rim] = ground
        res.append(Image.fromarray(cut))
    return res


def plain(im):
    """nothing on it but one colour"""
    a = np.asarray(im).astype(int).reshape(-1, 3)
    return (np.abs(a - np.median(a, 0)).sum(1) > UNLIKE).mean() < 0.003


def garments(im, ground=None):
    """[(photo, its garment's share, width by height)] of the garments the photo shows whole, clear of the frame. One that
    shows several is cut up, and stays a candidate itself: what looks like two may be one. One that holds a photo lying
    on the page is looked into."""
    if min(im.size) < LEAST:
        return []
    lab, sizes = regions(np.asarray(im), ground)
    if not sizes.any():
        return []
    apart = [hit for part in parts(im, lab, sizes) for hit in garments(part)]
    g = nd.binary_fill_holes(lab == sizes.argmax())
    ys, xs = np.nonzero(g)
    H, W = g.shape
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    if g[y0:y1 + 1, x0:x1 + 1].mean() > PANEL and min(x1 - x0, y1 - y0) >= LEAST:
        inside = im.crop((x0 + 3, y0 + 3, x1 - 2, y1 - 2))
        if not plain(inside):
            return apart + garments(inside)
    if min(x0, y0, W - 1 - x1, H - 1 - y1) <= CLEAR or not 0.12 < g.mean() < 0.9:
        return apart
    return [*apart, (im, g.mean(), (x1 - x0) / max(1, y1 - y0))]


def look(wide, ground, bare):
    """the garments of a scene. Of a photo as wide as the page, whose ground may be uneven, pieces alone are not trusted (they
    may be ground and half a garment): then only the photo whole, judged by its own border"""
    hits = garments(wide, ground)
    if bare is None or any(photo is wide for photo, *_ in hits):
        return hits
    return [hit for hit in garments(bare) if hit[0] is bare]


def alike(im):
    """[(photo, its garment's share, width by height)] of a photo with one even ground whose garment is of the ground's colour
    (a white tee on light grey: no region of it stands out), as the background remover cuts it out; [] if it does not"""
    a = np.asarray(im).astype(int)
    border = np.r_[a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]
    if min(im.size) < LEAST or np.percentile(np.abs(border - np.median(border, 0)).sum(1), 99) > EVEN:
        return []
    g = cutout.photo_mask(a)
    if g is None:
        return []
    ys, xs = np.nonzero(g)
    return [(im, g.mean(), np.ptp(xs) / max(1, np.ptp(ys)))]


def flat_candidates(files, d):
    """[(photo, its garment's share, width by height)] of the images and scenes that show the whole garment laid flat"""
    sc = d / "scenes"
    sc.mkdir(exist_ok=True)
    res = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if im.size[1] < 1.6 * im.size[0]:
            found = {"": garments(im) or alike(im)}
        else:
            found = {f"_s{k:02d}": look(*scene) for k, scene in enumerate(scenes(im))}
        for scene, hits in found.items():
            for n, (photo, *seen) in enumerate(hits):
                p = f
                if photo is not im:
                    p = sc / f"{f.stem}{scene}{f'_g{n}' if len(hits) > 1 else ''}.png"
                    photo.save(p)
                res.append((p, *seen))
    return res
