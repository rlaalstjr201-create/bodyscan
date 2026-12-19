"""How deep the back neckline dips below the shoulder-neck points, read off the flat-lay photo of the back.

The pattern's back neck was GarmentCode's (about 3 cm on m7870287); the photo shows 2.2 cm. The back panel's middle was
then 1.3 cm shorter than the garment's and its print sat that much nearer the neck (blind judges, 2026-12-16; measured
2026-12-19). From the back, nothing hides the neckline: its top edge is the cloth's top edge. The shoulder-neck points
are the highest cloth either side of the dip; the dip's floor is the lowest top edge between them.
"""
import numpy as np


def top_edge(m, x0, x1):
    """the first cloth row of each column x0..x1 (None where a column has no cloth)"""
    out = []
    for x in range(int(x0), int(x1) + 1):
        ys = np.nonzero(m[:, x])[0]
        out.append(ys[0] if len(ys) else None)
    return out


def back_depth(m, middle, ppc, half_cm):
    """(depth in cm, shoulder-neck row, floor row): m the back's cloth mask, middle its body middle (back_place.body_middle).
    The dip is looked for within half_cm of the middle: half the neck's width as the front photo shows it, and 4 cm more (a fixed 12 cm read a 28 cm wide neck 1.3 cm too shallow: outside review, 2026-12-19)"""
    h = int(round(half_cm * ppc))
    xs = np.arange(int(middle) - h, int(middle) + h + 1)
    top = np.array([np.nan if t is None else t for t in top_edge(m, xs[0], xs[-1])], float)
    assert not np.isnan(top).any(), "a column near the neck has no cloth: the dip cannot be read"
    k = len(xs) // 2
    left, right = int(np.argmin(top[:k])), k + int(np.argmin(top[k:]))     # the highest cloth either side of the middle
    floor = float(top[left:right + 1].max())
    shoulder = 0.5 * (top[left] + top[right])
    return (floor - shoulder) / ppc, shoulder, floor


def back_scale(fm, bm):
    """the back photo's scale against the front's: the ratio of the garments' heights"""
    rows = lambda m: np.ptp(np.nonzero(m.any(1))[0])
    return rows(bm) / rows(fm)


def read(front, back, ppc, neck_width):
    """the back neck's depth in cm from the two flat-lay photos (paths); ppc is the front's scale. The back photo's own
    scale is the front's times the ratio of the garments' heights (a back photo of one shoot was 2 % smaller)"""
    from PIL import Image
    from flat_photos import garment_mask
    from back_place import body_middle
    fm, bm = (garment_mask(np.asarray(Image.open(p).convert("RGB")).astype(int)) for p in (front, back))
    return back_depth(bm, body_middle(bm), ppc * back_scale(fm, bm), neck_width / 2 + 4)[0]
