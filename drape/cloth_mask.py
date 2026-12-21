"""The garment on a flat-lay photo WITHOUT its floor shadow. A plain mask (anything unlike the background) takes the
shadow for cloth: it put the hem 1.3 cm low and both inner cuff corners 0.8-1.0 cm out, in my own truth points too
(2026-12-11). A shadow is the background, darker: the same colour balance (chromaticity) at 50-99 % of its brightness.
Cloth is what differs in colour balance, or is darker than any shadow.

    cloth, shadow, ok = cloth_mask(rgb)     ok False: the garment's colour is the background's (grey on grey, white
                                            on white) and the background remover (cutout.py) does not tell it
                                            either: callers must not trust edges
    edge_check(points, cloth, shadow, ppc)  -> {name: (distance to the cloth's edge in cm, on shadow?)}
"""
import numpy as np
from scipy import ndimage as nd

import cutout


def _bg(a):
    border = np.r_[a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]
    return np.median(border, 0), border


def cloth_mask(rgb, chroma_tol=0.02, dark=0.5):
    cloth, shadow, ok = by_colour(rgb, chroma_tol, dark)
    if ok:
        return cloth, shadow, ok
    cut = cutout.photo_mask(rgb)      # white on white: a trained eye for what no colour tells
    return (cloth, shadow, False) if cut is None else (cut, shadow & ~cut, True)


def by_colour(rgb, chroma_tol, dark):
    a = np.asarray(rgb, np.float32)[..., :3]
    bg, border = _bg(a)
    lum = a.sum(2) + 1e-6; ch = a / lum[..., None]; bch = bg / bg.sum()
    cd = np.abs(ch - bch).sum(2)                                   # colour-balance distance from the background
    ratio = lum / bg.sum()
    noise = np.percentile(np.abs(border - bg).sum(1), 99)
    differs = np.abs(a - bg).sum(2) > max(24.0, 2.5 * noise)
    shadow = differs & (cd < chroma_tol) & (ratio >= dark) & (ratio < 1.0)
    cloth = differs & ~shadow
    cloth = nd.binary_opening(nd.binary_closing(cloth, iterations=2), iterations=1)
    lab, n = nd.label(cloth)
    if n == 0:
        return cloth, shadow, False
    cloth = nd.binary_fill_holes(lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1))
    # separable only if the garment's own colour balance is unlike the background's (median over the cloth)
    ok = bool(np.median(cd[cloth]) >= 3 * chroma_tol or np.median(ratio[cloth]) < dark)
    return cloth, shadow & ~cloth, ok


def edge_check(points, cloth, shadow, ppc):
    """for points that should sit on the garment's outline: distance (cm) to the cloth's edge, and whether the point
    is on shadow (a point read on the shadow is out by the shadow's width)"""
    edge = cloth & ~nd.binary_erosion(cloth)
    ys, xs = np.nonzero(edge); E = np.c_[xs, ys].astype(float)
    out = {}
    for n, p in points.items():
        if p is None:
            continue
        x, y = int(round(p[0])), int(round(p[1]))
        sh = bool(shadow[max(0, y - 2):y + 3, max(0, x - 2):x + 3].mean() > 0.5)
        out[n] = (float(np.min(np.linalg.norm(E - p, axis=1)) / ppc), sh)
    return out


def snap_to_edge(p, cloth, ppc, max_cm=1.5):
    """the nearest point of the cloth's edge, if within max_cm, else None"""
    edge = cloth & ~nd.binary_erosion(cloth)
    ys, xs = np.nonzero(edge); E = np.c_[xs, ys].astype(float); d = np.linalg.norm(E - p, axis=1); i = int(np.argmin(d))
    return E[i].tolist() if d[i] <= max_cm * ppc else None


def deep_point(name, p, cloth, ppc):
    """where a point read over 1 cm inside the cloth belongs, or None: the neck's end of the shoulder (hps_*) at the outline's corner
    within 2.5 cm, a blunt one (over 1 cm to each side: 14 to 80 deg on eleven shop photos), the hem's middle straight down on the
    outline, 1.5 cm at most (m6192530: read 1.4 and 1.0 cm inside, 2026-12-21)"""
    if name.startswith("hps_"):
        c = corner_near(p, cloth, ppc, r_cm=3.5, min_turn=10, k=max(int(ppc), 2))      # looked for wider: not the foot of one farther off
        return c[0] if c and np.hypot(*np.subtract(c[0], p)) <= 2.5 * ppc else None
    if name.startswith("shoulder_"):      # the seam's end, seen a little to the front where the shoulder rolls over (m3182323: 1.2 cm)
        return snap_to_edge(np.asarray(p, float), cloth, ppc)
    if name == "hem_bottom_center":
        rows = np.nonzero(cloth[:, int(round(p[0]))])[0]
        if len(rows) and 0 <= rows[-1] - p[1] <= 1.5 * ppc:
            return [float(p[0]), float(rows[-1])]
    return None


def corner_near(p, cloth, ppc, r_cm=1.0, min_turn=45.0, k=10):
    """the sharpest convex corner of the cloth's outline (shadow left out) within r_cm of p, or None. A cuff's
    corners are sharp (65-80 deg of turning over +-k outline points); the shadow-free outline put them within 0.3 cm
    of the truth, where readings on the shadow were 0.8-1.1 cm off (2026-12-11). Returns ([x, y], turning deg)."""
    import cv2
    cs, _ = cv2.findContours(cloth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:                                         # no cloth (garment the background's colour): no corner
        return None
    c = max(cs, key=len)[:, 0, :].astype(float); n = len(c); i = np.arange(n)
    a = c[(i - k) % n] - c; b = c[(i + k) % n] - c
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1)))
    turn = (180 - ang) * np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])      # convex corners positive here
    near = np.nonzero(np.linalg.norm(c - np.asarray(p, float), axis=1) < r_cm * ppc)[0]
    if not len(near):
        return None
    j = near[np.argmax(turn[near])]
    return (c[j].tolist(), float(turn[j])) if turn[j] >= min_turn else None


def follow_edge_up(cloth, start, y_to, ppc, cloth_side, fit_cm=4.0):
    """x of the outline at height y_to, followed row by row up from `start` (an outline point, e.g. a cuff corner),
    each row taking the edge nearest the previous one (within 0.3 cm) that has the cloth on `cloth_side` (+1: the
    cloth is at larger x; a sleeve's inner edge must not slide onto the body's edge where the gap between them closes). Where the outline ends (the sleeve touches the
    body: no background between), the last fit_cm of the followed edge is carried on in a straight line, at most as
    far as it was followed (further: None).
    Returns (x, followed_to_y) or (None, None)."""
    x = float(start[0]); y0 = int(round(start[1])); pts = []
    for y in range(y0, int(round(y_to)) - 1, -1):
        dd = np.diff(cloth[y].astype(np.int8)); e = np.nonzero(dd == cloth_side)[0] + 0.5
        e = e[abs(e - x) <= max(1.0, 0.3 * ppc)]
        if not len(e):
            break
        x = float(e[np.argmin(abs(e - x))]); pts.append((y, x))
    if not pts:
        return None, None
    if pts[-1][0] == int(round(y_to)):
        return pts[-1][1], pts[-1][0]
    tail = [p for p in pts if p[0] <= pts[-1][0] + fit_cm * ppc]
    if len(tail) < 5 or pts[-1][0] - y_to > len(pts):    # carried on further than followed: a guess, not a reading
        return None, None
    k, b = np.polyfit([p[0] for p in tail], [p[1] for p in tail], 1)
    return float(k * y_to + b), pts[-1][0]
