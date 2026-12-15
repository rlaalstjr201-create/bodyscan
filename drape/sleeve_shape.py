"""How wide a long sleeve is, from the cuff up, read off a flat-lay photo on which the sleeve lies on top of the body
(usually the back). Where it is widest there is not the under-arm: the sleeve folds (armhole_seam.py finds that from
this and the arm hole's seam, 2026-12-16). Below, "under-arm" is that widest place. The size chart does not say any of it. Until 2026-12-15 a ratio from a pattern-cutting page stood in for
it: the knit m7779210 got a sleeve 24 cm wide where the photo shows 17, and the cloth left over hung behind the arm.

    read(rgb, total_cm, sleeve_cm) -> (cm, why)      cm None when the photo does not show it clearly; why says so

The sleeve's outer edge is on the garment's outline: from the cuff's outer corner up, as far as the chart's sleeve
length. Its inner edge lies over the body, with a shadow beside it. That edge is followed from the cuff
up; the under-arm is where it stands furthest from the line through the outer edge's two ends. The width is taken there,
from the outline itself: the edge bows out from that line by a centimetre.
"""
import cv2
import numpy as np
import cloth_mask
import flat_auto

ALIKE_CM = 1.5       # the two sleeves may differ by this much
CLEAR = 0.06         # the step in brightness (log) over the inner edge: median from the cuff to the under-arm
CUFF_CM = 14.0       # a cuff laid flat is no wider
BEND_CM = 0.4        # the under-arm is a corner: the edge comes back by this much within 6 cm above it


def outline(cloth):
    cs, _ = cv2.findContours(cloth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=len)[:, 0, :].astype(float)


def scale(c, total_cm):
    """pixels per cm: from the neck's two highest points to the hem at the centre"""
    mid = 0.5 * (c[:, 0].min() + c[:, 0].max())
    tops = [c[(c[:, 0] - mid) * s > 0, 1].min() for s in (-1, 1)]
    near = np.abs(c[:, 0] - mid) < 0.05 * np.ptp(c[:, 0])
    return (c[near, 1].max() - np.mean(tops)) / total_cm, mid


def cuff(c, mid, side):
    """the cuff's outer corner: the sharp corner of the outline furthest out; None without one. side -1 is the image's left"""
    sharp = np.nonzero((np.abs(flat_auto.turning(c, 10)) > 45) & ((c[:, 0] - mid) * side > 0))[0]
    return c[sharp[np.argmax(c[sharp, 0] * side)]] if len(sharp) else None


def shoulder(c, outer, length):
    """the point of the outline `length` pixels up from the cuff's outer corner"""
    i = int(np.argmin(np.linalg.norm(c - outer, axis=1)))
    ways = [np.roll(c, -i, 0), np.roll(c, -i, 0)[::-1]]
    up = min(ways, key=lambda w: w[int(0.3 * length), 1])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(up, axis=0), axis=1))]
    return up[int(np.searchsorted(run, length))]


def frame(S, outer, side):
    """unit steps: up the sleeve, and across it towards the body"""
    u = (S - outer) / np.linalg.norm(S - outer)
    n = np.array([-u[1], u[0]])
    return u, -n * np.sign(n[0]) * side


def inner_edge(grey, body, S, outer, side, ppc):
    """(width, step) at every pixel of the way from the cuff up to the shoulder point S: how far the sleeve's inner
    edge stands from the line S - outer, and how much brighter the sleeve is than the body beside it there (nan: floor)"""
    u, n = frame(S, outer, side)
    t = np.arange(int(np.linalg.norm(S - outer)))
    w = np.arange(int(4 * ppc), int(30 * ppc))
    at = outer + t[:, None, None] * u + w[None, :, None] * n
    flat = cv2.remap(grey, at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    k = max(2, int(0.35 * ppc))
    step = np.zeros_like(flat)
    step[:, k:-k] = flat[:, :-2 * k] - flat[:, 2 * k:]
    step = cv2.GaussianBlur(step, (0, 0), sigmaX=2, sigmaY=0.4 * ppc)
    start = np.where(w < CUFF_CM * ppc, 0.0, -1e9)
    over = cv2.remap(body, at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_NEAREST) > 0
    wide, j = follow(step, start, w)
    rows, beside = np.arange(len(t)), np.minimum(j + 2 * k, len(w) - 1)
    return wide, np.where(over[rows, beside], step[rows, j], np.nan), t


def follow(step, start, w):
    """the strongest unbroken edge up the straightened picture: at most 2 pixels sideways a row"""
    best, back = start + step[0], []
    moves = np.arange(-2, 3)
    for row in step[1:]:
        from_ = np.stack([np.roll(best, m) for m in moves])
        pick = from_.argmax(0)
        back.append(pick)
        best = from_.max(0) + row
    j = int(best.argmax())
    path = [j]
    for pick in back[::-1]:
        j = (j - moves[pick[j]]) % len(w)
        path.append(j)
    path = np.array(path[::-1])
    return w[path], path


def bow(c, S, outer, side, at, ppc):
    """how far the outline lies outside the line S - outer, `at` pixels up from the cuff"""
    u, n = frame(S, outer, side)
    along, off = (c - outer) @ u, (c - outer) @ n
    near = (np.abs(along - at) < 2) & (np.abs(off) < 4 * ppc)
    return -float(off[near].min()) if near.any() else 0.0


def one(grey, c, cloth, ppc, mid, side, sleeve_cm):
    """(width at the under-arm, cm; None) or (None; why not) for one sleeve"""
    outer = cuff(c, mid, side)
    if outer is None:
        return None, "no corner at the cuff"
    S = shoulder(c, outer, sleeve_cm * ppc)
    wide, step, t = inner_edge(grey, cloth.astype(np.uint8), S, outer, side, ppc)
    low = t < 0.85 * t[-1]      # the last piece is the shoulder itself
    i = int(np.argmax(np.where(low, wide, 0)))
    above = wide[i:i + int(6 * ppc)]
    seen = step[:i + 1][np.isfinite(step[:i + 1])]
    if len(seen) < 5 * ppc or np.median(seen) < CLEAR:
        return None, f"the sleeve's inner edge does not show over the body (step {np.median(seen) if len(seen) else 0:.2f})"
    if (wide[i] - above.min()) / ppc < BEND_CM:
        return None, "the inner edge has no corner at the under-arm"
    across = (wide[i] + bow(c, S, outer, side, t[i], ppc)) / ppc
    return float(across), f"{across:.1f} cm wide {t[i] / ppc:.0f} cm above the cuff"


def read(rgb, total_cm, sleeve_cm):
    cloth, _, ok = cloth_mask.cloth_mask(rgb)
    if not ok:
        return None, "the garment is not told apart from its shadow"
    c = outline(cloth)
    ppc, mid = scale(c, total_cm)
    grey = np.log(cv2.GaussianBlur(np.asarray(rgb, np.float32)[..., :3].mean(2), (0, 0), 1.5) + 4)
    grey[~cloth] = np.percentile(grey[cloth], 2)      # the floor is as dark as a shadow: beside the sleeve, not brighter
    got = [one(grey, c, cloth, ppc, mid, side, sleeve_cm) for side in (-1, 1)]
    why = "; ".join(f"{n}: {g[1]}" for n, g in zip(("left", "right"), got))
    if any(g[0] is None for g in got):
        return None, why
    if abs(got[0][0] - got[1][0]) > ALIKE_CM:
        return None, why + "; the two sleeves differ"
    return round(float(np.mean([g[0] for g in got])), 1), why


def profile(rgb, total_cm, sleeve_cm, every=4):
    """{"widths": {cm above the cuff: cm wide}} up to where the sleeve folds, the mean of the two sleeves, for
    armhole_seam.py and pattern_outline.py. Only where read() gives a width"""
    cloth, _, _ = cloth_mask.cloth_mask(rgb)
    c = outline(cloth)
    ppc, mid = scale(c, total_cm)
    grey = np.log(cv2.GaussianBlur(np.asarray(rgb, np.float32)[..., :3].mean(2), (0, 0), 1.5) + 4)
    grey[~cloth] = np.percentile(grey[cloth], 2)
    high, wide = [], []
    for side in (-1, 1):
        outer = cuff(c, mid, side)
        S = shoulder(c, outer, sleeve_cm * ppc)
        w, _, t = inner_edge(grey, cloth.astype(np.uint8), S, outer, side, ppc)
        high.append(np.argmax(np.where(t < 0.85 * t[-1], w, 0)) / ppc)
        wide.append({h: (w[int(h * ppc)] + bow(c, S, outer, side, h * ppc, ppc)) / ppc for h in range(every, int(high[-1]) + 1, every)})
    both = sorted(set(wide[0]) & set(wide[1]))
    return {"widths": {str(h): round(float(np.mean([w[h] for w in wide])), 1) for h in both}}


if __name__ == "__main__":
    import sys
    from PIL import Image
    print(read(np.asarray(Image.open(sys.argv[1]).convert("RGB")), float(sys.argv[2]), float(sys.argv[3])))
