"""A long sleeve's under-arm, read off a flat-lay photo on which it cannot be seen.

Laid flat with the sleeves down, sleeve and body fold over each other under the arm. The widest place to be seen
(sleeve_shape.read) is where the sleeve folds, not the under-arm: taken for it, the knit m7779210 was cut with a cap
18.5 cm high, three times a drop shoulder's, and its shoulder stood up in a corner (2026-12-16).

Two lines can be seen, and both are straight as far as they go: the sleeve's width, growing evenly from the cuff up, and
the arm hole's seam, leaving the shoulder's tip at an angle to the sleeve's outer edge. The under-arm is where they meet.
That they stay straight where they are hidden is assumed.

    read(rgb, total_cm, sleeve_cm, cuff_cm) -> ({"width", "cap", "seam", "open", "widths"}, why)
        None when a line does not show; why says so. open: how wide the sleeve would be at the cuff's edge without its rib

The cuff is the ruler for widths: the same cuff is 9.2 cm on the knit's front photo and 10.0 on its back, where the
sleeves lie pulled wider. Measured by it, the back photo's widths are those of the shop's close-up of the sleeve
(12 cm up: 11.6 and 11.8; 16: 12.7 and 12.9; 20: 13.6 and 13.6). Until 2026-12-16 they were taken as they lay.
"""
import cv2
import numpy as np
import cloth_mask
import sleeve_shape

REACH = 9.0          # cm of the seam looked at, from 1.5 cm off the tip: further in it goes under the sleeve
TIP = 5.0            # the tip is looked for this far up and down the outline from the chart's sleeve length
CLEAR = 0.05         # how much darker (log) the seam is than the cloth on both sides of it, in the middle of its length
ALIKE_DEG = 6.0      # the two seams may differ by this much
EVEN_CM = 0.6        # and the widths may lie this far off one line
RIB_CM = 8           # below this the cuff's rib draws the sleeve in


def darkness(grey, T, d, ppc):
    """how much darker the line from T along d is than the cloth 0.35 cm to both sides of it"""
    e = np.array([-d[1], d[0]]) * 0.35 * ppc
    at = T + (np.arange(1.5, REACH, 0.1) * ppc)[:, None] * d
    look = lambda q: cv2.remap(grey, q[:, :1].astype(np.float32), q[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0]
    return float(np.median(np.minimum(look(at + e), look(at - e)) - look(at)))


def seam(grey, c, ppc, mid, side, sleeve_cm):
    """(angle between the arm hole's seam and the sleeve's outer edge, deg; darkness there; the darkest line elsewhere)"""
    outer = sleeve_shape.cuff(c, mid, side)
    got = []
    for off in np.arange(-TIP, TIP + 0.01, 0.2):
        T = sleeve_shape.shoulder(c, outer, (sleeve_cm + off) * ppc)
        down = sleeve_shape.shoulder(c, outer, (sleeve_cm + off - 20) * ppc)
        u, n = sleeve_shape.frame(down, T, side)      # down the sleeve, and towards the body
        for a in range(35, 106):
            d = np.cos(np.radians(a)) * u + np.sin(np.radians(a)) * n
            got.append((darkness(grey, T, d, ppc), off, a))
    best = max(got)
    other = max((g for g in got if abs(g[1] - best[1]) > 1.5 or abs(g[2] - best[2]) > 8), default=(-1.0,))
    return best[2], best[0], other[0]


def meet(widths, angle, sleeve_cm):
    """where the sleeve's width, going on as it grows, meets the seam: (width, cap); its width at the cuff's edge; how far
    the widths lie off a line"""
    h = np.array([float(k) for k in widths])
    w = np.array(list(widths.values()), float)
    use = h >= RIB_CM
    grow, start = np.polyfit(h[use], w[use], 1)
    s, k = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    long_ = (start + grow * sleeve_cm) / (s + grow * k)
    return long_ * s, long_ * k, start, float(np.abs(start + grow * h[use] - w[use]).max())


def cuff_width(cloth, c, ppc, mid, side, sleeve_cm):
    """the cuff's width, cm, where it lies on the floor beside the body; None where it lies on the body"""
    outer = sleeve_shape.cuff(c, mid, side)
    up = sleeve_shape.shoulder(c, outer, 12 * ppc)
    u, n = sleeve_shape.frame(up, outer, side)
    got = []
    for h in (1.0, 2.0, 3.0):
        q = np.round(outer + h * ppc * u + np.arange(-2 * ppc, 16 * ppc)[:, None] * n).astype(int)
        inside = ((q >= 0) & (q < [cloth.shape[1], cloth.shape[0]])).all(1)
        on = np.zeros(len(q), bool)
        on[inside] = cloth[q[inside, 1], q[inside, 0]] > 0
        first = int(on.argmax())
        gap = ~on[first:]
        if not on.any() or not gap.any():
            return None
        got.append(gap.argmax() / ppc)
    return float(np.median(got)) if np.ptp(got) < 1 else None


def ruler(cloth, c, ppc, mid, sleeve_cm, cuff_cm):
    """what the photo's widths are to be multiplied by: the cuff's own width over the one seen; 1 where none is seen"""
    if not cuff_cm:
        return 1.0
    got = [cuff_width(cloth, c, ppc, mid, side, sleeve_cm) for side in (-1, 1)]
    if None in got or abs(got[0] - got[1]) > 1 or not 0.8 < cuff_cm / np.mean(got) < 1.25:
        return 1.0
    return float(cuff_cm / np.mean(got))


def read(rgb, total_cm, sleeve_cm, cuff_cm=None):
    wide, why = sleeve_shape.read(rgb, total_cm, sleeve_cm)
    if wide is None:
        return None, why
    cloth, _, _ = cloth_mask.cloth_mask(rgb)
    c = sleeve_shape.outline(cloth)
    ppc, mid = sleeve_shape.scale(c, total_cm)
    grey = np.log(cv2.GaussianBlur(np.asarray(rgb, np.float32)[..., :3].mean(2), (0, 0), 0.06 * ppc) + 4)
    two = [seam(grey, c, ppc, mid, side, sleeve_cm) for side in (-1, 1)]
    said = " / ".join(f"{a} deg ({dark:.2f} dark, elsewhere {other:.2f})" for a, dark, other in two)
    if any(dark < CLEAR or dark < 2 * other for _, dark, other in two):
        return None, "the arm hole's seam does not show: " + said
    if abs(two[0][0] - two[1][0]) > ALIKE_DEG:
        return None, "the two arm hole seams differ: " + said
    by = ruler(cloth, c, ppc, mid, sleeve_cm, cuff_cm)
    widths = {h: round(w * by, 1) for h, w in sleeve_shape.profile(rgb, total_cm, sleeve_cm)["widths"].items()}
    if sum(float(h) >= RIB_CM for h in widths) < 3:
        return None, "too little of the sleeve shows"
    angle = float(np.mean([a for a, _, _ in two]))
    width, cap, start, uneven = meet(widths, angle, sleeve_cm)
    if uneven > EVEN_CM or cap < 0:
        return None, f"the sleeve does not widen evenly ({uneven:.1f} cm off a line)"
    got = {"width": round(float(width), 1), "cap": round(float(cap), 1), "seam": round(angle, 1),
           "open": round(float(start), 1), "widths": widths}
    return got, f"seam {said}; it meets the sleeve's widening {width:.1f} cm across, {cap:.1f} cm below the tip; widths x {by:.2f} by the cuff"


if __name__ == "__main__":
    import sys
    from PIL import Image
    print(read(np.asarray(Image.open(sys.argv[1]).convert("RGB")), float(sys.argv[2]), float(sys.argv[3])))
