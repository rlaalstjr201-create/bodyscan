"""How far a cuff's rib draws the cloth in, so that the rib is the same width from its edge to its top.

A rib lies on the photos as an upright column, while the sleeve it is knitted onto widens all the way up from the cuff.
Drawn in by one share over its whole height, the rib stayed a cone (the knit m7779210: 9.2 cm at the edge, 10.5 at the
top, where its photos show 9.2 and 9.6), and the judges saw a cuff that flares (2026-12-16).

    column(high, wide, height, rest) -> share to draw in at every point, 0 above the rib
        high, wide: every point's distance from the cuff's edge and from the over-arm fold; all in one unit
"""
import numpy as np
from scipy.spatial import ConvexHull


def column(high, wide, height, rest):
    high, wide = np.asarray(high, float), np.abs(np.asarray(wide, float))
    P = np.c_[high, wide][high < 1.5 * height]
    hull = ConvexHull(P)
    top = P[hull.simplices[hull.equations[:, 1] > 1e-9]]      # the outline's pieces that face away from the fold
    a, b = top[np.abs(np.ptp(top[..., 0], axis=1)).argmax()]
    grow = (b[1] - a[1]) / (b[0] - a[0])
    start = a[1] - grow * a[0]
    share = 1 - rest / (start + grow * high)
    return np.where(high < height, np.clip(share, 0, 0.5), 0.0)
