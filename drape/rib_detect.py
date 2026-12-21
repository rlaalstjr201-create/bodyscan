"""Where a rib band ends: going up from a garment edge (hem, cuff), the texture changes from fine parallel ridges
(structure-tensor coherence ~0.8-0.9) to plain knit or jersey (~0.2-0.4). The rib's top is where a band's mean
coherence crosses halfway between the two. Used to check rib tops read by eye or by a model (within 0.5 cm).

    y, plain, rib = rib_top(coh, cx, y_bottom, half_px, up_px)   (coh from flat_auto.coherence; None if no clear rib)
"""
import numpy as np


def rib_top(coh, cx, y_bottom, half, up, min_contrast=0.25):
    y_bottom = int(round(y_bottom)); up = int(round(up)); ys = np.arange(max(0, y_bottom - up), y_bottom)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        prof = np.array([np.nanmean(coh[y, int(cx - half):int(cx + half)]) for y in ys])
    ok = np.nonzero(np.isfinite(prof))[0]
    if len(ok) < 40:
        return None, None, None
    # start inside the rib: the highest coherence in the bottom third (right at the edge it falls off: the outline
    # zone is nan and the last rows are blurred with the background, 0.53 at the hem's last row)
    lo = ok[ok >= ok[-1] - len(ys) // 3]
    i0 = lo[np.nanargmax(prof[lo])]
    rib = float(np.nanpercentile(prof[lo], 90)); plain = float(np.nanmedian(prof[ok[:80]]))   # the rib plateau, not one row
    if rib - plain < min_contrast:
        return None, plain, rib
    mid = (rib + plain) / 2; i = i0
    # up to the first stretch of 12 rows below the midpoint: a single dark row (the cuff's fold, 0.28 on the
    # right cuff's last 2 cm) is not the rib's top
    below = ~(prof >= mid)                                  # nan counts as below
    while i > 12 and not below[i - 11:i + 1].all():
        i -= 1
    if i <= 12:
        return None, plain, rib
    i = i - 11 + int(np.argmax(below[i - 11:i + 1]))       # nearest-to-rib row of that stretch... (first below)
    while i < i0 and below[i + 1]:
        i += 1
    if not np.isfinite(prof[i]):      # the cloth itself ends there (the search ran off a slanted sleeve): no plain cloth above the ridges was seen
        return None, plain, rib
    # linear crossing between i (below mid) and i+1 (above)
    y = ys[i] + (mid - prof[i]) / (prof[i + 1] - prof[i]) if np.isfinite(prof[i + 1]) and prof[i + 1] != prof[i] else ys[i] + 0.5
    return float(y), plain, rib
