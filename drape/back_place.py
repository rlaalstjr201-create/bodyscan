"""Where a place on the front flat photo lies on the back flat photo.

The two photos are of the same garment turned over, so left and right swap. Their whole boxes hold the sleeves, and the sleeves
are laid out differently in each photo: a box's middle is not the body's middle (m7870287: 1.4 cm off, the back print sat
sideways, 2026-12-18). The sleeves of the two photos reach as far in all, so the boxes still give the scale. The body's middle
is taken between its side seams low on the body, below the sleeves; the top of the collar was tried and missed by 0.2-0.5 cm,
its band held the shoulder line (outside review, 2026-12-18).
"""
import numpy as np


def body_middle(m, low=0.55, high=0.95):
    """x of the body's middle: on each row from `low` to `high` of the garment's height, the middle of its longest run of
    cloth; the median of them, so a sleeve or cuff lying against the side on a few rows does not move it"""
    ys = np.nonzero(m.any(1))[0]
    mids = []
    for y in range(int(ys[0] + low * (ys[-1] - ys[0])), int(ys[0] + high * (ys[-1] - ys[0])) + 1):
        xs = np.nonzero(m[y])[0]
        if len(xs):
            run = max(np.split(xs, np.nonzero(np.diff(xs) > 1)[0] + 1), key=len)
            mids.append((run[0] + run[-1]) / 2)
    return float(np.median(mids))


def back_map(fbox, bbox, fm, bm):
    """p (x, y) on the front photo -> the same place on the back photo, seen from behind"""
    sx, sy = (bbox[2] - bbox[0]) / (fbox[2] - fbox[0]), (bbox[3] - bbox[1]) / (fbox[3] - fbox[1])      # the scale as before: only the middle moved
    fmid, bmid = body_middle(fm), body_middle(bm)

    def to_back(p):
        return np.array([bmid - (p[0] - fmid) * sx, bbox[1] + (p[1] - fbox[1]) * sy])
    return to_back
