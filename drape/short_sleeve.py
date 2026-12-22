"""A short sleeve's width and cap under the arm, read off the shop's flat photos (front, back or both).

No chart says it. Until 2026-12-23 every tee was cut with a drop shoulder's usual cap (7 cm on an arm hole of 26.5): 25 cm wide
under the arm where the photos show 21 to 22, and with the arms down the cloth left over stuck out behind them as a flap.

A tee on such a photo is not spread out: its sides are rolled to the back. The body is 49.5 cm wide on one, 44.5 on another,
where the chart says 57 and 55.5. The under-arm lies behind by half of that. What shows of the sleeve's lower edge, from the
cuff to where the body covers it, is therefore drawn on by the hidden part. That it goes on straight there is assumed.

    read(photos, total_cm, sleeve_cm, chest_cm) -> ({"width", "cap"}, why)      None when it does not show; why says so

width: from the over-arm fold to the under-arm, across the sleeve; cap: how much nearer the cuff the under-arm is than the
shoulder's tip, along the sleeve; the sleeve's own length from the chart says where the tip is.
"""
import numpy as np
import cloth_mask
import flat_auto
import sleeve_shape

LONGEST = 35         # cm: longer sleeves are read by armhole_seam.py
CUFF_CM = 8.0        # a sleeve is no narrower at its cuff: else the edge taken for the lower one is the cuff's
EDGE_CM = 2.0        # this much of the lower edge has to show for its direction
HOLLOW = 40          # deg: how sharply the outline turns in where the sleeve meets the body
ALIKE_CM = 1.5       # the sleeves, front and back, may differ from their middle by this much
BELOW = np.arange(1.5, 4.5, 0.5)      # the body's edge is followed this far below the corner, cm: past its rounding, above a short tee's hem


def corners(c, turn, outer, mid, side, ppc):
    """(the cuff's lower corner, where the sleeve's lower edge meets the body); None where the outline has no such corner"""
    way = np.sign(turn[np.argmin(np.linalg.norm(c - outer, axis=1))])
    near = (c[:, 1] > outer[1]) & ((c[:, 0] - mid) * side > 0) & (np.linalg.norm(c - outer, axis=1) < 35 * ppc)
    hollow = np.where(near, -way * turn, -999)
    meet = c[int(hollow.argmax())]
    if hollow.max() < HOLLOW:
        return None
    beside = near & (np.linalg.norm(c - meet, axis=1) < 15 * ppc) & ((c[:, 0] - meet[0]) * side > 0)
    if not beside.any():
        return None
    return c[int(np.where(beside, way * turn, -999).argmax())], meet


def lie(c, low, meet, ppc):
    """the direction of the lower edge from the cuff to the body, its rounded ends left out"""
    d = (meet - low) / np.linalg.norm(meet - low)
    along, off = (c - low) @ d, (c - low) @ np.array([-d[1], d[0]])
    on = (along > 0.6 * ppc) & (along < np.linalg.norm(meet - low) - 0.6 * ppc) & (np.abs(off) < 0.5 * ppc)
    if on.sum() < 5:
        return d
    slope = np.polyfit(along[on], off[on], 1)[0]
    w = d + slope * np.array([-d[1], d[0]])
    return w / np.linalg.norm(w)


def edge(cloth, meet, mid, side, ppc):
    """how far from the middle the body's edge would lie at the corner's height, cm: followed up from below it, for the body
    may taper. A cuff hanging beside it is not counted; further down it may end in a round hem"""
    far = []
    for d in BELOW:
        row = cloth[min(int(meet[1] + d * ppc), len(cloth) - 1), int(mid)::side]
        far.append(int(np.argmin(row > 0)))
    return float(np.polyval(np.polyfit(BELOW, far, 1), 0)) / ppc


def one(c, outer, got, body, ppc, side, sleeve_cm, chest_cm):
    """((width, cap), what was seen) of one sleeve, or (None, why not). got: its corners; body: how wide the body looks, cm"""
    low, meet = got
    if np.linalg.norm(low - outer) < CUFF_CM * ppc:
        return None, "the cuff's lower corner does not show"
    way = lie(c, low, meet, ppc) * np.linalg.norm(meet - low) / ppc
    if np.linalg.norm(way) < EDGE_CM:
        return None, f"{np.linalg.norm(way):.1f} cm of the sleeve's lower edge shows"
    if -way[0] * side < 0.5 * np.linalg.norm(way):
        return None, "the sleeve's lower edge runs down the body, not towards it"
    tip = sleeve_shape.shoulder(c, outer, sleeve_cm * ppc)
    hidden = max(0.0, (chest_cm - body) / 2)
    under = meet + way * ppc * hidden / abs(way[0])
    down, across = sleeve_shape.frame(outer, tip, side)
    return ((under - tip) @ across / ppc, (under - tip) @ down / ppc), f"{hidden:.1f} cm hidden"


def read(photos, total_cm, sleeve_cm, chest_cm):
    got, said = [], []
    for name, rgb in photos.items():
        cloth, _, ok = cloth_mask.cloth_mask(rgb)
        if not ok:
            said.append(f"{name}: the garment is not told apart from its shadow")
            continue
        c = sleeve_shape.outline(cloth)
        ppc, mid = sleeve_shape.scale(c, total_cm)
        turn = flat_auto.turning(c, 10)
        here = len(got)
        cuffs = {side: sleeve_shape.cuff(c, mid, side) for side in (-1, 1)}
        found = {side: None if o is None else corners(c, turn, o, mid, side, ppc) for side, o in cuffs.items()}
        if None in found.values():
            return None, "; ".join([*said, f"{name}: no corner at the cuff or where the sleeve meets the body"])
        body = sum(edge(cloth, at[1], mid, side, ppc) for side, at in found.items())
        for side, hand in ((-1, "left"), (1, "right")):
            at, why = one(c, cuffs[side], found[side], body, ppc, side, sleeve_cm, chest_cm)
            said.append(f"{name} {hand}: " + (f"{at[0]:.1f} wide, cap {at[1]:.1f}, " if at else "") + why)
            if at:
                got.append(at)
        if len(got) < here + 2:      # one sleeve that cannot be read: a crumpled or badly laid garment, the other is no better
            return None, "; ".join(said) + "; both sleeves of every photo are needed"
    why = "; ".join(said)
    if not got:
        return None, why
    middle = np.median(got, axis=0)
    if np.abs(np.array(got) - middle).max() > ALIKE_CM:
        return None, why + "; they differ"
    width, cap = (round(float(v), 1) for v in middle)
    if not 0 < cap < sleeve_cm - 2:
        return None, why + f"; a cap of {cap} cm is none"
    return {"width": width, "cap": cap}, why
