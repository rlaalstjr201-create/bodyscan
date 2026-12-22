"""Is the cut pattern the shape of the garment on the flat photos? Asked before anything is computed (user, 2026-12-16).

The size chart says how long and how wide, not how wide a sleeve is half way up. Until now nothing compared that with
the photo: the knit m7779210 was computed again and again with sleeves 42 % too large, every size check passed, and the
judges said each time that the sleeves were swollen.

    photo(front, P, ppc, under, rib) -> {...}         what the photos show, cm; product_build writes it into the chart
    off(UV, pid, sew, names, seen, shrink) -> [(what, cut, photo, limit)]      every measure of the pattern beside the photo's

Only lengths along the cloth are compared, never where a point lies on the photo. The shoulder's tip of a garment laid
flat hangs lower than it is cut: the knit's lies 15 cm below the neck and is cut 7 below, but the photo of its back shows
the shoulder seam bent over to the back (2026-12-16). Cut to that place it would have been wrong.

The under-arm is never compared: no flat photo shows it. What was taken for it, where the sleeve folds, passed a cap three
times too high (2026-12-16). In its place: how the arm hole's seam leaves the shoulder's tip.

The limit for the sleeves is how much the two of one garment differ on one photo (sleeve_shape.ALIKE_CM). A measure the
photo does not show is left out, and product_build says so.
"""
import numpy as np
import cloth_mask
import sleeve_shape

LIMIT = sleeve_shape.ALIKE_CM
WIDE_LIMIT = 2 * LIMIT      # the shoulder: the photo's outline runs beside the seam, not on it
RIB_LIMIT = 0.5             # a cuff's rib is a column: the knit's three photos widen by 0 to 0.2 cm over 4 cm
SEAM_CM = 9.0               # the arm hole's seam is compared this far from the shoulder's tip: further in it is hidden


def along(c, a, b):
    """how far it is from a to b along the closed outline c, the short way round, in c's own unit"""
    i, j = sorted(int(np.argmin(np.linalg.norm(c - np.asarray(q, float), axis=1))) for q in (a, b))
    ways = (c[i:j + 1], np.r_[c[j:], c[:i + 1]])
    long_ = []
    for w in ways:
        w = w[np.unique(np.linspace(0, len(w) - 1, 25).astype(int))]      # not the pixels' own steps
        long_.append(np.linalg.norm(np.diff(w, axis=0), axis=1).sum())
    return float(min(long_))


def shoulder(c, P, ppc):
    """the shoulder's length from the neck's side point to the sleeve's seam, cm; None where the two sides differ"""
    need = [[f"{k}_{s}" for k in ("hps", "shoulder")] for s in ("left", "right")]
    if any(P.get(k) is None for pair in need for k in pair):
        return None
    got = [along(c, P[a], P[b]) / ppc for a, b in need]
    return round(float(np.mean(got)), 1) if abs(got[0] - got[1]) <= LIMIT else None


def photo(front, P, ppc, under=None, rib=None, short=None):
    """what the photos show of the outline. under: what armhole_seam.py read off the back; rib: the cuff's (height, width);
    short: a short sleeve's width and cap (short_sleeve.py)"""
    seen = {}
    cloth, _, ok = cloth_mask.cloth_mask(front)
    if ok and (got := shoulder(sleeve_shape.outline(cloth), P, ppc)):
        seen["shoulder"] = got
    if under:
        seen["sleeve"] = {"widths": under["widths"], "seam": under["seam"]}
    if rib:
        seen["cuff rib"] = list(rib)
    if short:
        seen["short sleeve"] = [short["width"], short["cap"]]
    return seen


def shoulders(X, pid, sew, names):
    """the shoulder seam of every body panel, cm: from its highest point (the neck's side) to its arm hole's highest"""
    slv = [k for k, n in enumerate(names) if "sleeve" in n]
    S = np.asarray(sew, int).reshape(-1, 2)
    S = np.r_[S, S[:, ::-1]]
    out = []
    for k in [k for k, n in enumerate(names) if "torso" in n]:
        arm, x = X[S[(pid[S[:, 0]] == k) & np.isin(pid[S[:, 1]], slv), 0]], X[pid == k]
        if len(arm):
            out.append(float(np.linalg.norm(arm[arm[:, 1].argmax()] - x[x[:, 1].argmax()])))
    return out


def sleeve_widths(X, pid, sew, names, shrink):
    """for every sleeve panel: f(cm above the cuff) -> cm wide, and how far down the sleeve from the shoulder's tip the arm
    hole's seam lies SEAM_CM away from it"""
    S = np.asarray(sew, int).reshape(-1, 2)
    S = np.r_[S, S[:, ::-1]]
    tor = [k for k, n in enumerate(names) if "torso" in n]
    out = []
    for k in [k for k, n in enumerate(names) if "sleeve" in n]:
        x = X[pid == k]
        arm = X[S[(pid[S[:, 0]] == k) & np.isin(pid[S[:, 1]], tor), 0]]
        end = x[:, 0].min() if arm[:, 0].mean() > x[:, 0].mean() else x[:, 0].max()
        high = np.abs(x[:, 0] - end)
        tip = arm[arm[:, 1].argmax()]
        away = np.linalg.norm(arm - tip, axis=1)
        order = np.argsort(away)
        down = float(np.interp(SEAM_CM, away[order], np.abs(arm - tip)[order, 0]))
        drawn = np.asarray(shrink)[pid == k]
        def wide(h, x=x, high=high, drawn=drawn):
            at = np.abs(high - h) < 0.7
            return float(np.ptp(x[at, 1]) * (1 - drawn[at].mean()))      # as it lies, its rib drawn in
        out.append((wide, down))
    return out


def short_sleeves(X, pid, sew, names):
    """[(width under the arm, cap)] of every sleeve panel, cm: from the shoulder's tip to the arm hole's other end"""
    S = np.asarray(sew, int).reshape(-1, 2)
    S = np.r_[S, S[:, ::-1]]
    tor = [k for k, n in enumerate(names) if "torso" in n]
    out = []
    for k in [k for k, n in enumerate(names) if "sleeve" in n]:
        arm = X[S[(pid[S[:, 0]] == k) & np.isin(pid[S[:, 1]], tor), 0]]
        cap, width = np.abs(arm[arm[:, 1].argmin()] - arm[arm[:, 1].argmax()])
        out.append((float(width), float(cap)))
    return out


def off(UV, pid, sew, names, seen, shrink=None):
    X = 100 * np.asarray(UV, float)
    shrink = np.zeros(len(X)) if shrink is None else shrink
    pid = np.asarray(pid)
    far = lambda got, want: float(max(got, key=lambda g: abs(g - want)))      # left and right each: an average hides them
    rows = []
    if "shoulder" in seen:
        rows.append(("shoulder from the neck to the sleeve", far(shoulders(X, pid, sew, names), seen["shoulder"]), seen["shoulder"], WIDE_LIMIT))
    slv = sleeve_widths(X, pid, sew, names, shrink) if {"sleeve", "cuff rib"} & set(seen) else []
    if "cuff rib" in seen:
        tall, want = seen["cuff rib"]
        rows.append(("cuff's rib at its top", far([s[0](tall - 0.8) for s in slv], want), want, RIB_LIMIT))
    if "short sleeve" in seen:
        cut = short_sleeves(X, pid, sew, names)
        for i, what in enumerate(("sleeve's width under the arm", "sleeve's cap")):
            want = seen["short sleeve"][i]
            rows.append((what, far([c[i] for c in cut], want), want, LIMIT))
    if "sleeve" in seen:
        if seen["sleeve"].get("seam") is not None:
            want = SEAM_CM * float(np.cos(np.radians(seen["sleeve"]["seam"])))
            rows.append((f"arm hole's seam, {SEAM_CM:.0f} cm in, below the tip", far([s[1] for s in slv], want), want, LIMIT))
        for h, want in seen["sleeve"]["widths"].items():
            rows.append((f"sleeve {h} cm above the cuff", far([s[0](float(h)) for s in slv], want), want, LIMIT))
    return rows


def wrong(rows):
    return [f"{what}: {got:.1f} cut, {want:.1f} on the photo" for what, got, want, limit in rows if abs(got - want) > limit]
