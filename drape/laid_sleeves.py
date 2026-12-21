"""Sleeves laid down beside the body on a flat-lay photo: do they join it, and does their length tell the photo's scale? Read off the
sleeves' points (flat_points.json), as no width of the cloth tells a body from a body with a sleeve on each side."""
import numpy as np

SCALE_PCT = 5.0      # the photo's scale against the chart's
NEAR_CM = 4.0        # a sleeve's outer edge bows up to 3 off the straight line from the shoulder point to the cuff (1.5 on m7779210); of
                     # a sleeve that lies apart from the body, that line is a sleeve's width (8 or more) off the body's side


def beside_body(runs, sleeves, cm):
    """is the outer edge of the runs of cloth through the body's middle (prints.body_runs) a sleeve's, on either side? sleeves: (shoulder
    point, outer cuff corner) each. Long sleeves showing 1.2 cm beside the body made its print 4 % narrow, and a body 15 % over the
    chart with a narrow rib was taken for a body with sleeves (outside review, 2026-12-21)"""
    for S, Co in sleeves:
        off = []
        for a, b, y in runs:
            if S[1] < y < Co[1]:
                x = S[0] + (Co[0] - S[0]) * (y - S[1]) / (Co[1] - S[1])
                off.append(min(abs(a - x), abs(b - x)) / cm)
        if off and np.median(off) < NEAR_CM:
            return True
    return False


def sleeve_scale(m, cm, mid, top, laid):
    """(why not, middle line x = a + b*y, the body's visible half width cm) for a photo whose long sleeves lie down beside
    the body and hide its sides (m7779210, user 2026-12-20): the length's scale is checked by each sleeve's length, its
    shoulder point S to its outer cuff corner Co (flat_points, both on the outline), against the seller's 소매길이 (page.json,
    not the chart: the chart's cuff was measured on this photo at this scale, outside review 2026-12-20)"""
    for S, Co in laid["sleeves"]:
        for p in (S, Co):
            row = np.nonzero(m[int(p[1])])[0]
            edge = (row.min() if p[0] < mid else row.max()) if row.size else -1e9
            if abs(p[0] - edge) > cm:
                return f"the sleeve point {p} is not on the outline (its edge at x {edge}): the sleeve cannot be measured", None, None
        got = np.hypot(S[0] - Co[0], S[1] - Co[1]) / cm
        if abs(got / laid["seller"] - 1) * 100 > SCALE_PCT:
            return f"a sleeve is {got:.1f} cm long at the length's scale, the seller's {laid['seller']}: scales {SCALE_PCT:.0f} % apart", None, None
    (h0, hy), (h1, _) = laid["hem"]
    b = ((h0 + h1) / 2 - mid) / (hy - top)
    sides = [np.array([S[0] - (Ci[0] - S[0]) / (Ci[1] - S[1]) * S[1], (Ci[0] - S[0]) / (Ci[1] - S[1])]) for S, Ci in laid["inner"]]
    return None, np.array([mid - b * top, b]), sides          # the body's sides: the sleeves' inner edges, shoulder to inner
    # cuff corner (the rib hem is narrower than the body: cut to its width, a print 17-21 cm out was never read, outside review)


def seller_value(page, key, idx, L):
    """the seller's `key` for the idx-th size of the page's size table (page.json), its row checked by 총장 == L, or None"""
    for t in page.get("tables", []):
        head = t[0] if t else []
        rows = [r for r in t[1:] if len(r) == len(head)]
        if key not in head or "총장" not in head or idx >= len(rows):
            continue
        r = dict(zip(head, rows[idx]))
        try:
            if abs(float(r["총장"]) - L) <= 0.5:
                return float(r[key])
        except ValueError:
            continue
    return None


def laid_points(P, page, L):
    """the front photo's sleeves (S, Co each), hem ends and the seller's sleeve length, or None"""
    sl = [P.get(f"sleeve_image_{s}", {}) for s in ("left", "right")]
    seller = seller_value(page, "소매길이", 0, L)
    if seller is None or not all(q.get("S") and q.get("Co") and q.get("Ci") for q in sl) or not (P.get("hem_x") and P.get("hem_y")):
        return None
    return {"sleeves": [(q["S"], q["Co"]) for q in sl], "inner": [(q["S"], q["Ci"]) for q in sl],
            "hem": [(P["hem_x"][0], P["hem_y"]), (P["hem_x"][1], P["hem_y"])], "seller": seller}
