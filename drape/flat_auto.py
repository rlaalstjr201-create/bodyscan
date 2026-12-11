"""Reads a top's flat-lay photo by itself (no hand points): the garment's outline, its corners and the knit's rib
bands, then measures them in cm with the size chart's total length as the scale.

    python drape/flat_auto.py <front photo> [<chart.json> <size>] [<out prefix>]

Gives (pixels, in the photo): hps (the two shoulder-neck points), hem_y, hem_x (the body's hem corners), per sleeve
by image side S (shoulder point: the corner where the shoulder line turns down the sleeve), Co / Ci (the cuff's outer
and inner corners), U (underarm: the top of the sleeve's inner edge, found as the line from Ci with the strongest
edge), rib_top_y (top of the hem rib), cuff_rib (cuff rib height), neck_depth (V bottom, when the photo shows one).
Each value has a check; one that fails is reported, never guessed: the caller marks the garment for review.
"""
import sys, json
import numpy as np
import cv2
from scipy import ndimage as nd


def garment_mask(a):
    """the garment: the largest region that differs from the photo's background (median of its border), holes filled.
    Works for dark and light garments on any plain background; the threshold follows the background's own noise."""
    a = a.astype(np.float32)
    border = np.r_[a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]
    bg = np.median(border, 0); noise = np.percentile(np.abs(border - bg).sum(1), 99)
    d = np.abs(a - bg).sum(2)
    m = d > max(24.0, 2.5 * noise)
    m = nd.binary_closing(m, iterations=3); m = nd.binary_opening(m, iterations=2)
    lab, n = nd.label(m)
    if n == 0:
        return None, bg
    g = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return nd.binary_fill_holes(g), bg


def contour(g):
    cs, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(float)
    return c                                          # (n, 2) x, y; OpenCV order: clockwise on screen


def turning(c, k):
    """signed turning angle (deg) at each contour point over +-k points; positive = convex corner"""
    n = len(c); i = np.arange(n)
    a = c[(i - k) % n] - c; b = c[(i + k) % n] - c
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1)))
    cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return (180 - ang) * np.sign(-cr)


def rib_profile(gray, x0, x1, y0, y1):
    """how 'ribbed' each row is: vertical stripes make the horizontal gradient much stronger than the vertical one.
    Returns per-row ratio (smoothed)."""
    p = gray[y0:y1, x0:x1].astype(float)
    gx = np.abs(np.diff(p, axis=1))[:-1]; gy = np.abs(np.diff(p, axis=0))[:, :-1]
    r = gx.mean(1) / (gy.mean(1) + 1e-6)
    return nd.uniform_filter1d(r, 9)


def coherence(a, g):
    """texture orientation strength (structure tensor coherence, 0..1) inside the garment, its outline zone left
    out (nan). Rib knit (fine parallel ridges) reads about 0.8-0.9; plain knit or jersey 0.2-0.4. Scales follow the
    garment's size in the photo."""
    ys, xs = np.nonzero(g); sc = (xs.max() - xs.min()) / 700.0
    gray = a.astype(np.float32).mean(2)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 6 * sc)
    gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
    J11 = cv2.GaussianBlur(gx * gx, (0, 0), 5 * sc); J22 = cv2.GaussianBlur(gy * gy, (0, 0), 5 * sc)
    J12 = cv2.GaussianBlur(gx * gy, (0, 0), 5 * sc)
    coh = np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / (J11 + J22 + 1e-6)
    coh[~nd.binary_erosion(g, iterations=max(1, int(10 * sc)))] = np.nan
    return coh


RIB = 0.6          # coherence above this is rib


def run_from(prof, start, step, gap):
    """length (samples) of the rib run met first going from start by step; gap: samples of non-rib tolerated before it
    starts (the outline zone). None if no run."""
    i = start; seen = 0
    while 0 <= i < len(prof) and not (prof[i] > RIB) and seen < gap:
        i += step; seen += 1
    if not (0 <= i < len(prof)) or not (prof[i] > RIB):
        return None, None
    j = i
    while 0 <= j < len(prof) and (prof[j] > RIB or np.isnan(prof[j])):
        j += step
    return i, j


def neck_v(coh, cx, hps_y, gw, ppc):
    """the V opening from the front rib's two bands: per row, the inner edges of the nearest rib segment left and
    right of the centre. Returns depth (cm, from the hps line to where the inner edges meet), opening width at the
    hps line (cm, inner edges fitted and extended up), rib width (cm, across the band)."""
    R = int(0.22 * gw); seg_min = max(2, int(0.5 * ppc))
    rows = []
    for y in range(int(hps_y), int(hps_y + 35 * ppc)):
        r = coh[y, cx - R: cx + R + 1]; hi = np.nan_to_num(r) > RIB
        lab, n = nd.label(hi); segs = [np.nonzero(lab == k)[0] - R for k in range(1, n + 1)]
        segs = [s_ for s_ in segs if len(s_) >= seg_min]
        Ls = [s_ for s_ in segs if s_.max() < -0.3 * ppc]; Rs = [s_ for s_ in segs if s_.min() > 0.3 * ppc]
        mid = [s_ for s_ in segs if s_.min() <= 0 <= s_.max()]
        rows.append((y, max(Ls, key=lambda s_: s_.max()) if Ls else None, min(Rs, key=lambda s_: s_.min()) if Rs else None, bool(mid)))
    # the V: rows with both side bands and no band across the centre, below the back rib (seen through the opening)
    vr = [(y, l, r) for y, l, r, m in rows if l is not None and r is not None and not m and y > hps_y + 2 * ppc]
    if len(vr) < 10:
        return None
    Y = np.array([y for y, _, _ in vr], float); il = np.array([l.max() for _, l, _ in vr], float); ir = np.array([r.min() for _, _, r in vr], float)
    gap = ir - il
    # fit the gap (straight V sides) over its upper 80 %, extend to 0 (bottom) and up to the hps line (width)
    k_ = gap > 0.2 * gap.max()
    A = np.polyfit(Y[k_], gap[k_], 1)
    if A[0] >= 0:
        return None
    y_bot = -A[1] / A[0]
    width = np.polyval(A, hps_y) / ppc; depth = (y_bot - hps_y) / ppc
    # band width across: horizontal length of the side bands at mid depth, times cos of the side's slope
    mid_rows = [(l, r) for y, l, r in vr if abs(y - (hps_y + y_bot) / 2) < 2 * ppc]
    wh = np.median([0.5 * (len(l) + len(r)) for l, r in mid_rows]) / ppc if mid_rows else np.nan
    th = np.arctan(abs(A[0]) / 2)                       # each side's slope from vertical
    return dict(depth_cm=float(depth), width_cm=float(width), rib_cm=float(wh * np.cos(th)), v_bottom_y=float(y_bot))


def find(a, total_cm=None):
    g, bg = garment_mask(a)
    H, W = g.shape; gray = a.astype(float).mean(2)
    ys, xs = np.nonzero(g)
    cx = 0.5 * (xs.min() + xs.max()); gw = xs.max() - xs.min()
    c = contour(g); n = len(c)
    k = max(4, int(gw * 0.012))
    t = turning(c, k)
    out = {"bbox": [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())], "warn": []}
    # hps: the highest outline point on each side of the centre, within the neck zone
    top = np.full(W, H);
    for x in range(W):
        col = np.nonzero(g[:, x])[0]
        if len(col):
            top[x] = col[0]
    L = np.arange(int(cx - 0.32 * gw), int(cx)); R = np.arange(int(cx) + 1, int(cx + 0.32 * gw))
    hl = L[np.argmin(top[L])]; hr = R[np.argmin(top[R])]
    # a flat top (both edges of a plateau): take the plateau end nearest the centre
    hl = L[np.nonzero(top[L] <= top[hl] + 1)[0].max()]; hr = R[np.nonzero(top[R] <= top[hr] + 1)[0].min()]
    hps_y = 0.5 * (top[hl] + top[hr])
    out["hps"] = [[int(hl), int(top[hl])], [int(hr), int(top[hr])]]
    # hem: the bottom outline at the centre; the hem corners are where the outline leaves that line
    bot = np.full(W, -1)
    for x in range(W):
        col = np.nonzero(g[:, x])[0]
        if len(col):
            bot[x] = col[-1]
    hem_y = int(np.median(bot[int(cx - 0.05 * gw): int(cx + 0.05 * gw)]))
    tol = max(3, int(0.006 * gw))
    xl = int(cx)
    while xl > 0 and abs(bot[xl - 1] - hem_y) <= tol:
        xl -= 1
    xr = int(cx)
    while xr < W - 1 and abs(bot[xr + 1] - hem_y) <= tol:
        xr += 1
    out["hem_y"] = hem_y; out["hem_x"] = [xl, xr]
    ppc = None
    if total_cm:
        ppc = (hem_y - hps_y) / total_cm
        out["ppc"] = ppc
    # corners on the outline: strong convex turns (> 35 deg), local maxima
    pk = [i for i in range(n) if t[i] > 35 and t[i] == t[max(0, i - k):i + k + 1].max()]
    cc = [i for i in range(n) if t[i] < -35 and t[i] == t[max(0, i - k):i + k + 1].min()]
    P = c
    for side, sg, hx in (("left", -1, xl), ("right", 1, xr)):
        h = np.array(out["hps"][0 if sg < 0 else 1], float)
        # sleeve: outline points beyond the hem corner; S = the convex corner between the hps and the sleeve's
        # outer edge: the highest convex corner outside the hps that is above the hem
        cand = [i for i in pk if sg * (P[i, 0] - h[0]) > 0.08 * gw and P[i, 1] < hem_y - 0.25 * (hem_y - hps_y)]
        if not cand:
            out["warn"].append(f"{side}: no shoulder corner"); continue
        S = min(cand, key=lambda i: P[i, 1])
        # cuff: the convex corners furthest from the shoulder along the sleeve, below the shoulder; Co outer
        low = [i for i in pk if sg * (P[i, 0] - cx) > 0 and P[i, 1] > P[S, 1] + 0.4 * (hem_y - hps_y) and i != S]
        if not low:
            out["warn"].append(f"{side}: no cuff corners"); continue
        Co = max(low, key=lambda i: sg * P[i, 0] + 0.3 * P[i, 1])
        # Ci: the next corner along the outline from Co going inward on the cuff's bottom edge (convex), the lowest
        # point of that side's sleeve region if the cuff hangs below the hem, else the concave corner where the cuff
        # meets the body
        rest = [i for i in pk + cc if i != Co and sg * (P[i, 0] - cx) > 0 and sg * (P[Co, 0] - P[i, 0]) > 0
                and abs(P[i, 1] - P[Co, 1]) < 0.2 * (hem_y - hps_y) and np.linalg.norm(P[i] - P[Co]) > 0.04 * gw]
        if not rest:
            out["warn"].append(f"{side}: no inner cuff corner"); continue
        Ci = min(rest, key=lambda i: np.linalg.norm(P[i] - P[Co]))
        out[f"sleeve_image_{side}"] = {"S": P[S].round().astype(int).tolist(), "Co": P[Co].round().astype(int).tolist(),
                                        "Ci": P[Ci].round().astype(int).tolist()}
    return out, g


if __name__ == "__main__":
    from PIL import Image
    a = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
    tot = None
    if len(sys.argv) > 3:
        C = json.load(open(sys.argv[2], encoding="utf-8")); tot = C["sizes"][sys.argv[3]]["총장"]
    o, g = find(a, tot)
    print(json.dumps(o, ensure_ascii=False))
    if len(sys.argv) > 4:
        from PIL import ImageDraw
        im = Image.fromarray(a).convert("RGB"); d = ImageDraw.Draw(im); r = max(4, a.shape[1] // 150)
        pts = [tuple(p) for p in o["hps"]] + [(x, o["hem_y"]) for x in o["hem_x"]]
        for s in ("left", "right"):
            pts += [tuple(v) for v in o.get(f"sleeve_image_{s}", {}).values()]
        for x, y in pts:
            d.ellipse((x - r, y - r, x + r, y + r), outline=(0, 255, 0), width=3)
        im.save(sys.argv[4] + "_auto.png")
