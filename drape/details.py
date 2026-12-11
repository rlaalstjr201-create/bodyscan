# Small parts sewn onto a garment, placed on its draped cloth for the render (render_cycles.py DETAILS=...).
# They are fixed to the pattern: a point given in pattern coordinates (one panel, metres) sits in one triangle of the
# flat pattern, and on the draped cloth it is the same mix of that triangle's three draped corners. So a piping moves,
# bends and folds with the cloth it is sewn to.
# Chart JSON "details" (all optional):
#   "pockets": {"top_cm": 5.5, "len_cm": 16, "in_cm": 1.5, "bulge_cm": 2.0, "rgb": [r,g,b]}  slant side pockets on
#              the front panels: a piping curve from top_cm below the waist, len_cm long, in_cm in from the side seam
#              and bulging bulge_cm towards the centre front at its middle
#   "band_lining": [r,g,b]  the inside face (and top edge) of the waistband in another fabric
import numpy as np


def front_panels(M):
    """front panels (wrapped on the body at -y) and, for each, the sign that points from its side seam inwards."""
    out = []
    for k in np.unique(M["pid"]):
        m = M["pid"] == k
        if M["V"][m, 1].mean() < 0:
            uvx = M["UV"][m, 0]
            inward = 1.0 if abs(uvx.min()) < abs(uvx.max()) else -1.0     # the side seam is the edge nearer uv x 0
            out.append((int(k), inward))
    return out


def locate(M, Vd, k, Q, where=False):
    """draped points of pattern points Q (n x 2, panel k): barycentric in the flat triangle that holds each.
    where=True: also each point's triangle (3 vertex ids) and weights."""
    F = M["F"]; UV = M["UV"]
    Fk = F[(M["pid"][F] == k).all(1)]
    A, B, C = UV[Fk[:, 0]], UV[Fk[:, 1]], UV[Fk[:, 2]]
    out = []; tri = []; wts = []
    for q in Q:
        v0, v1, v2 = B - A, C - A, q - A
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01; den[np.abs(den) < 1e-14] = 1e-14
        b = (d11 * d20 - d01 * d21) / den; c = (d00 * d21 - d01 * d20) / den; a = 1 - b - c
        worst = np.minimum(np.minimum(a, b), c)
        t = int(worst.argmax())                             # inside if worst >= 0; else the nearest triangle
        w = np.clip([a[t], b[t], c[t]], 0, None); w /= w.sum()
        out.append(w[0] * Vd[Fk[t, 0]] + w[1] * Vd[Fk[t, 1]] + w[2] * Vd[Fk[t, 2]]); tri.append(Fk[t]); wts.append(w)
    return (np.array(out), np.array(tri), np.array(wts)) if where else np.array(out)


def normals(Vd, F):
    n = np.zeros_like(Vd); fn = np.cross(Vd[F[:, 1]] - Vd[F[:, 0]], Vd[F[:, 2]] - Vd[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def pocket_pipings(M, Vd, BV, spec, r=0.0025):
    """the piping of each slant pocket: a curve on the front panel, lifted r off the cloth on its outer side."""
    F = M["F"]; nrm = normals(Vd, F)
    lines = []
    for k, inward in front_panels(M):
        m = M["pid"] == k; uv = M["UV"][m]; top = uv[:, 1].max()
        s = np.linspace(0, 1, 40)
        y = top - (spec.get("top_cm", 5.5) + s * spec.get("len_cm", 16)) / 100
        d = (spec.get("in_cm", 1.5) + spec.get("bulge_cm", 2.0) * np.sin(np.pi * s)) / 100
        y = np.clip(y, uv[:, 1].min() + 0.01, top)
        side = []
        for yy in y:                                       # the side seam at this height: the nearest row of points
            row = np.abs(uv[:, 1] - yy) < max(0.006, np.sort(np.abs(uv[:, 1] - yy))[0] + 0.003)
            side.append(uv[row, 0].min() if inward > 0 else uv[row, 0].max())
        P, tri, w = locate(M, Vd, k, np.c_[np.array(side) + inward * d, y], where=True)
        # lift off the cloth along the cloth's own normal at that point (from its triangle), all to the side away
        # from the body (one sign for the whole piping, chosen by the body's centre axis at each height)
        n = (nrm[tri] * w[..., None]).sum(1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        ax = np.c_[np.zeros((len(P), 2)), P[:, 2]]
        ax[:, :2] = [BV[np.abs(BV[:, 2] - z) < 0.02, :2].mean(0) for z in P[:, 2]]
        n *= np.sign(np.median(((P - ax) * n).sum(1)))
        lines.append(P + n * r)
    return lines


def band_faces(M):
    """faces of the waistband (the points the elastic shrinks, above the knee)."""
    b = M["bandv"] if "bandv" in M else (M["shrink"] > 0) & (M["V"][:, 2] > 0.5)
    return b[M["F"]].all(1)


# ---- jeans (2026-12-10, OHESHIO denim; every part read off that product's flat-lay photos) ----
# Chart "details": {"jeans": {"thread": [r,g,b], "rows_top": [cm..], "rows_hem": [cm..], "parts": [...]}}
# A part sits on panels "on": front | back, optionally _left / _right (the wearer's; the body's +x is the wearer's
# left). Its points are [a, d] in cm: d below the panel's top edge, a in from the side seam (ref "side") or out from
# the centre seam (ref "centre") at that height, so one spec fits both legs (mirrored) and any size.
#   {"type": "stitch", "pts": [[a,d],..], "double": cm, "rgb": .., "r": cm}  topstitching (a second line `double` off)
#   {"type": "patch", "poly": [[a,d],..], "lift": cm, "rgb": [..] or none (= the garment's cloth), "stitch": true}
#   {"type": "stud", "at": [[a,d],..], "r": cm, "rgb": ..}                     rivets, button
#   {"type": "dots", "pts": [[a,d],..], "step": cm, "r": cm, "rgb": ..}       embroidery knots along a line
#   stitch / dots on top of a patch take "lift": the patch's lift + its thickness (0.15 cm in the render)
#   a is cloth as sewn: walking in from the seam, open darts of the flat pattern are stepped over (to_uv / walk)
def panel_info(M):
    """per panel: (k, is_front, wearer side 'left'/'right', inward sign of uv x)."""
    out = []
    for k in np.unique(M["pid"]):
        m = M["pid"] == k; uvx = M["UV"][m, 0]
        out.append((int(k), M["V"][m, 1].mean() < 0, "left" if M["V"][m, 0].mean() > 0 else "right",
                    1.0 if abs(uvx.min()) < abs(uvx.max()) else -1.0))
    return out


def panels_for(M, on):
    want_front = on.startswith("front"); side = on.split("_")[1] if "_" in on else None
    return [(k, inw) for k, fr, sd, inw in panel_info(M) if fr == want_front and (side is None or sd == side)]


def to_uv(M, k, inward, pts, ref):
    """[a, d] cm -> pattern uv (m) on panel k."""
    m = M["pid"] == k; uv = M["UV"][m]; top = uv[:, 1].max(); out = []
    for a, d in np.asarray(pts, float):
        y = top - d / 100
        dy = np.abs(uv[:, 1] - y); row = dy < dy.min() + 0.004
        xs = np.arange(uv[:, 0].min(), uv[:, 0].max(), 0.001)
        out.append((walk(xs, on_cloth(M, k, xs, y), a / 100, inward if ref == "side" else -inward), y))
    return np.array(out)


def on_cloth(M, k, xs, y):
    """which pattern points (xs, y) of panel k lie on its flat cloth (inside one of its triangles)."""
    F = M["F"][(M["pid"][M["F"]] == k).all(1)]; UV = M["UV"]
    A, B, C = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    near = (np.minimum(np.minimum(A[:, 1], B[:, 1]), C[:, 1]) <= y) & (np.maximum(np.maximum(A[:, 1], B[:, 1]), C[:, 1]) >= y)
    A, B, C = A[near], B[near], C[near]
    Q = np.c_[xs, np.full_like(xs, y)][:, None, :]
    def cr(P, U, W):
        return (W[..., 0] - U[..., 0]) * (P[..., 1] - U[..., 1]) - (W[..., 1] - U[..., 1]) * (P[..., 0] - U[..., 0])
    d1, d2, d3 = cr(Q, A, B), cr(Q, B, C), cr(Q, C, A)
    e = 1e-12
    inside = ((d1 >= -e) & (d2 >= -e) & (d3 >= -e)) | ((d1 <= e) & (d2 <= e) & (d3 <= e))
    return inside.any(1)


def walk(xs, cloth, a, sgn):
    """the x reached going a (m) of cloth into a row (samples xs, evenly spaced, `cloth` marks those on the cloth)
    from its end (sgn +1: from the low x end), over the cloth only: gaps (open darts, sewn shut on the garment) are
    jumped. Past the row's last cloth, it goes on straight."""
    o = np.argsort(xs * sgn); xs, cloth = xs[o], cloth[o]
    idx = np.nonzero(cloth)[0]
    if not len(idx):
        return float(xs[0])
    i0 = idx[0]; dx = abs(xs[1] - xs[0]) if len(xs) > 1 else 0.0
    run = np.cumsum(cloth[i0:]) * dx - dx       # cloth length walked when at each sample from the first cloth one
    j = np.searchsorted(run, a)
    if j >= len(run):
        return float(xs[idx[-1]] + sgn * (a - run[-1]))
    return float(xs[i0 + j])


CLOTH = float(__import__("os").environ.get("DETAIL_LIFT", 0.0043))   # render_cycles.py: the garment shell is 2.5 mm thick outwards and the layers (band, fly, hem) add 1.5 mm; 0.3 mm above that


def slice_centre(P, z, half=0.02):
    """centre (x, y) of the points P within `half` of height z: the middle of their extent (not their mean, which
    leans to where the mesh is denser). Called with the draped garment, not the body: the body's slice holds the
    arms and the hands in front of the hips, which moved the centre forward past the front of the jeans, and parts on
    the front were lifted inwards, into the cloth (model160n, 2026-12-10)."""
    sl = P[np.abs(P[:, 2] - z) < half][:, :2]
    if not len(sl):
        sl = P[:, :2]
    return (sl.min(0) + sl.max(0)) / 2


def lift(M, Vd, BV, k, Q, r, nrm=None):
    """draped points of pattern points Q, lifted r (m) off the cloth on the side away from the body; and that normal.
    Jeans parts pass r + CLOTH: lifted only by their own radius, the front stitching sat inside the rendered cloth."""
    nrm = normals(Vd, M["F"]) if nrm is None else nrm
    P, tri, w = locate(M, Vd, k, Q, where=True)
    n = (nrm[tri] * w[..., None]).sum(1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ax = np.array([np.r_[slice_centre(Vd, z), z] for z in P[:, 2]])
    n *= np.sign(np.median(((P - ax) * n).sum(1))) or 1.0
    return P + n * r, n


def resample(pts, step, closed=False):
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    n = max(int(np.ceil(s[-1] / step)), 1); t = np.linspace(0, s[-1], n + 1)
    out = np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]
    return out[:-1] if closed else out


def inset(poly, d):
    """polygon moved d (cm) towards its centroid at every point (a rough inset for stitching inside a patch edge)."""
    poly = np.asarray(poly, float); c = poly.mean(0); v = c - poly
    return poly + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * d


def jeans_parts(M, Vd, BV, spec):
    """-> lists: stitches [(pts, r, rgb)], patches [(V, F, rgb or None)], studs [(pos, normal, r, rgb)]."""
    nrm = normals(Vd, M["F"]); th = spec.get("thread", [0.55, 0.36, 0.14])
    st, pa, su = [], [], []
    def line(k, inw, pts, ref, r, rgb, lift_cm=0.0):
        uv = to_uv(M, k, inw, resample(pts, 0.4), ref)
        P, _ = lift(M, Vd, BV, k, uv, CLOTH + r + lift_cm / 100, nrm); st.append((P, r, rgb))
    for k, fr, sd, inw in panel_info(M):         # rows across the whole panel: waistband and hem topstitching
        m = M["pid"] == k; uv = M["UV"][m]; top, bot = uv[:, 1].max(), uv[:, 1].min()
        for d, y in [(d, top - d / 100) for d in spec.get("rows_top", [])] + [(d, bot + d / 100) for d in spec.get("rows_hem", [])]:
            dy = np.abs(uv[:, 1] - y); row = dy < dy.min() + 0.004
            xs = np.linspace(uv[row, 0].min() + 0.003, uv[row, 0].max() - 0.003, 80)
            P, _ = lift(M, Vd, BV, k, np.c_[xs, np.full_like(xs, y)], CLOTH + 0.0005, nrm); st.append((P, 0.0005, th))
    for p in spec.get("parts", []):
        rgb = p.get("rgb", th); ref = p.get("ref", "side"); r = p.get("r", 0.05) / 100
        for k, inw in panels_for(M, p["on"]):
            if p["type"] == "stitch":
                line(k, inw, p["pts"], ref, r, rgb, p.get("lift", 0.0))       # lift: sewn over a patch (cm)
                if p.get("double"):
                    line(k, inw, np.asarray(p["pts"], float) + [[p["double"], 0.0]], ref, r, rgb, p.get("lift", 0.0))
            elif p["type"] == "dots":
                Q = resample(p["pts"], p.get("step", 1.2))
                P, n = lift(M, Vd, BV, k, to_uv(M, k, inw, Q, ref), CLOTH + p.get("lift", 0.0) / 100, nrm)
                su += [(P[i], n[i], r, rgb) for i in range(len(P))]
            elif p["type"] == "stud":
                P, n = lift(M, Vd, BV, k, to_uv(M, k, inw, p["at"], ref), CLOTH, nrm)
                su += [(P[i], n[i], p.get("r", 0.45) / 100, rgb if "rgb" in p else [0.72, 0.72, 0.75]) for i in range(len(P))]
            elif p["type"] == "patch":
                ring = resample(p["poly"], 0.4, closed=True); c = ring.mean(0); R = len(ring)
                ts = [1.0, 0.75, 0.5, 0.25, 0.06]
                grid = np.concatenate([c + (ring - c) * t for t in ts])
                P, pn = lift(M, Vd, BV, k, to_uv(M, k, inw, grid, ref), CLOTH + p.get("lift", 0.15) / 100, nrm)
                F = [(i * R + j, i * R + (j + 1) % R, (i + 1) * R + (j + 1) % R, (i + 1) * R + j) for i in range(len(ts) - 1) for j in range(R)]
                # faces away from the body: the render thickens a patch against its face normals, and on the mirrored
                # panel the polygon's winding turned them inwards, so the patch grew over its own outline stitching
                Fa = np.array(F); fn = np.cross(P[Fa[:, 1]] - P[Fa[:, 0]], P[Fa[:, 2]] - P[Fa[:, 0]])
                if (fn * pn[Fa[:, 0]]).sum() < 0:
                    F = [f[::-1] for f in F]
                pa.append((P, np.array(F), p.get("rgb")))
                if p.get("stitch", True):
                    sp = np.vstack([inset(p["poly"], 0.35), inset(p["poly"], 0.35)[:1]])
                    line(k, inw, sp, ref, 0.0005, th, p.get("lift", 0.15))
                    if p.get("double"):
                        sp2 = np.vstack([inset(p["poly"], 0.35 + p["double"]), inset(p["poly"], 0.35 + p["double"])[:1]])
                        line(k, inw, sp2, ref, 0.0005, th, p.get("lift", 0.15))
    return st, pa, su


def fade_map(M):
    """worn-in wash per vertex, 0 (dark) .. 1 (faded), from the pattern: front thighs and knees, the seat and the back
    of the thighs, as on the product photos; darker towards the hem and under the waistband."""
    fade = np.zeros(len(M["V"]))
    for k, fr, sd, inw in panel_info(M):
        m = np.nonzero(M["pid"] == k)[0]; uv = M["UV"][m]
        top, bot = uv[:, 1].max(), uv[:, 1].min(); h = (uv[:, 1] - bot) / (top - bot)
        b = np.round(uv[:, 1] * 100).astype(int); u = np.zeros(len(m))
        for bb in np.unique(b):
            q = b == bb; lo, hi = uv[q, 0].min(), uv[q, 0].max()
            u[q] = (uv[q, 0] - (lo + hi) / 2) / max((hi - lo) / 2, 1e-3)
        # photos: a long pale streak down the middle of each front thigh (crotch to below the knee), fading at its
        # ends; behind, under the seat and the back of the knee. Round spots looked like clouds (2026-12-10).
        def band(h0, h1, soft):
            return np.clip((h - h0) / soft, 0, 1) * np.clip((h1 - h) / soft, 0, 1)
        if fr:
            f = np.exp(-(u / 0.42) ** 2) * (0.46 * band(0.33, 0.76, 0.2) + 0.15 * np.exp(-((h - 0.40) / 0.05) ** 2))
        else:
            f = np.exp(-(u / 0.5) ** 2) * (0.35 * band(0.50, 0.76, 0.12))
        f += 0.12 * np.clip((h - 0.15) / 0.3, 0, 1) * np.clip((0.95 - h) / 0.1, 0, 1)
        if WASH_LINES:
            f += wash_lines(uv, inw, fr, top, bot, k)
        fade[m] = np.clip(f, 0, 1)
    return fade


WASH_LINES = True


def _seg(P, a, b):
    """distance (same units) of points P to segment a-b, and the position along it 0..1."""
    ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1), t


def wash_lines(uv, inw, fr, top, bot, seed):
    """the wash's lines, as on the OHESHIO photos (2026-12-10): whiskers fanning from the crotch over the front of the
    upper thigh, short crinkles across the front of the knee, honeycomb creases behind the knee. In cm on the panel:
    x across (inward = towards the crotch), y up from the hem; drawn soft (cloth points are 0.75 cm apart)."""
    rng = np.random.default_rng(seed + 7)
    H = (top - bot) * 100; y = (uv[:, 1] - bot) * 100
    b = np.round(uv[:, 1] * 100).astype(int); x = np.zeros(len(uv)); wid = np.zeros(len(uv))
    for bb in np.unique(b):
        q = b == bb; lo, hi = uv[q, 0].min(), uv[q, 0].max()
        x[q] = (uv[q, 0] - (lo + hi) / 2) * 100 * inw; wid[q] = (hi - lo) * 100     # x > 0 towards the crotch
    P = np.c_[x, y]; out = np.zeros(len(uv))
    def line(a, b_, amp, sig):
        # brightest a third of the way from its start, broken along its length (worn in patches, not painted)
        d, t = _seg(P, np.array(a, float), np.array(b_, float))
        ph = rng.uniform(0, 6.3, 2); brk = 0.55 + 0.45 * np.sin(t * 9 + ph[0]) * np.sin(t * 4.3 + ph[1])
        prof = np.clip(t / 0.3, 0, 1) * np.clip((1 - t) / 0.7, 0, 1) ** 0.8
        out[:] = np.maximum(out, amp * np.exp(-(d / sig) ** 2) * prof * brk)
    yc = 0.715 * H                                   # the crotch (front rise 28.5 of 100)
    if fr:
        w0 = np.median(wid[np.abs(y - yc) < 3]) if np.any(np.abs(y - yc) < 3) else 30
        ys_ = np.sort(yc - 8 + np.cumsum(rng.uniform(1.2, 3.4, 5)))
        for i, y0 in enumerate(ys_):                 # whiskers: from the crotch out towards the hip, uneven, the upper ones rising
            x0 = (0.40 + rng.uniform(-0.05, 0.03)) * w0; x1 = x0 - (0.35 + 0.08 * i + rng.normal(0, 0.06)) * w0
            line((x0, y0), (x1, y0 + 1.0 + 1.5 * i + rng.normal(0, 0.5)), rng.uniform(0.32, 0.46), 0.45)
        wk = np.median(wid[np.abs(y - 0.45 * H) < 3])
        for i in range(5):                           # knee crinkles: short, nearly level, staggered
            yk = 0.40 * H + 2.4 * i + rng.normal(0, 0.5); xm = rng.normal(0, 0.08) * wk; L = (0.22 + rng.uniform(0, 0.12)) * wk
            line((xm - L, yk + rng.normal(0, 0.6)), (xm + L, yk + rng.normal(0, 0.6)), 0.24, 0.42)
    else:
        wk = np.median(wid[np.abs(y - 0.42 * H) < 3])
        for i in range(3):                           # honeycombs behind the knee: shallow V creases
            yk = 0.39 * H + 2.6 * i + rng.normal(0, 0.4); L = (0.2 + 0.04 * i) * wk
            line((-L, yk + 1.2), (0, yk), 0.3, 0.42); line((0, yk), (L, yk + 1.2), 0.3, 0.42)
    return out
