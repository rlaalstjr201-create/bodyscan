"""Quality gate for a draped garment: the defects a person sees turning the 3D model, counted, BEFORE anyone is shown it.
Started 2026-12-12 after the user found six defects by eye that no test looked for (spike at a sleeve hem, groove in
the back, sharp shoulder seam ridge, cloth through cloth, smeared texture). Every new kind of defect a person finds
gets a check here first, then the fix.

Two kinds of check (2026-12-12). FAULTS cannot happen to a real garment (cloth through cloth, cloth in the body, another
size than the chart's, a smeared or striped photo, fabric values that are not measured ones): they fail it. LOOKS
(crease, seam_fold, spike, shear) count folds. They once failed a garment too, and the cloth was then stiffened 140
times past real jersey until they passed: the numbers were met and the shirt was a plastic shell (user). So they are
only printed; whether the folds look real is for a judge who does not know this project (gates.py pack / verdict).

Usage: python drape/quality_gate.py <name> <draped.npz> <body fitted.npz> [tex_uv.npz] [--json out.json] [--chart chart.json]
  reads drape/<name>.json (panel names) and box_mesh.npz beside draped.npz (pid, UV in metres, sew)
Checks (limits are ours, set where the two reference garments looked wrong / right; tighten, never loosen):
  stretch    99th percentile of |length along the threads / the pattern's - 1|, %: the size is the product's   limit 10 %
  shear      90th percentile angle the threads are sheared by, deg: AT LEAST 5. Cloth that never shears is paper and stands
             in flat facets (user on the tee: "the side wants to be flat"): those results had 2.3-2.6, soft ones 8.5-15.7
  tex_shade  95th percentile colour distance (CIE Lab) of the texture, averaged over 2 cm, from the torso's median: the
             photo's own light painted on as stripes or blots. A print's ink (_uv.npz: ink) is left out   limit 6 (striped tee 9.4, evened 3.8)
  tex_stain  % of the cloth's area whose texture (over 5 mm) is another colour than the garment's median (CIEDE2000 over 4).
             tex_shade's 95 % let a dark band down one sleeve pass: the photo's shade between sleeve and body, painted on as a
             groove (user, 2026-12-12). A print's ink is left out, the cloth round it and between its lines is not    limit 1 % (that tee 2.8, its knit 2.0; made anew 0.3 and 0.8)
  crossing   cloth edges passing through cloth they are not joined to                      limit 0
  in_body    cloth points under the body's surface (over 2 mm)                              limit 0
  crease     welded-surface edges bent over 75 deg, % of all (a soft fabric at this mesh does not fold that sharp)  limit 0.5 %
  seam_fold  90th percentile bend across sewn edges, deg (a seam is not a hinge)           limit 40
  spike      open-edge points (hem, cuff, neck) whose edge turns over 45 deg more than in the flat pattern   limit 0
  notch      open-edge points where two panels meet (centre of a neckline, a seam's end at a hem) whose edge, in the
             flat pattern, turns more than 12 deg: a V or a point cut into the pattern itself                   limit 0
             (the under-arm seam's end at a sleeve hem is left out: that corner is the garment's own. So are the corners
             of a V-neck, when the chart measured off the photo says V: its point must then have the angle of the chart's
             depth, width and bow of its sides, within 12 deg, and the neckline turns again where it meets the back at the shoulders)
  seam_open  the widest gap between two points sewn together, cm (our garments 0.0): both sleeves torn off passed (code review, 2026-12-13)   limit 0.1
  off_body   the cloth point farthest from the body, cm (our garments 7.7): a tee 3 m beside the body passed (code review, 2026-12-13)   limit 15
  size       the size of the cut cloth farthest from the chart's, cm: length, hem, shoulder, chest, sleeve (a chart changed to 90 cm passed a 64 cm tee: code review, 2026-12-13)   limit 1
  tex_stretch  % of cloth area whose photo texture is stretched over 1.6x one way against the other         limit 3 %
Exit 1 if any check fails. Prints one line a check and where the worst spot is (x, y, z in metres; panel)."""
import sys, os, json
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS = {"fabric": 0, "body": 0, "stretch": 10.0, "crossing": 0, "in_body": 0, "crease": 0.5, "seam_fold": 40.0, "spike": 0, "notch": 0, "tex_stretch": 3.0, "tex_shade": 6.0, "tex_stain": 1.0, "turned_up": 5.0, "seam_open": 0.1, "off_body": 15.0, "size": 1.0}
AT_LEAST = {"shear": 5.0}
LOOK = {"crease", "seam_fold", "spike", "shear"}       # how the cloth folds: shown, never a reason to fail (see the top)
STAGE = {"size": "pattern", "notch": "pattern", "tex_stretch": "texture", "tex_shade": "texture", "tex_stain": "texture"}       # what has to be made again when a check fails; every other check is of the cloth as computed


def weld_pairs(n, sew, V=None, dist=0.006, pid=None):
    """sewn pairs -> one point: inv[i] = welded index. With V: sewn groups whose middles lie within `dist` join too
    (where three or four panels meet, and seam ends whose last points were not paired: left apart they read as a
    slit, an open edge doubling back on itself). With pid: never two places of one panel, they only lie on each other in a
    fold (2026-12-12: two such joins in a folded arm pit read as cloth through cloth)"""
    par = np.arange(n)
    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in np.asarray(sew, int).reshape(-1, 2):
        ra, rb = root(a), root(b)
        if ra != rb:
            par[rb] = ra
    r = np.array([root(i) for i in range(n)])
    if V is not None and len(sew):
        sv = np.unique(np.asarray(sew, int)); g, gi = np.unique(r[sv], return_inverse=True)
        C = np.zeros((len(g), 3)); np.add.at(C, gi, V[sv]); C /= np.bincount(gi)[:, None]
        on = {int(k): set() for k in g}; [on[int(g[a])].add(int(b)) for a, b in zip(gi, pid[sv])] if pid is not None else None      # the panels at each root: joined groups hold both's
        for i, j in sorted(cKDTree(C).query_pairs(dist)):
            ra, rb = int(root(g[i])), int(root(g[j]))
            if ra != rb and not on[ra] & on[rb]:
                par[rb] = ra; on[ra] |= on[rb]
        r = np.array([root(i) for i in range(n)])
    _, inv = np.unique(r, return_inverse=True)
    return inv


def crossings(V, Fw, chunk=4000):
    """edges of the welded mesh that pass through a triangle sharing no point with them. Returns edge array (k, 2).
    In chunks, and large triangles apart from small ones: all at once a fine cloth with a body filled 12 GB."""
    E = np.unique(np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1), axis=0)
    C = V[Fw].mean(1); rad = np.linalg.norm(V[Fw] - C[:, None], axis=2).max(1); out = []; cut = np.quantile(rad, 0.5) * 1.3
    mid = (V[E[:, 0]] + V[E[:, 1]]) / 2; half = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1) / 2
    for part in (np.nonzero(rad <= cut)[0], np.nonzero(rad > cut)[0]):
        if not len(part):
            continue
        kd = cKDTree(C[part]); top = rad[part].max()
        for c0 in range(0, len(E), chunk):
            sl = slice(c0, c0 + chunk); cand = kd.query_ball_point(mid[sl], half[sl] + top)
            ei = c0 + np.repeat(np.arange(len(cand)), [len(c) for c in cand]); ti = part[np.concatenate([np.asarray(c, int) for c in cand])]
            k = np.linalg.norm(mid[ei] - C[ti], axis=1) <= half[ei] + rad[ti]; ei, ti = ei[k], ti[k]
            share = (Fw[ti][:, :, None] == E[ei][:, None, :]).any((1, 2)); ei, ti = ei[~share], ti[~share]
            o = V[E[ei, 0]]; d = V[E[ei, 1]] - o; p0, p1, p2 = (V[Fw[ti, k]] for k in range(3))
            e1, e2 = p1 - p0, p2 - p0; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-14
            f = np.where(ok, 1 / np.where(ok, det, 1), 0); s = o - p0; u = f * (s * h).sum(1); q = np.cross(s, e1)
            v = f * (d * q).sum(1); t = f * (e2 * q).sum(1); out.append(ei[ok & (u > 0) & (v > 0) & (u + v < 1) & (t > 0) & (t < 1)])
    return E[np.unique(np.concatenate(out))] if out else E[:0]


def cloth_crossings(V, F, sew):
    """how often the cloth passes through itself, as it was computed: only what is sewn together is one point. Returns a
    point of V at each crossing. The gate's other measures also join seams that end within 6 mm of each other
    (weld_pairs); moved so, two seams lying close under the arm of the knit m7779210 passed through each other, where the
    computed cloth did not (2026-12-16)"""
    inv = weld_pairs(len(V), sew)
    n = inv.max() + 1
    P = np.zeros((n, 3))
    np.add.at(P, inv, V)
    P /= np.bincount(inv)[:, None]
    first = np.zeros(n, int)
    first[inv[::-1]] = np.arange(len(V))[::-1]
    return first[crossings(P, inv[F])[:, 0]]


def dihedrals(V, Fw):
    """bend at every edge with two faces, deg (0 flat). Returns (edges (k, 2), deg (k,))."""
    E = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1); fi = np.tile(np.arange(len(Fw)), 3)
    opp = np.concatenate([Fw[:, 2], Fw[:, 0], Fw[:, 1]])
    o = np.lexsort((E[:, 1], E[:, 0])); E, fi, opp = E[o], fi[o], opp[o]
    same = (E[1:] == E[:-1]).all(1); a = np.nonzero(same)[0]
    # an edge with exactly two faces: pairs (a, a+1) not part of a longer run
    run3 = np.zeros(len(E), bool); run3[a[1:][np.diff(a) == 1]] = True; run3[a[:-1][np.diff(a) == 1]] = True
    a = a[~run3[a]]
    e = E[a]; x0, x1 = V[e[:, 0]], V[e[:, 1]]; pa, pb = V[opp[a]], V[opp[a + 1]]
    ax = x1 - x0; ax /= np.linalg.norm(ax, axis=1)[:, None] + 1e-12
    ua = pa - x0; ua -= (ua * ax).sum(1)[:, None] * ax; ub = pb - x0; ub -= (ub * ax).sum(1)[:, None] * ax
    c = (ua * ub).sum(1) / (np.linalg.norm(ua, axis=1) * np.linalg.norm(ub, axis=1) + 1e-12)
    return e, 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def rest_uv(uv, sleeve, shrink):
    """the cloth's own shape, per triangle corner: uv (n, 3, 2) -> x round the body or the arm (courses), y lengthwise
    (wales). A sleeve's wales run along the arm; a ribbed hem or cuff (shrink, n x 3 corners) is knitted narrower round the
    body, not shorter. One function for the solver (gpu/garment_steps.py) and for the stretch check below: they had
    differed, and the check read a ribbed hem at rest as 13 % stretched (outside review, 2026-12-12)."""
    uv = uv.copy(); sl = np.asarray(sleeve, bool); uv[sl] = np.stack([-uv[sl][..., 1], uv[sl][..., 0]], -1); uv[..., 0] *= 1 - shrink.min(1)[:, None]
    return uv


def inside(X, V, F):
    """points in a closed body: the solid angles of its triangles add up to a full turn"""
    out = np.zeros(len(X), bool)
    for i, x in enumerate(X):
        a, b, c = (V[F[:, k]] - x for k in range(3)); la, lb, lc = (np.linalg.norm(z, axis=1) for z in (a, b, c))
        w = np.arctan2((a * np.cross(b, c)).sum(1), la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb).sum() / (2 * np.pi); out[i] = abs(w) > 0.5
    return out


def boundary_turns(P, F, UV, inv):
    """open-edge points of the welded mesh: (welded index, angle between its two open edges in 3D, the same angle in
    the flat pattern = sum of its triangles' corner angles there). P: welded positions."""
    Fw = inv[F]; keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2]); Fw, F = Fw[keep], F[keep]
    E = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
    u, cnt = np.unique(E, axis=0, return_counts=True); B = u[cnt == 1]
    nb = {}
    for a, b in B:
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    rest = np.zeros(inv.max() + 1)
    for k in range(3):
        p, q, r = UV[F[:, k]], UV[F[:, (k + 1) % 3]], UV[F[:, (k + 2) % 3]]
        c = ((q - p) * (r - p)).sum(1) / (np.linalg.norm(q - p, axis=1) * np.linalg.norm(r - p, axis=1) + 1e-12)
        np.add.at(rest, Fw[:, k], np.degrees(np.arccos(np.clip(c, -1, 1))))
    out = []
    for v, ns in nb.items():
        if len(ns) != 2:
            continue
        x, y = P[ns[0]] - P[v], P[ns[1]] - P[v]
        ang = np.degrees(np.arccos(np.clip(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12), -1, 1)))
        out.append((v, ang, min(rest[v], 360 - rest[v]) if rest[v] > 180 else rest[v]))
    return np.array(out).reshape(-1, 3)


def tex_stretch(F, UV, tuv, pid, size=None):
    """per triangle: the photo texture's stretch one way against the other (singular values of d(tex)/d(pattern),
    ratio >= 1). size: (width, height) of the picture, px: cloth with under 2 px of it a cm either way shows no picture (the garments have 24), the worst stretch.
    Without it the texture's own aspect is taken out by each panel's median, and a photo pulled evenly is not seen: 3 times as wide passed (code review, 2026-12-13)"""
    a, b, c = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]; A, B, C = tuv[F[:, 0]], tuv[F[:, 1]], tuv[F[:, 2]]
    M = np.stack([b - a, c - a], 2); T = np.stack([B - A, C - A], 2)
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]; ok = np.abs(det) > 1e-14
    Mi = np.zeros_like(M); Mi[ok, 0, 0] = M[ok, 1, 1] / det[ok]; Mi[ok, 1, 1] = M[ok, 0, 0] / det[ok]
    Mi[ok, 0, 1] = -M[ok, 0, 1] / det[ok]; Mi[ok, 1, 0] = -M[ok, 1, 0] / det[ok]
    J = T @ Mi; area = np.abs(det) / 2; ratio = np.ones(len(F)); fp = pid[F[:, 0]]
    J = J * np.array(size, float)[None, :, None] if size else J
    for k in np.unique(fp):
        m = (fp == k) & ok
        if m.any():      # the photo's own px aspect (4-photo strip): each way of the picture over its median. (The ratio itself over its median lost the direction: a photo squeezed along its long way passed, 2026-12-13)
            sv = np.linalg.svd(J[m] / (max(np.median(np.linalg.norm(J[m], axis=2)), 1e-12) if size else np.maximum(np.median(np.linalg.norm(J[m], axis=2), 0), 1e-12)[None, :, None]), compute_uv=False); ratio[m] = np.where(sv[:, 0] < 0.05, np.inf, sv[:, 0] / np.maximum(sv[:, 1], 1e-9))      # no picture at all on it (one point of it blown up) is the worst stretch: it counted as none (code review, 2026-12-13)
    if size:      # a panel on 5 x 5 px of it passed: the median takes a panel's own size out (code review, 2026-12-13)
        ratio[ok & (np.linalg.svd(J, compute_uv=False)[:, 1] < 200)] = np.inf
    return ratio, area


def printed(uvs, tuv):
    """which places tuv of the texture are ink, from what the texture program wrote (none on a garment without a print)"""
    if "ink" not in uvs:
        return np.zeros(len(tuv), bool)
    q = uvs["ink"]
    y, x = (((1 - tuv[:, 1]), tuv[:, 0]) * np.array(q.shape)[:, None]).astype(int)
    return q[np.clip(y, 0, q.shape[0] - 1), np.clip(x, 0, q.shape[1] - 1)] > 0.05


def tex_shade(png, tuv, UV, pid, names, where, uvs=()):
    from PIL import Image
    from skimage.color import rgb2lab
    im = np.asarray(Image.open(png).convert("RGB")); H, W = im.shape[:2]
    c = rgb2lab(im[np.clip(((1 - tuv[:, 1]) * H).astype(int), 0, H - 1), np.clip((tuv[:, 0] * W).astype(int), 0, W - 1)][None] / 255.0)[0]
    ink = printed(uvs, tuv)
    tor = np.array(["torso" in n for n in names])[pid] & ~ink; med = np.median(c[tor], 0); d = np.zeros(len(c))
    for k in np.unique(pid):
        i = np.nonzero((pid == k) & ~ink)[0]
        if not len(i):
            continue
        d[i] = [np.linalg.norm(c[i[j]].mean(0) - med) for j in cKDTree(UV[i]).query_ball_point(UV[i], 0.01)]
    return round(float(np.percentile(d[~ink], 95)), 1), where(int(np.argmax(d))) + f" {d.max():.0f}"


def tex_stain(png, tuv, UV, F, pid, where, uvs=()):
    from PIL import Image
    from skimage.color import rgb2lab, deltaE_ciede2000
    im = np.asarray(Image.open(png).convert("RGB")); H, W = im.shape[:2]; T = UV[F]; a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; ar = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]); r = np.random.default_rng(0)
    m = max(int(ar.sum() / 2 / 0.0015 ** 2), 1); f = r.choice(len(F), m, p=ar / ar.sum()); w = r.dirichlet([1, 1, 1], m)[..., None]; p, t = (T[f] * w).sum(1), (tuv[F[f]] * w).sum(1)
    plain = ~printed(uvs, t)
    f, p, t = f[plain], p[plain], t[plain]
    c = rgb2lab(im[np.clip(((1 - t[:, 1]) * H).astype(int), 0, H - 1), np.clip((t[:, 0] * W).astype(int), 0, W - 1)][None] / 255.0)[0]
    _, i0, inv = np.unique(np.c_[pid[F[f, 0]], np.floor(p / 0.005).astype(int)], axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); cnt = np.bincount(inv)
    C = np.stack([np.bincount(inv, c[:, k]) for k in range(3)], 1) / cnt[:, None]; d = np.where(cnt >= 4, deltaE_ciede2000(C, np.median(c, 0)[None]), 0); k = int(np.argmax(d))
    return round(100 * float((d > 4).sum() / max((cnt >= 4).sum(), 1)), 1), where(int(F[f[i0[k]], 0])) + f" {d[k]:.0f}"


def point_angle(neck):
    """the angle of a V neckline's point, deg: the straight V of the chart's width and depth, and on each side the slope there of a curve that bows
    out by bow_cm at its middle (the knit m7779210's photo: straight 55, with the bow 96, read off the photo about 90). Where the photo's own angle was read
    (point_deg, product_build.neck_point), that: the pattern is cut from the bow, and a gate that computes from it too agrees with any misreading (code review, 2026-12-13)"""
    if neck.get("point_deg"):
        return float(neck["point_deg"])
    w, d = neck["width_cm"] / 2, neck["front_depth_cm"]; return 2 * float(np.degrees(np.arctan2(w, d) + np.arctan(4 * neck.get("bow_cm", 0.0) / np.hypot(w, d))))


def turned_up(V, UV, pid, names):
    """(share in %, panel, point) of the worst hem or cuff that lies folded back on the garment, by 1 to 10 cm: the cloth D from its edge is farther out than the edge itself, seen from
    the cloth 8 cm further in than the fold could reach. (A sleeve that droops over its cuff is none: there the fold is further in than the edge.) How a garment was
    put on, not a fold of the cloth: a palm pushed half the knit's right cuff inside out, and every other check passed (2026-12-13). Until the outside review of that day
    only the last 1.5 cm were looked at, and a hem folded up by 3 cm passed"""
    worst = (0.0, "", None)
    for p, n in enumerate(names):
        k = np.nonzero(pid == p)[0]; slv = "sleeve" in n; d = np.abs(UV[k, 0]) if slv else UV[k, 1]; e = k[d < 1e-3]
        if not len(e) or not (slv or "torso" in n):
            continue
        g = np.array([np.sign(UV[k, 0].mean()), 0.0]) if slv else np.array([0.0, 1.0]); T = cKDTree(UV[k]); at = lambda c: V[k[T.query(UV[e] + c * g)[1]]]; x = at(0.0); out = np.full(len(e), -1.0)
        for c in np.arange(0.01, 0.101, 0.005):
            far = at(2 * c + 0.08); out = np.maximum(out, (np.linalg.norm(at(c) - far, axis=1) - np.linalg.norm(x - far, axis=1)) / c)
        share = 100 * float((out > 0.4).mean())
        if share > worst[0]:
            worst = (share, n, int(e[np.argmax(out)]))
    return worst


def notches(T, UV, inv, pid, names, neck, where):
    """the check "notch" of boundary_turns' T: it needs the flat pattern alone, so it can be asked before the cloth is computed (before)"""
    ti_ = T[:, 0].astype(int); two = np.bincount(inv)[ti_] > 1
    # not a fault: the under-arm seam's end at a sleeve hem. A sleeve narrows to the cuff and its hem is cut square
    # to the over-arm line (the flat-lay photo shows both), so the two under-arm corners add to more than 180
    # (m6238769: 107 + 107). The garment has that corner; only the cloth's own turn there is judged (spike).
    cuff = np.array([all("sleeve" in names[pid[i]] for i in np.nonzero(inv == v)[0]) for v in ti_], bool)
    own = np.full(len(T), 180.0)                   # the angle the product itself has there
    if neck and neck.get("shape", "").startswith("V"):
        for t_, v in enumerate(ti_):
            i = np.nonzero(inv == v)[0]; ps = {names[pid[k]] for k in i}; mid_ = UV[[k for k in range(len(UV)) if names[pid[k]] in ps], 1].mean()
            if len(ps) == 2 and all("torso" in p for p in ps) and UV[i, 1].min() > mid_:
                own[t_] = point_angle(neck) if all("ftorso" in p for p in ps) else T[t_, 2] if any("ftorso" in p for p in ps) else 180.0
    nt = T[two & ~cuff & (np.abs(T[:, 2] - own) > 12)]
    return len(nt), (where(int(nt[np.argmax(np.abs(nt[:, 2] - 180)), 0])) + f" {nt[np.argmax(np.abs(nt[:, 2] - 180)), 2]:.0f} deg in the pattern") if len(nt) else ""


def before(G, chart, fabric, tab):
    """the checks that need no computed cloth, of the panels as they go to the GPU (box_mesh.npz): {check: (value, where)}, with the same limits, so that
    a wrong pattern is found in seconds and not after the cloth has been computed of it (user, 2026-12-14)"""
    UV, pid, sew, V = G["UV"], G["pid"], G["sew"], G["V"]; names = [str(x) for x in G["names"]]; inv = weld_pairs(len(UV), sew, V, pid=pid); P = np.zeros((inv.max() + 1, 3)); np.add.at(P, inv, V); P /= np.bincount(inv)[:, None]
    first = np.zeros(len(P), int); first[inv[::-1]] = np.arange(len(UV))[::-1]; where = lambda w: f"{names[pid[first[w]]]} ({100 * UV[first[w], 0]:.1f}, {100 * UV[first[w], 1]:.1f}) cm"
    T = boundary_turns(P, G["F"], UV, inv); real = measured({"name": fabric, **tab.get(fabric, {})}, tab)
    return {"size": size_off(UV, pid, sew, names, chart), "notch": notches(T, UV, inv, pid, names, chart.get("neck"), where) if len(T) else (1, "no open edge: not a garment"), "fabric": (0 if real else 1, fabric if real else f"{fabric}: not in the measured table")}


def run(name, draped, bodyf, texuv=None, neck=None):
    D = np.load(draped); V, F = D["V"], D["F"]; G = np.load(os.path.join(os.path.dirname(draped), "box_mesh.npz"))
    UV, pid, sew = G["UV"], G["pid"], G["sew"]
    # panel names: the box mesh's own if it carries them (the pattern file's panel order changes between builds)
    names = [str(x) for x in G["names"]] if "names" in G.files else list(json.load(open(os.path.join(HERE, name + ".json"), encoding="utf-8"))["panels"])
    inv = weld_pairs(len(V), sew, V, pid=pid); n = inv.max() + 1
    P = np.zeros((n, 3)); np.add.at(P, inv, V); P /= np.bincount(inv)[:, None]
    Fw = inv[F]; Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    first = np.zeros(n, int); first[inv[::-1]] = np.arange(len(V))[::-1]
    where = lambda w: f"({P[w, 0]:+.2f}, {P[w, 1]:+.2f}, {P[w, 2]:.2f}) {names[pid[first[w]]]}"
    R = {}
    shrink = G["shrink"] if "shrink" in G.files else np.zeros(len(V))
    # along the threads only: a soft cloth's diagonals do change length, that is its shear
    slv = np.array(["sleeve" in x for x in names])[pid[F[:, 0]]]; rest = rest_uv(UV[F], slv, shrink[F]); ta, tb, tc = rest[:, 0], rest[:, 1], rest[:, 2]; M2 = np.stack([tb - ta, tc - ta], 2); okt = np.abs(np.linalg.det(M2)) > 1e-12
    J2 = np.zeros((len(F), 3, 2)); J2[okt] = np.stack([V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]], 2)[okt] @ np.linalg.inv(M2[okt])
    ln2 = np.linalg.norm(J2, axis=1); st = np.abs(ln2 - 1).max(1); st[~okt] = 0
    R["stretch"] = (round(100 * float(np.percentile(st, 99)), 1), where(inv[F[np.argmax(st), 0]]) + f" {100 * st.max():.0f} %")
    sh = np.degrees(np.arcsin(np.clip(np.abs((J2[:, :, 0] * J2[:, :, 1]).sum(1)) / np.maximum(ln2.prod(1), 1e-9), 0, 1)))[okt]
    R["shear"] = (round(float(np.percentile(sh, 90)), 1), "below the limit the cloth behaves like paper: flat facets")
    tu = turned_up(V, UV, pid, names); R["turned_up"] = (round(tu[0], 1), where(inv[tu[2]]) if tu[2] is not None else "")
    X = cloth_crossings(V, F, sew)
    R["crossing"] = (len(X), where(inv[X[0]]) if len(X) else "")
    Bd = np.load(bodyf); import trimesh
    body = trimesh.Trimesh(Bd["V"], Bd["F"], process=False); bs, bf = trimesh.sample.sample_surface_even(body, 300000, seed=0)
    gap = 100 * np.linalg.norm(V[sew[:, 0]] - V[sew[:, 1]], axis=1) if len(sew) else np.zeros(1); R["seam_open"] = (round(float(gap.max()), 2), where(inv[sew[int(np.argmax(gap)), 0]]) if len(sew) else "")
    d, j = cKDTree(bs).query(P); R["off_body"] = (round(100 * float(d.max()), 1), where(int(np.argmax(d)))); sd = ((P - bs[j]) * body.face_normals[bf[j]]).sum(1)
    cand = np.nonzero(sd < -0.002)[0]; deep = cand[d[cand] >= 0.03]; inb = np.union1d(cand[d[cand] < 0.03], deep[inside(P[deep], Bd["V"], Bd["F"])]).astype(int)      # the nearest surface's side is not enough far from it (past a finger, under an arm)
    R["in_body"] = (len(inb), where(inb[np.argmin(sd[inb])]) if len(inb) else "")
    e, deg = dihedrals(P, Fw)
    sharp = deg > 75; R["crease"] = (round(100 * sharp.mean(), 2), where(e[np.argmax(deg), 0]) + f" {deg.max():.0f} deg")
    sewn = np.zeros(n, bool); sewn[inv[np.unique(sew)]] = True; se = sewn[e[:, 0]] & sewn[e[:, 1]]
    R["seam_fold"] = (round(float(np.percentile(deg[se], 90)), 1) if se.any() else 0.0,
                      where(e[se][np.argmax(deg[se]), 0]) + f" {deg[se].max():.0f} deg" if se.any() else "")
    T = boundary_turns(P, F, UV, inv)
    bad = T[np.abs(T[:, 1] - T[:, 2]) > 45] if len(T) else T
    R["spike"] = (len(bad), where(int(bad[np.argmax(np.abs(bad[:, 1] - bad[:, 2])), 0])) if len(bad) else "")
    if len(T):
        R["notch"] = notches(T, UV, inv, pid, names, neck, where)
    if texuv:
        from PIL import Image
        png = texuv[:-len("_uv.npz")] + ".png"; ratio, area = tex_stretch(F, UV, np.load(texuv)["uv"].astype(float), pid, Image.open(png).size if os.path.exists(png) else None)
        st = ratio > 1.6; w = int(np.argmax(np.where(st, area, 0)))
        R["tex_stretch"] = (round(100 * area[st].sum() / area.sum(), 1), where(inv[F[w, 0]]) if st.any() else "")
        R["tex_shade"] = tex_shade(png, np.load(texuv)["uv"], UV, pid, names, lambda v: where(inv[v]), np.load(texuv)) if os.path.exists(png) else (999.0, "no texture picture " + png)
        if os.path.exists(png):
            R["tex_stain"] = tex_stain(png, np.load(texuv)["uv"], UV, F, pid, lambda v: where(inv[v]), np.load(texuv))
    return R


def worst(v, want):
    """of a size read at several places the one farthest from the chart"""
    return float(max(v, key=lambda x: abs(x - want)))


def size_off(UV, pid, sew, names, chart):
    """(how far, cm, the cut cloth is from the size chart at its worst place, which). Read off the mesh the cloth was computed with, so a pattern cut wrong and a mesh left
    over from another size both show. Half panels lie with the garment's middle at x = 0; shoulder and chest are where a body panel's arm hole begins and ends. Left and right are each
    held against the chart (averaged, one sleeve 6 cm too long and the other 6 too short passed), and the cuff and the neck too. The arm hole ends at the widest of its lowest
    points: where its bottom is flat the one beside the corner lies lower by a hair. 암홀 is not judged: it is no shop's size, product_build writes it off the pattern itself (code review, 2026-12-14)"""
    sizes = list((chart or {}).get("sizes", {}).values())
    if len(sizes) != 1:
        return 999.0, f"a chart with {len(sizes)} sizes: which one was cut is not known"
    X = 100 * np.asarray(UV, float); at = [np.nonzero(pid == k)[0] for k in range(len(names))]; tor = [k for k, n in enumerate(names) if "torso" in n]; slv = [k for k, n in enumerate(names) if "sleeve" in n]
    if not tor:
        return 999.0, "no body panels"
    S = np.asarray(sew, int).reshape(-1, 2); S = np.r_[S, S[:, ::-1]]; S = S[np.isin(pid[S[:, 1]], slv) & ~np.isin(pid[S[:, 0]], slv)]; low = min(X[at[k], 1].min() for k in tor); neck = chart.get("neck") or {}; want = {**sizes[0], "neck width": neck.get("width_cm"), "neck depth": neck.get("front_depth_cm")}
    side = [[k for k in tor if names[k].startswith(s)] for s in ("left", "right")]; side = [s for s in side if s] or [tor]; arm = {k: X[S[pid[S[:, 0]] == k, 0]] for k in tor}; ends = {k: (a[a[:, 1].argmax(), 0], np.abs(a[a[:, 1] < a[:, 1].min() + 1, 0]).max()) for k, a in arm.items() if len(a)}; half = lambda g: [2 * float(np.mean([g(k) for k in s])) for s in side if all(k in ends for k in s)]
    cut = {"총장": [np.ptp(X[at[k], 1]) for k in tor], "밑단단면": [2 * float(np.mean([np.abs(X[at[k]][X[at[k], 1] < X[at[k], 1].min() + 1, 0]).max() for k in s])) for s in side], "어깨너비": half(lambda k: abs(ends[k][0])), "가슴단면": half(lambda k: ends[k][1]), "소매길이": [np.ptp(X[at[k], 0]) for k in slv], "소매통단면": [], "소매폭": [np.ptp(X[at[k], 1]) for k in slv],
           "neck width": [2 * abs(X[at[k]][X[at[k], 1].argmax(), 0]) for k in tor], "neck depth": [X[at[k], 1].max() - m.max() for k in tor if "ftorso" in names[k] and len(m := X[at[k]][np.abs(X[at[k], 0]) < 0.3, 1])]}
    for k in slv:      # the sleeve's other end than the arm hole's
        x = X[at[k]]; a = X[S[pid[S[:, 1]] == k, 1], 0]; far = x[:, 0].max() if not len(a) or x[:, 0].max() - a.mean() > a.mean() - x[:, 0].min() else x[:, 0].min(); cut["소매통단면"].append(np.ptp(x[np.abs(x[:, 0] - far) < 0.3, 1]))
    cut = {k: worst(v, want[k]) for k, v in cut.items() if len(v) and want.get(k) is not None}; far = {k: abs(v - want[k]) for k, v in cut.items()}
    if not far:
        return 999.0, "the chart has none of the sizes"
    k = max(far, key=far.get); return round(float(far[k]), 1), f"{k}: {cut[k]:.1f} cut, {want[k]} on the chart"


def measured(used, tab):
    """is every value of the fabric the garment was made of the published table's, under that name?"""
    return bool(used) and {k: v for k, v in used.items() if k != "name"} == tab.get(used.get("name"))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; jf = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    ch = sys.argv[sys.argv.index("--chart") + 1] if "--chart" in sys.argv else os.path.join(os.path.dirname(HERE), "products", a[0], "chart.json"); a = [x for x in a if x not in (jf, ch)]
    chart = json.load(open(ch, encoding="utf-8")) if os.path.exists(ch) else {}; R = run(*a[:4], neck=chart.get("neck")); fail = []; G = np.load(os.path.join(os.path.dirname(a[1]), "box_mesh.npz"))
    R["size"] = size_off(G["UV"], G["pid"], G["sew"], [str(x) for x in G["names"]] if "names" in G.files else [], chart)
    fu = os.path.join(os.path.dirname(a[1]), "fabric_used.json"); tab = json.load(open(os.path.join(HERE, "fabrics.json"), encoding="utf-8")); used = json.load(open(fu))["fabric"] if os.path.exists(fu) else {}
    real = measured(used, tab)
    R["fabric"] = (0 if real else 1, used.get("name", "unknown") + ("" if real else ": not a measured fabric's values (forced)"))
    sys.path.append(os.path.join(HERE, "gpu")); from garment_steps import stamp          # the body looked at must be the one it was worn on (outside review, 2026-12-12: any body was taken)
    same = os.path.exists(fu) and json.load(open(fu)).get("body_stamp") == stamp(np.load(a[2])["V"]); R["body"] = (0 if same else 1, "" if same else "not the body this garment was worn on")
    for k, (v, w) in R.items():
        lo = k in AT_LEAST; lim = AT_LEAST[k] if lo else LIMITS[k]; ok = v >= lim if lo else v <= lim; fail += [] if ok or k in LOOK else [k]
        print(f"  {'look' if k in LOOK else 'ok  ' if ok else 'FAIL'} {k:11s} {v:>7} ({'at least' if lo else 'limit'} {lim})  {w}")
    print("GATE", "PASS" if not fail else "FAIL: " + ", ".join(fail))
    if jf:
        json.dump({"pass": not fail, "checks": {k: {"value": v, "limit": AT_LEAST.get(k, LIMITS.get(k)), "where": w} for k, (v, w) in R.items()}},
                  open(jf, "w", encoding="utf-8"), indent=1)
    sys.exit(1 if fail else 0)
