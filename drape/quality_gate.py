"""Quality gate for a draped garment: the defects a person sees turning the 3D model, counted, BEFORE anyone is shown it.
Started 2026-12-12 after the user found six defects by eye that no test looked for (spike at a sleeve hem, groove in
the back, sharp shoulder seam ridge, cloth through cloth, smeared texture). Every new kind of defect a person finds
gets a check here first, then the fix.

Usage: python drape/quality_gate.py <name> <draped.npz> <body fitted.npz> [tex_uv.npz] [--json out.json]
  reads drape/<name>.json (panel names) and box_mesh.npz beside draped.npz (pid, UV in metres, sew)
Checks (limits are ours, set where the two reference garments looked wrong / right; tighten, never loosen):
  stretch    99th percentile of |edge length / its length in the pattern - 1|, %: the size is the product's   limit 10 %
  crossing   cloth edges passing through cloth they are not joined to                      limit 0
  in_body    cloth points under the body's surface (over 2 mm)                              limit 0
  crease     welded-surface edges bent over 75 deg, % of all (a soft fabric at this mesh does not fold that sharp)  limit 0.5 %
  seam_fold  90th percentile bend across sewn edges, deg (a seam is not a hinge)           limit 40
  spike      open-edge points (hem, cuff, neck) whose edge turns over 45 deg more than in the flat pattern   limit 0
  notch      open-edge points where two panels meet (centre of a neckline, a seam's end at a hem) whose edge, in the
             flat pattern, turns more than 12 deg: a V or a point cut into the pattern itself                   limit 0
             (the under-arm seam's end at a sleeve hem is left out: that corner is the garment's own)
  tex_stretch  % of cloth area whose photo texture is stretched over 1.6x one way against the other         limit 3 %
Exit 1 if any check fails. Prints one line a check and where the worst spot is (x, y, z in metres; panel)."""
import sys, os, json
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS = {"stretch": 10.0, "crossing": 0, "in_body": 0, "crease": 0.5, "seam_fold": 40.0, "spike": 0, "notch": 0, "tex_stretch": 3.0}


def weld_pairs(n, sew, V=None, dist=0.006):
    """sewn pairs -> one point: inv[i] = welded index. With V: sewn groups whose middles lie within `dist` join too
    (where three or four panels meet, and seam ends whose last points were not paired: left apart they read as a
    slit, an open edge doubling back on itself)"""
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
        for i, j in cKDTree(C).query_pairs(dist):
            ra, rb = root(g[i]), root(g[j])
            if ra != rb:
                par[rb] = ra
        r = np.array([root(i) for i in range(n)])
    _, inv = np.unique(r, return_inverse=True)
    return inv


def crossings(V, Fw):
    """edges of the welded mesh that pass through a triangle sharing no point with them. Returns edge array (k, 2)."""
    E = np.unique(np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1), axis=0)
    C = V[Fw].mean(1); rad = np.linalg.norm(V[Fw] - C[:, None], axis=2).max(1)
    kd = cKDTree(C); mid = (V[E[:, 0]] + V[E[:, 1]]) / 2; half = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1) / 2
    cand = kd.query_ball_point(mid, half.max() + rad.max())
    ei = np.repeat(np.arange(len(E)), [len(c) for c in cand]); ti = np.concatenate([np.asarray(c, int) for c in cand])
    share = (Fw[ti][:, :, None] == E[ei][:, None, :]).any((1, 2)); ei, ti = ei[~share], ti[~share]
    o = V[E[ei, 0]]; d = V[E[ei, 1]] - o; p0, p1, p2 = (V[Fw[ti, k]] for k in range(3))
    e1, e2 = p1 - p0, p2 - p0; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-14
    f = np.where(ok, 1 / np.where(ok, det, 1), 0); s = o - p0; u = f * (s * h).sum(1); q = np.cross(s, e1)
    v = f * (d * q).sum(1); t = f * (e2 * q).sum(1)
    hit = ok & (u > 0) & (v > 0) & (u + v < 1) & (t > 0) & (t < 1)
    return E[np.unique(ei[hit])]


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


def tex_stretch(F, UV, tuv, pid):
    """per triangle: the photo texture's stretch one way against the other (singular values of d(tex)/d(pattern),
    ratio >= 1), with the texture's own aspect taken out by each panel's median"""
    a, b, c = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]; A, B, C = tuv[F[:, 0]], tuv[F[:, 1]], tuv[F[:, 2]]
    M = np.stack([b - a, c - a], 2); T = np.stack([B - A, C - A], 2)
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]; ok = np.abs(det) > 1e-14
    Mi = np.zeros_like(M); Mi[ok, 0, 0] = M[ok, 1, 1] / det[ok]; Mi[ok, 1, 1] = M[ok, 0, 0] / det[ok]
    Mi[ok, 0, 1] = -M[ok, 0, 1] / det[ok]; Mi[ok, 1, 0] = -M[ok, 1, 0] / det[ok]
    J = T @ Mi; sv = np.linalg.svd(J, compute_uv=False); area = np.abs(det) / 2
    ratio = np.ones(len(F)); fp = pid[F[:, 0]]
    for k in np.unique(fp):
        m = (fp == k) & ok & (sv[:, 1] > 0)
        if m.any():
            r = sv[m, 0] / sv[m, 1]; ratio[m] = r / np.median(r)        # the photo's own px aspect (4-photo strip)
    return ratio, area


def run(name, draped, bodyf, texuv=None):
    D = np.load(draped); V, F = D["V"], D["F"]; G = np.load(os.path.join(os.path.dirname(draped), "box_mesh.npz"))
    UV, pid, sew = G["UV"], G["pid"], G["sew"]
    # panel names: the box mesh's own if it carries them (the pattern file's panel order changes between builds)
    names = [str(x) for x in G["names"]] if "names" in G.files else list(json.load(open(os.path.join(HERE, name + ".json"), encoding="utf-8"))["panels"])
    inv = weld_pairs(len(V), sew, V); n = inv.max() + 1
    P = np.zeros((n, 3)); np.add.at(P, inv, V); P /= np.bincount(inv)[:, None]
    Fw = inv[F]; Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    first = np.zeros(n, int); first[inv[::-1]] = np.arange(len(V))[::-1]
    where = lambda w: f"({P[w, 0]:+.2f}, {P[w, 1]:+.2f}, {P[w, 2]:.2f}) {names[pid[first[w]]]}"
    R = {}
    shrink = G["shrink"] if "shrink" in G.files else np.zeros(len(V))
    ee = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); rest = np.linalg.norm(UV[ee[:, 0]] - UV[ee[:, 1]], axis=1) * (1 - shrink[ee].mean(1))
    st = np.abs(np.linalg.norm(V[ee[:, 0]] - V[ee[:, 1]], axis=1) / np.maximum(rest, 1e-9) - 1)
    R["stretch"] = (round(100 * float(np.percentile(st, 99)), 1), where(inv[ee[np.argmax(st), 0]]) + f" {100 * st.max():.0f} %")
    X = crossings(P, Fw)
    R["crossing"] = (len(X), where(X[0, 0]) if len(X) else "")
    Bd = np.load(bodyf); import trimesh
    body = trimesh.Trimesh(Bd["V"], Bd["F"], process=False); bs, bf = trimesh.sample.sample_surface_even(body, 300000, seed=0)
    d, j = cKDTree(bs).query(P); sd = ((P - bs[j]) * body.face_normals[bf[j]]).sum(1)
    inb = np.nonzero((sd < -0.002) & (d < 0.03))[0]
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
        ti_ = T[:, 0].astype(int); two = np.bincount(inv, minlength=n)[ti_] > 1
        # not a fault: the under-arm seam's end at a sleeve hem. A sleeve narrows to the cuff and its hem is cut square
        # to the over-arm line (the flat-lay photo shows both), so the two under-arm corners add to more than 180
        # (m6238769: 107 + 107). The garment has that corner; only the cloth's own turn there is judged (spike).
        cuff = np.array([all("sleeve" in names[pid[i]] for i in np.nonzero(inv == v)[0]) for v in ti_], bool)
        nt = T[two & ~cuff & (np.abs(T[:, 2] - 180) > 12)]
        R["notch"] = (len(nt), (where(int(nt[np.argmax(np.abs(nt[:, 2] - 180)), 0])) + f" {nt[np.argmax(np.abs(nt[:, 2] - 180)), 2]:.0f} deg in the pattern") if len(nt) else "")
    if texuv:
        ratio, area = tex_stretch(F, UV, np.load(texuv)["uv"].astype(float), pid)
        st = ratio > 1.6; w = int(np.argmax(np.where(st, area, 0)))
        R["tex_stretch"] = (round(100 * area[st].sum() / area.sum(), 1), where(inv[F[w, 0]]) if st.any() else "")
    return R


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; jf = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if jf:
        a.remove(jf)
    R = run(*a[:4]); fail = []
    for k, (v, w) in R.items():
        ok = v <= LIMITS[k]; fail += [] if ok else [k]
        print(f"  {'ok  ' if ok else 'FAIL'} {k:11s} {v:>7} (limit {LIMITS[k]})  {w}")
    print("GATE", "PASS" if not fail else "FAIL: " + ", ".join(fail))
    if jf:
        json.dump({"pass": not fail, "checks": {k: {"value": v, "limit": LIMITS[k], "where": w} for k, (v, w) in R.items()}},
                  open(jf, "w", encoding="utf-8"), indent=1)
    sys.exit(1 if fail else 0)
