"""One self-contained HTML page with the dressed body in 3D (three.js): drag to turn, wheel to zoom, and a switch
between the garments' own colours and an ease map (how far each cloth point stands off the body: red touching,
blue loose), the fit a flat try-on picture cannot show.
Usage: python drape/export_viewer.py <out.html> <body fitted.npz> [shoes.npz] <garment>...
  garment = <draped.npz>:<name>:<look>[:<box_mesh.npz>[:<chart.json>]]
    look = denim | r,g,b (linear 0..1) | tex=<png>;<uv.npz> (a printed tee: drape/tee_print.py)
  denim with a box_mesh (same vertex order as draped.npz) uses the product photos' wash (details.fade_map), a twill
  texture on the pattern's UV, and with the chart its sewn details (details.jeans_parts: stitches, rivets, patches,
  label) as their own small meshes, as render_cycles.py draws them.
Coordinates: ours are z up, toes along -y; three.js is y up, so (x, y, z) -> (x, z, -y): the front faces +z."""
import sys, os, json, base64
import numpy as np
import trimesh
sys.path.insert(0, "drape")

out, body_p = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
shoes_p = rest.pop(0) if rest and not rest[0].count(":") else None


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def to3(V):
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1).astype(np.float32)


def srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def col8(c):
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def png_url(img):
    import io
    from PIL import Image
    bio = io.BytesIO(); (img if isinstance(img, Image.Image) else Image.fromarray(img)).save(bio, "PNG")
    return "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode()


def twill_tile(n=256, period=16, seed=0):
    """grey 0.78..1: 3/1 twill ridges at 45 deg (one tile = TWILL_M of cloth), with warp slub along the yarn"""
    y, x = np.mgrid[0:n, 0:n]; ph = ((x + y) % period) / period
    ridge = 0.5 + 0.5 * np.cos(2 * np.pi * ph) ** 3
    rng = np.random.default_rng(seed); slub = np.repeat(rng.normal(0, 1, (1, n)), n, 0)
    from scipy.ndimage import gaussian_filter1d
    slub = gaussian_filter1d(slub, 1.5, axis=1, mode="wrap")   # periodic: the tile repeats
    v = 0.86 + 0.08 * ridge + 0.04 * slub / (np.abs(slub).max() + 1e-6)
    return (np.clip(v, 0, 1)[..., None].repeat(3, 2) * 255).astype(np.uint8)


TWILL_M = 0.015


def tube_mesh(P, r, sides=6):
    P = np.asarray(P, float)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]; P = P[keep]   # repeated points: no tangent
    if len(P) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    a = np.where(np.abs(t[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    n1 = np.cross(t, a); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(t, n1)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = (P[:, None, :] + r * (np.cos(ang)[None, :, None] * n1[:, None] + np.sin(ang)[None, :, None] * n2[:, None])).reshape(-1, 3)
    F = []
    for i in range(len(P) - 1):
        for j in range(sides):
            a0, a1, b0, b1 = i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + j, (i + 1) * sides + (j + 1) % sides
            F += [[a0, a1, b0], [a1, b1, b0]]          # outward: (around) x (along) points away from the axis
    return V, np.array(F, int).reshape(-1, 3)


_ico = trimesh.creation.icosphere(1)


def stud_mesh(pos, n, r):
    n = np.asarray(n, float) / np.linalg.norm(n); p = _ico.vertices * r
    p = p - 0.65 * (p @ n)[:, None] * n
    return p + pos, _ico.faces




def orient(V, F, BV):
    """faces turned outward, one vote per panel (connected piece of the unsewn mesh). The patterns wind some panels
    inward (the tee's back panels, two jeans panels): welded seams then averaged opposite normals to ~0 and drew the
    neck rib, the shoulder seams and the jeans' side seams as dark lines (user, 2026-12-11)."""
    from scipy.spatial import cKDTree
    tm = trimesh.Trimesh(V, F, process=False); c = V[F].mean(1)
    _, ib = cKDTree(BV).query(c); out = (tm.face_normals * (c - BV[ib])).sum(1) > 0
    F = F.copy()
    for comp in trimesh.graph.connected_components(tm.face_adjacency, nodes=np.arange(len(F))):
        if out[comp].mean() < 0.5:
            F[comp] = F[comp][:, ::-1]
    return F


def weld(V, F, sew, dist=0.012):
    """as render_cycles.py draws a garment: sewn points (the sew pairs, and any sewn points within 1.2 cm of each
    other) become one point. Here they keep their own UVs (the print stays on its panel): each group gets the mean
    position, and normals are those of the welded surface, so seams are closed and shaded smooth across."""
    par = np.arange(len(V))
    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in np.asarray(sew, int).reshape(-1, 2):          # the sew pairs: small groups (a seam point, its partner)
        ra, rb = root(a), root(b)
        if ra != rb:
            par[rb] = ra
    rep_ = np.array([root(i) for i in range(len(V))])
    # then groups whose middles are within dist join, as Blender's remove_doubles does: each group joins the nearest
    # group kept before it, and kept groups do not move or chain. A transitive union of all sewn points within dist
    # chained whole seams (points 0.7 cm apart) into one point: jeans seams pulled up to 54 cm (review, 2026-12-11).
    sv = np.unique(np.asarray(sew, int).ravel())
    if len(sv):
        from scipy.spatial import cKDTree
        g, gi = np.unique(rep_[sv], return_inverse=True)
        C = np.zeros((len(g), 3)); np.add.at(C, gi, V[sv]); C /= np.bincount(gi)[:, None]
        tree = cKDTree(C); to = np.arange(len(g)); kept = np.zeros(len(g), bool)
        for k in range(len(g)):
            near = [j for j in tree.query_ball_point(C[k], dist) if kept[j]]
            if near:
                to[k] = min(near, key=lambda j: np.linalg.norm(C[j] - C[k]))
            else:
                kept[k] = True
        rep_[sv] = g[to[gi]]
    u, inv = np.unique(rep_, return_inverse=True)
    P = np.zeros((len(u), 3)); np.add.at(P, inv, V); P /= np.bincount(inv)[:, None]
    Fw = inv[F]; ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    # No display smoothing by default: one (bounded Laplacian, open edges held) crumpled the neck rib strip into dark
    # wedges the simulation does not have (user, 2026-12-11). SMOOTH=1 does a Loop subdivision instead (loop_subdivide).
    Fo = Fw[ok]; N = np.array(trimesh.Trimesh(P, Fo, process=False).vertex_normals)[inv]
    zero = np.linalg.norm(N, axis=1) < 1e-6                 # a point left with no face after welding: its own normal
    N[zero] = trimesh.Trimesh(V, F, process=False).vertex_normals[zero]
    weld.inv = inv                                          # for loop_subdivide
    return P[inv], N, int(len(V) - len(u))


def loop_subdivide(V, F, inv, attrs):
    """one Loop subdivision for display (SMOOTH=1): the cloth's 2-3 cm triangles show as hard creases in folds.
    Positions come from Loop's rule on the welded surface (inv: each point's welded point), so seams stay closed and
    are rounded like the rest; each panel keeps its own points, and attrs (uv, colour) are halved along edges.
    Open edges (hem, cuffs, neck) follow the boundary rule and keep their line; their corners sharper than 150 degrees
    (the V's tip: rounded off 2.4 cm) do not move."""
    nW = inv.max() + 1; Fw = inv[F]; ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    Pw = np.zeros((nW, 3)); np.add.at(Pw, inv, V); Pw /= np.bincount(inv, minlength=nW)[:, None]
    Fw = Fw[ok]
    from collections import defaultdict
    opp = defaultdict(list)                                  # welded edge -> the opposite corners of its faces
    for f in Fw:
        for i in range(3):
            a_, b_, c_ = f[i], f[(i + 1) % 3], f[(i + 2) % 3]; opp[(min(a_, b_), max(a_, b_))].append(c_)
    nbr = [set() for _ in range(nW)]; bnd = [[] for _ in range(nW)]
    for (a_, b_), cs in opp.items():
        nbr[a_].add(b_); nbr[b_].add(a_)
        if len(cs) == 1:
            bnd[a_].append(b_); bnd[b_].append(a_)
    even = Pw.copy()
    for i in range(nW):
        if bnd[i]:
            if len(bnd[i]) == 2:                             # a corner of an open edge (the V's tip) stays put
                e1, e2 = Pw[bnd[i][0]] - Pw[i], Pw[bnd[i][1]] - Pw[i]
                if e1 @ e2 / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-12) < np.cos(np.radians(150)):
                    even[i] = 0.75 * Pw[i] + 0.125 * (Pw[bnd[i][0]] + Pw[bnd[i][1]])
        elif nbr[i]:
            n_ = len(nbr[i]); be = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / n_) / 4) ** 2) / n_
            even[i] = (1 - n_ * be) * Pw[i] + be * Pw[list(nbr[i])].sum(0)
    def odd(a_, b_):
        cs = opp.get((min(a_, b_), max(a_, b_)), [])
        if len(cs) == 2:
            return 0.375 * (Pw[a_] + Pw[b_]) + 0.125 * (Pw[cs[0]] + Pw[cs[1]])
        return 0.5 * (Pw[a_] + Pw[b_])
    # the panel-level mesh, split 1 -> 4, new points on its own edges
    Vn = [even[inv]]; An = [[x] for x in attrs]; invn = [inv]; mid = {}; F2 = []; k = len(V)
    for f in F:
        m_ = []
        for i in range(3):
            a_, b_ = int(f[i]), int(f[(i + 1) % 3]); key = (min(a_, b_), max(a_, b_))
            if key not in mid:
                wa, wb = inv[a_], inv[b_]
                mid[key] = k; k += 1
                Vn.append(odd(wa, wb)[None] if wa != wb else Pw[wa][None])
                for j, x in enumerate(attrs):
                    An[j].append(((x[a_] + x[b_]) / 2)[None])
                invn.append(np.array([-1]))
            m_.append(mid[key])
        a_, b_, c_ = (int(x) for x in f); ab, bc, ca = m_
        F2 += [[a_, ab, ca], [ab, b_, bc], [ca, bc, c_], [ab, bc, ca]]
    V2 = np.vstack(Vn); F2 = np.array(F2)
    # welded identity of the new points (same welded edge -> same point), for the normals
    keyw = {}; inv2 = np.concatenate(invn).copy(); nxt = nW
    for (a_, b_), i_ in mid.items():
        wk = (min(inv[a_], inv[b_]), max(inv[a_], inv[b_]))
        if wk[0] == wk[1]:
            inv2[i_] = wk[0]; continue
        if wk not in keyw:
            keyw[wk] = nxt; nxt += 1
        inv2[i_] = keyw[wk]
    P2 = np.zeros((nxt, 3)); np.add.at(P2, inv2, V2); P2 /= np.maximum(np.bincount(inv2, minlength=nxt), 1)[:, None]
    Fw2 = inv2[F2]; ok2 = (Fw2[:, 0] != Fw2[:, 1]) & (Fw2[:, 1] != Fw2[:, 2]) & (Fw2[:, 0] != Fw2[:, 2])
    N2 = np.array(trimesh.Trimesh(P2, Fw2[ok2], process=False).vertex_normals)[inv2]
    zero = np.linalg.norm(N2, axis=1) < 1e-6                 # no face left after welding: its own normal (as weld)
    if zero.any():
        N2[zero] = trimesh.Trimesh(V2, F2, process=False).vertex_normals[zero]
    return V2, F2, N2, [np.vstack(x) for x in An]


def merge(items):
    Vs, Fs, Cs, k = [], [], [], 0
    for V, F, c in items:
        Vs.append(V); Fs.append(F + k); Cs.append(np.tile(c, (len(V), 1))); k += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


B = np.load(body_p); body = trimesh.Trimesh(B["V"], B["F"], process=False)
meshes = [dict(name="몸", V=to3(B["V"]), F=B["F"].astype(np.uint32),
               col=col8(np.tile(srgb(np.array([0.62, 0.45, 0.38])), (len(B["V"]), 1))), ease=None)]
TWILL = png_url(twill_tile())

def relax_seams(V, F, UV, sew, inv, band=0.04, its=40):
    """the sim joins panels with sewing springs only: nothing resists bending ACROSS a seam, so seams hinge into sharp
    creases (armhole and sleeve seams 2-4x sharper than the cloth beside them; user, 2026-12-12: 'the side looks caved
    in', back folds). Real seams are smooth across (the allowance stiffens them). Taubin-smooth the welded surface in a
    band of `band` (on the pattern) round each sewn edge, fading to nothing at its edge; open edges (neck, hem, cuffs)
    stay put. V: welded positions per original point, inv: original -> welded point. Returns new V (per original)."""
    from scipy.spatial import cKDTree
    n = inv.max() + 1; P = np.zeros((n, 3)); np.add.at(P, inv, V); P /= np.bincount(inv)[:, None]
    Fw = inv[F]; Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    # weight: 1 on the seam, 0 at `band` from it, by distance on each panel's pattern (panels: pieces of the unwelded mesh)
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    E0 = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, comp = cg.connected_components(sp.coo_matrix((np.ones(len(E0)), (E0[:, 0], E0[:, 1])), shape=(len(V), len(V))), directed=False)
    sv = np.unique(np.asarray(sew, int).ravel()); w0 = np.zeros(len(V))
    for c in np.unique(comp[sv]):
        m = np.nonzero(comp == c)[0]; s_ = np.intersect1d(sv, m)
        d = cKDTree(UV[s_]).query(UV[m])[0]; w0[m] = np.clip(1 - d / band, 0, 1)
    w = np.zeros(n); np.maximum.at(w, inv, w0)
    E = np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]); Es = np.sort(E, 1)
    u_, cnt = np.unique(Es, axis=0, return_counts=True)
    w[np.unique(u_[cnt == 1].ravel())] = 0                          # open edges of the welded garment hold
    A = sp.coo_matrix((np.ones(2 * len(u_)), (np.r_[u_[:, 0], u_[:, 1]], np.r_[u_[:, 1], u_[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    P0 = P.copy(); d0 = body_dist(P0)
    for _ in range(its):
        for lam in (0.5, -0.53):
            P = P + (w * lam)[:, None] * (A @ P / deg[:, None] - P)
    bad = body_dist(P) < np.minimum(d0, 0.004)                     # never into the body (cloth stands 3 mm off)
    P[bad] = P0[bad]
    relax_seams.moved = float(np.linalg.norm(P - P0, axis=1).max())
    return P[inv]


# distance to the body surface: nearest of dense points sampled on its faces (about 3 mm apart; no rtree needed)
from scipy.spatial import cKDTree
_bs, _ = trimesh.sample.sample_surface_even(body, 400000, seed=0)
_bt = cKDTree(np.vstack([_bs, B["V"]]))


def body_dist(V):
    return _bt.query(V)[0]


# ease: distance from each cloth point to the body surface, in cm, mapped red (0) - yellow (1) - green (2.5) - blue (6+)
STOPS = np.array([[0.0, .85, .10, .10], [1.0, .95, .80, .15], [2.5, .30, .75, .35], [6.0, .20, .40, .90], [12.0, .15, .20, .55]])


def ease_col(d_cm):
    return np.stack([np.interp(d_cm, STOPS[:, 0], STOPS[:, k]) for k in (1, 2, 3)], 1)


# denim ramp: linear colours read off the product photo's pixel percentiles (p3 / p50 / p75 / p97), by fade 0..1
DEN = np.array([[0.00, .007, .025, .048], [0.35, .021, .053, .105], [0.70, .065, .114, .175], [1.00, .198, .266, .328]])
for g in rest:
    parts = g.split(":"); path, name, look = parts[0], parts[1], parts[2]
    D = np.load(path); V, F = D["V"], D["F"]; tex = uv = None; extra_parts = []
    Nw = None
    if "sew" in D.files and len(D["sew"]):
        F = orient(V, F, B["V"])
        V, Nw, nw = weld(V, F, D["sew"]); print(f"{name}: {nw} sewn points merged", flush=True)
        if os.environ.get("SEAM_RELAX", "1") == "1" and "UV" in D.files:
            V = relax_seams(V, F, D["UV"], D["sew"], weld.inv)
            u_, i_ = np.unique(weld.inv, return_index=True)
            Nw = np.array(trimesh.Trimesh(V[i_], weld.inv[F], process=False).vertex_normals)[weld.inv]
            print(f"{name}: seams smoothed across (moved at most {relax_seams.moved * 100:.1f} cm)", flush=True)
            if os.environ.get("SEAM_DUMP"):                            # the smoothed garment, for measuring
                np.savez(os.environ["SEAM_DUMP"], V=V, F=D["F"], UV=D["UV"], sew=D["sew"])
    if look == "denim":
        fade = np.full(len(V), 0.35)
        if len(parts) > 3:
            import details
            M = dict(np.load(parts[3])); fade = np.clip(details.fade_map(M), 0, 1)
            if len(parts) > 4:
                spec = json.load(open(parts[4], encoding="utf-8")).get("details", {}).get("jeans")
                if spec:
                    st, pa, su = details.jeans_parts(M, V, B["V"], spec)
                    den_p = srgb(np.array([np.interp(0.15 + 0.7 * 0.12, DEN[:, 0], DEN[:, k]) for k in (1, 2, 3)]))
                    c3 = lambda rgb: srgb(np.array(rgb, float)[:3])
                    items = [tube_mesh(P, r) + (c3(rgb),) for P, r, rgb in st if len(P) > 1]
                    tri = lambda Fp: np.asarray(Fp) if np.asarray(Fp).shape[1] == 3 else np.vstack([np.asarray(Fp)[:, [0, 1, 2]], np.asarray(Fp)[:, [0, 2, 3]]])
                    items += [(Pp, tri(Fp), den_p if rgb is None else c3(rgb)) for Pp, Fp, rgb in pa]
                    items += [stud_mesh(pos, n, r) + (c3(rgb),) for pos, n, r, rgb in su]
                    items = [it for it in items if len(it[0])]
                    if not items:
                        print(f"{name}: no details", flush=True)
                    else:
                      Vd_, Fd_, Cd_ = merge(items)
                      extra_parts.append(dict(name=name + " 디테일", V=to3(Vd_), F=Fd_.astype(np.uint32), col=col8(Cd_), ease=None, look_only=True, parent=name))
                    print(f"{name}: {len(st)} stitch lines, {len(pa)} patches, {len(su)} studs", flush=True)
        lin = np.stack([np.interp(0.15 + 0.7 * fade, DEN[:, 0], DEN[:, k]) for k in (1, 2, 3)], 1)
        col = srgb(lin) / 0.9                   # the twill texture averages ~0.9
        tex, uv = TWILL, (D["UV"] / TWILL_M).astype(np.float32)
    elif look.startswith("tex="):
        png_, uvf_ = look[4:].split(";")
        from PIL import Image
        tex, uv = png_url(Image.open(png_).convert("RGB")), np.load(uvf_)["uv"].astype(np.float32)
        col = np.ones((len(V), 3))
    else:
        col = np.tile(srgb(np.array([float(x) for x in look.split(",")])), (len(V), 1))
    if os.environ.get("SMOOTH", "0") == "1" and Nw is not None:
        attrs = [col] + ([uv.astype(float)] if uv is not None else [])
        V, F, Nw, at_ = loop_subdivide(V, F, weld.inv, attrs)
        col = at_[0]; uv = at_[1].astype(np.float32) if uv is not None else None
        print(f"{name}: Loop subdivision for display: {len(F)} faces", flush=True)
    d_cm = body_dist(V) * 100
    print(f"{name}: {len(V)} points, ease to the body: median {np.median(d_cm):.1f} cm, "
          f"{(d_cm < 0.6).mean() * 100:.0f}% touching (<0.6 cm)", flush=True)
    meshes.append(dict(name=name, V=to3(V), F=F.astype(np.uint32), col=col8(col), ease=col8(ease_col(d_cm)),
                       tex=tex, uv=uv, rep=tex is TWILL, N=None if Nw is None else to3(Nw)))
    meshes += extra_parts
if shoes_p:
    S = np.load(shoes_p); part = S["part"]
    pal = {0: [.022, .009, .005], 1: [.025, .018, .014], 2: [.03, .014, .008], 3: [.02, .015, .012]}
    c = np.array([srgb(np.array(pal.get(int(p), pal[0]))) for p in part])
    meshes.append(dict(name="신발", V=to3(S["V"]), F=S["F"].astype(np.uint32), col=col8(c), ease=None))

# centre: the body's middle (in plan) on the turning axis, the lowest point (sole or foot) on the floor
bv = meshes[0]["V"]; c = np.array([(bv[:, 0].min() + bv[:, 0].max()) / 2, min(m["V"][:, 1].min() for m in meshes),
                                   (bv[:, 2].min() + bv[:, 2].max()) / 2], np.float32)
for m in meshes:
    m["V"] = m["V"] - c
data = [dict(name=m["name"], V=b64(m["V"]), F=b64(m["F"]), col=b64(m["col"]),
             ease=b64(m["ease"]) if m["ease"] is not None else None, tex=m.get("tex"),
             uv=b64(m["uv"]) if m.get("uv") is not None else None, rep=bool(m.get("rep")),
             look_only=bool(m.get("look_only")), parent=m.get("parent"), N=b64(m["N"]) if m.get("N") is not None else None) for m in meshes]
legend = "".join(f'<span style="background:rgb({int(r*255)},{int(g*255)},{int(b*255)})"></span>{int(d) if d == int(d) else d}'
                 for d, r, g, b in STOPS[:4])
html = """<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>3D 피팅</title>
<style>
html,body{margin:0;height:100%;background:#e9e9e7;font-family:system-ui,sans-serif;overflow:hidden}
#ui{position:absolute;left:14px;top:14px;background:#fffd;border-radius:8px;padding:10px 12px;font-size:14px;line-height:1.9}
#ui label{display:block;cursor:pointer} #leg{display:none;margin-top:6px;font-size:12px}
#leg span{display:inline-block;width:18px;height:10px;margin:0 3px 0 8px;vertical-align:middle}
#hint{position:absolute;right:14px;bottom:12px;font-size:12px;color:#666}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
</head><body><div id="ui"><b>표시</b><label><input type="radio" name="m" value="look" checked> 옷 색</label>
<label><input type="radio" name="m" value="ease"> 여유 (옷과 몸 사이, cm)</label><div id="leg">LEGEND</div>
<hr style="border:0;border-top:1px solid #ccc"><div id="vis"></div></div>
<div id="hint">드래그: 돌리기 · 휠: 확대 · 오른쪽 드래그: 이동</div>
<script type="module">
import * as THREE from "three"; import {OrbitControls} from "three/addons/controls/OrbitControls.js";
const DATA = DATAJSON;
const dec = (s, T) => { const b = Uint8Array.from(atob(s), c => c.charCodeAt(0)); return new T(b.buffer); };
const r = new THREE.WebGLRenderer({antialias: true}); r.setPixelRatio(devicePixelRatio); r.setSize(innerWidth, innerHeight);
r.outputColorSpace = THREE.SRGBColorSpace; document.body.appendChild(r.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xe9e9e7);
const cam = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 0.05, 50); cam.position.set(0, 0.95, 4.2);
const ctl = new OrbitControls(cam, r.domElement); ctl.target.set(0, 0.85, 0); ctl.enableDamping = true;
// a fixed view from the address, for checking close-ups: #t=x,y,z&az=deg&el=deg&d=metres (az 0 = front, 90 = wearer's left)
{ const q = new URLSearchParams(location.hash.slice(1));
  if (q.get("ui") === "0") for (const i of ["ui", "hint"]) document.getElementById(i).style.display = "none";   // sheet.html
  if (q.has("t")) { const [x, y, z] = q.get("t").split(",").map(Number); ctl.target.set(x, y, z); }
  if (q.has("d") || q.has("az") || q.has("el")) {
    const az = (+q.get("az") || 0) * Math.PI / 180, el = (+q.get("el") || 0) * Math.PI / 180, d = +q.get("d") || 4.2;
    cam.position.set(ctl.target.x + d * Math.cos(el) * Math.sin(az), ctl.target.y + d * Math.sin(el), ctl.target.z + d * Math.cos(el) * Math.cos(az)); } }
ctl.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a85, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(1.5, 3, 2.5); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.6); fill.position.set(-2, 1.5, -2.5); scene.add(fill);
const floor = new THREE.Mesh(new THREE.CircleGeometry(1.2, 64), new THREE.MeshStandardMaterial({color: 0xd6d6d3}));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.002; scene.add(floor);
const objs = [];
// colours are stored as 8-bit sRGB (as the legend shows them); three.js lights vertex colours as linear values
function lin(u8) { const f = new Float32Array(u8.length);
  for (let i = 0; i < u8.length; i++) { const c = u8[i] / 255; f[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  return f; }
let easeMode = false;
for (const d of DATA) {
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(dec(d.V, Float32Array), 3));
  g.setIndex(new THREE.BufferAttribute(dec(d.F, Uint32Array), 1));
  const look = new THREE.BufferAttribute(lin(dec(d.col, Uint8Array)), 3); g.setAttribute("color", look);
  const ease = d.ease ? new THREE.BufferAttribute(lin(dec(d.ease, Uint8Array)), 3) : null;
  if (d.N) g.setAttribute("normal", new THREE.BufferAttribute(dec(d.N, Float32Array), 3)); else g.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.9, side: THREE.DoubleSide});
  let tex = null;
  if (d.tex) {
    g.setAttribute("uv", new THREE.BufferAttribute(dec(d.uv, Float32Array), 2));
    tex = new THREE.TextureLoader().load(d.tex); tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = r.capabilities.getMaxAnisotropy();
    if (d.rep) tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    mat.map = tex;
  }
  const m = new THREE.Mesh(g, mat);
  const o = {m, look, ease, tex, name: d.name, lookOnly: d.look_only, parent: d.parent, shown: true};
  scene.add(m); objs.push(o);
  if (d.look_only) continue;
  const lb = document.createElement("label"); lb.innerHTML = `<input type="checkbox" checked> ${d.name}`;
  lb.firstChild.onchange = e => { o.shown = e.target.checked; m.visible = o.shown;
    for (const c of objs) if (c.parent === d.name) c.m.visible = o.shown && !easeMode; };
  document.getElementById("vis").appendChild(lb);
}
for (const el of document.querySelectorAll("input[name=m]")) el.onchange = () => {
  const e = document.querySelector("input[name=m]:checked").value === "ease"; easeMode = e;
  document.getElementById("leg").style.display = e ? "block" : "none";
  for (const o of objs) {
    if (o.lookOnly) { const p = objs.find(q => q.name === o.parent); o.m.visible = !e && (!p || p.shown); continue; }
    if (o.ease) { o.m.geometry.setAttribute("color", e ? o.ease : o.look); o.m.material.map = e ? null : o.tex; o.m.material.needsUpdate = true; }
    else if (o.name === "몸") { o.m.material.opacity = e ? 0.35 : 1; o.m.material.transparent = e; o.m.material.needsUpdate = true; }
  }
};
addEventListener("resize", () => { cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); r.setSize(innerWidth, innerHeight); });
(function loop() { requestAnimationFrame(loop); ctl.update(); r.render(scene, cam); })();
</script></body></html>"""
html = html.replace("DATAJSON", json.dumps(data)).replace("LEGEND", legend + " cm 이상")
open(out, "w", encoding="utf-8").write(html)
print(f"wrote {out} ({len(html) / 1e6:.1f} MB)")
