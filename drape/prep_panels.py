"""GarmentCode pattern (drape/<name>.json) -> triangle mesh of every panel, wrapped around OUR body (rest pose, metres),
with sewing pairs, ready for Blender cloth.
Placement: each panel row (one height) runs from its side seam (s=0) to its inner edge (s=1). Above the crotch it is
laid on an ellipse around the torso (side -> centre front/back); below, on a tube around its own leg (side -> inner).
Each shape clears the body by MARGIN, so the cloth starts outside the body and the springs pull it onto it.
Usage: python drape/prep_panels.py <run_dir> <name>      (MESH_OUT=<file>: write there instead of drape/<name>_mesh.npz)
"""
import sys, os, json
import numpy as np
from scipy.spatial import Delaunay
from matplotlib.path import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from prep_panels_lib import inside_triangles
HERE = os.path.dirname(os.path.abspath(__file__))
run, name = sys.argv[1], sys.argv[2]
pat = json.load(open(os.path.join(HERE, name + ".json")))
SP = float(os.environ.get("SP_CM", 1.5))   # cm between cloth vertices (finer lets smaller folds form; ~1/SP^2 points)
MARGIN = 0.02     # m


def sample_edge(V, e, n):
    a, b = V[e["endpoints"][0]], V[e["endpoints"][1]]
    t = np.linspace(0, 1, n)[:, None]
    cu = e.get("curvature")
    ab = b - a; nrm = np.array([-ab[1], ab[0]])
    if cu and cu["type"] == "quadratic":
        x = np.asarray(cu["params"][0]); c = a + ab * x[0] + nrm * x[1]
        return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b
    if cu and cu["type"] == "cubic":
        c1, c2 = [a + ab * np.asarray(x)[0] + nrm * np.asarray(x)[1] for x in cu["params"]]
        return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * b
    return a + (b - a) * t


def arclen(s):
    return float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)))


# sample counts: stitched edges share one count so their vertices pair up
P = pat["panels"]
count = {}
for pn, p in P.items():
    V = np.array(p["vertices"], float)
    for i, e in enumerate(p["edges"]):
        count[(pn, i)] = max(2, int(np.ceil(arclen(sample_edge(V, e, 50)) / SP)) + 1)
for st in pat["stitches"]:
    k = [(s["panel"], s["edge"]) for s in st]
    n = max(count[x] for x in k)
    for x in k:
        count[x] = n

# ---- body
d = np.load(os.path.join(run, "fitted.npz")); BV, BF, lab = d["V"], d["F"], d["lab"]
nonarm = ~np.isin(lab, [2, 3])
crotch_z = BV[4356, 2]
meta = pat["_meta"]["body_params"]
waist_level = meta["_waist_level"]       # cm, GarmentCode's waist height = ours (set in make_pants.py)


def torso_shape(z):
    m = nonarm & (np.abs(BV[:, 2] - z) < 0.01)
    P_ = BV[m]
    return np.abs(P_[:, 0]).max() + MARGIN, -P_[:, 1].min() + MARGIN, P_[:, 1].max() + MARGIN


def leg_shape(z, sg):
    for h in (0.01, 0.02, 0.04, 0.08):           # the mesh is sparse on the shins
        m = nonarm & (np.abs(BV[:, 2] - z) < h) & (sg * BV[:, 0] > 0.005)
        if m.sum() >= 6:
            break
    else:
        raise ValueError(f"no leg vertices near z={z:.3f} side {sg}")
    P_ = BV[m]
    c = P_[:, :2].mean(0)
    return c, np.linalg.norm(P_[:, :2] - c, axis=1).max() + MARGIN


# body shapes per height, smoothed along z: the shins have few vertices, and raw per-row values jumped between rows
# (stretching the starting cloth 2-5x vertically)
ZG = np.arange(0.0, 1.2, 0.01)
def _smooth(a, w=9):
    k = np.ones(w) / w
    return np.convolve(np.pad(a, (w // 2, w // 2), mode="edge"), k, mode="valid")
TOR = np.array([torso_shape(z) if z > crotch_z - 0.05 else (np.nan,) * 3 for z in ZG])
for c_ in range(3):
    col = TOR[:, c_]; ok = ~np.isnan(col)
    TOR[:, c_] = np.interp(ZG, ZG[ok], col[ok])
    TOR[:, c_] = _smooth(TOR[:, c_])
LEG = {}
for sg_ in (-1.0, 1.0):
    L_ = np.array([np.r_[leg_shape(max(z, 0.03), sg_)[0], leg_shape(max(z, 0.03), sg_)[1]] if z < crotch_z + 0.03 else (np.nan,) * 3 for z in ZG])
    for c_ in range(3):
        col = L_[:, c_]; ok = ~np.isnan(col)
        L_[:, c_] = _smooth(np.interp(ZG, ZG[ok], col[ok]), 15)
    LEG[sg_] = L_
torso_s = lambda z: tuple(np.interp(z, ZG, TOR[:, c_]) for c_ in range(3))
leg_s = lambda z, sg_: (np.array([np.interp(z, ZG, LEG[sg_][:, 0]), np.interp(z, ZG, LEG[sg_][:, 1])]), np.interp(z, ZG, LEG[sg_][:, 2]))

verts, faces, uv, pid, edge_vids, tight = [], [], [], [], {}, []
for k, (pn, p) in enumerate(P.items()):
    V = np.array(p["vertices"], float)
    bnd, ids = [], []
    for i, e in enumerate(p["edges"]):
        s = sample_edge(V, e, count[(pn, i)])
        ids.append(list(range(len(bnd) + len(verts) - 0, 0)))   # placeholder
        edge_vids[(pn, i)] = (len(bnd), len(bnd) + len(s) - 1)
        bnd += list(s[:-1])
    bnd = np.array(bnd)
    nb = len(bnd)
    # fix edge index ranges (last point of an edge = first point of the next)
    rng = {}
    for i in range(len(p["edges"])):
        a, b = edge_vids[(pn, i)]
        rng[i] = [x % nb for x in range(a, b + 1)]
    poly = Path(bnd)
    lo, hi = bnd.min(0), bnd.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], SP), np.arange(lo[1], hi[1], SP * 0.866))
    gx = gx + (np.arange(gx.shape[0])[:, None] % 2) * SP / 2
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    G = G[poly.contains_points(G)]
    if len(G):
        dmin = np.min(np.linalg.norm(G[:, None] - bnd[None], axis=2), axis=1)
        G = G[dmin > 0.6 * SP]
    X = np.concatenate([bnd, G])
    T = Delaunay(X).simplices
    T = inside_triangles(X, T, poly)
    # ---- wrap into 3D
    tr = np.array(p["translation"], float)
    front = tr[2] > 0
    sg = -1.0 if tr[0] < 0 else 1.0                       # person's right = -x (GarmentCode and Anny agree)
    # row extents per height (scanline of the outline)
    Y = X[:, 1]
    # row extents from the exact outline (crossings of the horizontal line), not from the hex rows: neighbouring
    # rows of points disagree and made the wrap zigzag
    A_, B_ = bnd, np.roll(bnd, -1, 0)
    xmin = np.empty(len(X)); xmax = np.empty(len(X))
    for j, y in enumerate(Y):
        yy = np.clip(y, bnd[:, 1].min() + 1e-6, bnd[:, 1].max() - 1e-6)
        c = (A_[:, 1] - yy) * (B_[:, 1] - yy) <= 0
        t_ = (yy - A_[c, 1]) / np.where(np.abs(B_[c, 1] - A_[c, 1]) < 1e-9, 1, B_[c, 1] - A_[c, 1])
        xs = A_[c, 0] + t_ * (B_[c, 0] - A_[c, 0])
        xmin[j], xmax[j] = (xs.min(), xs.max()) if len(xs) else (X[j, 0], X[j, 0])
    # which side of the panel is the side seam? The crotch edges (stitched to the OTHER leg's panel) are on the inner
    # side, so the side seam is the opposite end.
    leg = pn[-1]
    cro = [st[j]["edge"] for st in pat["stitches"] for j in (0, 1)
           if st[j]["panel"] == pn and st[1 - j]["panel"][-1] != leg]
    cx = np.mean([bnd[i0] for e_ in cro for i0 in rng[e_]], axis=0)[0]
    side_is_min = cx > bnd[:, 0].mean()
    s = (X[:, 0] - xmin) / np.maximum(xmax - xmin, 1e-6)
    if not side_is_min:
        s = 1 - s
    z = (tr[1] + Y) / 100 + (BV[4090, 2] - waist_level / 100) - 0.01     # waist on our waist, 1 cm low
    W = np.zeros((len(X), 3)); Wt = np.zeros((len(X), 3))
    BL = 0.06                                              # blend half-width around the crotch (m)
    for j in range(len(X)):
        zz = z[j]
        rw = (xmax[j] - xmin[j]) / 100                   # this row's width of cloth (m)
        # torso: quarter ellipse, scaled up to the row's width
        a, bf, bb = torso_s(zz)
        b_ = bf if front else bb
        q = np.pi / 2 * np.sqrt((a * a + b_ * b_) / 2)
        ks = max(1.0, rw / q)
        phi = np.pi / 2 * s[j]
        e = MARGIN - 0.006
        Pt_tight = np.array([sg * (a - e) * np.cos(phi), (-(bf - e) if front else (bb - e)) * np.sin(phi), zz])
        Pt = np.array([sg * a * ks * np.cos(phi), (-bf * ks if front else bb * ks) * np.sin(phi), zz])
        # leg: half tube, radius from the row width (isometric) unless the leg needs more room
        c, r = leg_s(max(zz, 0.12), sg)                  # below the shins the feet would widen the tube
        r = max(r, rw / np.pi)
        th = np.pi * s[j]
        Pl = np.array([c[0] + sg * r * np.cos(th), c[1] + (-r if front else r) * np.sin(th), zz])
        w = np.clip((zz - (crotch_z - BL)) / (2 * BL), 0, 1)     # 0 = leg, 1 = torso
        w = w * w * (3 - 2 * w)
        W[j] = w * Pt + (1 - w) * Pl
        Wt[j] = w * Pt_tight + (1 - w) * Pl
    off = len(verts)
    verts += list(W); tight += list(Wt); uv += list(X / 100); pid += [k] * len(X)
    faces += list(T + off)
    for i in rng:
        edge_vids[(pn, i)] = [off + v for v in rng[i]]

verts = np.array(verts)
# ---- sewing pairs: match each stitched edge pair, direction chosen by distance in the wrapped placement
pairs = []
for st in pat["stitches"]:
    A = edge_vids[(st[0]["panel"], st[0]["edge"])]; B = edge_vids[(st[1]["panel"], st[1]["edge"])]
    if len(A) != len(B):
        print("count mismatch", st, len(A), len(B)); continue
    d1 = np.linalg.norm(verts[A] - verts[B], axis=1).sum(); d2 = np.linalg.norm(verts[A] - verts[B[::-1]], axis=1).sum()
    Bo = B if d1 <= d2 else B[::-1]
    pairs += [(a, b) for a, b in zip(A, Bo) if a != b]
# waistband: top edges of every panel. The edge whose points are highest, and every other edge lying along the panel's
# top with it (both ends within 1.5 cm of it, in the pattern): darts split a jeans back panel's top into several.
uv_a = np.array(uv)
top = []; top_edges = {}
for pn, p in P.items():
    best = max(range(len(p["edges"])), key=lambda i: np.mean(verts[edge_vids[(pn, i)], 2]))
    ytop = uv_a[edge_vids[(pn, best)], 1].mean()
    top_edges[pn] = [i for i in range(len(p["edges"]))
                     if i == best or (abs(uv_a[edge_vids[(pn, i)][0], 1] - ytop) < 0.015 and abs(uv_a[edge_vids[(pn, i)][-1], 1] - ytop) < 0.015)]
    for i in top_edges[pn]:
        top += edge_vids[(pn, i)]
top = list(dict.fromkeys(top))
zt = verts[top, 2].mean()
uv_ = np.array(uv); pid_ = np.array(pid)
ELASTIC = float(os.environ.get("ELASTIC", 0))      # relaxed elastic waist, cm round (2 x 허리단면); 0 = the old pinned band
shrink = np.zeros(len(verts)); stiff = np.ones(len(verts)); bandv = np.zeros(len(verts), bool)
if ELASTIC > 0:
    # elastic waist as it is made: the cloth is cut as wide as the hip and the elastic in the waistband pulls it in.
    # The band (BAND_CM from the top edge, measured in the pattern, so a sloping back waist is all inside it) shrinks
    # in the simulation to the elastic's relaxed length; it stretches back over the body's waist and holds there, and
    # the extra cloth gathers into folds. Nothing is pinned.
    from scipy.spatial import cKDTree
    BAND = float(os.environ.get("BAND_CM", 3.5)) / 100; topset = np.array(top); band_l = []; dtop = np.zeros(len(verts))
    tl = sum(np.linalg.norm(np.diff(uv_[edge_vids[(pn, i)]], axis=0), axis=1).sum() for pn in P for i in top_edges[pn])
    for k in range(len(P)):
        m = np.nonzero(pid_ == k)[0]; tk = topset[pid_[topset] == k]
        dd = cKDTree(uv_[tk]).query(uv_[m])[0]; band_l += m[dd < BAND].tolist(); dtop[m] = dd
    band_v = np.array(band_l); frac = float(np.clip(1 - ELASTIC / (tl * 100), 0, 0.6))
    shrink[band_v] = frac; bandv[band_v] = True
    band = np.zeros(0, int)
    if os.environ.get("PIN_TOP", "0") == "1":
        # hold only the top edge on the body (laid round the waist, as the old band was); the band below it is free to
        # shrink and gather
        band = topset
        wt = np.clip((verts[:, 2] - (zt - 0.10)) / 0.07, 0, 1)[:, None]
        verts = wt * np.array(tight) + (1 - wt) * verts
        # gathers: laid evenly round the waist, the extra cloth only compresses and stays a smooth tube below. Ruffle
        # the gathered part outward every PLEAT_CM of cloth (as an elastic gathers it), so folds start there and fall.
        PL = float(os.environ.get("PLEAT_CM", 3.0)) / 100
        if PL > 0:
            cut = 1 - frac                                     # gathered length / cut length
            amp = PL * np.sqrt(max(1 / cut ** 2 - 1, 0)) / np.pi / 2   # zigzag of this height takes up the extra length
            ph = np.zeros(len(verts))
            for k in range(len(P)):
                m = pid_ == k; ph[m] = uv_[m, 0] / PL * 2 * np.pi
            rad = verts[:, :2] / np.maximum(np.linalg.norm(verts[:, :2], axis=1, keepdims=True), 1e-6)
            verts[:, :2] += rad * (amp * (1 - np.cos(ph)) * wt[:, 0])[:, None]
            print(f"gathers: one every {PL * 100:.1f} cm of cloth, {amp * 200:.1f} cm deep at the top")
    # gathered zone: the elastic bunches the cut width into folds a few mm apart, finer than the 1.5 cm mesh can bend.
    # The mesh would push that cloth outward as one smooth puff at the hip instead. Below the band for GATHER_CM the
    # cloth is let shorten in-plane (sim_blender.py GATHER_COMP), as the unresolved folds would; full stiffness below.
    G_CM = float(os.environ.get("GATHER_CM", 20)) / 100
    stiff = np.clip((dtop - G_CM) / 0.05, 0, 1)
    print(f"gathered zone: {int((stiff < 1).sum())} points within {G_CM * 100 + 5:.0f} cm of the top soften in-plane")
    print(f"elastic waist: cut {tl * 100:.1f} cm round, elastic {ELASTIC:.0f} cm: band of {len(band_v)} points ({BAND * 100:.1f} cm) shrinks by {frac:.2f}")
else:
    band = np.nonzero(verts[:, 2] > zt - 0.03)[0]
    # elastic gathered onto the body (pinned there in the simulation), easing into the loose cloth over 7 cm below it
    wt = np.clip((verts[:, 2] - (zt - 0.10)) / 0.07, 0, 1)[:, None]
    verts = wt * np.array(tight) + (1 - wt) * verts
# HEM_CINCH=<cm round>: a drawcord in the hem channel pulled to that girth per leg. The hem channel (HEM_BAND_CM from
# the bottom edge, in the pattern) shrinks to it in the simulation, so the cut width gathers into folds at the ankle,
# as the cord gathers it. Unset or 0: the cord is left loose and the hem hangs at its cut width.
HEM_CINCH = float(os.environ.get("HEM_CINCH") or 0)
if HEM_CINCH > 0:
    from scipy.spatial import cKDTree
    HB = float(os.environ.get("HEM_BAND_CM", 0.5)) / 100; hem_l = []; bl = 0.0   # the edge row only: the cord pulls the edge, the cloth above gathers
    for k, (pn, p) in enumerate(P.items()):
        bi = min(range(len(p["edges"])), key=lambda i: np.mean(verts[edge_vids[(pn, i)], 2]))
        be = edge_vids[(pn, bi)]; bl += np.linalg.norm(np.diff(uv_[be], axis=0), axis=1).sum()
        m = np.nonzero(pid_ == k)[0]
        hem_l += m[cKDTree(uv_[be]).query(uv_[m])[0] < HB].tolist()
    hem_round = bl * 100 / 2                              # two legs
    hf = float(np.clip(1 - HEM_CINCH / hem_round, 0, 0.6))
    shrink[np.array(hem_l)] = np.maximum(shrink[np.array(hem_l)], hf)
    # a cinched hem is pulled up off the foot onto the ankle when the cord is drawn: start the hem HEM_LIFT_CM higher
    # (the lower leg squeezed up, as the cloth bunches above a drawn cord); it then slides down until the leg is as
    # thick as the cord is long, and the extra length blouses over it
    LIFT = float(os.environ.get("HEM_LIFT_CM", 8)) / 100; zk = 0.45; z0 = verts[:, 2].min()
    lo = (verts[:, 2] < zk) & (os.environ.get("REST_FLAT", "0") == "1")   # without a flat rest the lift would stay
    verts[lo, 2] = z0 + LIFT + (verts[lo, 2] - z0) * (zk - z0 - LIFT) / (zk - z0)
    print(f"hem cinch: hem {hem_round:.1f} cm round a leg, cord {HEM_CINCH:.0f} cm: {len(hem_l)} points ({HB * 100:.1f} cm) shrink by {hf:.2f}")
# START_LIFT_CM (no cinch): start the lower legs that much higher, squeezed up the same way, so they begin clear of
# the shoes (SHOES in sim_blender.py). Started round the shoe, the leg tube caught the toe and the jeans were dragged
# down off the hips (2026-12-10). With the flat rest the legs fall back to their length and land on the shoes.
if not HEM_CINCH and float(os.environ.get("START_LIFT_CM") or 0) > 0 and os.environ.get("REST_FLAT", "0") == "1":
    LIFT = float(os.environ["START_LIFT_CM"]) / 100; zk = 0.45; z0 = verts[:, 2].min()
    lo = verts[:, 2] < zk
    verts[lo, 2] = z0 + LIFT + (verts[lo, 2] - z0) * (zk - z0 - LIFT) / (zk - z0)
    print(f"start lift: lower legs start {LIFT * 100:.0f} cm higher")
gap = np.linalg.norm(verts[np.array(pairs)[:, 0]] - verts[np.array(pairs)[:, 1]], axis=1)
print(f"verts {len(verts)} faces {len(faces)} sewing pairs {len(pairs)} (gap median {np.median(gap)*100:.1f} cm, max {gap.max()*100:.1f})")
print("waist band verts", len(band), "top z", round(zt, 3), "body waist z", round(BV[4090, 2], 3))
np.savez(os.environ.get("MESH_OUT") or os.path.join(HERE, name + "_mesh.npz"), V=verts, F=np.array(faces), UV=np.array(uv), pid=np.array(pid),
         sew=np.array(pairs), band=band, top=np.array(top), shrink=shrink, stiff=stiff, bandv=bandv)
