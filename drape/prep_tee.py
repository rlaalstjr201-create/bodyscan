"""GarmentCode shirt pattern (drape/<name>.json) -> cloth mesh wrapped around our body, with sewing pairs.
Torso panels: each row (one height) laid on a quarter ellipse around the torso, side seam -> centre, the top of the
panel (shoulder/neck point) at our HPS. Sleeves: each row (one distance along the arm) laid on a half tube around the
arm's centre line, over-arm seam -> under-arm seam; the cap's top sits at the shoulder seam (chart shoulder width).
Shapes are as wide as the cloth row (isometric) unless the body needs more room.
Usage: python drape/prep_tee.py <run_dir> <name> <shoulder_width_cm>
"""
import sys, os, json
import numpy as np
from scipy.spatial import Delaunay
from matplotlib.path import Path
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from prep_panels_lib import sample_edge, inside_triangles
import garment_fit as GF

run, name, shoulder_w = sys.argv[1], sys.argv[2], float(sys.argv[3])
pat = json.load(open(os.path.join(HERE, name + ".json")))
SP, MARGIN = float(os.environ.get("SP_CM", 1.5)), 0.015     # SP_CM: cloth point spacing, cm
d = np.load(os.path.join(run, "fitted.npz")); BV, BF, lab = d["V"], d["F"], d["lab"]
Bd = GF.body_dims(BV, BF, lab)
L = np.load(os.path.join(ROOT, "model", "landmarks_fit.npz")); Lv = {str(n): BV[i] for n, i in zip(L["names"], L["ids"])}
hps_z = Bd["hps_z"]


def arclen(s):
    return float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)))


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


def _smooth(a, w=9):
    return np.convolve(np.pad(a, (w // 2, w // 2), mode="edge"), np.ones(w) / w, mode="valid")


UNDER = np.load(sys.argv[4])["V"] if len(sys.argv) > 4 else None
# torso profile (arms excluded), smoothed along z
torso_v = ~np.isin(lab, [2, 3])
ZG = np.arange(0.6, 1.6, 0.01)
TOR = []
for z in ZG:
    m = torso_v & (np.abs(BV[:, 2] - z) < 0.01) & (BV[:, 2] < hps_z + 0.01)
    Q = BV[m] if m.sum() > 5 else BV[torso_v & (np.abs(BV[:, 2] - min(z, hps_z)) < 0.015)]
    if UNDER is not None:                                  # the garment worn underneath counts as body
        mu = np.abs(UNDER[:, 2] - z) < 0.01
        if mu.sum():
            Q = np.concatenate([Q, UNDER[mu]])
    TOR.append([np.abs(Q[:, 0]).max(), -Q[:, 1].min(), Q[:, 1].max()])
TOR = np.array(TOR) + MARGIN
for c in range(3):
    TOR[:, c] = _smooth(TOR[:, c])
torso_s = lambda z: [np.interp(z, ZG, TOR[:, c]) for c in range(3)]

# arm centre lines (left arm = part 2 = +x, right = part 3)
ARM = {}
for sd, part in (("L", 2), ("R", 3)):
    A, W = Lv[f"acromion_{sd}"], Lv[f"wrist_{sd}"]
    dv = (W - A) / np.linalg.norm(W - A)
    Q = BV[lab == part]; t = (Q - A) @ dv
    TG = np.arange(0.0, np.linalg.norm(W - A), 0.01)
    cen, rad = [], []
    for tt in TG:
        m = np.abs(t - tt) < 0.015
        if m.sum() < 5:
            cen.append(cen[-1] if cen else A); rad.append(rad[-1] if rad else 0.05); continue
        c = Q[m].mean(0); cen.append(c)
        rel = Q[m] - c; rel -= np.outer(rel @ dv, dv)
        rad.append(np.linalg.norm(rel, axis=1).max())
    cen, rad = np.array(cen), np.array(rad) + MARGIN
    for c in range(3):
        cen[:, c] = _smooth(cen[:, c])
    rad = _smooth(rad)
    up = np.array([0, 0, 1.0]); eu = up - (up @ dv) * dv; eu /= np.linalg.norm(eu)
    ef = np.cross(dv, eu); ef = ef if ef[1] < 0 else -ef        # towards the front (-y)
    # the shoulder seam: where the arm's top line reaches half the chart shoulder width from the midline
    t0 = max(0.0, (shoulder_w / 200 - abs(A[0])) / max(abs(dv[0]), 1e-3))
    ARM[sd] = dict(A=A, dv=dv, TG=TG, cen=cen, rad=rad, eu=eu, ef=ef, t0=t0)


# top of the shoulders: for |x|, the highest body point (head excluded) and the front-back middle there
NECK_X = abs(Lv["hps_L"][0])
nh = lab != 1
def shoulder_top(xa):
    m = nh & (np.abs(np.abs(BV[:, 0]) - xa) < 0.01) & (BV[:, 2] < hps_z + 0.005) & (BV[:, 2] > hps_z - 0.25)
    if m.sum() < 3:
        return hps_z - 0.1, 0.0
    Q = BV[m]; k = np.argmax(Q[:, 2])
    return float(Q[k, 2]), float(Q[k, 1])


def arm_at(sd, t):
    a = ARM[sd]
    c = np.array([np.interp(t, a["TG"], a["cen"][:, k]) for k in range(3)])
    return c, float(np.interp(t, a["TG"], a["rad"]))


def side_of(pn):
    return "R" if pn.startswith("right") else "L"


def outline_mesh(p, pn):
    V = np.array(p["vertices"], float)
    bnd, rng = [], {}
    for i, e in enumerate(p["edges"]):
        s = sample_edge(V, e, count[(pn, i)])
        rng[i] = (len(bnd), len(bnd) + len(s) - 1)
        bnd += list(s[:-1])
    bnd = np.array(bnd); nb = len(bnd)
    rng = {i: [x % nb for x in range(a, b + 1)] for i, (a, b) in rng.items()}
    poly = Path(bnd)
    lo, hi = bnd.min(0), bnd.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], SP), np.arange(lo[1], hi[1], SP * 0.866))
    gx = gx + (np.arange(gx.shape[0])[:, None] % 2) * SP / 2
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    G = G[poly.contains_points(G)]
    if len(G):
        G = G[np.min(np.linalg.norm(G[:, None] - bnd[None], axis=2), axis=1) > 0.6 * SP]
    X = np.concatenate([bnd, G])
    T = Delaunay(X).simplices
    T = inside_triangles(X, T, poly)
    return X, T, bnd, rng


def extents(bnd, X, axis):
    """For each point: min/max of the outline along the other axis, on the line through it (exact crossings)."""
    o = 1 - axis
    A_, B_ = bnd, np.roll(bnd, -1, 0)
    lo = np.empty(len(X)); hi = np.empty(len(X))
    for j, y in enumerate(X[:, axis]):
        yy = np.clip(y, bnd[:, axis].min() + 1e-6, bnd[:, axis].max() - 1e-6)
        c = (A_[:, axis] - yy) * (B_[:, axis] - yy) <= 0
        den = B_[c, axis] - A_[c, axis]
        t_ = (yy - A_[c, axis]) / np.where(np.abs(den) < 1e-9, 1, den)
        xs = A_[c, o] + t_ * (B_[c, o] - A_[c, o])
        lo[j], hi[j] = (xs.min(), xs.max()) if len(xs) else (X[j, o], X[j, o])
    return lo, hi


verts, faces, uv, pid, edge_vids = [], [], [], [], {}
for k, (pn, p) in enumerate(P.items()):
    X, T, bnd, rng = outline_mesh(p, pn)
    sd = side_of(pn); sg = -1.0 if sd == "R" else 1.0
    front = ("ftorso" in pn) or pn.endswith("_f")
    W = np.zeros((len(X), 3))
    if "sleeve" not in pn:
        # centre side = edges stitched to the other side's panel
        cro = [st[j]["edge"] for st in pat["stitches"] for j in (0, 1)
               if st[j]["panel"] == pn and side_of(st[1 - j]["panel"]) != sd and "sleeve" not in st[1 - j]["panel"]]
        cx = np.mean([bnd[i0] for e_ in cro for i0 in rng[e_]], axis=0)[0]
        # straight elliptic cylinder around the torso, mapped by arc length (a cylinder bend keeps every length):
        # no stress at the start; front and back shoulder edges meet over the shoulders by the sewing springs
        u = np.abs(X[:, 0] - cx) / 100                                 # distance from the centre line
        zz = hps_z - (bnd[:, 1].max() - X[:, 1]) / 100
        zr = (ZG > zz.min()) & (ZG < hps_z - 0.17)          # below the armpits (shoulders are wider)
        a = TOR[zr, 0].max() + 0.01; bd = TOR[zr, 1 if front else 2].max() + 0.01
        half = np.abs(bnd[:, 0] - cx).max() / 100
        ph = np.linspace(0, np.pi, 400)
        def arcs(a, b):
            P2 = np.stack([a * np.sin(ph), b * np.cos(ph)], 1)
            return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]
        b_ = bd
        while arcs(a, b_)[200] < half * 0.97 and b_ < 0.4:            # widen the front-back depth until the quarter arc fits
            b_ += 0.005
        L_ = arcs(a, b_); phi = np.interp(u, L_, ph)
        W[:, 0] = sg * a * np.sin(phi); W[:, 1] = (-1 if front else 1) * b_ * np.cos(phi); W[:, 2] = zz
        print(pn, f"cylinder a {a:.3f} b {b_:.3f} half width {half:.3f}")
    else:
        # along the arm = local x (cuff at x = 0), across = local y; the over-arm seam is the end whose rows reach farther
        ax_ = np.abs(X[:, 0]); along_max = ax_.max()
        ylo, yhi = extents(bnd, X, 0)
        ends = bnd[:, 1].min(), bnd[:, 1].max()
        top_is_hi = np.abs(bnd[np.abs(bnd[:, 1] - ends[1]) < 0.5, 0]).max() > np.abs(bnd[np.abs(bnd[:, 1] - ends[0]) < 0.5, 0]).max()
        s = (X[:, 1] - ylo) / np.maximum(yhi - ylo, 1e-6)
        if top_is_hi:
            s = 1 - s                                                # s = 0 on the over-arm seam
        a = ARM[sd]
        for j in range(len(X)):
            t = a["t0"] + (along_max - ax_[j]) / 100
            c, r = arm_at(sd, t)
            r = max(r, (yhi[j] - ylo[j]) / 100 / np.pi)
            th = np.pi * s[j]
            W[j] = c + r * (np.cos(th) * a["eu"] + np.sin(th) * (a["ef"] if front else -a["ef"]))
    off = len(verts)
    verts += list(W); uv += list(X / 100); pid += [k] * len(X); faces += list(T + off)
    for i in rng:
        edge_vids[(pn, i)] = [off + v for v in rng[i]]

verts = np.array(verts)
from scipy.spatial import cKDTree
# shoulder seams: placed on the top of the shoulders and pinned there (a T-shirt hangs from them); the cloth
# around them follows the move, fading out over 12 cm of pattern distance
uv_a, pid_a = np.array(uv), np.array(pid); names_ = list(P)
pins = []
for st in pat["stitches"]:
    a_, b_ = st
    if "sleeve" in a_["panel"] + b_["panel"] or side_of(a_["panel"]) != side_of(b_["panel"]):
        continue
    ea = np.array(edge_vids[(a_["panel"], a_["edge"])])
    if uv_a[ea, 1].mean() < 0.5 * uv_a[pid_a == pid_a[ea[0]], 1].max():
        continue                                                     # the side seam, not the shoulder
    for e_ in (a_, b_):
        ev = np.array(edge_vids[(e_["panel"], e_["edge"])]); k_ = names_.index(e_["panel"])
        tgt = []
        for v in ev:
            xa = abs(verts[v, 0]); zt, yr = shoulder_top(xa)
            ar = ARM["L" if verts[v, 0] > 0 else "R"]
            if xa > abs(ar["A"][0]):                  # past the shoulder bone: lie along the top of the sloping arm
                t_ = (xa - abs(ar["A"][0])) / max(abs(ar["dv"][0]), 1e-3)
                c_, r_ = arm_at("L" if verts[v, 0] > 0 else "R", t_)
                tgt.append(list(c_ + (r_ + 0.005) * ar["eu"]))
            else:
                tgt.append([np.sign(verts[v, 0]) * xa, yr, zt + MARGIN])
        disp = np.array(tgt) - verts[ev]
        vs = np.nonzero(pid_a == k_)[0]
        dd_ = np.linalg.norm(uv_a[vs][:, None] - uv_a[ev][None], axis=2)
        w = np.clip(1 - dd_.min(1) / 0.12, 0, 1) ** 2
        verts[vs] += w[:, None] * disp[dd_.argmin(1)]
        pins += [v for v in ev if abs(verts[v, 0]) < abs(Lv['acromion_L'][0]) + 0.005]   # past the shoulder bone it hangs
pins = np.array(sorted(set(pins)))
print("shoulder pins", len(pins))
# armholes: each sleeve cap is moved onto its (already placed) torso armhole, the move fading over 10 cm
for st in pat["stitches"]:
    a_, b_ = st
    if ("sleeve" in a_["panel"]) == ("sleeve" in b_["panel"]):
        continue
    sl_, to_ = (a_, b_) if "sleeve" in a_["panel"] else (b_, a_)
    A_ = np.array(edge_vids[(sl_["panel"], sl_["edge"])]); B_ = np.array(edge_vids[(to_["panel"], to_["edge"])])
    if np.linalg.norm(verts[A_] - verts[B_], axis=1).sum() > np.linalg.norm(verts[A_] - verts[B_[::-1]], axis=1).sum():
        B_ = B_[::-1]
    disp = verts[B_] - verts[A_]
    vs = np.nonzero(pid_a == names_.index(sl_["panel"]))[0]
    dd_ = np.linalg.norm(uv_a[vs][:, None] - uv_a[A_][None], axis=2)
    w = np.clip(1 - dd_.min(1) / 0.10, 0, 1) ** 2
    verts[vs] += w[:, None] * disp[dd_.argmin(1)]
# garment worn underneath (optional 4th argument: draped.npz): keep at least 1 cm outside it, radially
if len(sys.argv) > 4:
    U = np.load(sys.argv[4])["V"]; kdu = cKDTree(U[:, :2] * 0 + U[:, :2]) if False else None
    from scipy.spatial import cKDTree as _K
    ku = _K(U)
    for _ in range(3):
        dd_, ii = ku.query(verts)
        near = (dd_ < 0.04) & ~np.isin(np.arange(len(verts)), pins)
        rt = np.linalg.norm(verts[:, :2], axis=1); ru = np.linalg.norm(U[ii, :2], axis=1)
        fix = near & (rt < ru + 0.01)
        verts[fix, :2] *= ((ru[fix] + 0.012) / np.maximum(rt[fix], 1e-6))[:, None]
    print("outside the garment underneath: moved", int(fix.sum()), "on the last pass")
# relax: position-based passes toward the flat pattern's edge lengths (seams pulled shut, pins held), with the
# body pushed out every few passes -- the moves above stretch some edges many times over, which blows the sim up
Fa = np.array(faces); Ea = np.unique(np.sort(np.vstack([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]]), 1), axis=0)
rest = np.linalg.norm(uv_a[Ea[:, 0]] - uv_a[Ea[:, 1]], axis=1)
SWp = []
for st in pat["stitches"]:
    A2 = np.array(edge_vids[(st[0]["panel"], st[0]["edge"])]); B2 = np.array(edge_vids[(st[1]["panel"], st[1]["edge"])])
    if np.linalg.norm(verts[A2] - verts[B2], axis=1).sum() > np.linalg.norm(verts[A2] - verts[B2[::-1]], axis=1).sum():
        B2 = B2[::-1]
    SWp += [(x, y) for x, y in zip(A2, B2) if x != y]
SWp = np.array(SWp)
free = np.ones(len(verts)); free[pins] = 0
fn0 = np.cross(BV[BF[:, 1]] - BV[BF[:, 0]], BV[BF[:, 2]] - BV[BF[:, 0]]); vn0 = np.zeros_like(BV)
for c_ in range(3):
    np.add.at(vn0, BF[:, c_], fn0)
vn0 /= np.linalg.norm(vn0, axis=1, keepdims=True); kd0 = cKDTree(BV)
for it in range(300):
    dv_ = verts[Ea[:, 1]] - verts[Ea[:, 0]]; ln = np.linalg.norm(dv_, axis=1) + 1e-9
    corr = ((ln - rest) / ln)[:, None] * dv_ * 0.5
    acc = np.zeros_like(verts); cnt = np.zeros(len(verts))
    np.add.at(acc, Ea[:, 0], corr); np.add.at(acc, Ea[:, 1], -corr); np.add.at(cnt, Ea[:, 0], 1); np.add.at(cnt, Ea[:, 1], 1)
    ds = (verts[SWp[:, 1]] - verts[SWp[:, 0]]) * 0.5
    np.add.at(acc, SWp[:, 0], ds); np.add.at(acc, SWp[:, 1], -ds); np.add.at(cnt, SWp[:, 0], 1); np.add.at(cnt, SWp[:, 1], 1)
    verts += 0.8 * acc / np.maximum(cnt, 1)[:, None] * free[:, None]
    if it % 5 == 4:
        _, ii = kd0.query(verts); sd_ = ((verts - BV[ii]) * vn0[ii]).sum(1); b_ = (sd_ < 0.008) & (free > 0)
        verts[b_] += (0.010 - sd_[b_])[:, None] * vn0[ii[b_]]
r_ = np.linalg.norm(verts[Ea[:, 0]] - verts[Ea[:, 1]], axis=1) / rest
print("after relaxing: stretch pct 1/50/99/max", np.percentile(r_, [1, 50, 99, 100]).round(2))
# nothing may start inside the body: push such points out along the body normal
from scipy.spatial import cKDTree
fn = np.cross(BV[BF[:, 1]] - BV[BF[:, 0]], BV[BF[:, 2]] - BV[BF[:, 0]]); vn = np.zeros_like(BV)
for c_ in range(3):
    np.add.at(vn, BF[:, c_], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True)
kd = cKDTree(BV)
for _ in range(3):
    _, ii = kd.query(verts); sdist = ((verts - BV[ii]) * vn[ii]).sum(1)
    bad = (sdist < 0.008) & ~np.isin(np.arange(len(verts)), pins)
    verts[bad] += (0.010 - sdist[bad])[:, None] * vn[ii[bad]]
print("pushed out", int(bad.sum()))
pairs = []
for st in pat["stitches"]:
    A_ = edge_vids[(st[0]["panel"], st[0]["edge"])]; B_ = edge_vids[(st[1]["panel"], st[1]["edge"])]
    d1 = np.linalg.norm(verts[A_] - verts[B_], axis=1).sum(); d2 = np.linalg.norm(verts[A_] - verts[B_[::-1]], axis=1).sum()
    Bo = B_ if d1 <= d2 else B_[::-1]
    pairs += [(a_, b_) for a_, b_ in zip(A_, Bo) if a_ != b_]
gap = np.linalg.norm(verts[np.array(pairs)[:, 0]] - verts[np.array(pairs)[:, 1]], axis=1)
print(f"verts {len(verts)} faces {len(faces)} sewing pairs {len(pairs)} (gap median {np.median(gap)*100:.1f} cm, max {gap.max()*100:.1f})")
np.savez(os.path.join(HERE, name + "_mesh.npz"), V=verts, F=np.array(faces), UV=np.array(uv), pid=np.array(pid),
         sew=np.array(pairs), band=pins, top=np.zeros(0, int))
