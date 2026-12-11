"""Finishing pass after the cloth sim: the garment as ONE sewn surface. Blender joins panels with sewing springs, so
nothing resists bending across a seam (seams hinge: quality_gate seam_fold 114-136 deg), sewn points keep a gap, seam
ends at hems stick out as spikes, and its armpit has no cloth-cloth collision. Here the sewn pairs become one point
and the welded cloth is carried on while the arms come down, then settles.

Solver: projective dynamics (local step: every edge turned to its pattern length; global step: one sparse solve for
the whole garment, so the pull of the garment hanging from the shoulders reaches every point at once. A point-by-point
solver left the cloth 1-5 % long there, 2026-12-12). Bending is the fabric's own: a quadratic bending energy over the
welded surface, seams included, set by the fabric's bending length (how far a strip sticks out before it droops: jersey
about 1.7 cm, a heavy knit about 3.5). The body and cloth-cloth contact are pulls towards the pushed-out position, then
a hard push at the end of each step; friction on the body is Coulomb.

Usage: python drape/finish_weld.py <draped.npz | snap_NNN.npy> <body fitted.npz[;next pose;...]> <out draped.npz>
  reads box_mesh.npz beside the input (UV, sew, shrink); copies it beside the output if that is another folder
  several bodies: the body moves through them over MOVE steps (take the sim over at a snapshot before the arms come
  down: SNAP=58), then STEPS to settle
Env: MOVE (0), STEPS (120), BEND_CM (4: bending length used on a 0.75 cm mesh; the fabric's own 1.7 crumples at
  that mesh size), RHO (0.2 kg/m2), SELF_MM (2: cloth kept this far from cloth; 3 inflated knots under the arm), MU (0.4 body friction),
  SEAM_STIFF (60: how many times harder a seam bends than the cloth)"""
import sys, os, shutil
import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality_gate import weld_pairs, crossings


def build(V, F, UV, sew, shrink):
    inv = weld_pairs(len(V), sew, V); n = inv.max() + 1
    P = np.zeros((n, 3)); np.add.at(P, inv, V); P /= np.bincount(inv)[:, None]
    Fw = inv[F]; keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2]); Fw, Fo = Fw[keep], F[keep]
    # rest edge lengths from the pattern (each triangle's own panel), shrunk where a rib shrinks; seam edges: the mean
    k = 1 - (shrink[Fo[:, [0, 1, 2]]] + shrink[Fo[:, [1, 2, 0]]]) / 2
    L3 = np.linalg.norm(UV[Fo[:, [1, 2, 0]]] - UV[Fo], axis=2) * k                 # (f, 3): edges 01, 12, 20
    e3 = np.sort(np.stack([Fw, Fw[:, [1, 2, 0]]], 2), 2).reshape(-1, 2); key = e3[:, 0] * n + e3[:, 1]
    uk, ei, cnt = np.unique(key, return_inverse=True, return_counts=True)
    E = np.c_[uk // n, uk % n]; L = np.zeros(len(uk)); np.add.at(L, ei, L3.ravel()); L /= cnt
    return inv, P, Fw, E, L


def self_pairs(X, Fw, near2, h):
    """(point, triangle) pairs closer than about h that are not neighbours (within 2 edges)"""
    C = X[Fw].mean(1); rad = np.linalg.norm(X[Fw] - C[:, None], axis=2).max(1).max()
    cand = cKDTree(C).query_ball_point(X, h * 2 + rad)
    pi = np.repeat(np.arange(len(X)), [len(c) for c in cand]); ti = np.concatenate([np.asarray(c, int) for c in cand]) if len(pi) else np.zeros(0, int)
    ok = ~np.asarray(near2[pi[:, None], Fw[ti]].todense()).any(1) if len(pi) else np.zeros(0, bool)
    return pi[ok], ti[ok]


def solve_self(X, Fw, pi, ti, h, side):
    a, b, c = X[Fw[ti, 0]], X[Fw[ti, 1]], X[Fw[ti, 2]]; nrm = np.cross(b - a, c - a); nl = np.linalg.norm(nrm, axis=1) + 1e-12
    nrm /= nl[:, None]; p = X[pi]; s = ((p - a) * nrm).sum(1); q = p - s[:, None] * nrm
    v0, v1, v2 = b - a, c - a, q - a; d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1); den = d00 * d11 - d01 ** 2 + 1e-20
    bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den; bu = 1 - bv - bw
    ins = (bu > -0.15) & (bv > -0.15) & (bw > -0.15)
    new = ins & (side == 0)                            # first time over this triangle: the side it is on now is kept
    side[new] = np.where(s[new] >= 0, 1, -1)
    sg = side
    pen = h - s * sg; act = ins & (pen > 0) & (np.abs(s) < 4 * h)
    D = np.zeros_like(X); cnt = np.zeros(len(X)); mv = (0.5 * pen * sg)[:, None] * nrm
    np.add.at(D, pi[act], mv[act]); np.add.at(cnt, pi[act], 1)
    for k, bk in enumerate((bu, bv, bw)):
        wk = np.clip(bk[act], 0, 1); np.add.at(D, Fw[ti[act], k], -mv[act] * wk[:, None]); np.add.at(cnt, Fw[ti[act], k], wk > 1e-6)
    return D / np.maximum(cnt, 1)[:, None], int(act.sum())


def self_rows(Y, Fw, pi, ti, h, side, Xp=None):
    """cloth-cloth pairs in touch at Y, as rows c.x = h of the solve: the point may not come nearer than h to the
    triangle's plane, on the side it has been on. Returns (cols, vals, target): c as (k, 12)-shaped arrays and each row's distance to hold."""
    a, b, c = Y[Fw[ti, 0]], Y[Fw[ti, 1]], Y[Fw[ti, 2]]; nrm = np.cross(b - a, c - a); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
    p = Y[pi]; s = ((p - a) * nrm).sum(1); q = p - s[:, None] * nrm
    v0, v1, v2 = b - a, c - a, q - a; d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1); den = d00 * d11 - d01 ** 2 + 1e-20
    bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den; bu = 1 - bv - bw
    ins = (bu > -0.15) & (bv > -0.15) & (bw > -0.15)
    new = ins & (side == 0); side[new] = np.where(s[new] >= 0, 1, -1)
    act = np.nonzero(ins & (side != 0) & (s * side < h) & (np.abs(s) < 4 * h))[0]
    n_ = nrm[act] * side[act][:, None]; w4 = np.c_[np.ones(len(act)), -np.clip(bu[act], 0, 1), -np.clip(bv[act], 0, 1), -np.clip(bw[act], 0, 1)]
    w4[:, 1:] /= np.maximum(-w4[:, 1:].sum(1), 1e-9)[:, None]
    idx = np.c_[pi[act], Fw[ti[act]]]                                                # (k, 4) points
    cols = (3 * idx[:, :, None] + np.arange(3)[None, None, :]).reshape(len(act), 12)
    vals = (w4[:, :, None] * n_[:, None, :]).reshape(len(act), 12)
    # how far apart to hold each pair: as far as it was before this step, between 0.5 mm and h. Holding every pair
    # at the full h pushed layers that lay closer apart; under the arm that swelled a small knot until it spread
    # over the garment (cloth-cloth pairs 8 000 -> 1 000 000 in 20 steps, 2026-12-12). A pair may not get nearer.
    tgt = np.full(len(act), h)
    if Xp is not None and len(act):
        rel = Xp[idx[:, 0]] + (w4[:, 1:, None] * Xp[idx[:, 1:]]).sum(1)
        tgt = np.clip((rel * n_).sum(1), 0.0005, h)
    return cols, vals, tgt


def edge_pairs(X, E, near2, h):
    """(edge, edge) pairs closer than about 2 h that share no point and are not neighbours. Returns (ei, ej), ei < ej."""
    A, B = X[E[:, 0]], X[E[:, 1]]; mid = (A + B) / 2; half = np.linalg.norm(B - A, axis=1) / 2
    pr = cKDTree(mid).query_pairs(2 * half.max() + 2 * h, output_type="ndarray")
    if not len(pr):
        return np.zeros(0, int), np.zeros(0, int)
    i, j = pr[:, 0], pr[:, 1]
    far = np.linalg.norm(mid[i] - mid[j], axis=1) < half[i] + half[j] + 2 * h; i, j = i[far], j[far]
    s, t, diff = _closest(X, E, i, j)[:3]; ok = np.linalg.norm(diff, axis=1) < 2 * h; i, j = i[ok], j[ok]
    if len(i):
        nb = np.zeros(len(i), bool)
        for u in (0, 1):
            for v in (0, 1):
                nb |= np.asarray(near2[E[i, u], E[j, v]]).ravel()
        i, j = i[~nb], j[~nb]
    return i, j


def _closest(X, E, i, j):
    """nearest points of edges i and j: parameters s, t in [0, 1], their difference, and the unclamped s, t"""
    a, c = X[E[i, 0]], X[E[j, 0]]; d1 = X[E[i, 1]] - a; d2 = X[E[j, 1]] - c; r = a - c
    A_, B_, C_ = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1); D_, F_ = (d1 * r).sum(1), (d2 * r).sum(1)
    den = A_ * C_ - B_ * B_ + 1e-20
    s0 = (B_ * F_ - C_ * D_) / den; t0 = (A_ * F_ - B_ * D_) / den
    s = np.clip(s0, 0, 1); t = np.clip((B_ * s + F_) / (C_ + 1e-20), 0, 1); s = np.clip((B_ * t - D_) / (A_ + 1e-20), 0, 1)
    return s, t, (a + s[:, None] * d1) - (c + t[:, None] * d2), s0, t0


def edge_rows(Y, E, ei, ej, h, side, Xp=None):
    """edge-edge pairs in touch at Y as rows of the solve, like self_rows: two edges that cross over one another may
    not come nearer than their distance before the step (0.5 mm .. h) along the common normal, on the side they have
    been on. Point-triangle rows alone let the ridge of one fold pass through the ridge of another: no point goes
    through a triangle when that happens (crossings 118 -> 508 on the 0.75 cm tee, 2026-12-12).
    Returns (cols (k, 12), vals (k, 12), target (k,))."""
    s, t, diff, s0, t0 = _closest(Y, E, ei, ej)
    d1 = Y[E[ei, 1]] - Y[E[ei, 0]]; d2 = Y[E[ej, 1]] - Y[E[ej, 0]]; nrm = np.cross(d1, d2); ln = np.linalg.norm(nrm, axis=1)
    skew = ln > 0.2 * np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1)       # near-parallel edges: left to the point-triangle rows
    nrm /= (ln + 1e-20)[:, None]; sgn = (diff * nrm).sum(1)
    ins = skew & (s0 > -0.1) & (s0 < 1.1) & (t0 > -0.1) & (t0 < 1.1)
    new = ins & (side == 0); side[new] = np.where(sgn[new] >= 0, 1, -1)
    act = np.nonzero(ins & (side != 0) & (sgn * side < h) & (np.abs(sgn) < 4 * h))[0]
    n_ = nrm[act] * side[act][:, None]; w4 = np.c_[1 - s[act], s[act], -(1 - t[act]), -t[act]]
    idx = np.c_[E[ei[act]], E[ej[act]]]
    cols = (3 * idx[:, :, None] + np.arange(3)[None, None, :]).reshape(len(act), 12)
    vals = (w4[:, :, None] * n_[:, None, :]).reshape(len(act), 12)
    tgt = np.full(len(act), h)
    if Xp is not None and len(act):
        tgt = np.clip(((w4[:, :, None] * Xp[idx]).sum(1) * n_).sum(1), 0.0005, h)
    return cols, vals, tgt


def fold_pairs(n, Fw, E, L):
    """for each edge with two faces: the two points opposite it and how far apart they are with the cloth flat"""
    key = E[:, 0] * n + E[:, 1]
    def rest(u, w):
        kk = np.sort(np.c_[u, w], 1); return L[np.searchsorted(key, kk[:, 0] * n + kk[:, 1])]
    e3 = np.sort(np.stack([Fw, Fw[:, [1, 2, 0]]], 2), 2).reshape(-1, 2); k3 = e3[:, 0] * n + e3[:, 1]
    opp = Fw[:, [2, 0, 1]].ravel(); o = np.argsort(k3, kind="stable"); ks_ = k3[o]
    two = np.nonzero((ks_[1:] == ks_[:-1]))[0]; cnt = np.bincount(np.searchsorted(key, ks_), minlength=len(key))
    two = two[cnt[np.searchsorted(key, ks_[two])] == 2]
    a, b = ks_[two] // n, ks_[two] % n; o1, o2 = opp[o[two]], opp[o[two + 1]]; Le = rest(a, b)
    def apex(q):
        la, lb = rest(a, q), rest(b, q); x = (la ** 2 - lb ** 2 + Le ** 2) / (2 * Le); return x, np.sqrt(np.maximum(la ** 2 - x ** 2, 0))
    (x1, y1), (x2, y2) = apex(o1), apex(o2)
    return np.c_[o1, o2], np.hypot(x1 - x2, y1 + y2)


def cot_bending(n, Fw, E, L, uk_key, stiff=None, hem=0.0, straight=None):
    """K = Lc^T A^-1 Lc: cotan Laplacian and point areas from the PATTERN's lengths (flat rest, seams included);
    open-edge points carry no bending. Returns (K, area per point)."""
    def rest(u, w):
        kk = np.sort(np.c_[u, w], 1); return L[np.searchsorted(uk_key, kk[:, 0] * n + kk[:, 1])]
    a, b, c = rest(Fw[:, 1], Fw[:, 2]), rest(Fw[:, 2], Fw[:, 0]), rest(Fw[:, 0], Fw[:, 1])       # opposite 0, 1, 2
    s_ = (a + b + c) / 2; ar = np.sqrt(np.maximum(s_ * (s_ - a) * (s_ - b) * (s_ - c), 1e-16))
    cot = [np.clip((y * y + z * z - x * x) / (4 * ar), -5, 5) for x, y, z in ((a, b, c), (b, c, a), (c, a, b))]
    I = np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]]; J = np.r_[Fw[:, 2], Fw[:, 0], Fw[:, 1]]; W = 0.5 * np.r_[cot[0], cot[1], cot[2]]
    Wm = sp.coo_matrix((np.r_[W, W], (np.r_[I, J], np.r_[J, I])), shape=(n, n)).tocsr()
    Lc = (sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm).tolil()
    area = np.zeros(n); np.add.at(area, Fw.ravel(), np.repeat(ar / 3, 3))
    e3 = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1); u, cnt = np.unique(e3, axis=0, return_counts=True)
    open_ = np.unique(u[cnt == 1]); keep = np.ones(n); keep[open_] = 0
    Lc = sp.diags(keep) @ Lc.tocsr()
    K = Lc.T @ sp.diags((1.0 if stiff is None else stiff) / np.maximum(area, 1e-12)) @ Lc
    # open edges (hem, cuff, neckline): a folded and stitched strip, bending like a beam along the edge. Left with no
    # bending at all (the rows above are off there) the edge ruffled and stuck out in points (spike 20-28).
    ob = u[cnt == 1]; nbr = {}
    for p_, q_ in ob:
        nbr.setdefault(p_, []).append(q_); nbr.setdefault(q_, []).append(p_)
    tri_ = np.array([(v, w[0], w[1]) for v, w in nbr.items() if len(w) == 2], int).reshape(-1, 3)
    if straight is not None and len(tri_):               # a curved edge (neckline) would be pulled straight: left out
        tri_ = tri_[straight(tri_)]
    if len(tri_):
        l_ = (rest(tri_[:, 0], tri_[:, 1]) + rest(tri_[:, 0], tri_[:, 2])) / 2; k_ = len(tri_)
        R = sp.coo_matrix((np.r_[-2 * np.ones(k_), np.ones(k_), np.ones(k_)], (np.tile(np.arange(k_), 3), tri_.T.ravel())), shape=(k_, n)).tocsr()
        K = K + R.T @ sp.diags(hem / l_ ** 3) @ R
    return K.tocsc(), area


def finish(V, F, UV, sew, shrink, bodies, BF, move=0, steps=120, bend_cm=4.0, rho=0.2, self_h=0.002, mu=0.4,
           ks=2000.0, iters=12, dt=1 / 60, wc_mult=1.0, thick=0.003, self_hard=False, seam_stiff=60.0, refac=8, edge_edge=True, fold_deg=70.0, fold_k=0.5, untangle=12, log_every=20, stop=None, log=print):
    """bodies: list of body vertex arrays (same faces BF). With more than one the body moves through them over `move`
    steps (arms lowered: the welded cloth is carried along, cloth-cloth contact kept from the start), then `steps`
    more to settle on the last."""
    import trimesh
    from scipy.sparse.linalg import splu, cg, LinearOperator
    inv, X, Fw, E, L = build(V, F, UV, sew, shrink); n = len(X)
    # a seam is stiffer than the cloth beside it (two seam allowances and the stitching lie on it): sewn points and the
    # points next to them bend `seam_stiff` times harder. Without it a soft fabric's seams zigzag at the mesh's size
    # (armhole, 2026-12-12); with the whole cloth made stiff instead the tee stood off the body like neoprene.
    sw = np.zeros(n, bool); sw[inv[np.unique(sew)]] = True; s0 = sw.copy(); sw[E[s0[E[:, 0]], 1]] = True; sw[E[s0[E[:, 1]], 0]] = True
    def straight(t3):                                  # open-edge point and its two neighbours in line in the pattern
        ok = np.ones(len(t3), bool)
        for k_, (v, a_, b_) in enumerate(t3):
            mv, ma, mb = (np.nonzero(inv == q)[0] for q in (v, a_, b_))
            for i_ in mv:                              # the member of v whose panel holds both neighbours
                ca = ma[np.argmin(np.linalg.norm(UV[ma] - UV[i_], axis=1))]; cb_ = mb[np.argmin(np.linalg.norm(UV[mb] - UV[i_], axis=1))]
                la, lb = np.linalg.norm(UV[ca] - UV[i_]), np.linalg.norm(UV[cb_] - UV[i_])
                if max(la, lb) < 3 * L.mean():        # same panel: neighbours at edge distance
                    ok[k_] = np.linalg.norm(UV[ca] + UV[cb_] - 2 * UV[i_]) < 0.15 * (la + lb) / 2
                    break
        return ok
    K, area = cot_bending(n, Fw, E, L, E[:, 0] * n + E[:, 1], np.where(sw, seam_stiff, 1.0), hem=seam_stiff * 0.02, straight=straight)   # a 2 cm hem, as stiff as a seam
    m = rho * area; kb = rho * 9.81 * (bend_cm / 100) ** 3                 # bending length c: B = rho g c^3
    Gs = sp.coo_matrix((np.r_[np.ones(len(E)), np.ones(len(E)), -np.ones(len(E)), -np.ones(len(E))],
                        (np.r_[E[:, 0], E[:, 1], E[:, 0], E[:, 1]], np.r_[E[:, 0], E[:, 1], E[:, 1], E[:, 0]])), shape=(n, n)).tocsc()
    # no fold sharper than `fold_deg` across one edge: the two points opposite an edge are kept at least
    # cos(fold_deg / 2) of their flat distance apart. Without it compressed cloth (the sleeve's underside as the arm
    # comes down) folds flat onto its own neighbours, which no cloth-cloth check sees: 638 of the 800 crossings on the
    # 0.75 cm tee were between an edge and a triangle 1-2 edges away (2026-12-12). Cloth has thickness: it cannot.
    Ef, Lf = fold_pairs(n, Fw, E, L); Lf_min = Lf * np.cos(np.radians(fold_deg) / 2); kf = ks * fold_k
    Gf = sp.coo_matrix((np.r_[np.ones(len(Ef)), np.ones(len(Ef)), -np.ones(len(Ef)), -np.ones(len(Ef))],
                        (np.r_[Ef[:, 0], Ef[:, 1], Ef[:, 0], Ef[:, 1]], np.r_[Ef[:, 0], Ef[:, 1], Ef[:, 1], Ef[:, 0]])), shape=(n, n))
    A0 = sp.kron((sp.diags(m / dt ** 2) + ks * Gs + kf * Gf + kb * K).tocsc(), sp.identity(3), format="csc")   # x, y, z of a point side by side
    wc = ks * wc_mult; wb = ks                              # pulls along a normal: cloth on cloth, cloth on the body
    i3 = np.arange(3)
    b0 = trimesh.Trimesh(bodies[0], BF, process=False); _, bf = trimesh.sample.sample_surface_even(b0, 120000, seed=0)
    bc = np.random.default_rng(0).dirichlet(np.ones(3), len(bf))             # the same body points in every pose
    def body_at(t):                                    # t in [0, len(bodies) - 1]
        k = min(int(t), len(bodies) - 2) if len(bodies) > 1 else 0; u = t - k if len(bodies) > 1 else 0.0
        BV = bodies[k] if len(bodies) == 1 else (1 - u) * bodies[k] + u * bodies[k + 1]
        tri = BV[BF[bf]]; pts = (tri * bc[:, :, None]).sum(1); nr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        return pts, nr / (np.linalg.norm(nr, axis=1)[:, None] + 1e-12)
    Aadj = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr(); Aadj = Aadj + Aadj.T + sp.identity(n)
    near2 = (Aadj @ Aadj).astype(bool).tocsr()
    g = np.array([0, 0, -9.81]); Vel = np.zeros_like(X); THICK = thick; VMAX = 0.2
    # a start that is already tangled stays tangled: the sides the cloth-cloth rows hold are read from it (the tee's
    # left armpit, where four seams meet, came out of the sewing stage with 43 crossings and kept 23 of the same ones,
    # 2026-12-12). Where the start crosses itself the cloth is first smoothed flat (each point to the mean of its
    # neighbours, 3 edges round each crossing) until nothing crosses; the solve then gives it its lengths back.
    for _ in range(untangle):
        rc = crossings(X, Fw)
        if not len(rc):
            break
        mk = np.zeros(n, bool); mk[rc.ravel()] = True
        for _r in range(3):
            mk[E[mk[E[:, 0]], 1]] = True; mk[E[mk[E[:, 1]], 0]] = True
        for _s in range(5):
            X[mk] = ((Aadj @ X) / np.asarray(Aadj.sum(1)))[mk]
        log(f"start crossed itself at {len(rc)} edges: {mk.sum()} points smoothed")
    X0 = X.copy(); key_old = side_old = np.zeros(0, np.int64); lu = None; lu_it = -1; cg_n = 0; keye_old = sidee_old = np.zeros(0, np.int64)
    bs, bn = body_at(0.0); bt = cKDTree(bs); bs_prev = bs; total = move + steps
    for it in range(total):
        if move and it <= move and len(bodies) > 1:
            bs_prev = bs; bs, bn = body_at((len(bodies) - 1) * (0.5 - 0.5 * np.cos(np.pi * it / move))); bt = cKDTree(bs)
        elif it == move + 1:
            bs_prev = bs
        # cloth-cloth pairs, every step. A pair's side (which face of the triangle the point is on) is fixed the first
        # time the point is over the triangle and carried from step to step: taken afresh each time, a point that had
        # slipped through between two looks was then held on the wrong side, and the tangle grew (pairs 525 -> 264728).
        pi, ti = self_pairs(X, Fw, near2, self_h); key = pi.astype(np.int64) * len(Fw) + ti
        side = np.zeros(len(pi), int)
        if len(key_old) and len(key):
            w = np.searchsorted(key_old, key).clip(0, len(key_old) - 1); hit_ = key_old[w] == key; side[hit_] = side_old[w[hit_]]
        ei, ej = edge_pairs(X, E, near2, self_h) if edge_edge else (np.zeros(0, int), np.zeros(0, int))
        keye = ei.astype(np.int64) * len(E) + ej; sidee = np.zeros(len(ei), int)
        if len(keye_old) and len(keye):
            w = np.searchsorted(keye_old, keye).clip(0, len(keye_old) - 1); hit_ = keye_old[w] == keye; sidee[hit_] = sidee_old[w[hit_]]
        if len(pi) > 60 * n:
            raise SystemExit(f"finish_weld: the cloth crumpled (cloth-cloth pairs {len(pi)} by step {it}); stopped")
        if stop is not None and it == stop:              # for looking at a step on the way
            break
        Xp = X.copy(); Y = X + Vel * dt + g * dt * dt
        d, j = bt.query(Y); nn, pn_ = bn[j], bs[j]
        sdy = ((Y - pn_) * nn).sum(1)
        # held by the body this step: only points that would be IN it where they are heading (a point resting on it
        # always is, by its own weight). A wider set pins nearby free points to where they were heading and the cloth
        # between them stretches (+6 % in 16 steps, 2026-12-12). `cw`, wider: the hard push that ends the step.
        cb = (sdy < THICK) & (d < 0.05); cw = (sdy < THICK + 0.006) & (d < 0.05)
        # the body holds a point along its normal only (n n^T): sideways the point is free, so cloth lying on a slope
        # or on the moving arm is carried by the cloth's own pull in the same solve. (A pull in every direction tied
        # such points to where they were heading and stretched the cloth round them; a weak one let the lowering arm
        # throw the sleeve: 2026-12-12.) Cloth on cloth the same way: one row a pair, along the triangle's normal.
        ib = np.nonzero(cb)[0]; nb_ = nn[ib]
        Nb = sp.coo_matrix(((wb * nb_[:, :, None] * nb_[:, None, :]).ravel(),
                            (np.repeat(3 * ib[:, None] + i3[None, :], 3, axis=1).ravel(), np.tile(3 * ib[:, None] + i3[None, :], (1, 3)).ravel())),
                           shape=(3 * n, 3 * n))
        rhs0 = (m / dt ** 2)[:, None] * Y
        rhs0[ib] += (wb * ((pn_[ib] * nb_).sum(1) + THICK))[:, None] * nb_
        Asys = A0 + Nb; n_self = 0
        if len(pi) or len(ei):
            cols, vals, tgt = self_rows(Y, Fw, pi, ti, self_h, side, Xp)
            if len(ei):
                c2, v2, t2 = edge_rows(Y, E, ei, ej, self_h, sidee, Xp); cols, vals, tgt = np.r_[cols, c2], np.r_[vals, v2], np.r_[tgt, t2]
            n_self = len(cols)
            if n_self:
                C = sp.coo_matrix((vals.ravel(), (np.repeat(np.arange(n_self), 12), cols.ravel())), shape=(n_self, 3 * n)).tocsr()
                Asys = Asys + wc * (C.T @ C); rhs0 = rhs0 + (wc * (C.T @ tgt)).reshape(-1, 3)
        # the factorisation is the cost (4 s on 16 000 points): one is kept for `refac` steps and used as the
        # preconditioner of a conjugate-gradient solve on this step's own matrix (the contacts change little from
        # step to step, so that takes a few passes); a new one when the passes grow.
        Asys = Asys.tocsr(); X = Y.copy()
        if lu is None or it - lu_it >= refac or cg_n > 12:
            lu = splu(Asys.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)); lu_it = it
        Minv = LinearOperator((3 * n, 3 * n), matvec=lu.solve); cg_n = 0
        for _ in range(iters):
            dvec = X[E[:, 0]] - X[E[:, 1]]; dvec *= (L / (np.linalg.norm(dvec, axis=1) + 1e-12))[:, None]
            rhs = rhs0.copy(); np.add.at(rhs, E[:, 0], ks * dvec); np.add.at(rhs, E[:, 1], -ks * dvec)
            fv = X[Ef[:, 0]] - X[Ef[:, 1]]; fl = np.linalg.norm(fv, axis=1) + 1e-12; fv *= (kf * np.maximum(fl, Lf_min) / fl)[:, None]
            np.add.at(rhs, Ef[:, 0], fv); np.add.at(rhs, Ef[:, 1], -fv)
            if lu_it == it:
                X = lu.solve(rhs.ravel()).reshape(-1, 3)
            else:
                cnt_ = [0]
                def _cb(_):
                    cnt_[0] += 1
                xs, _info = cg(Asys, rhs.ravel(), x0=X.ravel(), M=Minv, rtol=1e-5, maxiter=40, callback=_cb)
                if _info != 0:                       # not there in 40 passes: a fresh factorisation, solved outright
                    lu = splu(Asys.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)); lu_it = it
                    Minv = LinearOperator((3 * n, 3 * n), matvec=lu.solve); xs = lu.solve(rhs.ravel())
                X = xs.reshape(-1, 3); cg_n = max(cg_n, cnt_[0])
        st_solve = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1) / L - 1
        # hard contact to finish the step, then Coulomb friction on the body
        if len(pi) and self_hard:
            X = X + solve_self(X, Fw, pi, ti, self_h, side)[0]
        sd = ((X - pn_) * nn).sum(1); push = np.maximum(THICK - sd, 0) * cw; X += push[:, None] * nn
        on = cw & (((X - pn_) * nn).sum(1) < THICK + 5e-4)
        rel = (X - Xp) - (pn_ - bs_prev[j]); rel -= (rel * nn).sum(1)[:, None] * nn
        load = np.maximum(push, 9.81 * dt * dt * np.abs(nn[:, 2]))          # at least the point's own weight on it
        rl = np.linalg.norm(rel, axis=1) + 1e-12; back = np.minimum(mu * load / rl, 1.0) * on
        X -= rel * back[:, None]
        o_ = np.argsort(key); key_old, side_old = key[o_], side[o_]
        o_ = np.argsort(keye); keye_old, sidee_old = keye[o_], sidee[o_]
        Vel = (X - Xp) / dt * (0.97 if it < move else 0.9)        # settling: calmer
        sp_ = np.linalg.norm(Vel, axis=1); fast = sp_ > VMAX; Vel[fast] *= (VMAX / sp_[fast])[:, None]
        if it % log_every == 0 or it == total - 1:
            st = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1) / L - 1
            log(f"step {it:4d}  moved max {np.linalg.norm(X - X0, axis=1).max() * 100:.1f} cm  length mean {st.mean() * 100:+.2f} % p99 {np.percentile(np.abs(st), 99) * 100:.1f} %  "
                f"(after the solve {st_solve.mean() * 100:+.2f} / {np.percentile(np.abs(st_solve), 99) * 100:.1f})  speed {sp_.mean() * 100:.2f} cm/s  on body {int(on.sum())}  cloth pairs {len(pi)} in touch {n_self}  cg {cg_n}", flush=True)
    return X[inv]


if __name__ == "__main__":
    src, bodyf, dst = sys.argv[1:4]
    ld = lambda f: dict(np.load(f))                          # read whole: the output may be the same file
    D = ld(src) if src.endswith(".npz") else None; G = ld(os.path.join(os.path.dirname(src), "box_mesh.npz"))
    V0 = D["V"] if D is not None else np.load(src)                       # a sim snapshot (snap_058.npy) or draped.npz
    Dm = ld(os.path.join(os.path.dirname(src), "draped.npz")) if D is None else D
    Bs = [np.load(f) for f in bodyf.split(";")]
    shrink = G["shrink"] if "shrink" in G else np.zeros(len(V0))
    Vn = finish(V0, Dm["F"], G["UV"], G["sew"], shrink, [b["V"] for b in Bs], Bs[0]["F"], move=int(os.environ.get("MOVE", 0)),
                steps=int(os.environ.get("STEPS", 120)), bend_cm=float(os.environ.get("BEND_CM", 4.0)), rho=float(os.environ.get("RHO", 0.2)),
                self_h=float(os.environ.get("SELF_MM", 2)) / 1000, mu=float(os.environ.get("MU", 0.4)),
                seam_stiff=float(os.environ.get("SEAM_STIFF", 60)))
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    np.savez(dst, V=Vn, F=Dm["F"], UV=Dm["UV"], sew=Dm["sew"])
    gb = os.path.join(os.path.dirname(dst), "box_mesh.npz")
    if os.path.abspath(gb) != os.path.abspath(os.path.join(os.path.dirname(src), "box_mesh.npz")):
        np.savez(gb, **G)
    print("wrote", dst)
