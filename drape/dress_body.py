"""A body wearing draped trousers, as one closed surface: every torso/leg point pushed out along its normal to just
over the trousers there (their stand-off + GAP). A top draped on this body hangs over the trousers the way a top on
the bare body hangs (closed, two-sided body collider), where settling the top against the trousers' single sheet
trapped part of the tee inside the jeans' waist and held its hem up 10 cm on one side (2026-12-11, out_tee160s/x).
The same push is applied to the other poses of the body (arms differ, torso and legs are the same points).
Usage: python drape/dress_body.py <trousers draped.npz> <body run> <out run> [<body run> <out run> ...]
The first body is the one the trousers were draped on."""
import sys, os, json, shutil
import numpy as np, trimesh
from scipy.spatial import cKDTree

GAP = 0.006   # with 3 mm, jeans showed through a tee at the hip (tee collision distance 3 mm, and the viewer then smoothed 3 mm in)


def dress(BV, BF, lab, J, JF, gap=GAP):
    """displacement (per body point) that puts the body's torso and legs GAP outside the trousers (J, JF)"""
    cov = np.isin(lab, [0, 4, 5]) & (BV[:, 2] < J[:, 2].max() + 0.01)   # torso and legs, up to the trousers' top
    # each covered point goes out along the trousers' own normal at the nearest trousers point, to GAP over them.
    # Pushing along the body's normal left the hollow between the buttocks (the jeans bridge it) and a tee's back hem
    # was drawn into it (out_tee160d, 2026-12-11).
    Jn = trimesh.Trimesh(J, JF, process=False).vertex_normals.copy()
    # outward = away from the nearest torso/leg point (a hand hanging by the hip must not decide it), then one vote
    # per connected piece of the trousers, so a vertex pressed into the skin does not turn its own normal inwards
    cv = np.nonzero(cov)[0]; _, ib = cKDTree(BV[cv]).query(J)
    sgn = np.where(((J - BV[cv[ib]]) * Jn).sum(1) < 0, -1.0, 1.0)
    piece = trimesh.Trimesh(J, JF, process=False)
    for comp in trimesh.graph.connected_components(piece.face_adjacency, nodes=np.arange(len(JF))):
        vs = np.unique(JF[comp]); sgn[vs] = 1.0 if sgn[vs].mean() >= 0 else -1.0
    Jn *= sgn[:, None]
    jt = cKDTree(J); d, i = jt.query(BV)
    s_ = ((BV - J[i]) * Jn[i]).sum(1)
    mv = cov & (d < 0.08) & (s_ < gap)
    need = np.where(mv, gap - s_, 0.0); nrm = Jn[i]
    D = need[:, None] * nrm
    # smooth the push over the body surface (neighbour means, moved points only). Averaging leaves the deepest points
    # (a dent the trousers bridge) short; the second pass below pushes them out again (test_dress_body.py)
    E = np.vstack([BF[:, [0, 1]], BF[:, [1, 2]], BF[:, [2, 0]]])
    for _ in range(3):
        acc = np.zeros_like(D); deg = np.zeros(len(BV))
        np.add.at(acc, E[:, 0], D[E[:, 1]]); np.add.at(deg, E[:, 0], 1)
        D = np.where(mv[:, None], 0.5 * (D + acc / np.maximum(deg, 1)[:, None]), D)
    # second pass, from the trousers to the body: a trousers point that stands proud of every body point's own nearest
    # trousers point (the jeans' side-seam ridge, 2 cm out) was left outside the dressed body and showed through a
    # tee at the hip (out_tee160e, 2026-12-11). Each such point pushes its nearest covered body point (and those
    # within 1 cm fully, less out to 3 cm) out along the body normal until it is GAP inside.
    # pushes go along the bare body's normals: the dressed surface's normals tilt sideways next to a pushed ridge and
    # slid its neighbours along the surface instead of out (test_dress_body.py seed 10)
    Nb = trimesh.Trimesh(BV, BF, process=False).vertex_normals.copy()
    if ((BV - BV.mean(0)) * Nb).sum(1).mean() < 0:
        Nb = -Nb
    # a trousers point may only push body points near its own nearest bare-body point: the inside of one jeans leg is
    # often nearest to the other leg once that is pushed, and pushed the other thigh 10-19 cm across (2026-12-11)
    own = cv[cKDTree(BV[cv]).query(J)[1]]
    for _ in range(6):                       # repeat: after a push, a neighbour pushed less becomes the nearest
        X = BV + D
        ct = cKDTree(X[cv]); dj, kj = ct.query(J); kj = cv[kj]
        exc = ((J - X[kj]) * Nb[kj]).sum(1) + gap
        mine = (lab[kj] == lab[own]) & (np.linalg.norm(BV[kj] - BV[own], axis=1) < 0.03)   # same leg, same place
        todo = np.nonzero((exc > 0.0005) & (dj < 0.08) & mine)[0]
        if not len(todo):
            break
        extra = np.zeros(len(BV))
        for j in todo:
            nb = cv[ct.query_ball_point(X[kj[j]], 0.03)]
            nb = nb[(lab[nb] == lab[own[j]]) & (np.linalg.norm(BV[nb] - BV[own[j]], axis=1) < 0.05)]
            # full push within 1 cm (a ridge narrower than the body's point spacing falls between two points), none at 3
            w = np.clip(1.5 - np.linalg.norm(X[nb] - X[kj[j]], axis=1) / 0.02, 0, 1)
            np.maximum.at(extra, nb, exc[j] * w)
        D += extra[:, None] * Nb
        mv = mv | (extra > 0)
    return D, mv


if __name__ == "__main__":
    low_p = sys.argv[1]; pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
    Jd = np.load(low_p)
    B0 = np.load(os.path.join(pairs[0][0], "fitted.npz"))
    D, mv = dress(B0["V"], B0["F"], B0["lab"], Jd["V"], Jd["F"])
    n_ = np.linalg.norm(D, axis=1)
    if not mv.any():
        sys.exit("no body point is under the trousers: wrong body or trousers?")
    print(f"pushed {int(mv.sum())} body points out: median {np.median(n_[mv]) * 100:.1f} cm, max {n_.max() * 100:.1f} cm")
    for src, dst in pairs:
        S = np.load(os.path.join(src, "fitted.npz"))
        assert len(S["V"]) == len(D) and (S["lab"] == B0["lab"]).all(), f"{src}: not the same body points as {pairs[0][0]}"
        V = S["V"] + D
        os.makedirs(dst, exist_ok=True); np.savez(os.path.join(dst, "fitted.npz"), V=V, F=S["F"], lab=S["lab"])
        if os.path.exists(os.path.join(src, "fit_params2.json")):
            shutil.copy(os.path.join(src, "fit_params2.json"), dst)
        print("wrote", dst)
