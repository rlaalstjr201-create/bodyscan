"""Flesh gives way to cloth in the armpit: soft_armpit.pressed(V, F, arm) -> V.
Where the arm hangs, its skin and the side's lie within a few mm of each other for some cm below the armpit. On a person the sleeve goes in there and
the flesh gives; the solver's body is stone, and cloth between two faces of it with no room stops the solver (a tee M on 170 cm, 80 kg: its under-arm
seam lay where the gap was 1 to 5 mm; size L, 4 cm lower, where it was 13, went on. exp/pinch.py, 2026-12-23). So both faces go in, each by half of
what is missing of ROOM: 5 mm where they touch. ROOM is chosen, not measured."""
import numpy as np
import trimesh
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

ROOM = 0.010      # m
ROUNDS = 10
FOLD = 45              # deg the angle between two neighbouring faces may grow: two that turn opposite ways, each under TILT, made a crease
TILT = 60              # deg a face may turn: at the join of arm and side the two ways meet, and pressed in full its faces turned over
AT = (0.60, 0.82)      # shares of the height between which an armpit lies; a hand by the hip is not one


def facing(V, N, arm, on):
    """m from each point of `on` to the nearest skin it looks at across the air, arm to trunk or trunk to arm; inf where there is none within ROOM"""
    P, n, a_arm = V[on], N[on], arm[on]
    pairs = cKDTree(P).query_pairs(ROOM * 1.2, output_type="ndarray")
    pairs = pairs[a_arm[pairs[:, 0]] != a_arm[pairs[:, 1]]]
    a, b = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    d = P[b] - P[a]
    deep = (d * n[a]).sum(1)
    beside = np.linalg.norm(d - deep[:, None] * n[a], axis=1)      # the skin's points are 8 mm apart: the one across is not straight across
    # below 0: skin already through the skin across. Left out, the join kept 166 crossings of 198 on a body of 167 cm; pushed apart too, 28
    ok = (deep > -0.012) & (beside < 0.007) & ((n[a] * n[b]).sum(1) < -0.3)
    out = np.full(len(P), np.inf)
    np.minimum.at(out, a[ok], np.maximum(deep[ok], 0))
    return out


def neighbours(F, n):
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    A.data[:] = 1
    return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def tilted(V, W, F):
    """the points of the faces that turn more than TILT from V to W, and of the edges that fold by more than FOLD"""
    a, b = (np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]) for X in (V, W))
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)
    m, n = (trimesh.Trimesh(X, F, process=False) for X in (V, W))
    edges = m.face_adjacency_edges[n.face_adjacency_angles - m.face_adjacency_angles > np.radians(FOLD)]
    return np.unique(np.r_[F[c < np.cos(np.radians(TILT))].ravel(), edges.ravel()])


def pressed(V, F, arm):
    """arm: True for each point of an arm"""
    H, low = np.ptp(V[:, 2]), V[:, 2].min()
    z = (V[:, 2] - low) / H
    on = np.nonzero((z > AT[0]) & (z < AT[1]))[0]
    N = trimesh.Trimesh(V, F, process=False).vertex_normals
    miss = np.zeros(len(V))
    miss[on] = np.maximum((ROOM - facing(V, N, arm, on)) / 2, 0)
    A = neighbours(F, len(V))
    want = -N * miss[:, None]
    held = miss > 0
    go = want
    for _ in range(ROUNDS):      # the skin round the pressed place slopes down to it; where arm and side join, their two ways even out to none
        go = 0.5 * go + 0.5 * (A @ go)
        go[held] = 0.5 * go[held] + 0.5 * want[held]
    for _ in range(20):
        bad = tilted(V, V + go, F)
        if not len(bad):
            break
        less = np.ones(len(V))
        less[bad] = 0
        go = go * (0.5 + 0.5 * (A @ less))[:, None]      # less where they are, and a little less beside them
    return V + go
