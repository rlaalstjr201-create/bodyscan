"""The turned edge of a garment, for the viewer only: the cloth solver's cloth is a sheet without thickness, so collar, cuffs and hem ended like paper
("stiff card", "skin cuts across its edge", blind judges, 2026-12-12). Real ones are folded double and round. The surface itself is not touched."""
import numpy as np
from scipy.spatial import cKDTree
BACK = 0.005      # how far the fold's inner side runs back under the cloth (m)


def stand_out(V, N, uv, high):
    """points V (m) of the cloth, moved along their normals N by as much as what is sewn on or folded there stands out: high, cm, a picture laid over the texture (uv). Points in the
    same place (a seam's two sides) go together, by their mean; nowhere is the cloth pressed in"""
    from scipy.ndimage import map_coordinates
    up = np.maximum(map_coordinates(high, [(1 - uv[:, 1]) * high.shape[0] - 0.5, uv[:, 0] * high.shape[1] - 0.5], order=1, mode="nearest"), 0) / 100
    _, w = np.unique(np.round(V, 6), axis=0, return_inverse=True); w = w.ravel(); return V + N * (np.bincount(w, up) / np.bincount(w))[w][:, None]


def room(V, p, m, thick, w, e):
    """the thickness the fold may have at each open-edge point p (normals m): where another layer of cloth lies close under the edge (a crumpled cuff),
    four fifths of the gap. At 4 mm everywhere the knit's fold came out through the layer below, like torn scraps (blind judge, 2026-12-13). Evened along
    the edges e. w: welded index of V. Another layer is cloth that lies steeper than 25 degrees under the edge point: its own sheet bends less than that"""
    t = np.full(w.max() + 1, thick); T = cKDTree(V)
    for k, near in enumerate(T.query_ball_point(V[p], 1.6 * thick + 0.003)):
        d = V[near] - V[p[k]]; h = -(d @ m[k]); side = np.linalg.norm(d + h[:, None] * m[k], axis=1); other = h[(h > 0.47 * side) & (h > 0.0003)]
        if len(other):
            t[w[p[k]]] = min(t[w[p[k]]], 0.8 * other.min())
    a, b = w[e].T
    for _ in range(40):      # from a narrow place the fold grows by no more than 0.3 of the way along the edge
        d = 0.3 * np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); old = t.copy(); np.minimum.at(t, a, old[b] + d); np.minimum.at(t, b, old[a] + d)
    return t[w[p]][:, None]


def roll(V, F, N, thick, steps=6):
    """a fold `thick` (m; less where the garment's next layer leaves no room) round along every open edge of the cloth V, F with outward normals N: from the edge out, under, and back to the cloth's inner
    side. Points in the same place are the same place of a seam. Returns (V, F, N, src): src is the old point each point takes its colour from."""
    _, w = np.unique(np.round(V, 6), axis=0, return_inverse=True); w = w.ravel(); e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = e[w[e[:, 0]] != w[e[:, 1]]]
    _, i, c = np.unique(np.sort(w[e], 1), axis=0, return_inverse=True, return_counts=True); e = e[c[i.ravel()] == 1]      # sides of one face only
    if not len(e) or thick <= 0:
        return V, F, N, np.arange(len(V))
    n = w.max() + 1; Nw = np.zeros((n, 3)); np.add.at(Nw, w, N); Nw /= np.linalg.norm(Nw, axis=1)[:, None] + 1e-12; t = V[e[:, 1]] - V[e[:, 0]]; t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
    out = np.zeros((n, 3)); [np.add.at(out, w[e[:, k]], np.cross(t, Nw[w[e[:, k]]])) for k in (0, 1)]; out -= (out * Nw).sum(1)[:, None] * Nw; out /= np.linalg.norm(out, axis=1)[:, None] + 1e-12      # away from the cloth, in its plane
    p = np.unique(e); at = np.full(len(V), -1); at[p] = np.arange(len(p)); o, m = out[w[p]], Nw[w[p]]; thick = room(V, p, m, thick, w, e); r = thick / 2; rings = []
    for a in np.linspace(0, np.pi, steps + 1)[1:]:
        rings.append((V[p] + r * np.sin(a) * o - r * (1 - np.cos(a)) * m, np.cos(a) * m + np.sin(a) * o))
    rings += [(V[p] - BACK * o - thick * m, -m), (V[p] - (BACK + thick) * o - 0.0002 * m, -m)]
    G = [F]; a, b = e.T; row = lambda k, q: q if k == 0 else len(V) + (k - 1) * len(p) + at[q]
    for k in range(len(rings)):      # the next ring lies on the far side of the edge a-b from the face: a, its next, b
        a0, b0, a1, b1 = row(k, a), row(k, b), row(k + 1, a), row(k + 1, b); G += [np.c_[a0, a1, b0], np.c_[b0, a1, b1]]
    return np.vstack([V] + [x for x, _ in rings]), np.vstack(G), np.vstack([N] + [x for _, x in rings]), np.r_[np.arange(len(V)), np.tile(p, len(rings))]
