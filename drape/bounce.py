"""The light that reaches a point from the cloth and the skin it sees, after any number of turns between them (radiosity). Before, the viewer
guessed it from the share of the sky a point sees: a narrow gap at the armpit got none and was speckled black, a half-open fold got up to
1.3 times too much (code review and blind judges, 2026-12-21).

    sent(meshes, lamps, round_) -> for each mesh (points, 2, 3): light falling on its outer and on its inner side, red, green, blue"""
import numpy as np
from numba import njit, prange

from open_sky import directions

CELL = 0.004      # m: the grid each direction's first hit is looked up in
LAMP_CELL = 0.0015      # and for the lamps, only a few directions: at 4 mm a face's own hollows hid the lamps from it (code review, 2026-12-22)
BEND = 0.9      # cosine: over a sharper turn, as round a hem's edge (rolled in steps of 30 degrees, 0.866), no light is evened out
NEAR, EVEN = 0.01, 12      # m, and how often: over the cloth's 2.5 mm edges about 8 mm
OWN = 0.4      # of a cell: what lies nearer than this to the plane of the point's own surface is that surface
TURNS = 30      # light goes to and fro; at a colour of 0.9 what is left after these is 4 % of the last


def samples(V, F, gap):
    """points on every face at most about `gap` apart, and for each the corner of its face nearest to it"""
    if not len(F):
        return np.zeros((0, 3)), np.zeros(0, int)
    corners = V[F]
    parts = np.ceil(np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2).max(1) / gap).astype(int).clip(1)
    points, owner = [], []
    for k in np.unique(parts):
        f = np.flatnonzero(parts == k)
        i, j = (x.ravel() for x in np.meshgrid((np.arange(k) + 1 / 3) / k, (np.arange(k) + 1 / 3) / k))
        inside = i + j < 1
        w = np.c_[1 - i - j, i, j][inside]
        points.append(np.einsum("sc,fcx->fsx", w, corners[f]).reshape(-1, 3))
        owner.append(F[f][:, w.argmax(1)].ravel())
    return np.vstack(points), np.concatenate(owner)


@njit(cache=True)
def one_way(S, P, N, d, cell, found):
    """first_seen for one direction"""
    e = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.7 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, e)
    u /= np.sqrt((u * u).sum())
    w = np.cross(d, u)
    a, b, h = across(S, u, w, d)
    pa, pb, ph = across(P, u, w, d)
    a0, b0, h0 = min(a.min(), pa.min()), min(b.min(), pb.min()), min(h.min(), ph.min()) - 1.0
    wide = int((max(b.max(), pb.max()) - b0) / cell) + 1
    deep = max(h.max(), ph.max()) - h0 + 1.0      # key: the cell, and how far along the direction as its fraction
    key = np.floor((a - a0) / cell) * wide + np.floor((b - b0) / cell) + (h - h0) / deep
    order = np.argsort(key)
    key = key[order]
    for i in range(len(P)):
        side = 1.0 if N[i, 0] * d[0] + N[i, 1] * d[1] + N[i, 2] * d[2] > 0 else -1.0
        home = np.floor((pa[i] - a0) / cell) * wide + np.floor((pb[i] - b0) / cell)
        k = np.searchsorted(key, home + (ph[i] - h0) / deep)
        while k < len(key) and key[k] < home + 1:
            s = order[k]
            off = (S[s, 0] - P[i, 0]) * N[i, 0] + (S[s, 1] - P[i, 1]) * N[i, 1] + (S[s, 2] - P[i, 2]) * N[i, 2]
            if off * side > OWN * cell:
                found[i] = s
                break
            k += 1


@njit(parallel=True, cache=True)
def first_seen(S, P, N, D, cell):
    """(direction, point): the number of the first sample the point sees that way, -1 for the open"""
    out = np.full((len(D), len(P)), -1, np.int32)
    for q in prange(len(D)):
        one_way(S, P, N, D[q], cell, out[q])
    return out


@njit(cache=True)
def across(X, u, w, d):
    a, b, h = np.empty(len(X)), np.empty(len(X)), np.empty(len(X))
    for i in range(len(X)):
        a[i] = X[i, 0] * u[0] + X[i, 1] * u[1] + X[i, 2] * u[2]
        b[i] = X[i, 0] * w[0] + X[i, 1] * w[1] + X[i, 2] * w[2]
        h[i] = X[i, 0] * d[0] + X[i, 1] * d[1] + X[i, 2] * d[2]
    return a, b, h


@njit(parallel=True, cache=True)
def gathered(seen, N, D, glow):
    """(point, side, colour): the cosine-weighted mean of what the seen samples send. seen: twice the seen point's number, and its side; -1 the open"""
    out = np.zeros((len(N), 2, 3))
    for i in prange(len(N)):
        whole = np.zeros(2)
        for q in range(len(D)):
            c = N[i, 0] * D[q, 0] + N[i, 1] * D[q, 1] + N[i, 2] * D[q, 2]
            side = 0 if c > 0 else 1
            whole[side] += abs(c)
            if seen[q, i] >= 0:
                out[i, side] += abs(c) * glow[seen[q, i] // 2, seen[q, i] % 2]
        for side in range(2):
            out[i, side] /= max(whole[side], 1e-9)
    return out


def turned_to(first, owner, N, D, solid=None):
    """what first_seen found, as twice the point's number and the side that is turned to the one who looks (1: the inner). solid: the points
    of closed bodies, whose inside nobody sees: a look that ends there went through skin too near to be told from the point's own, and is
    taken to have met skin as light as the point itself"""
    v = owner[np.maximum(first, 0)]
    inner = np.stack([(N[v[q]] @ D[q]) > 0 for q in range(len(D))])
    seen = np.where(first < 0, -1, 2 * v + inner)
    if solid is not None:
        own = 2 * np.arange(len(N)) + ((N @ D.T).T < 0)
        seen = np.where((first >= 0) & inner & solid[v], own, seen)
    return seen.astype(np.int32)


def lit(P, N, first, D, lamps, round_, fine):
    """(point, side): what falls on each side straight from the lamps and from all round"""
    side = np.array([1.0, -1.0])
    out = np.zeros((len(P), 2))
    c = np.abs(N @ D.T)
    for k in range(2):
        faces = (N @ D.T) * side[k] > 0
        up = round_[1] + (round_[0] - round_[1]) * (N[:, 1] * side[k] + 1) / 2      # as three.js has it, by the way the point faces
        out[:, k] = round_[2] * up * (c * faces * (first.T < 0)).sum(1) / np.maximum((c * faces).sum(1), 1e-9)
    L = np.array([x[:3] for x in lamps], float) - [0, 0.9, 0]      # they all look at the middle of the body
    L /= np.linalg.norm(L, axis=1)[:, None]
    free = first_seen(fine, P, N, L, LAMP_CELL) < 0
    for j, lamp in enumerate(lamps):
        out += lamp[3] * np.maximum((N @ L[j])[:, None] * side, 0) * free[j][:, None]
    return out


def turns(seen, N, D, straight, colour):
    """the light sent on, turn after turn: straight (point, side) falls on every point first, colour (point, 3) is what it sends back"""
    sent_ = np.zeros((len(N), 2, 3))
    for _ in range(TURNS):
        sent_ = gathered(seen, N, D, (straight[..., None] + sent_) * colour[:, None])
    return sent_


def evened(V, F, N, x):
    """x (point, ...) evened out along the surface over about NEAR: the grid leaves blotches a blind judge saw. Points at one place (a seam)
    are one. Edges much longer than NEAR carry nothing over, nor do those round a sharp turn: the inside of a hem got the outside's light"""
    from scipy.sparse import coo_matrix
    if not len(F):
        return x
    place = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].ravel()
    n = place.max() + 1
    edge = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.exp(-((np.linalg.norm(V[edge[:, 0]] - V[edge[:, 1]], axis=1) / NEAR) ** 2))
    turn = np.stack([np.bincount(place, N[:, k], n) for k in range(3)], 1)[place]
    turn /= np.maximum(np.linalg.norm(turn, axis=1), 1e-9)[:, None]
    w[(turn[edge[:, 0]] * turn[edge[:, 1]]).sum(1) < BEND] = 0
    a, b = place[edge].T
    A = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    whole = np.asarray(A.sum(1)).ravel() + 1
    flat = x.reshape(len(x), -1)
    y = np.stack([np.bincount(place, flat[:, k], n) for k in range(flat.shape[1])], 1) / np.bincount(place, minlength=n)[:, None]
    for _ in range(EVEN):
        y = (y + A @ y) / whole[:, None]
    return y[place].reshape(x.shape)


def sent(meshes, lamps, round_, n=192):
    """meshes: [(V, F, N, colour linear, one (3,) or each point's (n, 3), a closed body?), ...] in metres. round_: the light from above, from below, its power"""
    starts = np.cumsum([0] + [len(m[0]) for m in meshes])
    P, N = (np.vstack([np.asarray(m[k], float) for m in meshes]) for k in (0, 2))
    N = np.nan_to_num(N)      # one normal that is no number made the whole page's light none (code review, 2026-12-22)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    colour = np.vstack([np.broadcast_to(np.asarray(m[3], float), (len(m[0]), 3)) for m in meshes])
    parts = [samples(np.asarray(m[0], float), np.asarray(m[1], int), CELL * 0.8) for m in meshes]
    S, owner = np.vstack([p[0] for p in parts]), np.concatenate([p[1] + a for p, a in zip(parts, starts)])
    if not len(S):      # no surface anywhere
        return [np.zeros((len(m[0]), 2, 3)) for m in meshes]
    D = directions(n)
    first = first_seen(S, P, N, D, CELL)
    solid = np.concatenate([np.full(len(m[0]), bool(m[4])) for m in meshes])
    fine = np.vstack([samples(np.asarray(m[0], float), np.asarray(m[1], int), LAMP_CELL * 0.8)[0] for m in meshes])
    out = turns(turned_to(first, owner, N, D, solid), N, D, lit(P, N, first, D, lamps, round_, fine), colour)
    return [evened(np.asarray(m[0], float), np.asarray(m[1], int), N[a:b], out[a:b]) for m, a, b in zip(meshes, starts, starts[1:])]
