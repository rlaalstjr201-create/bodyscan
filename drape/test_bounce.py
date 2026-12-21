"""bounce.py against the textbook: python drape/test_bounce.py [seed]
(1) inside a closed ball of colour c on which light 1 falls everywhere, c / (1 - c) more comes from its own wall, to 3 % a turn (FAULT=once: one turn);
    outside the ball none;
(2) on a floor at distance d from a long wall of height h, lit 1 and of colour c: c (1 - cos(atan(h / d))) / 2 (FAULT=side: the wall's other side);
(3) a point between a white sheet and, behind that, a black one sees the white one (FAULT=far);
(4) samples lie on their faces, none further from the next than asked, each with the corner of its face that weighs most in it;
(5) lit: a sheet in the open gets each lamp's power times the cosine on the side that faces it and nothing on the other; turned any way.
    What is hidden of the sky or the ground is missing, above and below differ, and a lamp behind something gives nothing (FAULT=sun);
(6) evened: an even light stays, a rough one is smoother by half or more, one sheet's light does not get to the next 2 mm away, both sides
    of a seam agree (FAULT=rough), and round a sharp edge nothing goes over (FAULT=bend);
(7) a look that goes through a closed body's skin meets skin as light as the point (FAULT=through); the lamps reach a shallow hollow in
    the body wherever nothing stands in the way (FAULT=coarse);
(8) sent, the whole way: a black body sends a white sheet nothing (2 % at most), the sheet lights the body, and the order they come in changes nothing
    (FAULT=order); the body is taken for closed, the light is evened, no grid cell is left without a sample, enough turns are made (FAULT=open);
(9) a mesh without faces and a normal that is no number stop nothing."""
import inspect
import os
import sys

import numpy as np
import trimesh

import bounce as b

FAULT = os.environ.get("FAULT", "")
if FAULT == "far":      # the last surface that way, not the first
    source = inspect.getsource(b).replace(", cache=True", "").replace("(cache=True)", "")
    way = "                found[i] = s\n                break\n"
    assert way in source
    exec(source.replace(way, "                found[i] = s\n"), b.__dict__)
SQUARE = np.array([[0, 1, 2], [0, 2, 3]])


def sheet(w, h, z):
    return np.array([[-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]], float)


def looked(P, N, V, F, VN, n=400):
    S, owner = b.samples(V, F, b.CELL * 0.8)
    D = b.directions(n)
    first = b.first_seen(S, P, N, D, b.CELL)
    seen = b.turned_to(first, owner, VN, D)
    return (np.where(seen >= 0, seen ^ 1, -1) if FAULT == "side" else seen), D


def ball(r):
    s = trimesh.creation.icosphere(subdivisions=4, radius=r.uniform(0.1, 0.2))
    V, N, c = np.array(s.vertices), np.array(s.vertex_normals), r.uniform(0.2, 0.9)
    seen, D = looked(V, N, V, np.array(s.faces), N, 192)
    keep, b.TURNS = b.TURNS, 1 if FAULT == "once" else 120
    got = b.turns(seen, N, D, np.ones((len(V), 2)), np.full((len(V), 3), c))
    b.TURNS = keep
    sum_ = np.median(got[:, 1])      # per turn: what a turn loses to the grid adds up over the turns
    assert abs(sum_ / (1 + sum_) / c - 1) < 0.03, f"(1) in a ball of {c:.2f}: {sum_:.2f}, textbook {c / (1 - c):.2f}"
    assert got[:, 0].max() < 0.05 * c / (1 - c), "(1) light from outside the ball's own wall"


def wall(r, R):
    h, c, d = r.uniform(0.05, 0.2), r.uniform(0.2, 0.9), r.uniform(0.05, 0.2, 6)
    V = np.array([[0, -1.2, 0], [0, 1.2, 0], [0, 1.2, h], [0, -1.2, h]], float)
    P, N = np.c_[d, np.zeros(6), np.zeros(6)], np.tile([0.0, 0, 1], (6, 1))
    seen, D = looked(P @ R.T, N @ R.T, V @ R.T, SQUARE, np.tile([1.0, 0, 0], (4, 1)) @ R.T)
    glow = np.zeros((4, 2, 3))
    glow[:, 0] = c
    got, want = b.gathered(seen, N @ R.T, D, glow)[:, 0, 0], c * (1 - np.cos(np.arctan(h / d))) / 2
    assert np.abs(got - want).max() < 0.03, f"(2) wall {h:.2f} at {d.round(2)}: {got.round(3)}, textbook {want.round(3)}"


def sheets(r, R):
    gap = r.uniform(0.03, 0.06)
    V = np.vstack([sheet(0.4, 0.4, gap), sheet(0.4, 0.4, gap + 0.05)])
    F, N = np.vstack([SQUARE, SQUARE + 4]), np.tile([0.0, 0, 1], (8, 1))
    P, up = np.zeros((1, 3)), np.array([[0.0, 0, 1]])
    seen, D = looked(P @ R.T, up @ R.T, V @ R.T, F, N @ R.T)
    glow = np.zeros((8, 2, 3))
    glow[:4] = 1
    got = b.gathered(seen, up @ R.T, D, glow)[0, 0, 0]
    assert got > 0.9, f"(3) under a white sheet {got:.2f} of its light arrives"


def points(r):
    V, F = r.uniform(-0.1, 0.1, (30, 3)), np.arange(30).reshape(-1, 3)
    S, owner = b.samples(V, F, 0.01)
    face = owner // 3
    T = V[F][face]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    assert np.abs(((S - T[:, 0]) * n).sum(1)).max() < 1e-9, "(4) a sample off its face"
    weight = np.array([np.linalg.lstsq(np.vstack([t.T, np.ones(3)]), np.r_[s, 1], rcond=None)[0] for t, s in zip(T[::50], S[::50])])
    assert (weight[np.arange(len(weight)), owner[::50] % 3] > weight.max(1) - 1e-6).all(), "(4) a corner that is not near"
    for f in range(10):
        tree = trimesh.proximity.cKDTree(S[face == f])
        try_ = r.dirichlet([1, 1, 1], 200) @ V[F[f]]
        assert tree.query(try_)[0].max() < 0.013, "(4) a bare place on a face"


def smooth(r):
    grid = trimesh.creation.box([0.1, 0.1, 0.002]).subdivide_to_size(0.004)
    V, F = np.array(grid.vertices), np.array(grid.faces)
    flat = np.abs(V[F][:, :, 2] - V[F][:, :1, 2]).max(1) < 1e-9      # the two sheets, without the rim between them
    F = F[flat]
    top = V[:, 2] > 0
    N = np.tile([0.0, 0, 1], (len(V), 1)) * np.where(top, 1, -1)[:, None]
    assert np.allclose(b.evened(V, F, N, np.full((len(V), 2, 3), 0.7)), 0.7), "(6) an even light changed"
    two = b.evened(V, F, N, np.where(top, 1.0, 0.0)[:, None])[:, 0]
    assert np.allclose(two, top), "(6) light went from one sheet to the next"
    rough = r.normal(1, 0.1, (len(V), 1))
    used = np.unique(F)      # the rim's own points hang on no face
    got = (rough if FAULT == "rough" else b.evened(V, F, N, rough))[used]
    assert got.std() < 0.5 * rough.std() and abs(got.mean() - rough[used].mean()) < 0.01, "(6) as rough as before"
    twice = np.vstack([V, V])
    got = b.evened(twice, np.vstack([F, F[::2] + len(V)]), np.vstack([N, N]), r.normal(1, 0.1, (len(twice), 1)))
    assert np.allclose(got[: len(V)], got[len(V):]), "(6) a step at a seam"
    turn = np.radians(np.r_[np.zeros(9), np.arange(0, 181, 30), np.full(9, 180)])      # a hem: down, round in steps of 30 degrees, up
    down = np.r_[np.arange(-9, 0) * 0.0025, np.zeros(7), np.arange(-1, -10, -1) * 0.0025] + 0.001 * np.sin(turn)
    k, m = len(turn), 20
    V = np.array([[0.0025 * i, -down[j], 0.001 * np.cos(turn[j])] for i in range(m) for j in range(k)])
    N = np.tile(np.c_[0 * turn, -np.sin(turn), np.cos(turn)], (m, 1))
    at = np.add.outer(np.arange(m - 1) * k, np.arange(k - 1)).ravel()
    F = np.vstack([np.c_[at, at + 1, at + k], np.c_[at + 1, at + k + 1, at + k]])
    keep, b.BEND = b.BEND, 0.8 if FAULT == "bend" else b.BEND
    got = b.evened(V, F, N, np.tile(turn < 1.5, m)[:, None] * 1.0)[:, 0].reshape(m, k)
    b.BEND = keep
    assert got[:, turn > 1.6].max() < 1e-9 and got[:, turn < 1.5].min() > 0.999, f"(6) round the edge: {got[5].round(2)}"


def skin(r):
    """(7)"""
    N, D = np.array([[0.0, 0, 1], [0, 0, 1]]), np.array([[0.0, 0, 1], [0, 0, -1]])
    first = np.array([[1, -1], [-1, 0]])      # upwards the first point meets the second's inner side, downwards the second the first's outer one
    got = b.turned_to(first, np.array([0, 1]), N, D, None if FAULT == "through" else np.array([True, True]))
    assert got.tolist() == [[0, -1], [-1, 0]], f"(7) {got.tolist()}"
    ball = trimesh.creation.icosphere(subdivisions=5, radius=r.uniform(0.01, 0.015))      # a hollow as an eye's: the lower inner half of a small ball
    V, F, inward = np.array(ball.vertices), np.array(ball.faces), -np.array(ball.vertex_normals)
    F = F[V[F][:, :, 1].max(1) < -0.002]
    P = V[np.unique(F)]
    cell = b.CELL if FAULT == "coarse" else b.LAMP_CELL
    free = b.first_seen(b.samples(V, F, cell * 0.8)[0], P, inward[np.unique(F)], np.array([[0.0, 1, 0]]), cell) < 0
    assert free.mean() > 0.97, f"(7) a lamp straight above reaches {100 * free.mean():.0f} % of an open hollow"


def lamps(r):
    n = r.normal(size=3)
    n /= np.linalg.norm(n)
    P, N = np.zeros((1, 3)), n[None]
    at = r.normal(size=(3, 3)) * 3 + [0, 0.9, 0]
    power, away = r.uniform(1, 3, 3), np.array([[9.0, 9, 9], [9.1, 9, 9], [9, 9.1, 9]])
    D = b.directions(192)
    got = b.lit(P, N, np.full((192, 1), -1), D, [[*a, p, 1] for a, p in zip(at, power)], (1.0, 1.0, 0.5), away)[0]
    L = (at - [0, 0.9, 0]) / np.linalg.norm(at - [0, 0.9, 0], axis=1)[:, None]
    want = [0.5 + (power * np.maximum(k * L @ n, 0)).sum() for k in (1, -1)]
    assert np.abs(got - want).max() < 1e-6, f"(5) {got}, by hand {want}"


def whole(r):
    box = trimesh.creation.box([0.06, 0.06, 0.06]).subdivide_to_size(0.02)
    grid = trimesh.creation.box([0.1, 0.1, 0.002]).subdivide_to_size(0.02)
    F = np.array(grid.faces)
    F = F[np.array(grid.vertices)[F][:, :, 2].min(1) > 0]      # one sheet, its outer side up
    body = (np.array(box.vertices), np.array(box.faces), np.array(box.vertex_normals), (0, 0, 0), True)
    cloth = (np.array(grid.vertices) + [0, 0, 0.05], F, np.tile([0.0, 0, 1], (len(grid.vertices), 1)), r.uniform(0.5, 0.9, 3), False)
    one = b.sent([body, cloth], [[0, 0.9, 3, 2, 1]], (1.0, 0.6, 0.6))
    two = b.sent([cloth, body], [[0, 0.9, 3, 2, 1]], (1.0, 0.6, 0.6))[:: 1 if FAULT == "order" else -1]
    assert all(x.shape == y.shape and np.allclose(x, y) for x, y in zip(one, two)), "(8) another order, another light"
    top = body[0][:, 2] > 0.029
    back = one[1][np.unique(F)].max()      # at the box's corners a look may end on its inside and count as the sheet's own light
    assert back < 0.02 and one[0][top, 0].mean() > 0.05, f"(8) the black body sends {back:.3f} back"


def shade(r, R):
    """(5): the axes of a turned room are the ways to three lamps, the first behind a small plate"""
    n = r.normal(size=3)
    while np.abs(R.T @ n).min() < 0.2 * np.linalg.norm(n):
        n = r.normal(size=3)
    n /= np.linalg.norm(n)
    plate = 0.1 * R[:, 0] + np.stack(np.meshgrid(*[np.arange(-8, 9) * 0.0005] * 2), -1).reshape(-1, 2) @ R[:, 1:].T
    D, power, (above, below, round_) = b.directions(192), r.uniform(1, 3, 3), r.uniform(0.2, 1, 3)
    hidden = r.random(192) < 0.4
    first = np.where(hidden, 0, -1)[:, None]
    lamps_ = [[*(3 * R[:, j] + [0, 0.9, 0]), power[j], 1] for j in range(3)]
    if FAULT == "sun":
        plate = plate + 1
    got = b.lit(np.zeros((1, 3)), n[None], first, D, lamps_, (above, below, round_), plate)[0]
    for k, m in enumerate((n, -n)):
        c = np.maximum(D @ m, 0)
        want = round_ * (above * (1 + m[1]) + below * (1 - m[1])) / 2 * c[~hidden].sum() / c.sum() + power[1:] @ np.maximum(R[:, 1:].T @ m, 0)
        assert abs(got[k] - want) < 1e-6, f"(5) side {k}: {got[k]:.3f}, by hand {want:.3f}"


def gentle(r):
    """(6) a fold of 15 degrees a step is still evened"""
    turn = np.radians(np.arange(0, 91, 15))
    V = np.array([[0.0025 * i, 0.01 * np.sin(a), 0.01 * np.cos(a)] for i in range(2) for a in turn])
    N, at = np.tile(np.c_[0 * turn, np.sin(turn), np.cos(turn)], (2, 1)), np.arange(6)
    F = np.vstack([np.c_[at, at + 1, at + 7], np.c_[at + 1, at + 8, at + 7]])
    got = b.evened(V, F, N, np.tile(turn < 0.7, 2)[:, None] * 1.0)[:, 0]
    assert 0.05 < got.min() and got.max() < 0.95, f"(6) a soft fold is cut: {got.round(2)}"


def joined(r):
    """(8) what sent hands on, and (9)"""
    ball_ = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    V, F, N = np.array(ball_.vertices), np.array(ball_.faces), np.array(ball_.vertex_normals)
    N[5] = np.nan
    two = [(V, F, N, (1, 0.5, 0.2), FAULT != "open"), (V + [0.12, 0, 0], F, N, (0.8, 0.8, 0.8), False), (V[:4], F[:0], N[:4], (1, 1, 1), False)]
    keep, even, solids, gaps = (b.turned_to, b.samples), b.EVEN, [], []
    b.turned_to = lambda *a: (solids.append(a[4]), keep[0](*a))[1]
    b.samples = lambda V, F, gap: (gaps.append(gap), keep[1](V, F, gap))[1]
    try:
        got = b.sent(two, [[0, 0.9, 3, 2, 1]], (1.0, 0.6, 0.6))
        b.EVEN = 0
        rough = b.sent(two, [[0, 0.9, 3, 2, 1]], (1.0, 0.6, 0.6))
    finally:
        (b.turned_to, b.samples), b.EVEN = keep, even
    assert solids[0].tolist() == [True] * len(V) + [False] * (len(V) + 4), "(8) the closed body is not told"
    assert min(gaps) < b.LAMP_CELL and sorted(gaps)[len(gaps) // 2] < b.CELL and 0.9 ** b.TURNS < 0.05, "(8) grid cells without a sample, or few turns"
    assert np.abs(got[0] - rough[0]).max() > 1e-4, "(8) the light is not evened"
    assert all(np.isfinite(x).all() for x in got) and got[2].shape == (4, 2, 3) and got[1].max() > 0.01, "(9) no light"
    assert b.sent(two[2:], [[0, 0.9, 3, 2, 1]], (1.0, 0.6, 0.6))[0].tolist() == np.zeros((4, 2, 3)).tolist(), "(9) light without a surface"


def main(seed):
    for case in range(3):
        r = np.random.default_rng(50 * seed + case)
        R = trimesh.transformations.random_rotation_matrix(r.random(3))[:3, :3]
        ball(r)
        wall(r, R)
        sheets(r, R)
        points(r)
        lamps(r)
        smooth(r)
        skin(r)
        whole(r)
        shade(r, R)
        gentle(r)
        joined(r)
    print(f"seed {seed}: ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
