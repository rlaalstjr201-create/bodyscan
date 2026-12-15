"""Property test of wrap_sleeve.py on random bent arms and random sleeves (width, length, height of the cap):
  (1) the upper seam's two sides lie 4 mm apart, above every point of the arm beneath them
  (2) the whole arm is inside the sleeve, the cloth nowhere nearer to it than 5 mm
  (3) no edge is longer than in the flat or shorter than its chord on the roll; nothing crosses; the body panels are not reached
  (4) on sleeves that narrow to a cuff: either the arm lies above the open lower edges from the under-arm to the cuff, seen
      in slices of the placed sleeve itself, or the sleeve is refused; and the place
      found is within 6 mm of the best that a search from four other starts finds
Run: PYTHONPATH=".pylib;drape" python drape/gpu/test_wrap_sleeve.py [seed]     FAULT=low|tight|near|apart|high|silent plants a fault"""
import os
import sys
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import quality_gate as q
import wrap_sleeve


def start_faults(P, Q, skin, arm):
    """what is wrong with a sleeve's start. P, Q: the two sides of the upper seam, points in pairs; skin: its points; arm"""
    top = 0.5 * (P + Q)
    order = np.abs(top[:, 0]).argsort()
    a, b = top[order[0]], top[order[-1]]
    along = (b - a) / np.linalg.norm(b - a)
    up = np.array([0, 0, 1.0]) - along[2] * along
    up = up / np.linalg.norm(up)
    front = np.cross(along, up)
    wall = np.c_[(skin - a) @ front, (skin - a) @ up]
    at = (arm - a) @ along
    arm = arm[(at > 0) & (at < (b - a) @ along)]
    inner = np.c_[(arm - a) @ front, (arm - a) @ up]
    middle = np.array([0, -np.ptp(wall[:, 0]) / 2])
    reach, begins = np.linalg.norm(inner - middle, axis=1).max(), np.linalg.norm(wall - middle, axis=1).min()
    out = []
    if np.linalg.norm(P - Q, axis=1).max() > 0.006:
        out.append(f"upper seam open by {1000 * np.linalg.norm(P - Q, axis=1).max():.0f} mm")
    if inner[:, 1].max() > -0.005:
        out.append(f"the arm rises to {100 * inner[:, 1].max():.1f} cm of the upper seam")
    if reach > begins - 0.005:
        out.append(f"the arm reaches {100 * reach:.1f} cm from the middle, the sleeve begins at {100 * begins:.1f}")
    return out


def bent_arm(r, side, much=0.25, thick=0.055, wrist=0.03):
    """a thin arm from the shoulder out, sloping down, bent at the elbow to the front by up to `much`, round"""
    n, m = 60, 16
    t = np.linspace(0, 1, n)
    bend = np.maximum(t - 0.5, 0)
    mid = np.c_[side * (0.1 + 0.62 * t), 0.02 - r.uniform(0, much) * bend, 1.4 - r.uniform(0, 0.25) * t]
    thick = thick - (thick - wrist) * t
    turn = np.linspace(0, 2 * np.pi, m, endpoint=False)
    ring = np.c_[np.zeros(m), np.cos(turn), np.sin(turn)]
    return (mid[:, None] + thick[:, None, None] * ring).reshape(-1, 3)


def panel(side, y, width, long_, cap, step=0.02):
    """a flat upright half sleeve, its arm hole's edge slanted: the cap stands `cap` further in than the under-arm"""
    nx, ny = int(long_ / step), int(width / step)
    u, v = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    x = cap * v + (long_ - cap * v) * u
    P = np.c_[side * (0.2 + x).ravel(), np.full(x.size, y), (1.5 - width * v).ravel()]
    i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return P, np.r_[np.c_[a, b, d], np.c_[a, d, c]], i[0]


def arm_over_edges(new, arm, side, under):
    """how far the arm's lowest point lies above the placed sleeve's lowest, at the worst slice across x, m. `under`: the
    |x| of the under-arm: nearer in there is no lower seam"""
    worst = np.inf
    for x in np.arange(under + 0.03, np.abs(new[:, 0]).max() - 0.03, 0.02):
        a, s = (P[np.abs(P[:, 0] * side - x) < 0.012, 2] for P in (arm, new))
        if len(a) and len(s):
            worst = min(worst, a.min() - s.min())
    return worst


def best_of(arm, a, b, radius, score, r):
    """the highest score from four random starts"""
    move = lambda q: (a + [0, q[0], q[1]], b + [0, q[2], q[3]])
    cost = lambda q: -score(*move(q)) + 100 * max(wrap_sleeve.far(arm, *move(q)) - (radius - wrap_sleeve.ROOM), 0)
    how = dict(xatol=1e-5, fatol=1e-5, maxiter=800)
    return max(-minimize(cost, r.uniform(-0.02, 0.02, 4), method="Nelder-Mead", options=how).fun for _ in range(4))


def cuffs(seed, fault, cases=12):
    """(4)"""
    keep, out, worse = (wrap_sleeve.lowered, wrap_sleeve.above_edges), [], []
    if fault == "high":         # the tube stands where it is thinnest, as until 2026-12-16
        wrap_sleeve.lowered = lambda arm, a, b, *_: (a, b)
    if fault == "silent":       # and nobody looks whether the arm lies in it
        wrap_sleeve.lowered, wrap_sleeve.above_edges = lambda arm, a, b, *_: (a, b), lambda *_: 1.0
    find = wrap_sleeve.lowered

    def watched(arm, a, b, radius, score):
        got = find(arm, a, b, radius, score)
        worse.append(best_of(arm, a, b, radius, score, np.random.default_rng(seed)) - score(*got))
        return got
    wrap_sleeve.lowered = watched
    for case in range(cases):
        r = np.random.default_rng(1000 * seed + 500 + case)
        side, width, long_ = r.choice([-1, 1]), r.uniform(0.17, 0.21), r.uniform(0.42, 0.5)
        arm = bent_arm(r, side, 0.1, 0.046, 0.022)      # as thick and as bent as the bodies' own, arms raised; the wrist 15 cm round
        hand = np.abs(arm[:, 0]) > 0.64
        arm[hand, 2] -= r.uniform(0, 0.3) * (np.abs(arm[hand, 0]) - 0.64)
        (Pf, F, up), (Pb, _, _) = (panel(side, y, width, long_, 0.07) for y in (-0.17, 0.19))
        far_ = (np.abs(Pf[:, 0]) - 0.2) / long_
        down = 1 - far_ * r.uniform(0.4, 0.55)
        n = len(Pf)
        for P in (Pf, Pb):
            P[:, 2] = 1.5 - (1.5 - P[:, 2]) * down
        on = np.isin(np.arange(n), up)
        try:
            (X, Y), _ = wrap_sleeve.place(np.r_[Pf, Pb], [np.arange(n), np.arange(n) + n], [on, on], np.r_[arm, [[0, 0, 0], [0, 0, 1.7]]], 0.22)
        except AssertionError as e:
            assert "would close above it" in str(e)
            continue
        low = arm_over_edges(np.r_[X, Y], arm, side, 0.31)
        if low < -0.004:
            out.append(f"(4) case {case}: the arm lies {-100 * low:.1f} cm below the sleeve's edges and nothing was said")
    wrap_sleeve.lowered, wrap_sleeve.above_edges = keep
    return out + ([f"(4) a place {100 * max(worse):.1f} cm better was there"] if max(worse) > 0.006 else [])


def check(r, fault):
    side = r.choice([-1, 1])
    width, long_, cap = r.uniform(0.13, 0.26), r.uniform(0.15, 0.55), r.uniform(0.0, 0.13)
    inner = r.uniform(0.2, 0.3)
    arm = bent_arm(r, side)
    body = np.r_[arm, [[0, 0, 0], [0, 0, 1.7]]]
    (Pf, F, up), (Pb, _, _) = (panel(side, y, width, long_, cap) for y in (-0.17, 0.19))
    n = len(Pf)
    V = np.r_[Pf, Pb]
    on = np.isin(np.arange(n), up)
    seen = body - [0, 0, 0.06] if fault == "low" else body
    room = wrap_sleeve.ROOM
    wrap_sleeve.ROOM = -0.01 if fault == "tight" else room
    try:
        (X, Y), _ = wrap_sleeve.place(V, [np.arange(n), np.arange(n) + n], [on, on], seen, inner - 0.05 * (fault == "near"))
    except AssertionError as e:      # a sleeve narrower than the arm: refused, and (4) looks at whether rightly
        assert "would close above it" in str(e)
        return None
    finally:
        wrap_sleeve.ROOM = room
    Y = Y + [0, 0.02 * (fault == "apart"), 0]
    new = np.r_[X, Y]
    out = start_faults(X[up], Y[up], new, arm)
    E = np.r_[F, F + n]
    E = np.r_[E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]
    size = lambda A: np.linalg.norm(A[E[:, 0]] - A[E[:, 1]], axis=1)
    ratio = size(new) / size(V)
    if ratio.max() > 1 + 1e-9 or ratio.min() < 0.98:
        out.append(f"an edge changed its length, {ratio.min():.3f} to {ratio.max():.3f}")
    if len(q.crossings(new, np.r_[F, F + n])):
        out.append("the cloth crosses itself")
    if (new[:, 0] * side).min() < inner - 1e-9:
        out.append("the sleeve begins between the body panels")
    return [f"width {width:.2f} length {long_:.2f} cap {cap:.2f}: {o}" for o in out]


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    bad, placed = [], 0
    for case in range(25):
        said = check(np.random.default_rng(1000 * seed + case), os.environ.get("FAULT", ""))
        placed += said is not None
        bad += [f"seed {seed} case {case} {b}" for b in said or []]
    if placed < 12:
        bad.append(f"only {placed} of 25 random sleeves were placed")
    bad += cuffs(seed, os.environ.get("FAULT", ""))
    print("\n".join(["FAIL " + str(len(bad))] + bad[:5]) if bad else "PASS")
    sys.exit(bool(bad))
