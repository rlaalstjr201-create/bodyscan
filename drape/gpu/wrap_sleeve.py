"""Where a sleeve starts before it is sewn: rolled round the arm, its upper seam all but closed on top of it.

Until 2026-12-15 the two sleeve panels stood flat in front of and behind the arm. The arm hole's seam then drew the
sleeve down before its upper seam had closed over the arm, and the seam closed below it: twice on the 176 cm body, once
with the panel hung too low and once with a narrower sleeve. A panel rolled on a cylinder keeps all its lengths.
"""
import numpy as np
from scipy.optimize import minimize

GAP = 0.002      # half the distance between the two panels at the upper seam, m: the solver refuses a start that touches
ROOM = 0.012     # between the arm and the cloth, m


def slanted(a, b):
    """unit steps along the line a-b, and up and to the front (-y) square to it"""
    along = (b - a) / np.linalg.norm(b - a)
    up = np.array([0, 0, 1.0]) - along[2] * along
    up = up / np.linalg.norm(up)
    front = np.cross(along, up)
    return along, up, front * -np.sign(front[1])


def far(arm, a, b):
    """how far the arm's points lie from the line a-b, at most"""
    along = (b - a) / np.linalg.norm(b - a)
    rel = arm - a
    return float(np.linalg.norm(rel - (rel @ along)[:, None] * along, axis=1).max())


def tube(arm, x0, x1):
    """the straight tube round the arm between x0 and x1, as thin as it can be: its axis' two ends and the arm's reach from it"""
    near = np.abs(x1 - x0) * 0.1
    ends = [arm[np.abs(arm[:, 0] - x) < near] for x in (x0, x1)]
    assert len(ends[0]), "there is no arm where the sleeve begins"
    ends = [e if len(e) else arm[np.argsort(np.abs(arm[:, 0] - x))[:20]] for e, x in zip(ends, (x0, x1))]      # a sleeve longer than the arm
    first = np.r_[[(0.5 * (e.min(0) + e.max(0)))[1:] for e in ends]].ravel()
    line = lambda p: (np.array([x0, p[0], p[1]]), np.array([x1, p[2], p[3]]))
    best = minimize(lambda p: far(arm, *line(p)), first, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-5, maxiter=4000))
    return (*line(best.x), far(arm, *line(best.x)))


def flat(V, upper):
    """a flat upright panel's points as (along the upper seam from the shoulder's end, down from it), m; `upper`: the seam's points"""
    P = V[:, [0, 2]]
    Q = P[upper]
    assert len(Q) > 1, "the sleeve has no straight edge over the arm"
    out = np.abs(Q[:, 0])
    a, b = Q[out.argmin()], Q[out.argmax()]
    along = (b - a) / np.linalg.norm(b - a)
    down = np.array([along[1], -along[0]])
    down = down * -np.sign(down[1])
    return (P - a) @ along, (P - a) @ down


def above_edges(arm, a, along, up, begin, panels, radius):
    """by how much the arm's lowest point lies above the open edges of the lower seam, at the worst place from the
    under-arm to the cuff, m. Below 0 the two edges may meet above the arm and the sleeve close without it: the knit's
    cuff did, twice, at -1.0 cm; the wider one before it had closed at -0.5 (2026-12-16)"""
    t, q = (np.concatenate(x) for x in zip(*panels))
    at = t > t[q.argmax()]
    rel = arm - a
    along_, high = rel @ along + begin, rel @ up
    worst = np.inf
    for s in np.arange(t[q.argmax()], t.max(), 0.01):
        here, edge = np.abs(along_ - s) < 0.005, at & (np.abs(t - s) < 0.012)
        if here.any() and edge.any():
            worst = min(worst, high[here].min() - radius * np.cos(q[edge].max() / radius))
    return worst


def lowered(arm, a, b, radius, score):
    """the tube's axis moved inside the room it has round the arm to where score(a, b) is highest: thinnest round the whole
    arm, it stands too high over the wrist, which needs far less room than the shoulder"""
    move = lambda p: (a + [0, p[0], p[1]], b + [0, p[2], p[3]])
    cost = lambda p: -score(*move(p)) + 100 * max(far(arm, *move(p)) - (radius - ROOM), 0)
    first = np.array([[0, 0, 0, 0], [0, -0.01, 0, 0], [0, 0, 0, -0.02], [0.005, 0, 0, 0], [0, 0, 0.005, 0]], float)
    best = minimize(cost, first[0], method="Nelder-Mead", options=dict(initial_simplex=first, xatol=1e-5, fatol=1e-5, maxiter=800))
    return move(best.x)


def place(V, panels, uppers, body, inner):
    """the points of one sleeve rolled round the arm. V: all points, the panels upright; panels: the point numbers of the
    front and the back panel; uppers: for each, which of its points lie on the upper seam; body: the arm as it is while
    the seams close; inner: |x| the sleeve may not come nearer than. Returns (new places front, back; what was done)"""
    side = np.sign(V[panels[0], 0].mean())
    (tf, qf), (tb, qb) = (flat(V[p], u) for p, u in zip(panels, uppers))
    assert min(qf.min(), qb.min()) > -1e-6, "the sleeve's upper seam is not its highest line"
    long_, wide = max(tf.max(), tb.max()), max(qf.max(), qb.max())
    begin = min(tf.min(), tb.min())
    x0, x1 = side * inner, side * (inner + long_ - begin)
    arm = body[(body[:, 0] * side > inner) & (body[:, 0] * side < abs(x1)) & (body[:, 2] > 0.6 * np.ptp(body[:, 2]))]
    a, b, reach = tube(arm, x0, x1)
    radius = max(wide / np.pi, reach + ROOM)
    under = ((tf, qf), (tb, qb))
    edge = lambda p, q: above_edges(arm, p, *slanted(p, q)[:2], begin, under, radius)
    a, b = lowered(arm, a, b, radius, edge)
    reach = far(arm, a, b)
    along, up, front = slanted(a, b)
    out = []
    for t, q, way in ((tf, qf, front), (tb, qb, -front)):
        angle = (q / radius)[:, None]
        out.append(a + (t - begin)[:, None] * along + radius * (np.cos(angle) * up + np.sin(angle) * way) + GAP * way)
    slide = max(inner - min((p[:, 0] * side).min() for p in out), 0) / abs(along[0])      # its slanted end off the body panels
    out = [p + slide * along for p in out]
    low = above_edges(body[body[:, 0] * side > inner], a + slide * along, along, up, begin, under, radius)
    assert low > 0, f"the arm lies {-100 * low:.1f} cm lower than the sleeve's open edges: the seam would close above it"
    open_ = 2 * (np.pi * radius - wide)
    return out, f"rolled round the arm, {200 * radius:.1f} cm across, {100 * (radius - reach):.1f} cm off it, {100 * open_:.1f} cm open below, the arm {100 * low:.1f} cm above its edges"
