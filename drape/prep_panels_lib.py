import numpy as np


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
    if cu and cu["type"] == "circle":
        # GarmentCode circle arc: params [radius, large_arc, right]. The true arc, evenly spaced. (Until 2026-12-12 a
        # quadratic through the arc's middle stood in for it: on a crew neck's quarter circle that is up to 1.6 mm off
        # and meets the centre front 9.5 deg off level, a V cut into every round neckline.)
        r, la, right = cu["params"]
        L = np.linalg.norm(ab); r = max(abs(r), L / 2 + 1e-9); h = np.sqrt(max(r * r - L * L / 4, 0))
        u = (-1 if right else 1) * nrm / max(L, 1e-9)                # towards the arc's middle
        cen = (a + b) / 2 + u * (h if la else -h); mid = cen + u * r
        ang = lambda q: np.arctan2(q[1] - cen[1], q[0] - cen[0])
        half = (ang(mid) - ang(a) + np.pi) % (2 * np.pi) - np.pi     # a -> middle, the short way round (never over 180)
        th = ang(a) + 2 * half * t[:, 0]
        out = cen + r * np.c_[np.cos(th), np.sin(th)]; out[0], out[-1] = a, b
        return out
    return a + (b - a) * t


def panel_outline(p, n=24):
    V = np.array(p["vertices"], float)
    return [sample_edge(V, e, n if "curvature" in e else 2) for e in p["edges"]]


def clear_of(G, bnd, sp):
    """the grid's points far enough from the outline: 0.6 of the grid's step from its points, and outside the circle on each bit between
    two of them (then the triangles keep that bit whole). Where those points stood 1.2 steps apart, one half way between two of an armhole
    passed the first alone, 0.02 cm from the seam: the edge was cut in two there and that bit stayed open, sewn to nothing
    (m7331028, 2026-12-21)"""
    nxt = np.roll(bnd, -1, 0)
    mid, half = (bnd + nxt) / 2, np.linalg.norm(nxt - bnd, axis=1) / 2
    from_points = np.linalg.norm(G[:, None] - bnd[None], axis=2).min(1)
    outside = (np.linalg.norm(G[:, None] - mid[None], axis=2) > half * 1.001).all(1)
    return G[(from_points > 0.6 * sp) & outside]


def inside_triangles(X, T, poly, q_min=0.05):
    """Delaunay triangles of the panel's points that are inside its outline (matplotlib Path `poly`), without flat
    slivers. Three outline points on one straight edge (a straightened armhole) make a zero-area triangle whose centroid
    sits on the outline, so the inside test keeps or drops it by rounding. Kept, one tied the knit's right shoulder corner
    to the armhole 19 cm down and held that seam 2.2 cm open (2026-12-11). Quality 4*sqrt(3)*area / sum of squared
    edges: 1 equilateral, 0 flat."""
    T = T[poly.contains_points(X[T].mean(1))]
    P3 = X[T]; e2 = ((P3 - np.roll(P3, 1, axis=1)) ** 2).sum(2).sum(1)
    u, v = P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]; ar = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    return T[4 * np.sqrt(3) * ar > q_min * np.maximum(e2, 1e-12)]
