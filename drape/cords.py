# Hem drawcords of a pair of pants, simulated on the draped cloth (render_cycles.py DETAILS=..., chart "hem_cord").
# A cord is thin and light: it hangs straight down from where it leaves the cloth and lies on the cloth wherever the
# cloth bulges out under it, and on the floor once it reaches it. That is all that is simulated here: each cord is
# walked down in 4 mm steps, pushed out of the cloth (along the direction away from the body) and kept above the floor.
#   hem: "loop" (an elastic cord loop leaving the hem channel at the outer side of each leg), "" (none)
import numpy as np

DS = 0.004


def _nn(P, Q):
    """index of the nearest row of P for each row of Q (brute force in chunks)."""
    out = np.empty(len(Q), int)
    for i in range(0, len(Q), 256):
        d = ((Q[i:i + 256, None, :] - P[None]) ** 2).sum(-1); out[i:i + 256] = d.argmin(1)
    return out


class Surface:
    def __init__(self, Vd, BV, F=None, floor=0.0):
        self.V = Vd; self.floor = floor
        j = _nn(BV, Vd)
        o = Vd - BV[j]                                      # away from the body
        if F is not None:                                   # the cloth's own normal, turned to face away from the body
            n = np.zeros_like(Vd); fn = np.cross(Vd[F[:, 1]] - Vd[F[:, 0]], Vd[F[:, 2]] - Vd[F[:, 0]])
            for k in range(3):
                np.add.at(n, F[:, k], fn)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            o = n * np.sign((n * o).sum(1, keepdims=True) + 1e-12)
        self.out = o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)

    def push(self, p, r):
        for _ in range(3):
            near = np.nonzero(((self.V - p) ** 2).sum(1) < 0.03 ** 2)[0]
            if not len(near):
                break
            h = ((p - self.V[near]) * self.out[near]).sum(1)
            lat = np.linalg.norm((p - self.V[near]) - h[:, None] * self.out[near], axis=1)
            k = (lat < 0.012) & (h > -0.01)                 # not a layer of cloth far behind (a back fold)
            if not k.any():
                break
            i = near[k][h[k].argmin()]; hh = h[k].min()
            if hh >= r:
                break
            p = p + (r - hh) * self.out[i]
        p[2] = max(p[2], self.floor + r)                    # floor
        return p


def hang(S, p0, length, r, side=np.zeros(3)):
    """walk a cord down from p0: gravity first, the cloth and the floor push it aside; on the floor it runs outward."""
    pts = [np.array(p0, float)]
    n = int(length / DS)
    for _ in range(n):
        p = pts[-1]
        d = np.array([0, 0, -1.0]) if p[2] > S.floor + r + 0.002 else side + np.array([0, 0, -0.01])
        q = p + DS * d / np.linalg.norm(d)
        for _ in range(4):                                  # out of the cloth, then back to one step's length
            q = S.push(q, r); st = np.linalg.norm(q - p)
            if st <= DS * 1.2:
                break
            q = p + DS * (q - p) / st
        pts.append(q)
    return np.array(pts)


def rope(S, P0, pin, r, iters=600, bend=0.3, fric=0.8, g=9.8, dt=1 / 240):
    """a cord as particles DS apart (position-based dynamics): gravity, fixed lengths, a little bending stiffness,
    pinned ends; the cloth and the floor push it out (S.push) and the floor holds it by friction. From the start P0
    (it may hang in the air) it falls and settles however its weight and stiffness take it."""
    P = np.array(P0, float); Pp = P.copy(); n = len(P)
    L0 = np.linalg.norm(np.diff(P, axis=0), axis=1); L2 = np.linalg.norm(P[2:] - P[:-2], axis=1)
    def lengths(P, k):
        for _ in range(k):
            d = P[1:] - P[:-1]; ln = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            c = (ln - L0[:, None]) / ln * d * 0.5
            P[:-1] += c; P[1:] -= c
            d = P[2:] - P[:-2]; ln = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            c = np.minimum(ln - L2[:, None], 0) / ln * d * 0.5 * bend     # bending: only resists folding up
            P[:-2] += c; P[2:] -= c
            P[pin] = P0[pin]
    far = np.abs(np.arange(n)[:, None] - np.arange(n)[None]) > 2
    for _ in range(iters):
        v = (P - Pp) * 0.98; Pp = P.copy()
        P = P + v + np.array([0, 0, -g]) * dt * dt
        lengths(P, 8)
        D = P[:, None] - P[None]; dd = np.linalg.norm(D, axis=2)    # the cord does not pass through itself
        hit = far & (dd < 2 * r) & (dd > 1e-9)
        if hit.any():
            P += (D / np.maximum(dd, 1e-9)[..., None] * ((2 * r - dd) * hit)[..., None]).sum(1) * 0.25
        for i in range(n):
            q = S.push(P[i].copy(), r)
            if q[2] <= S.floor + r + 1e-6:                     # on the floor: friction keeps it from sliding
                Pp[i, :2] = P[i, :2] * fric + Pp[i, :2] * (1 - fric)
            P[i] = q
        P[pin] = P0[pin]
        lengths(P, 4)                                       # the push must not stretch the cord
    for _ in range(5):
        lengths(P, 10)
        for i in range(n):
            P[i] = S.push(P[i].copy(), r)
    return P


def hem_loops(S, Vd, r=0.0016, L=0.16):
    """the elastic cord loop leaving the hem channel at the outer side of each leg (L of cord out of the channel):
    started as an open loop sticking out sideways from the hem, it falls under its own weight and settles on the
    cloth or the floor."""
    lines = []
    for sg in (-1, 1):
        leg = np.nonzero(sg * Vd[:, 0] > 0.03)[0]
        zb = Vd[leg, 2].min(); ring = leg[Vd[leg, 2] < zb + 0.015]
        o = ring[(sg * Vd[ring, 0]).argmax()]; p = Vd[o]
        a = S.push(p + [0, -0.007, 0], r); b = S.push(p + [0, 0.007, 0], r)
        n = int(L / DS)
        # a loop hanging under the exit, in the plane along the hem (front to back); squashed to start above the floor
        t = np.linspace(0, 2 * np.pi, n); R = L / (2 * np.pi)
        h = min(R, (p[2] - S.floor - r) / 2 - 0.001); w = max(L / np.pi - h, R)     # ellipse of about length L
        c = (a + b) / 2 + np.array([0, 0, -h])
        P0 = c + np.c_[0 * t, -w * np.sin(t), h * np.cos(t)]
        P0[0], P0[-1] = a, b
        lines.append(rope(S, P0, [0, n - 1], r))
    return lines


def all_cords(mesh_npz, draped_V, BV, hem="loop", floor=0.0):
    M = np.load(mesh_npz); nV = len(M["V"]); Vd = draped_V[:nV]
    S = Surface(Vd, BV, M["F"], floor)
    return [(l, 0.0016, (0.01, 0.01, 0.012)) for l in hem_loops(S, Vd)] if hem else []
