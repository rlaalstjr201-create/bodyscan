"""The geometry of ppf_garment.py's steps, without the solver: so that it can be tested where there is no GPU
(test_garment_steps.py)."""
import hashlib, os, time
import numpy as np
from scipy.spatial import cKDTree
import quality_gate as q


def stamp(*arrays):
    """what a result was made from, so that it cannot be taken for another garment's or another body's"""
    h = hashlib.sha256(); [h.update(np.ascontiguousarray(np.round(np.asarray(a, float), 6) + 0.0).tobytes()) for a in arrays]; return h.hexdigest()[:16]


def mesh_stamp(G):
    return stamp(G["V"], G["F"], G["UV"], G["sew"], G["shrink"])


STEPS = ("ppf_garment.py", "ppf_crumple.py", "garment_steps.py")        # how a garment is put on: a result carries their stamp too


def code_stamp(d, files=("ppf_cloth.py", "ppf_tests.py", "fabrics.json", "build_solver.py")):
    """the hash gates.py gpu files its evidence under; on the GPU host the files lie in one folder"""
    h = hashlib.sha256(); up = os.path.dirname(d); [h.update(open(next(p for p in (os.path.join(d, f), os.path.join(up, f)) if os.path.exists(p)), "rb").read().replace(b"\r\n", b"\n")) for f in files]; return h.hexdigest()[:16]


def file_stamp(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


class Cloth:
    def __init__(self, J, pre):
        self.V, F, self.UV, self.sew, self.pid = J[pre + "V"].astype(float), J[pre + "F"].astype(np.int32), J[pre + "UV"].astype(float), J[pre + "sew"], J[pre + "pid"]
        uv = q.rest_uv(self.UV[F], J[pre + "sleeve"], J[pre + "shrink"][F])
        # All panels were laid with the same side to the front, so the back ones are inside out. Sewn like that, a flat
        # side seam is "folded by 180 deg" to the solver and its bending force folds every side, shoulder and sleeve
        # seam into a ridge (seen 2026-12-12). Turn the back panels' triangles over; their pattern is mirrored with them.
        back = J[pre + "back"][F[:, 0]]; F[back] = F[back][:, [0, 2, 1]]; uv[back] = uv[back][:, [0, 2, 1]] * [-1.0, 1.0]
        self.F, self.uv, self.inv = F, uv, q.weld_pairs(len(self.V), self.sew); self.Fw = self.inv[F]; w = self.Fw
        assert (w[:, 0] != w[:, 1]).all() and (w[:, 1] != w[:, 2]).all() and (w[:, 2] != w[:, 0]).all(), "a triangle lost a side in the weld"
        e = np.r_[w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]; assert len(np.unique(e, axis=0)) == len(e), "two triangles at a seam face opposite ways"

    def weld(self, X):
        W = np.zeros((self.inv.max() + 1, 3)); np.add.at(W, self.inv, X); return W / np.bincount(self.inv)[:, None]


def cuts(a, b, T):
    """does the edge a-b pass through any of the triangles T (k, 3, 3)"""
    M = np.stack([np.broadcast_to(a - b, (len(T), 3)), T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]], 2); ok = np.abs(np.linalg.det(M)) > 1e-18; x = np.linalg.solve(M[ok], (a - T[ok, 0])[..., None])[..., 0]
    return bool(((x[:, 0] > 0) & (x[:, 0] < 1) & (x[:, 1] > 0) & (x[:, 2] > 0) & (x[:, 1] + x[:, 2] < 1)).any())


def caught(X, sew, body, BF):
    """the pairs of seam points between whose two sides the body stands: that seam can never be joined. (The cuff's seam
    closed on the thumb, 7 mm open and so within the limit, and untangle went on for 16 minutes, 2026-12-16)"""
    T = body[BF]
    near = cKDTree(T.mean(1)).query_ball_point(X[sew].mean(1), 0.02)
    return np.array([i for i, k in enumerate(near) if k and cuts(X[sew[i, 0]], X[sew[i, 1]], T[k])], int)


def untangle(V, F, body, BF, rounds=200, seconds=120):
    """where the cloth cuts through the body its points there are moved out of it, 1 mm a round; where it cuts through
    itself they are evened out with their neighbours; until nothing cuts through anything. (Evened out over a shoulder,
    which is round, cloth only goes deeper into it: two crossings there never ended.) Only the surroundings of what was
    moved are looked at again, and all of it at the end."""
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0); n = len(V); deg = np.bincount(E.ravel(), minlength=n)[:, None]; V0 = V.copy()
    N = np.zeros_like(body); fn = np.cross(body[BF[:, 1]] - body[BF[:, 0]], body[BF[:, 2]] - body[BF[:, 0]]); [np.add.at(N, BF[:, k], fn) for k in range(3)]; N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; kb = cKDTree(body)
    own = set(map(tuple, q.crossings(body, BF).tolist()))      # the body's own (an arm pit may close): not the cloth's doing
    moved = None
    end = time.time() + seconds
    for it in range(rounds):
        assert time.time() < end, f"the joined cloth still cuts through something after {seconds:.0f} s, {it} rounds"
        fc, fb = F, BF
        if moved is not None:
            kd = cKDTree(V[moved]); fc, fb = F[kd.query(V[F].mean(1), distance_upper_bound=0.05)[0] < 0.05], BF[kd.query(body[BF].mean(1), distance_upper_bound=0.05)[0] < 0.05]
        self_ = set(map(tuple, q.crossings(V, fc).tolist())); x = set(map(tuple, q.crossings(np.r_[V, body], np.r_[fc, fb + n]).tolist())); x = {e for e in x if (e[0] - n, e[1] - n) not in own}
        if own:                                       # an edge of the body that cuts the body itself may cut the cloth too
            x |= {(a + n, b + n) for a, b in own if cuts(body[a], body[b], V[fc])}
        if not x:
            if moved is None:
                break
            moved = None; continue
        m = np.zeros(n, bool); out = np.zeros(n, bool); m[[i for e in self_ for i in e]] = True; hit = np.array([i for e in x - self_ for i in e], int); out[hit[hit < n]] = True
        if (hit >= n).any():
            out[np.unique(cKDTree(V).query(body[hit[hit >= n] - n])[1])] = True
        for _ in range(1 + it // 10):
            for z in (m, out):
                k = z[E].any(1); z[E[k].ravel()] = True
        S = np.zeros_like(V); np.add.at(S, E[:, 0], V[E[:, 1]]); np.add.at(S, E[:, 1], V[E[:, 0]]); V = np.where(m[:, None], 0.5 * V + 0.5 * S / deg, V); V = np.where(out[:, None], V + 0.001 * N[kb.query(V)[1]], V); moved = np.union1d(moved if moved is not None else [], np.nonzero(m | out)[0]).astype(int)
    else:
        raise AssertionError("the joined cloth still cuts through something")
    d = np.linalg.norm(V - V0, axis=1); print(f"weld: {it} rounds, {int((d > 1e-6).sum())} points moved, by up to {d.max() * 1000:.1f} mm", flush=True)
    return V


def refine(X, c, f):
    """positions X of the coarse points -> positions of the fine ones: the same place of the same panel in the flat"""
    Y = np.zeros((len(f.V), 3)); worst = 0
    for i in np.unique(f.pid):
        T = c.F[c.pid[c.F[:, 0]] == i]; p = np.nonzero(f.pid == i)[0]; u = c.UV[T]; k = min(24, len(T)); cand = cKDTree(u.mean(1)).query(f.UV[p], k)[1].reshape(len(p), k)
        M = np.linalg.inv(np.stack([u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]], 2)); ab = np.einsum("pkij,pkj->pki", M[cand], f.UV[p][:, None] - u[cand, 0]); w = np.concatenate([1 - ab.sum(2, keepdims=True), ab], 2)
        j = w.min(2).argmax(1); r = np.arange(len(p)); w, t = w[r, j], T[cand[r, j]]; worst = max(worst, -w.min()); Y[p] = np.einsum("pi,pid->pd", w, X[t])
    print(f"fine mesh laid on the coarse one; farthest outside its edge {worst:.2f} of a triangle"); assert worst < 0.5, "the two meshes do not match"
    return Y


def hands_of(B, height):
    """(wrist points, hand points, tip) of each side, found in the first pose: a hand is about 0.108 of the height"""
    X, L, out = B[0], 0.108 * height, []
    for sd in (1, -1):
        tip = np.argmax(X[:, 0] * sd); d = np.linalg.norm(X - X[tip], axis=1); wrist = np.nonzero(np.abs(d - L) < 0.012)[0]
        assert len(wrist) >= 6 and np.ptp(X[wrist], axis=0).max() < 0.12, "the wrist was not found"
        out.append((wrist, np.nonzero(d < L)[0], tip))
    return out


def along(P, wrist, hand, tip):
    """the wrist's middle, the hand's direction, and every hand point's way along it and off it"""
    w = P[wrist].mean(0); ax = P[tip] - w; ax /= np.linalg.norm(ax); v = P[hand] - w; a = v @ ax; return w, ax, a, v - a[:, None] * ax


def thumb_in(a, r, L, tuck):
    """the hand's points, r off its axis and a along it, with the thumb laid against the palm by tuck (0..1): what stands
    out beyond the palm's other edge is pressed to an eighth"""
    palm = (a > 0.2 * L) & (a < 0.7 * L)
    th = r[palm][np.argmax(np.linalg.norm(r[palm], axis=1))]
    th = th / np.linalg.norm(th)
    s = r @ th
    return r - (tuck * 0.875 * np.maximum(s + 1.1 * s[palm].min(), 0))[:, None] * th


def forearm(P, w, ax):
    """the direction of the last 10 cm of the arm before the wrist's middle w, the hand pointing along ax"""
    v = P - w
    a = v @ ax
    near = (np.abs(a + 0.10) < 0.01) & (np.linalg.norm(v - a[:, None] * ax, axis=1) < 0.08)
    f = w - 0.5 * (P[near].min(0) + P[near].max(0))
    return f / np.linalg.norm(f)


def small_hands(B, height, k=0.3):
    """the body's poses with the hands drawn together into a thin, short stump, as a hand is put through a sleeve: with
    the hand open the cuff closed in front of the fingers and the sleeve hung from them, stretched by half. The thumb is laid in:
    left out, it stood in the gap of the sleeve's lower seam, and the seam closed on it (the knit, 2026-12-16).
    In the first pose, in which the sleeve is sewn, the hand goes on straight from the forearm; by the last it hangs as it does. Hanging, 14 degrees
    down, it lay lower than the sleeve's open edges, and the cuff closed above it. B (poses, n, 3)"""
    out = B.copy()
    for wrist, hand, tip in hands_of(B, height):
        for i, P in enumerate(B):
            w, ax, a, r = along(P, wrist, hand, tip); t = np.clip(a / 0.04, 0, 1); t = t * t * (3 - 2 * t); r = thumb_in(a, r, 0.108 * height, t)
            own = i / max(len(B) - 1, 1); ax = (1 - own) * forearm(P, w, ax) + own * ax; ax = ax / np.linalg.norm(ax)
            out[i, hand] = w + np.where(a > 0.04, 0.04 + k * (a - 0.04), a)[:, None] * ax + (1 - (1 - k) * t)[:, None] * r
    return out


def sway(B, up=0.5, n=40):
    """n+1 poses: from the last of the poses B back towards the first by `up` of the way and down again, slow at both ends and at the top: the arms lifted
    and let down once, as one does after putting a garment on. A fold that the sleeve was caught in while the arm came down opens, and the cloth lies down anew"""
    out = []
    for i in range(n + 1):
        x = (len(B) - 1) * (1 - up * (0.5 - 0.5 * np.cos(2 * np.pi * i / n))); k = min(int(x), len(B) - 2); out.append(B[k] + (x - k) * (B[k + 1] - B[k]))
    return out


RAMP = 0.06      # of the palm's length (m) over which it widens from the stem. (A flat face, 1 cm, on a stem a third of the wrist: the cuff's edge, pushed against the
                 # face with nothing inside it, rolled over: half the left cuff and a third of the right, film of the knit, 2026-12-13. A cuff pushed up sits on the hand's slope)
NECK = 0.03      # this much of the hand past the wrist (m) is drawn out into the thin stem that carries the palm


def drawn_hands(B, height, front, short, stem, wide, tuck):
    """the last of the poses B with the palm and fingers carried on a stem: they begin `front` m past the wrist, `short` times as
    long and `wide` times as wide as they are, the stem (the hand's first NECK) `stem` times as thick; tuck 0..1: the thumb laid
    against the palm (what stands out beyond the palm's other edge, pressed to an eighth). (NECK, 1, 1, 1, 0) is the hand."""
    P = B[-1]; out = P.copy(); L = 0.108 * height
    for wrist, hand, tip in hands_of(B, height):
        w, ax, a, r = along(P, wrist, hand, tip); r = thumb_in(a, r, L, tuck); f = lambda z: np.clip(z, 0, 1) ** 2 * (3 - 2 * np.clip(z, 0, 1))
        size = 1 + (stem - 1) * f(a / 0.015) + (wide - stem) * f((a - NECK + 0.005) / RAMP); go = np.where(a > NECK, front + short * (a - NECK), np.where(a > 0, a * front / NECK, a)); out[hand] = w + go[:, None] * ax + size[:, None] * r
    return out


def open_hands(B, height, n=40):
    """n steps from the last of small_hands(B) to the last of the poses B, as a cuff is pushed up to the wrist by the other hand:
    the palm goes out beyond the cuff on a thin stem, which grows to a little less than the wrist, takes a width no cuff that fits it passes over, moves back to its own place with
    the cuff before it, and becomes the hand again, the thumb coming out last and beyond the cuff. (It went on to the wrist, 2.5 cm further, until
    2026-12-13: that folded half of the knit's right cuff over on itself, and heaped up a sleeve nobody had pushed up.)
    (Measured on the knit, whose sleeve is 9 cm longer than the arm, 2026-12-12: a hand that only grew where it was, tips first, got
    inside the cuff between the fingers, pushed it 1 cm and stretched it from 18 to 30 cm round.)"""
    a, b, d = n // 5, n // 10, 3 * n // 10; c = n - a - b - d; far, near, thin, stem, over = 0.14 * height, NECK, 0.3, 0.8, 1.35; u = lambda i, m: (i + 1) / m; mix = lambda x, y, t: x + (y - x) * t      # far: beyond any finger
    H = lambda *q: drawn_hands(B, height, *q)
    return [H(mix(0.04, far, u(i, a)), mix(0.4, 1.0, u(i, a)), thin, thin, 1.0) for i in range(a)] + [H(far, 1.0, mix(thin, stem, u(i, b)), mix(thin, over, u(i, b)), 1.0) for i in range(b)] + [H(mix(far, near, u(i, c)), 1.0, stem, over, 1.0) for i in range(c)] \
        + [H(*(mix(x, y, u(i, d)) for x, y in zip((near, 1.0, stem, over, 1.0), (NECK, 1.0, 1.0, 1.0, 0.0)))) for i in range(d)]


def rest_on(rest, W, moving, at_rest=5e-4, more=2):
    """the settled cloth rested on while it still moves, on average, `at_rest` m or more in its last 0.5 s (import_result.py's
    limit), at most `more` times: nothing pushes it, it is given time (m7870287, 2026-12-20: mean 0.64 mm after its 3 s).
    rest(W) -> (W rested on, its mean move). Returns the last W and its mean move"""
    for _ in range(more):
        if moving < at_rest:
            break
        W, moving = rest(W)
    return W, moving
