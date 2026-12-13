"""smooth_body.py on random round bodies (a bumpy ellipsoid of triangles as coarse as the body's):
(1) the faces meet at less than 0.6 of the angle they met at before; (2) it stays closed and turned outward, and the old points keep their numbers;
(3) the surface stays where it was: the girths within 1 %; (4) it goes with the body: turned, moved or bigger before or after is the same;
(5) full_bust, on a standing figure with two cones for breasts: 3.5 cm from each tip the body falls off by 13 mm at most (a ball of 8 cm: 8; the cones: 16 to 27), nothing moves
inwards, the tips stay (3 mm), so does the bust measure (2 %) and all that is farther off than 11 cm.
Run: PYTHONPATH=".pylib;drape" python drape/test_smooth_body.py [seed]     FAULT=flat|order|shrink|pointed|hollow|wide plants a fault"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import smooth_body as sb
from scipy.spatial import ConvexHull
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []


def smooth(V, F):
    W, G, E = sb.loop_closed(V, F); n = len(V)
    if FAULT == "flat":
        W = np.r_[V, (V[E[:, 0]] + V[E[:, 1]]) / 2]
    if FAULT == "order":
        W, G = W[::-1], len(W) - 1 - G
    if FAULT == "shrink":
        W = W.mean(0) + 0.97 * (W - W.mean(0))
    return W, G


def bends(V, F):
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None]; e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); o = np.lexsort(e.T); f = np.tile(np.arange(len(F)), 3)[o]; e = e[o]; assert (e[::2] == e[1::2]).all()
    return np.degrees(np.arccos(np.clip((N[f[::2]] * N[f[1::2]]).sum(1), -1, 1)))


def girth(V, F, z):
    P = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = V[F[:, i]], V[F[:, j]]; k = (a[:, 2] - z) * (b[:, 2] - z) < 0; w = ((z - a[k, 2]) / (b[k, 2] - a[k, 2]))[:, None]; P.append((a[k] + w * (b[k] - a[k]))[:, :2])
    P = np.vstack(P); h = ConvexHull(P); return h.area


for case in range(12):
    r = np.random.default_rng(1000 * seed + case); n = 700; g = np.arange(n) + 0.5; th = np.arccos(1 - 2 * g / n); ph = np.pi * (1 + 5 ** 0.5) * g; U = np.c_[np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th), np.cos(th)] + r.normal(0, 0.008, (n, 3)); U /= np.linalg.norm(U, axis=1)[:, None]; F = ConvexHull(U).simplices
    out = (np.cross(U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]) * U[F].mean(1)).sum(1) < 0; F[out] = F[out][:, ::-1]; V = U * r.uniform(0.1, 0.2, 3) * (1 + 0.06 * np.sin(3 * U @ r.normal(0, 1, 3)))[:, None]
    W, G = smooth(V, F); a, b = bends(V, F), bends(W, G); t = f"seed {seed} case {case}: "
    if np.sqrt((b ** 2).mean()) > 0.6 * np.sqrt((a ** 2).mean()): bad.append(t + f"(1) the faces still meet at {np.sqrt((b ** 2).mean()):.1f} deg (was {np.sqrt((a ** 2).mean()):.1f})")
    vol = lambda V, F: np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    if len(G) != 4 * len(F) or vol(W, G) <= 0 or np.linalg.norm(W[:n] - V, axis=1).max() > 0.006: bad.append(t + f"(2) {len(G)} faces of {len(F)}, volume {vol(W, G):.4f}, old points moved by {np.linalg.norm(W[:n] - V, axis=1).max() * 100:.1f} cm")
    for z in (-0.04, 0.0, 0.05):
        x, y = girth(V, F, z), girth(W, G, z)
        if abs(y / x - 1) > 0.01: bad.append(t + f"(3) girth {x * 100:.1f} became {y * 100:.1f} cm")
    Q = np.linalg.qr(r.normal(0, 1, (3, 3)))[0]; Q *= np.sign(np.linalg.det(Q)); s, m = r.uniform(0.5, 2), r.normal(0, 1, 3); d = np.abs(smooth(s * V @ Q + m, F)[0] - (s * W @ Q + m)).max()
    if d > 1e-9: bad.append(t + f"(4) turned, moved and scaled first: {d:.1e} apart")
for case in range(6):
    r = np.random.default_rng(500 + 1000 * seed + case); n = 9000; g = np.arange(n) + 0.5; th = np.arccos(1 - 2 * g / n); ph = np.pi * (1 + 5 ** 0.5) * g; U = np.c_[np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th), np.cos(th)]; F = ConvexHull(U).simplices
    out = (np.cross(U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]) * U[F].mean(1)).sum(1) < 0; F[out] = F[out][:, ::-1]; tall = r.uniform(1.5, 1.8); V = U * [r.uniform(0.16, 0.2), r.uniform(0.1, 0.13), tall / 2] + [0, 0, tall / 2]; x, z, hgt = r.uniform(0.075, 0.095), tall * r.uniform(0.7, 0.75), r.uniform(0.035, 0.055); flat = V.copy()
    for s in (1, -1): V[:, 1] -= np.where(V[:, 1] < 0, np.maximum(hgt * (1 - np.hypot(V[:, 0] - s * x, V[:, 2] - z) / 0.07), 0), 0)
    W, tips = sb.full_bust(V, F); W = {"pointed": V, "hollow": V + 0.8 * (flat - V) * (np.abs(W - V).max(1) > 1e-4)[:, None], "wide": np.where(V[:, 1:2] < 0.03, W * [1.06, 1, 1], W)}.get(FAULT, W); t = f"seed {seed} figure {case}: "; N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); P = np.zeros_like(V); [np.add.at(P, F[:, i], N) for i in range(3)]; P /= np.linalg.norm(P, axis=1)[:, None]
    far = np.linalg.norm(V[:, None] - V[tips][None], axis=2); nt = [P[far[:, j] < 0.035].mean(0) for j in (0, 1)]; drop = [((W[q] - W[far[:, j] < 0.035]) @ (nt[j] / np.linalg.norm(nt[j]))).max() for j, q in enumerate(tips)]; inward = ((W - V) * P).sum(1).min(); g0, g1 = girth(V, F, V[tips[0], 2] + 1e-5), girth(W, F, V[tips[0], 2] + 1e-5); still = np.linalg.norm(W - V, axis=1)
    if max(drop) > 0.013 or inward < -1e-4 or still[tips].max() > 0.003 or abs(g1 / g0 - 1) > 0.02 or still[far.min(1) > 0.11].max() > 1e-9:
        bad.append(t + f"(5) falls off by {1000 * max(drop):.0f} mm near the tip (the cone by {1000 * hgt * 0.5:.0f}), {-1000 * min(inward, 0):.0f} mm inwards, tips moved {1000 * still[tips].max():.1f} mm, bust {100 * g0:.1f} -> {100 * g1:.1f} cm")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
