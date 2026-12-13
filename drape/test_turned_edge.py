"""turned_edge.roll on random tubes of cloth (two panels sewn at two seams, open above and below, as a sleeve or a body is):
(1) the cloth itself is unchanged; (2) the fold stands at most half the thickness beyond the edge, and nothing of it lies outside the cloth's outer side;
(3) the sewn seams stay closed on it; (4) its faces are turned as its normals are; (5) no open side is left but the fold's hidden end;
(6) with another layer of cloth under the edge, nearer than the fold is thick, the fold stays on its own side of it, and is full elsewhere.
Run: PYTHONPATH=".pylib;drape" python drape/test_turned_edge.py [seed]     FAULT=above|gap|turned|open|through plants a fault"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import turned_edge as te
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []


if FAULT == "through":
    te.room = lambda V, p, m, thick, w, e: np.full((len(p), 1), thick)


def roll(V, F, N, t):
    W, G, M, src = te.roll(V, F, N, t); n = len(V)
    if FAULT == "above": W[n:] = V[src[n:]] + (W[n:] - V[src[n:]]) * 1 + 2 * t * N[src[n:]]
    if FAULT == "gap": W[n:] += 0.001 * (src[n:, None] > n // 2)
    if FAULT == "turned": G[len(F):] = G[len(F):][:, ::-1]
    if FAULT == "open": G = np.delete(G, len(F) + 3, 0)
    return W, G, M, src


for case in range(20):
    r = np.random.default_rng(1000 * seed + case); R, H, a, b, t = r.uniform(0.05, 0.2), r.uniform(0.1, 0.4), r.uniform(-0.3, 0.3), r.uniform(0.7, 1.3), r.uniform(0.001, 0.004); nu, nv = int(r.integers(12, 30)), int(r.integers(8, 20)); V, F = [], []
    for half in (0, 1):
        u, v = (x.ravel() for x in np.meshgrid(np.pi * (half + np.arange(nu + 1) / nu), np.linspace(0, 1, nv + 1), indexing="ij")); q = R * (1 + a * v); q = np.c_[q * np.cos(u), b * q * np.sin(u), H * v]
        i, j = (x.ravel() for x in np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")); k = i * (nv + 1) + j + half * (nu + 1) * (nv + 1); V.append(q); F += [np.c_[k, k + nv + 1, k + 1], np.c_[k + 1, k + nv + 1, k + nv + 2]]
    V, F = np.vstack(V), np.vstack(F); g = lambda z: R * (1 + a * z / H); N = np.c_[V[:, 0] / g(V[:, 2]), V[:, 1] / g(V[:, 2]) / b ** 2, -(R * a / H) * np.ones(len(V)) * 1.0]; N /= np.linalg.norm(N, axis=1)[:, None]
    W, G, M, src = roll(V, F, N, t); n = len(V); s = f"seed {seed} case {case}: "
    if not (np.array_equal(W[:n], V) and np.array_equal(G[:len(F)], F) and np.array_equal(M[:n], N)): bad.append(s + "(1) the cloth changed")
    d = W[n:] - V[src[n:]]; up = (d * N[src[n:]]).sum(1); z = np.array([0, 0, 1.0]) - N[src[n:], 2:] * N[src[n:]]; z *= np.where(V[src[n:], 2:] > H / 2, 1, -1) / np.linalg.norm(z, axis=1)[:, None]; over = (d * z).sum(1)      # along the cloth
    if up.max() > 1e-9 or over.max() > t / 2 + 1e-6 or over.max() < 0.3 * t: bad.append(s + f"(2) {up.max() * 1000:.2f} mm outside the cloth, {over.max() * 1000:.2f} mm beyond the edge, for {t * 1000:.1f} mm thick")
    P = lambda X: np.unique(np.round(X, 7), axis=0, return_inverse=True)[1].ravel(); w = P(V); cnt = len(np.unique(np.round(W[n:], 7), axis=0)); want = 8 * len(np.unique(w[src[n:]]))
    if cnt != want: bad.append(s + f"(3) the fold has {cnt} places, {want} if its seams were closed")
    A = W[G[len(F):]]; f = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); ok = np.linalg.norm(f, axis=1) > 1e-12; m = (f * M[G[len(F):]].sum(1)).sum(1)[ok]; inner = (m <= 0).mean()
    if inner > 0.13: bad.append(s + f"(4) {100 * inner:.0f} % of the fold's faces are turned against its normals")
    w = P(W); e = np.sort(w[np.r_[G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]], 1); e = e[e[:, 0] != e[:, 1]]; E, c = np.unique(e, axis=0, return_counts=True); last = set(w[-len(np.unique(src[n:])):]); left = [k for k in E[c == 1] if not (k[0] in last and k[1] in last)]
    if left or c.max() > 2: bad.append(s + f"(5) {len(left)} open sides, {int((c > 2).sum())} sides of three faces")
    nu = 90; nv = int(H / 0.004); u, v = (x.ravel() for x in np.meshgrid(2 * np.pi * np.arange(nu) / nu, np.linspace(0, H, nv + 1), indexing="ij")); i, j = (x.ravel() for x in np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")); tube = np.r_[np.c_[i * (nv + 1) + j, (i + 1) % nu * (nv + 1) + j, i * (nv + 1) + j + 1], np.c_[i * (nv + 1) + j + 1, (i + 1) % nu * (nv + 1) + j, (i + 1) % nu * (nv + 1) + j + 1]]
    R6, gap = r.uniform(0.03, 0.06), r.uniform(0.3, 0.8) * t; n6 = np.c_[np.cos(u), np.sin(u), 0 * u]; half = np.where(v < H / 2, gap, 4 * t + 0.01); lay = lambda q: n6 * np.c_[q, q, q] + np.c_[0 * u, 0 * u, v]; V6 = np.vstack([lay(R6 + 0 * u), lay(R6 - half) + [0, 0, -0.02] * 1]); W, G, M, src = roll(V6, np.vstack([tube, tube + len(u)]), np.vstack([n6, n6]), t); f6 = np.arange(len(W)) >= len(V6); rad = np.linalg.norm(W[:, :2], axis=1)
    low, high = f6 & (src < len(u)) & (V6[src, 2] < H / 2), f6 & (src < len(u)) & (V6[src, 2] > H / 2)
    if rad[low].min() < R6 - gap or abs(R6 - rad[high].min() - t) > 0.0003: bad.append(s + f"(6) the fold reaches {1000 * (R6 - rad[low].min()):.2f} mm in, the next layer is {1000 * gap:.2f} mm away; {1000 * (R6 - rad[high].min()):.2f} mm where it is free, for {1000 * t:.2f}")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
