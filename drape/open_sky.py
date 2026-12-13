"""How much of the sky each point of a surface sees: the light that reaches an arm pit or the inside of a sleeve. The viewer lit the cloth
deep between sleeve and body as brightly as the chest: pale, hard-edged patches a blind judge took for torn cloth (2026-12-12)."""
import numpy as np
from numba import njit, prange


def directions(n):
    i = np.arange(n) + 0.5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** 0.5) * i; r = np.sqrt(1 - z * z); return np.c_[r * np.cos(a), r * np.sin(a), z]


def scatter(V, F, gap):
    """points on every face, at most about `gap` apart"""
    T = V[F]; e = np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1); out = [V]
    for k in np.unique(np.ceil(e / gap).astype(int)):
        s = T[np.ceil(e / gap).astype(int) == k]; k = max(int(k), 1); i, j = (x.ravel() for x in np.meshgrid(np.arange(k + 1), np.arange(k + 1))); ok = i + j <= k; i, j = i[ok] / k, j[ok] / k
        out.append((s[:, None, 0] * (1 - i - j)[None, :, None] + s[:, None, 1] * i[None, :, None] + s[:, None, 2] * j[None, :, None]).reshape(-1, 3))
    return np.vstack(out)


@njit(parallel=True, cache=True)
def look(S, P, N, D, cell):
    """what open_sky sums over the directions D, each on a processor of its own (48 s by numpy, 2026-12-13)"""
    m = len(D); n = len(P); parts = 16; seen = np.zeros((parts, 2, n)); whole = np.zeros((parts, 2, n))
    for part in prange(parts):
        for q in range(part, m, parts):
            d = D[q]; e = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.7 else np.array([0.0, 1.0, 0.0]); u = np.array([d[1] * e[2] - d[2] * e[1], d[2] * e[0] - d[0] * e[2], d[0] * e[1] - d[1] * e[0]]); u /= np.sqrt((u * u).sum())
            w = np.array([d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]]); a0 = b0 = np.inf; a1 = b1 = -np.inf
            for X in (S, P):
                for i in range(len(X)):
                    a = X[i, 0] * u[0] + X[i, 1] * u[1] + X[i, 2] * u[2]; b = X[i, 0] * w[0] + X[i, 1] * w[1] + X[i, 2] * w[2]; a0 = min(a0, a); a1 = max(a1, a); b0 = min(b0, b); b1 = max(b1, b)
            H = np.full((int((a1 - a0) / cell) + 3, int((b1 - b0) / cell) + 3), -np.inf)
            for i in range(len(S)):
                a = int((S[i, 0] * u[0] + S[i, 1] * u[1] + S[i, 2] * u[2] - a0) / cell) + 1; b = int((S[i, 0] * w[0] + S[i, 1] * w[1] + S[i, 2] * w[2] - b0) / cell) + 1; h = S[i, 0] * d[0] + S[i, 1] * d[1] + S[i, 2] * d[2]
                if h > H[a, b]:
                    H[a, b] = h
            for i in range(n):
                a = int((P[i, 0] * u[0] + P[i, 1] * u[1] + P[i, 2] * u[2] - a0) / cell) + 1; b = int((P[i, 0] * w[0] + P[i, 1] * w[1] + P[i, 2] * w[2] - b0) / cell) + 1; c = N[i, 0] * d[0] + N[i, 1] * d[1] + N[i, 2] * d[2]
                slack = cell * (1.5 + 1.5 * np.sqrt(max(1 - c * c, 0.0)) / max(abs(c), 0.1)); k = 0 if c > 0 else 1; whole[part, k, i] += abs(c)      # slack: its own surface is not in its way
                if H[a, b] <= P[i, 0] * d[0] + P[i, 1] * d[1] + P[i, 2] * d[2] + slack:
                    seen[part, k, i] += abs(c)
    return seen, whole


def open_sky(P, N, blockers, cell=0.004, n=192):
    """(outside, inside): the cosine-weighted share, 0..1, of the half space over each point P on the side of its normal N, and on the other side,
    not hidden by the blockers ([(V, F), ...], metres). For each direction the blockers are laid into a grid across it (a depth picture)."""
    S = np.vstack([scatter(np.asarray(V, float), np.asarray(F, int), cell * 0.8) for V, F in blockers]); N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    seen, whole = look(S, np.asarray(P, float), N, directions(n), cell); return seen.sum(0) / np.maximum(whole.sum(0), 1e-9)
