"""Fit a smooth body model to turntable silhouettes.
Body model: PCA of random MPFB bodies (model/bodies400.npz), so every result is a full, smooth human mesh.
Search: CMA-ES over shape coefficients + position, scoring how well rendered silhouettes overlap the video's.
Usage: python fit.py <run_dir> [n_components] [n_views]
"""
import sys, os, json, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = 0.5  # silhouettes compared at half resolution


def load_model(k, name=None):
    # BODY_MODEL picks the sample set, e.g. bodies_female.npz (macro-only, one gender); default: mixed 400
    d = np.load(os.path.join(HERE, "model", name or os.environ.get("BODY_MODEL", "bodies400.npz")))
    V = d["V"].astype(np.float64)
    V[:, :, 2] -= V[:, :, 2].min(axis=1, keepdims=True)  # feet on the floor
    mean = V.mean(0)
    X = (V - mean).reshape(len(V), -1)
    # PCA through the small sample-by-sample Gram matrix (a full SVD of the wide matrix could stall)
    ev, U = np.linalg.eigh(X @ X.T)
    o = np.argsort(ev)[::-1]; ev, U = np.clip(ev[o], 0, None), U[:, o]
    S = np.sqrt(ev)
    Wt = (U[:, :k].T @ X) / np.maximum(S[:k, None], 1e-12)
    std = S / np.sqrt(len(V) - 1)
    return mean, Wt, std[:k], d["F"], float(np.sum(S[:k] ** 2) / np.sum(S ** 2))


def draw_silhouette(uv, F, size):
    """Union of all triangles. One triangle per call: fillPoly with many polygons fills even-odd and leaves holes."""
    img = np.zeros((size[1], size[0]), np.uint8)
    for p in np.round(uv[F] * 16).astype(np.int32):
        cv2.fillConvexPoly(img, p, 1, shift=4)
    return img.astype(bool)


class Views:
    def __init__(self, run, every):
        cam = json.load(open(os.path.join(run, "camera.json")))
        self.K = np.array(cam["K"]) * [[SCALE], [SCALE], [1]]
        self.w2c = np.array(cam["w2c"])
        self.size = (int(cam["W"] * SCALE), int(cam["H"] * SCALE))
        sel = list(range(0, len(cam["angles"]), every))
        self.angles = [cam["angles"][i] for i in sel]
        self.masks = []
        for i in sel:
            m = cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), cv2.IMREAD_GRAYSCALE)
            self.masks.append(cv2.resize(m, self.size, interpolation=cv2.INTER_AREA) > 127)

    def render(self, V, F, th):
        c, s = np.cos(th), np.sin(th)
        x, y = c * V[:, 0] - s * V[:, 1], s * V[:, 0] + c * V[:, 1]
        P = self.w2c[:3] @ np.stack([x, y, V[:, 2], np.ones(len(V))])
        # -0.5: Blender measures pixels from their edge, OpenCV from their centre
        uv = np.stack([self.K[0, 0] * P[0] / P[2] + self.K[0, 2], self.K[1, 1] * P[1] / P[2] + self.K[1, 2]], 1) - 0.5
        return draw_silhouette(uv, F, self.size)

    def loss(self, V, F):
        tot = 0.0
        for th, m in zip(self.angles, self.masks):
            r = self.render(V, F, th)
            tot += 1.0 - np.sum(r & m) / max(1, np.sum(r | m))
        return tot / len(self.angles)


_W = {}


def _init(run, k, every):
    mean, comps, std, F, _ = load_model(k)
    _W.update(mean=mean, comps=comps, std=std, F=F, k=k, views=Views(run, every))


def body_from(x, mean, comps, std, k):
    V = mean + ((x[:k] * std) @ comps).reshape(-1, 3)
    V[:, 0] += x[k] * 0.05
    V[:, 1] += x[k + 1] * 0.05
    return V


PRIOR = 0.002


def _f(x):
    w = _W
    return w["views"].loss(body_from(x, w["mean"], w["comps"], w["std"], w["k"]), w["F"]) + PRIOR * np.mean(x[:w["k"]] ** 2)


def cma_es(f, x0, sigma, iters, popsize, seed=0, log=None, fmap=None):
    """Plain CMA-ES (Hansen's defaults). fmap evaluates a whole population (e.g. in parallel)."""
    fmap = fmap or (lambda X: [f(x) for x in X])
    rng = np.random.default_rng(seed)
    n = len(x0); lam = popsize; mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n); cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = np.array(x0, float); C = np.eye(n); pc = np.zeros(n); ps = np.zeros(n)
    best = (np.inf, m.copy())
    for g in range(iters):
        D2, B = np.linalg.eigh(C); D = np.sqrt(np.maximum(D2, 1e-20))
        Z = rng.standard_normal((lam, n)); Y = Z @ (B * D).T; X = m + sigma * Y
        fit = np.array(fmap(X)); order = np.argsort(fit)
        if fit[order[0]] < best[0]:
            best = (fit[order[0]], X[order[0]].copy())
        yw = w @ Y[order[:mu]]; m = m + sigma * yw
        invsqrtC = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsqrtC @ yw
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        Yo = Y[order[:mu]]
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cmu * (Yo.T * w) @ Yo
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        if log and g % 10 == 0:
            log(g, best[0], sigma)
    return best


if __name__ == "__main__":
    run = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    from multiprocessing import Pool
    mean, comps, std, F, kept = load_model(k)
    print(f"shape space: {k} components keep {kept*100:.2f}% of body variation", flush=True)
    t = time.time()
    with Pool(10, initializer=_init, initargs=(run, k, every)) as pool:
        best = cma_es(None, np.zeros(k + 2), 0.5, iters=int(os.environ.get("ITERS", 150)), popsize=20,
                      fmap=lambda X: pool.map(_f, list(X)),
                      log=lambda g, b, s: print(f"gen {g:4d}  loss {b:.4f}  step {s:.3f}  {time.time()-t:.0f}s", flush=True))
    x = best[1]
    V = body_from(x, mean, comps, std, k)
    np.savez(os.path.join(run, "fitted.npz"), V=V, F=F, x=x)
    print("final loss", round(best[0], 4))
