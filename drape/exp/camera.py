"""Was it the camera? Height and distance of the shop's camera fitted on the front photo, then tried on the back photo.
A level camera: a point nearer than the body's middle is drawn larger about the camera's height. python camera.py"""
import sys

import numpy as np

sys.path[:0] = ["drape/exp"]
import fitcmp as f
import quick

J = np.load("drape/gpu/jobs/m6120599c.npz")
d = np.load(sys.argv[1] if len(sys.argv) > 1 else "drape/out_exp/male3/m6120599c_worn.npz")
V, Bd = d["V"].astype(float), d["body"].astype(float)
b = "products/m6120599/scenes/04_202604081340016853881472069d5dc21a7559_s0"
KEYS = ("length", "sleeve tips down", "sleeve span", "width 10 down", "width 15 down", "width 45 down", "width 55 down")
want = {i: f.measure(*f.photo(b + f"{i}.png", 187)[:2]) for i in (0, 2)}


def seen(P, h, D, side):
    """side 0: from the front (-y), 2: from the back"""
    depth = P[:, 1] if side == 0 else -P[:, 1]
    k = D / (D + depth)
    return np.c_[P[:, 0] * k, P[:, 1], h + (P[:, 2] - h) * k]


def ours(h, D, side):
    im = quick.views(J, seen(V, h, D, side), seen(Bd, h, D, side), ((0, np.pi)[side // 2],))[0]
    a = np.asarray(im).astype(int)
    return f.measure(f.biggest(a[..., 1] - a[..., 0] > 12), quick.PX)


def off(h, D, side):
    g = ours(h, D, side)
    return np.array([g[k] - want[side][k] for k in KEYS])


if __name__ == "__main__":
    grid = [(h, D) for h in (0.3, 0.6, 0.9, 1.2, 1.5) for D in (2.0, 3.0, 5.0)] + [(1.0, 1e6)]
    r = [off(*g, 0) for g in grid]
    print("front, off by", KEYS)
    for g, e in sorted(zip(grid, r), key=lambda x: np.sum(x[1] ** 2)):
        print(g, e.round(1), "rms", round(float(np.sqrt((e ** 2).mean())), 2))
    best = min(zip(grid, r), key=lambda x: np.sum(x[1] ** 2))[0]
    for g in (best, (1.0, 1e6)):
        e = off(*g, 2)
        print("back", g, e.round(1), "rms", round(float(np.sqrt((e ** 2).mean())), 2))
