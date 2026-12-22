"""Is a dark gap in the viewer dark in truth? The light stored in a page against the same sum with many more directions and a finer grid.
  python drape/exp/gap_light.py <page name>      (PYTHONPATH=".pylib;drape")"""
import base64
import json
import sys

import numpy as np

import bounce
from open_sky import directions

text = open(f"viewer/{sys.argv[1]}.html", encoding="utf-8").read()
data = json.JSONDecoder().raw_decode(text[text.index("DATA = ") + 7:])[0]
read = lambda s, t: np.frombuffer(base64.b64decode(s), t)
mesh = [(read(o["V"], "<f4").reshape(-1, 3).astype(float), read(o["F"], "<u4").reshape(-1, 3)) for o in data]
V, F = mesh[1]
n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1)
N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
sky = read(data[1]["sky"], "<f4").reshape(-1, 2)[:, 0]
sent = read(data[1]["sent"][0], "<u2").reshape(-1, 3).mean(1) / 65535 * data[1]["most"]

az, el = np.radians(35), np.radians(30)
eye = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def round_arm(m):
    """only the faces about one arm: the finer sum over the whole figure took more than six minutes"""
    c = m[0][m[1]].mean(1)
    return m[0], m[1][(c[:, 0] > 0) & (np.abs(c[:, 1] - 1.27) < 0.3)]


fine = np.vstack([bounce.samples(v, f, 0.0016)[0] for v, f in map(round_arm, mesh)])
near = (np.abs(V[:, 0] - 0.2) < 0.08) & (np.abs(V[:, 1] - 1.27) < 0.12)
pick = np.flatnonzero(near & (N @ eye > 0.05))
stand = np.array([0, 1.25, 0]) + 1.1 * eye      # the camera is near: rays spread, they are not parallel
right = np.array([np.cos(az), 0, -np.sin(az)])


def picture(X):
    """where the camera has X: across, up (each per metre away), and how far"""
    d = X - stand
    far = -(d @ eye)
    return (d @ right) / far, (d @ np.cross(eye, right)) / far, far


grid = 0.0025
x, y, far = picture(fine)
key = (np.floor(x / grid) * 100003 + np.floor(y / grid)).astype(int)
order = np.lexsort((far, key))
first_of, at = np.unique(key[order], return_index=True)
x, y, away = picture(V[pick])
k = (np.floor(x / grid) * 100003 + np.floor(y / grid)).astype(int)
found = np.searchsorted(first_of, k).clip(0, len(first_of) - 1)
seen = (first_of[found] == k) & (away < far[order][at][found] + 0.004)
total = sky + sent
pick = pick[seen & (total[pick] < 0.06)]
print(f"{len(pick)} points of the cloth's outside seen by view 5 under one arm get under 0.06 of light; where: {V[pick].mean(0).round(3) if len(pick) else ''}")
pick = pick[:: max(1, len(pick) // 200)]


def share(points, directions_, cell):
    """the cosine-weighted share of the sky on the outer side"""
    first = bounce.first_seen(points, V[pick], N[pick], directions_, cell)
    c = np.maximum(N[pick] @ directions_.T, 0)
    return (c * (first.T < 0)).sum(1) / np.maximum(c.sum(1), 1e-9)


coarse = np.vstack([bounce.samples(v, f, 0.0032)[0] for v, f in map(round_arm, mesh)])
for name, x in (("stored", sky[pick]), ("192 directions, 4 mm", share(coarse, directions(192), 0.004)), ("700 directions, 4 mm", share(coarse, directions(700), 0.004)),
                ("192 directions, 2 mm", share(fine, directions(192), 0.002)), ("700 directions, 2 mm", share(fine, directions(700), 0.002))):
    print(f"{name:24s} sky: mean {x.mean():.4f}, tenth {np.percentile(x, 10):.4f}, middle {np.median(x):.4f}; none at all {np.mean(x < 1e-6) * 100:.0f} %")
print(f"stored light sent on: mean {sent[pick].mean():.4f}, middle {np.median(sent[pick]):.4f}")
