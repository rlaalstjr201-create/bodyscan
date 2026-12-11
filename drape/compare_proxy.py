"""Flat-shaded front projection of body + draped garment (no renderer), beside a product photo with a pixel grid.
Usage: python drape/compare_proxy.py <body fitted.npz> <draped.npz> <photo.png> <out.png> [px_per_cm_of_photo head_top_y_px]
"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image
bodyf, garf, photof, out = sys.argv[1:5]
B = np.load(bodyf); G = np.load(garf); ph = Image.open(photof).convert("RGB")
C = np.array([0, -5.6, 1.30]); T = np.array([0, 0, 1.15]); f = T - C; f /= np.linalg.norm(f)
r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f); L = np.array([-0.4, -0.7, 0.6]); L /= np.linalg.norm(L)


def polys(V, F, col):
    P = V - C; d = P @ f; xy = np.c_[P @ r, P @ u] / d[:, None] * np.linalg.norm(T - C)   # metres at the body's plane
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    sh = 0.45 + 0.55 * np.abs(n @ L)
    return xy[F], d[F].mean(1), np.clip(np.array(col)[None] * sh[:, None], 0, 1)


a = polys(B["V"], B["F"], (0.72, 0.72, 0.74)); b = polys(G["V"], G["F"], (0.86, 0.80, 0.62))   # sRGB read off the product photo (219, 205, 159)
tri = np.concatenate([a[0], b[0]]); dep = np.r_[a[1], b[1] - 0.004]; col = np.concatenate([a[2], b[2]])
o = np.argsort(-dep)
H = B["V"][:, 2].max()
fig, ax = plt.subplots(1, 2, figsize=(15, 9))
ax[0].imshow(ph); ax[0].set_xticks(range(0, ph.width, 50)); ax[0].set_yticks(range(0, ph.height, 25)); ax[0].grid(True, lw=0.3, color="k", alpha=0.4)
ax[0].tick_params(labelsize=6); ax[0].set_title("product photo (px)")
ax[1].add_collection(PolyCollection(tri[o], facecolors=col[o], edgecolors="none"))
ax[1].set_aspect("equal"); ax[1].set_xlim(-0.48, 0.48); zc = T[2]
ticks = np.arange(0.55, 1.75, 0.05)
ax[1].set_ylim(0.58 - zc, 1.72 - zc); ax[1].set_yticks(ticks - zc); ax[1].set_yticklabels([f"{t*100:.0f}" for t in ticks], fontsize=6)
ax[1].set_xticks(np.arange(-0.45, 0.46, 0.05)); ax[1].set_xticklabels([f"{t*100:.0f}" for t in np.arange(-0.45, 0.46, 0.05)], fontsize=6)
ax[1].grid(True, lw=0.3, color="k", alpha=0.4); ax[1].set_title(f"simulation, stand-in body {H*100:.0f} cm (cm above floor)")
plt.tight_layout(); plt.savefig(out, dpi=110)
