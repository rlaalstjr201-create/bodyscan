"""Bake image-AI looks of several camera views onto a draped garment, as one texture for the 3D viewer.

The garment is rendered white from a few sides (render_cycles.py, same cameras), each render is dressed by the image
AI (Gemini, strict "texture swap" prompt, so every edge stays where it was), and here every texel of the garment's
pattern is looked up in the views that see it, weighted by how squarely each view faces it. Texels no view sees
take the colour of the nearest seen texel.

Usage: python drape/bake_views.py <draped.npz> <body fitted.npz> <out prefix> <image>@<az deg>[@x0,y0,x1,y1[@mask.png]] ...
  image: the AI result for that view; with a box, the image covers that box of the full render (the crop the AI
  was given), else the whole frame. mask: render_cycles' magenta garment render of that view (only its inside, shrunk
  by ERODE px, is sampled). az: render_cycles.py's turn (front 0, side 90, back 180, az270).
  -> <prefix>.png (texture), <prefix>_uv.npz ("uv" per garment vertex) for export_viewer.py look "tex=<png>;<uv>",
     <prefix>_cover.png (which view each texel took: red front, green 90, blue back, yellow 270, black none).
Camera (render_cycles.shoot): 85 mm lens on a 36 mm sensor fitted to the longer side, 900 x 1400 px, at distance 5.6
from (0, 0, 0.88), raised 0.15, looking at (0, 0, 0.88)."""
import os, sys
import numpy as np
from PIL import Image

RES = tuple(int(v) for v in os.environ.get("RES", "900,1400").split(","));   # as render_cycles.py
LENS, SENSOR = 85.0, 36.0; CZ, DIST, RISE = 0.88, 5.6, 0.15
PX_CM = 8                                       # texture texels per cm of pattern
ERODE = 4                                       # px the garment mask is shrunk by
VIS_TOL = 0.012                                 # a point is seen if it is within 1.2 cm of the nearest surface there


def camera(az):
    """World -> (pixel x, pixel y, depth) for render_cycles' camera turned by az (radians)."""
    c = np.array([DIST * np.sin(az), -DIST * np.cos(az), CZ + RISE]); t = np.array([0, 0, CZ])
    fwd = (t - c) / np.linalg.norm(t - c); right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = LENS / SENSOR * max(RES)

    def proj(P):
        d = P - c; z = d @ fwd
        return np.stack([RES[0] / 2 + f_px * (d @ right) / z, RES[1] / 2 - f_px * (d @ up) / z, z], -1)
    return proj, c


def raster(P2, F, shape, vals=None):
    """Rasterize triangles (pixel coords + depth in P2[:, 2]) into a depth buffer; with vals (per triangle, int),
    also an id buffer. Plain numpy, triangle by triangle over its bounding box."""
    H, W = shape; zb = np.full((H, W), np.inf); ib = np.full((H, W), -1, int)
    for k, f in enumerate(F):
        p = P2[f]; x0, y0 = np.floor(p[:, :2].min(0)).astype(int); x1, y1 = np.ceil(p[:, :2].max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = p[0, :2], p[1, :2], p[2, :2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den; w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * p[0, 2] + w1 * p[1, 2] + w2 * p[2, 2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]; better = inside & (z < sub)
        sub[better] = z[better]
        if vals is not None:
            ib[y0:y1 + 1, x0:x1 + 1][better] = vals[k]
    return zb, ib


def atlas(UV, F, pid):
    """Lay the pattern panels side by side (rows of panels, 2 cm apart): per-vertex atlas coordinates in texels."""
    out = np.zeros_like(UV); x = y = row_h = 0.0; gap = 0.02; width = 1.6
    for k in np.unique(pid):
        m = pid == k; lo, hi = UV[m].min(0), UV[m].max(0)
        if x > 0 and x + (hi - lo)[0] > width:
            x, y, row_h = 0.0, y + row_h + gap, 0.0
        out[m] = UV[m] - lo + [x, y]; x += (hi - lo)[0] + gap; row_h = max(row_h, (hi - lo)[1])
    return (out + gap) * 100 * PX_CM


def main():
    draped, bodyf, pre = sys.argv[1:4]
    D = np.load(draped); V, F, UV = D["V"], D["F"], D["UV"]
    B = np.load(bodyf); BV, BF = B["V"], B["F"]
    pid = np.load(draped.replace("draped.npz", "box_mesh.npz"))["pid"]
    views = []
    for a in sys.argv[4:]:
        parts = a.split("@"); img = Image.open(parts[0]).convert("RGB"); az = np.radians(float(parts[1]))
        if len(parts) > 2:
            x0, y0, x1, y1 = (int(v) for v in parts[2].split(","))
            full = Image.new("RGB", RES, (0, 0, 0)); full.paste(img.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))
            img = full
            gm = np.zeros((RES[1], RES[0]), bool); gm[y0:y1, x0:x1] = True     # outside the box the AI said nothing
        else:
            img = img.resize(RES, Image.LANCZOS); gm = None
        if len(parts) > 3:      # the simulation's own garment mask render (magenta), shrunk 4 px: the AI's edge can sit a
            from scipy.ndimage import binary_erosion          # few px off, and there it would paint background or skin
            mk = np.asarray(Image.open(parts[3]).convert("RGB"), int)
            gm = gm & binary_erosion((mk[..., 0] - mk[..., 1] > 40) & (mk[..., 2] - mk[..., 1] > 40), iterations=ERODE)
        views.append((np.asarray(img, float), az, gm))

    # texel -> 3D point: rasterize the garment's faces in atlas space
    A = atlas(UV, F, pid); W, H = (np.ceil(A.max(0)).astype(int) + 2 * PX_CM)
    A3 = np.c_[A, np.zeros(len(A))]
    _, tri = raster(A3, F, (H, W), vals=np.arange(len(F)))
    ty, tx = np.nonzero(tri >= 0); fk = tri[ty, tx]
    p = A[F[fk]]; q = np.stack([tx + 0.5, ty + 0.5], 1)
    v0, v1 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; v2 = q - p[:, 0]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1); d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01; wb = (d11 * d20 - d01 * d21) / den; wc = (d00 * d21 - d01 * d20) / den
    bary = np.stack([1 - wb - wc, wb, wc], 1)
    P = (V[F[fk]] * bary[:, :, None]).sum(1)
    n = np.cross(V[F[fk, 1]] - V[F[fk, 0]], V[F[fk, 2]] - V[F[fk, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12

    acc = np.zeros((len(P), 3)); wsum = np.zeros(len(P)); best = np.full(len(P), -1); bestw = np.zeros(len(P))
    allV = np.r_[V, BV]; allF = np.r_[F, BF + len(V)]
    for j, (img, az, gm) in enumerate(views):
        proj, c = camera(az)
        zb, _ = raster(proj(allV), allF, (RES[1], RES[0]))
        pp = proj(P); xi, yi = pp[:, 0].astype(int), pp[:, 1].astype(int)
        ok = (xi >= 0) & (xi < RES[0]) & (yi >= 0) & (yi < RES[1])
        seen = np.zeros(len(P), bool); seen[ok] = pp[ok, 2] <= zb[yi[ok], xi[ok]] + VIS_TOL
        if gm is not None:
            seen[ok] &= gm[yi[ok], xi[ok]]
        to_cam = c - P; to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
        w = np.abs((n * to_cam).sum(1)) ** 4 * seen          # cloth normals point either way: use |cos|
        acc[seen] += w[seen, None] * img[yi[seen], xi[seen]]; wsum += w
        b = w > bestw; best[b] = j; bestw[b] = w[b]
        print(f"view az {np.degrees(az):.0f}: sees {seen.mean() * 100:.0f}% of the cloth", flush=True)

    tex = np.zeros((H, W, 3)); have = np.zeros((H, W), bool)
    got = wsum > 1e-6; tex[ty[got], tx[got]] = acc[got] / wsum[got, None]; have[ty[got], tx[got]] = True
    print(f"texels seen by some view: {got.mean() * 100:.0f}%", flush=True)
    from scipy.ndimage import distance_transform_edt
    _, (iy, ix) = distance_transform_edt(~have, return_indices=True)
    tex = tex[iy, ix]                                        # unseen texels and the margins: nearest seen colour
    Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8)).save(pre + ".png")
    pal = np.array([[220, 40, 40], [40, 200, 40], [40, 80, 230], [230, 200, 30], [200, 60, 200], [60, 200, 200]])
    cov = np.zeros((H, W, 3), np.uint8); cov[ty[got], tx[got]] = pal[best[got] % len(pal)]
    Image.fromarray(cov).save(pre + "_cover.png")
    np.savez(pre + "_uv.npz", uv=np.c_[A[:, 0] / W, 1 - A[:, 1] / H].astype(np.float32))
    print(f"wrote {pre}.png ({W} x {H}), {pre}_uv.npz, {pre}_cover.png")


if __name__ == "__main__":
    main()
