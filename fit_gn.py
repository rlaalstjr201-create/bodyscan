"""Silhouette fit by damped Gauss-Newton on contour distances (SMPLify-style), instead of blind search.
For every view:
  A) model outline vertices should sit on the video outline  (signed distance of the video mask)
  B) every video outline point should have a model outline vertex next to it
The body is linear in its shape coefficients, so the Jacobian is exact.
Usage: python fit_gn.py <run_dir> [n_components] [every_nth_view]
"""
import sys, os, json, time
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy import ndimage
import fit as FT


def signed_dist(mask):
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return outside - inside  # >0 outside the person


def bilinear(img, uv):
    h, w = img.shape
    u = np.clip(uv[:, 0], 0, w - 1.001); v = np.clip(uv[:, 1], 0, h - 1.001)
    i, j = v.astype(int), u.astype(int); fy, fx = v - i, u - j
    return (img[i, j] * (1 - fx) * (1 - fy) + img[i, j + 1] * fx * (1 - fy)
            + img[i + 1, j] * (1 - fx) * fy + img[i + 1, j + 1] * fx * fy)


class View:
    def __init__(self, views, k):
        self.K, self.w2c, self.size = views.K, views.w2c, views.size
        self.items = []
        for th, m in zip(views.angles, views.masks):
            sd = signed_dist(m)
            gy, gx = np.gradient(sd)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outline = np.concatenate([c[:, 0, :] for c in cs]).astype(float)[::2]
            self.items.append((th, sd, gx, gy, outline))

    def project(self, V, th):
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        A = self.w2c[:3, :3] @ R
        P = V @ A.T + self.w2c[:3, 3]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        uv = np.stack([fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy], 1) - 0.5
        # d(uv)/d(V) per vertex: (N, 2, 3)
        z = P[:, 2]
        dP = np.zeros((len(V), 2, 3))
        dP[:, 0, 0] = fx / z; dP[:, 0, 2] = -fx * P[:, 0] / z ** 2
        dP[:, 1, 1] = fy / z; dP[:, 1, 2] = -fy * P[:, 1] / z ** 2
        return uv, dP @ A

    def outline_vertices(self, uv, F):
        img = FT.draw_silhouette(uv, F, self.size).astype(np.uint8)
        edge = img - cv2.erode(img, np.ones((3, 3), np.uint8))
        d_edge = ndimage.distance_transform_edt(edge == 0)
        return np.nonzero(bilinear(d_edge, uv) < 1.0)[0], img.astype(bool)


def main():
    run = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    mean, comps, std, F, _ = FT.load_model(k)
    n = len(mean)
    # dV/dx: (N*3, k+2)
    Bm = (comps * std[:, None]).T  # (N*3, k)
    Bt = np.zeros((n * 3, 2)); Bt[0::3, 0] = 0.05; Bt[1::3, 1] = 0.05
    Bfull = np.concatenate([Bm, Bt], 1).reshape(n, 3, k + 2)
    x = np.zeros(k + 2)
    PRIOR = float(os.environ.get("PRIOR", 2.0))   # pull toward the average body, in pixel^2 units per coefficient
    t0 = time.time()
    for scale, iters in ((0.25, 15), (0.5, 12), (1.0, int(os.environ.get("FULL_ITERS", 8)))):
        FT.SCALE = scale
        views = View(FT.Views(run, every), k)
        mu = 1.0
        for it in range(iters):
            V = FT.body_from(x, mean, comps, std, k)
            JTJ = PRIOR * np.diag(np.r_[np.ones(k), np.zeros(2)])
            JTr = PRIOR * np.r_[x[:k], np.zeros(2)]
            cost, iou = PRIOR * np.sum(x[:k] ** 2), []
            for th, sd, gx, gy, outline in views.items:
                uv, duv = views.project(V, th)
                b, mimg = views.outline_vertices(uv, F)
                tgt = sd < 0
                iou.append(np.sum(mimg & tgt) / max(1, np.sum(mimg | tgt)))
                Jv = np.einsum("nij,njk->nik", duv[b], Bfull[b])           # (nb, 2, k+2)
                # A: outline vertices onto the video outline
                rA = bilinear(sd, uv[b])
                g = np.stack([bilinear(gx, uv[b]), bilinear(gy, uv[b])], 1)
                JA = np.einsum("ni,nik->nk", g, Jv)
                wA = 1.0 / max(1, len(b))
                # B: each video outline point pulls its nearest model outline vertex
                tree = cKDTree(uv[b])
                dist, nn = tree.query(outline)
                keep = dist < 40 * scale * 4
                rB = (uv[b][nn[keep]] - outline[keep]).ravel()
                JB = Jv[nn[keep]].reshape(-1, k + 2)
                wB = 1.0 / max(1, keep.sum())
                JTJ += wA * JA.T @ JA + wB * JB.T @ JB
                JTr += wA * JA.T @ rA + wB * JB.T @ rB
                cost += wA * np.sum(rA ** 2) + wB * np.sum(rB ** 2)
            step = np.linalg.solve(JTJ + mu * np.diag(np.diag(JTJ) + 1e-6), -JTr)
            x = x + step
            print(f"scale {scale:.2f} it {it:2d}  overlap {np.mean(iou)*100:5.1f}%  cost {cost:9.3f}  {time.time()-t0:4.0f}s", flush=True)
            mu = max(0.05, mu * 0.6)
    V = FT.body_from(x, mean, comps, std, k)
    np.savez(os.path.join(run, "fitted.npz"), V=V, F=F, x=x)


if __name__ == "__main__":
    main()
