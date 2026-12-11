"""Second stage for a real subject, on top of fit_real2.py (pose, camera, turn angles stay fixed):
 1) detail transfer - keep the fitted body's smooth shape but take the fine surface detail (wavelengths
    below ~7 cm) from the default MPFB body. Removes creases the PCA shape space extrapolated.
 2) smooth offsets along the normal - d = Phi c, Phi = the 300 lowest mesh harmonics (model/harmonics.npz),
    fitted to all silhouettes. The "SMPL + D" idea of Alldieck et al. 2018, kept smooth so mask noise
    cannot carve bumps. Each silhouette residual touches one vertex, so the data term is diagonal per vertex.
Held near zero: head (hair), inner thighs/crotch (touching thighs leave no gap in any silhouette),
hands and feet; arms and armpit sides are held more firmly (their per-frame pose errors would become shape).
Usage: python fit_detail.py <run_dir>      Env: LAM_MAG, LAM_SMOOTH
"""
import sys, os, json, time
import numpy as np
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
import fit as FT
from fit_gn import signed_dist, bilinear
from fit_real import project

HERE = os.path.dirname(os.path.abspath(__file__))
LAM_MAG = float(os.environ.get("LAM_MAG", 1.0))
LAM_SMOOTH = float(os.environ.get("LAM_SMOOTH", 0.3))


def normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for j in range(3):
        np.add.at(N, F[:, j], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def main():
    run = sys.argv[1]
    base = os.path.join(run, "fitted_base.npz")
    if not os.path.exists(base):
        os.replace(os.path.join(run, "fitted.npz"), base)
    d0 = np.load(base)
    V, VP, F, lab = d0["V"], d0["Vposed_views"], d0["F"], d0["lab"]
    n = len(V)
    prm = json.load(open(os.path.join(run, "fit_params2.json")))
    cam = json.load(open(os.path.join(run, "camera.json")))
    K0 = np.array(cam["K"])
    th = np.radians(prm["angles_deg"]); Tv = np.array(prm["T_views"]); tilt = np.radians(prm["tilt_deg"])
    nv = len(th)
    masks = [cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), cv2.IMREAD_GRAYSCALE) > 127 for i in range(nv)]
    hm = np.load(os.path.join(HERE, "model", "harmonics.npz")); Phi, lam = hm["Phi"], hm["lam"]

    # 1) detail transfer
    N0 = normals(V, F)
    mean = FT.load_model(1)[0]
    mean = mean * (np.ptp(V[:, 2]) / np.ptp(mean[:, 2]))
    D = mean - V
    high = D - Phi @ (Phi.T @ D)                        # fine detail difference
    dn = np.sum(high * N0, 1)                           # use its normal part, so posed views can follow
    V1 = V + dn[:, None] * N0
    NP = [normals(VP[v], F) for v in range(nv)]
    VP1 = [VP[v] + dn[:, None] * NP[v] for v in range(nv)]
    print(f"detail transfer: |change| mean {np.abs(dn).mean()*1000:.1f}mm, max {np.abs(dn).max()*1000:.1f}mm")

    # 2) smooth offsets
    Hh = np.ptp(V[:, 2])
    arms = (lab == 2) | (lab == 3)
    inner = (V[:, 2] > 0.30 * Hh) & (V[:, 2] < 0.50 * Hh) & (np.abs(V[:, 0]) < 0.07)
    armpit_sides = (lab == 0) & (V[:, 2] > 0.66 * Hh) & (np.abs(V[:, 0]) > 0.10)
    mag = np.full(n, LAM_MAG)
    mag[arms | armpit_sides] = 30 * LAM_MAG
    mag[(lab == 1) | inner | (arms & (V[:, 2] < 0.60 * Hh)) | (V[:, 2] < 0.06 * Hh)] = 3e3
    Pc = (Phi * mag[:, None]).T @ Phi + LAM_SMOOTH * np.diag(lam) * n

    NP1 = [normals(VP1[v], F) for v in range(nv)]
    N1 = normals(V1, F)
    c = np.zeros(len(lam))
    t0 = time.time()
    for scale, iters in ((0.5, 5), (1.0, 3)):
        size = (int(cam["W"] * scale), int(cam["H"] * scale))
        Ks = K0 * [[scale], [scale], [1]]
        items = []
        for m in masks:
            ms = cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127
            sd = signed_dist(ms); gy, gx = np.gradient(sd)
            cs, _ = cv2.findContours(ms.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            items.append((ms, sd, gx, gy, np.concatenate([q[:, 0, :] for q in cs]).astype(float)[::2]))
        for it in range(iters):
            d = Phi @ c
            H = np.zeros(n); g = np.zeros(n); ious = []
            for v, (ms, sd, gx, gy, outline) in enumerate(items):
                X = VP1[v] + d[:, None] * NP1[v]
                uv, duv = project(X, th[v], Tv[v], tilt, Ks)
                img = FT.draw_silhouette(uv, F, size)
                ious.append(np.sum(img & ms) / max(1, np.sum(img | ms)))
                edge = img.astype(np.uint8) - cv2.erode(img.astype(np.uint8), np.ones((3, 3), np.uint8))
                b = np.nonzero(bilinear(ndimage.distance_transform_edt(edge == 0), uv) < 1.0)[0]
                if len(b) < 10:
                    continue
                m2 = np.einsum("nij,nj->ni", duv[b], NP1[v][b])          # pixels per metre of offset
                rA = bilinear(sd, uv[b])
                JA = np.sum(np.stack([bilinear(gx, uv[b]), bilinear(gy, uv[b])], 1) * m2, 1)
                wA = 1.0 / len(b)
                np.add.at(H, b, wA * JA ** 2); np.add.at(g, b, wA * JA * rA)
                dd, nn = cKDTree(uv[b]).query(outline)
                keep = dd < 30 * scale * 4
                wB = 1.0 / max(1, keep.sum())
                idx = nn[keep]
                np.add.at(H, b[idx], wB * np.sum(m2[idx] ** 2, 1))
                np.add.at(g, b[idx], wB * np.sum(m2[idx] * (uv[b][idx] - outline[keep]), 1))
            A = (Phi * H[:, None]).T @ Phi + Pc
            c = c - np.linalg.solve(A + 1e-9 * np.eye(len(c)), Phi.T @ g + Pc @ c)
            d = Phi @ c
            print(f"offsets scale {scale:.1f} it {it}  overlap {np.mean(ious)*100:5.1f}%  |d| mean {np.abs(d).mean()*1000:4.1f}mm "
                  f"max {np.abs(d).max()*1000:4.1f}mm  {time.time()-t0:4.0f}s", flush=True)

    d = Phi @ c
    Vout = V1 + d[:, None] * N1
    Vout[:, 2] -= Vout[:, 2].min()
    Vposed = np.array([VP1[v] + d[:, None] * NP1[v] for v in range(nv)])
    np.savez(os.path.join(run, "fitted.npz"), V=Vout, Vposed_views=Vposed, F=F, x=d0["x"], lab=lab, offset=d, detail=dn)
    prm["overlap_detail"] = float(np.mean(ious))
    json.dump(prm, open(os.path.join(run, "fit_params2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
