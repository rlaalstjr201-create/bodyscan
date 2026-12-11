"""Fit the body model to a real turntable video (People Snapshot or the user's own).
Unknowns: shape (PCA), per-view turn angle, camera position (3) and tilt (1), arm and leg spread (6 angles).
Known: lens (K), the person's height. The head is left out of the outline match (hair).
Usage: python fit_real.py <run_dir> [n_components]
"""
import sys, os, json, time
import numpy as np
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
import fit as FT
import measure as M
from fit_gn import signed_dist, bilinear


# ---------- body parts on the template (same vertex order for every body) ----------
def part_labels(mean, F):
    """0 torso, 1 head, 2 left arm, 3 right arm, 4 left leg, 5 right leg (left = +x)."""
    Hm = mean[:, 2].max()
    zs = np.arange(0.30 * Hm, 0.95 * Hm, 0.005)
    prof = M.truth_profile(mean, F, zs)
    st = M.standard(zs, prof, Hm)
    crotch = st["crotch_height"]
    g = np.array([p[1] for p in prof])
    neck_band = (zs > 0.80 * Hm) & (zs < 0.90 * Hm)
    z_neck = float(zs[neck_band][np.argmin(g[neck_band])])
    lab = np.zeros(len(mean), int)
    lab[mean[:, 2] > z_neck] = 1
    for z in np.arange(0.0, z_neck, 0.01):
        sel = np.nonzero((mean[:, 2] >= z - 0.005) & (mean[:, 2] < z + 0.005) & (lab == 0))[0]
        loops = M.mesh_slice(mean, F, z)
        if not sel.size or not loops:
            continue
        areas = np.array([M.poly_area(l) for l in loops])
        owner = np.full(len(sel), -1)
        best = np.full(len(sel), np.inf)
        for li, l in enumerate(loops):
            d, _ = cKDTree(l).query(mean[sel, :2])
            better = d < best
            owner[better], best[better] = li, d[better]
        order = np.argsort(-areas)
        if z >= crotch:
            body = {order[0]}
            for li, v in zip(owner, sel):
                if li not in body:
                    lab[v] = 2 if mean[v, 0] > 0 else 3
        else:
            legs = set(order[:2])
            for li, v in zip(owner, sel):
                if li in legs:
                    lab[v] = 4 if mean[v, 0] > 0 else 5
                else:
                    lab[v] = 2 if mean[v, 0] > 0 else 3
    return lab, z_neck, crotch


def smooth_weights(w, F, iters=6):
    """Blend a 0/1 part mask across the seam so bending does not tear the surface."""
    n = len(w)
    rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    deg = np.bincount(rows, minlength=n).astype(float)
    for _ in range(iters):
        w = 0.5 * w + 0.5 * np.bincount(rows, weights=w[cols], minlength=n) / np.maximum(deg, 1)
    return w


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class Rig:
    """Arms swing out (about y) and forward (about x) at the shoulder; legs spread (about y) at the hip."""
    def __init__(self, mean, F, lab):
        self.parts = []
        for part, sign in ((2, 1), (3, -1), (4, 1), (5, -1)):
            m = (lab == part).astype(float)
            w = smooth_weights(m, F)
            zz = mean[lab == part, 2]
            top = (lab == part) & (mean[:, 2] > zz.max() - 0.03)
            self.parts.append((w, np.nonzero(top)[0], sign, part in (2, 3)))

    def apply(self, V, ang):
        """ang: [armL_out, armR_out, armL_fwd, armR_fwd, legL_out, legR_out]. Returns posed V and per-vertex 3x3 maps."""
        Vp = V.copy()
        Mv = np.broadcast_to(np.eye(3), (len(V), 3, 3)).copy()
        for k, (w, top, sign, is_arm) in enumerate(self.parts):
            pivot = V[top].mean(0)
            if is_arm:
                R = rot("y", -sign * ang[k]) @ rot("x", ang[2 + k])
            else:
                R = rot("y", -sign * ang[4 + (k - 2)])
            moved = (V - pivot) @ R.T + pivot
            sel = w > 1e-3
            Vp[sel] = V[sel] + w[sel, None] * (moved[sel] - V[sel])
            Mv[sel] = (1 - w[sel, None, None]) * np.eye(3) + w[sel, None, None] * R
        return Vp


A0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])  # world (x right, y away, z up) -> camera (x right, y down, z fwd)


def project(V, th, T, tilt, K):
    c, s = np.cos(th), np.sin(th)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    A = rot("x", tilt) @ A0 @ Rz
    P = V @ A.T + T
    uv = np.stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]], 1)
    z = P[:, 2]
    d = np.zeros((len(V), 2, 3))
    d[:, 0, 0] = K[0, 0] / z; d[:, 0, 2] = -K[0, 0] * P[:, 0] / z ** 2
    d[:, 1, 1] = K[1, 1] / z; d[:, 1, 2] = -K[1, 1] * P[:, 1] / z ** 2
    return uv, d @ A


def main():
    run = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    cam = json.load(open(os.path.join(run, "camera.json")))
    mean, comps, std, F, _ = FT.load_model(k)
    n = len(mean)
    lab, z_neck, crotch = part_labels(mean, F)
    # put the model's origin on the torso's vertical centre line (it turns about this line)
    mean = mean - np.r_[mean[lab == 0, :2].mean(0), 0.0]
    np.save(os.path.join(run, "part_labels.npy"), lab)
    rig = Rig(mean, F, lab)
    Bfull = (comps * std[:, None]).T.reshape(n, 3, k)
    crown = int(np.argmax(mean[:, 2]))
    Hk = cam["known_height"]
    nv = len(cam["angles"])
    masks_full = [cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), cv2.IMREAD_GRAYSCALE) > 127 for i in range(nv)]
    K0 = np.array(cam["K"])

    # unknowns: beta(k) | dtheta(nv) | T(3) | tilt(1) | pose(6) | turning-axis offset(2)
    iB, iA, iT, iL, iP, iO = 0, k, k + nv, k + nv + 3, k + nv + 4, k + nv + 10
    npar = iO + 2

    def start():
        x = np.zeros(npar)
        ys, xs = np.nonzero(masks_full[0])
        d0 = K0[1, 1] * Hk / (ys.max() - ys.min())
        x[iT:iT + 3] = [(np.median(xs) - K0[0, 2]) / K0[0, 0] * d0, (ys.max() - K0[1, 2]) / K0[1, 1] * d0, d0]
        x[iP:iP + 2] = np.radians(-15)   # this subject's arms hang closer than the template's A-pose
        return x

    def shaped(x):
        return mean + np.einsum("nik,k->ni", Bfull, x[iB:iA])

    def view_items(scale):
        size = (int(cam["W"] * scale), int(cam["H"] * scale))
        items = []
        for m in masks_full:
            ms = cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127
            sd = signed_dist(ms); gy, gx = np.gradient(sd)
            cs, _ = cv2.findContours(ms.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            items.append((ms, sd, gx, gy, np.concatenate([c[:, 0, :] for c in cs]).astype(float)[::2]))
        return items, size

    def axis(V, x):
        return V - np.r_[x[iO:iO + 2], 0.0]

    def run_stage(x, angles0, scale, iters, freeze_shape, t0, tag):
        items, size = view_items(scale)
        Ks = K0 * [[scale], [scale], [1]]
        PRI = np.zeros(npar)
        PRI[iB:iA] = 1e4 if freeze_shape else 0.5
        PRI[iA:iT] = 2.0
        PRI[iP:iP + 6] = 0.5
        mu, iou = 1.0, [0]
        for it in range(iters):
            Vs = shaped(x)
            Vp = rig.apply(Vs, x[iP:iP + 6])
            Vpose = []
            for j in range(6):
                xx = x.copy(); xx[iP + j] += 1e-3
                Vpose.append(rig.apply(Vs, xx[iP:iP + 6]))
            JTJ = np.diag(PRI.copy()); JTr = PRI * x
            iou = []
            hrow = np.zeros(npar); hrow[iB:iA] = Bfull[crown, 2]
            rh = (Vp[crown, 2] - Vp[:, 2].min()) - Hk
            JTJ += 2e5 * np.outer(hrow, hrow); JTr += 2e5 * hrow * rh
            for vi, (ms, sd, gx, gy, outline) in enumerate(items):
                th = angles0[vi] + x[iA + vi]
                T, tilt = x[iT:iT + 3], x[iL]
                uv, duv = project(axis(Vp, x), th, T, tilt, Ks)
                img = FT.draw_silhouette(uv, F, size)
                iou.append(np.sum(img & ms) / max(1, np.sum(img | ms)))
                edge = img.astype(np.uint8) - cv2.erode(img.astype(np.uint8), np.ones((3, 3), np.uint8))
                b = np.nonzero(bilinear(ndimage.distance_transform_edt(edge == 0), uv) < 1.0)[0]
                if len(b) < 10:
                    continue
                J = np.zeros((len(b), 2, npar))
                J[:, :, iB:iA] = np.einsum("nij,njk->nik", duv[b], Bfull[b])
                for col in [iA + vi, iT, iT + 1, iT + 2, iL, iO, iO + 1]:
                    xx = x.copy(); xx[col] += 1e-4
                    uv2, _ = project(axis(Vp[b], xx), angles0[vi] + xx[iA + vi], xx[iT:iT + 3], xx[iL], Ks)
                    J[:, :, col] = (uv2 - uv[b]) / 1e-4
                for j in range(6):
                    uv2, _ = project(axis(Vpose[j][b], x), th, T, tilt, Ks)
                    J[:, :, iP + j] = (uv2 - uv[b]) / 1e-3
                rA = bilinear(sd, uv[b])
                g = np.stack([bilinear(gx, uv[b]), bilinear(gy, uv[b])], 1)
                JA = np.einsum("ni,nik->nk", g, J)
                dist, nn = cKDTree(uv[b]).query(outline)
                keep = dist < 30 * scale * 4
                rB = (uv[b][nn[keep]] - outline[keep]).ravel()
                JB = J[nn[keep]].reshape(-1, npar)
                wA, wB = 1.0 / len(b), 1.0 / max(1, keep.sum())
                JTJ += wA * JA.T @ JA + wB * JB.T @ JB
                JTr += wA * JA.T @ rA + wB * JB.T @ rB
            x = x + np.linalg.solve(JTJ + mu * np.diag(np.diag(JTJ) + 1e-6), -JTr)
            mu = max(0.05, mu * 0.6)
            print(f"{tag} scale {scale:.2f} it {it:2d}  overlap {np.mean(iou)*100:5.1f}%  height {(rh+Hk)*100:5.1f}cm  "
                  f"dist {x[iT+2]:.2f}m  {time.time()-t0:4.0f}s", flush=True)
        return x, float(np.mean(iou))

    t0 = time.time()
    # Stage 1 for both turning directions (a mirror-symmetric body cannot tell them apart from width alone)
    a = np.array(cam["angles"])
    trials = []
    for sgn in (1, -1):
        xs_, ov = run_stage(start(), sgn * a, 0.25, 8, True, t0, f"dir{sgn:+d}")
        trials.append((ov, sgn, xs_))
    ov, sgn, x = max(trials, key=lambda t: t[0])
    angles0 = sgn * a
    print(f"turning direction {sgn:+d} (overlap {ov*100:.1f}%)", flush=True)

    def angle_search(x, span, step):
        """Per view, try every turn angle in a window and keep the one whose outline overlaps best.
        Small local steps cannot escape an angle that is 30+ degrees off; this can."""
        items, size = view_items(0.25)
        Ks = K0 * [[0.25], [0.25], [1]]
        Vp = axis(rig.apply(shaped(x), x[iP:iP + 6]), x)
        moved = []
        for vi, (ms, *_rest) in enumerate(items):
            best = (-1, 0.0)
            for d in np.radians(np.arange(-span, span + 1e-9, step)):
                uv, _ = project(Vp, angles0[vi] + x[iA + vi] + d, x[iT:iT + 3], x[iL], Ks)
                img = FT.draw_silhouette(uv, F, size)
                ov_ = np.sum(img & ms) / max(1, np.sum(img | ms))
                if ov_ > best[0]:
                    best = (ov_, d)
            x[iA + vi] += best[1]
            moved.append(np.degrees(best[1]))
        print(f"angle search +-{span}deg: moved views by {np.round(moved).astype(int).tolist()}  {time.time()-t0:4.0f}s", flush=True)
        return x

    x = angle_search(x, 60, 5)
    x, ov = run_stage(x, angles0, 0.25, 4, True, t0, "frozen")
    x, ov = run_stage(x, angles0, 0.25, 10, False, t0, "fit")
    x = angle_search(x, 20, 2)
    for scale, iters in ((0.25, 4), (0.5, 10), (1.0, 6)):
        x, ov = run_stage(x, angles0, scale, iters, False, t0, "fit")
    V = shaped(x)
    V[:, 2] -= V[:, 2].min()
    Vposed = axis(rig.apply(shaped(x), x[iP:iP + 6]), x)
    np.savez(os.path.join(run, "fitted.npz"), V=V, Vposed=Vposed, F=F, x=x, lab=lab)
    json.dump({"angles_deg": np.degrees(angles0 + x[iA:iT]).tolist(), "pose_deg": np.degrees(x[iP:iP + 6]).tolist(),
               "T": x[iT:iT + 3].tolist(), "tilt_deg": float(np.degrees(x[iL])), "axis": x[iO:iO + 2].tolist(),
               "overlap": ov}, open(os.path.join(run, "fit_params.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
