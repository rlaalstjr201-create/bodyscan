"""Real-video body fit with the two ingredients of Alldieck et al. 2018 that fit_real.py lacked:
  1) a 2D keypoint term in every frame (OpenPose joints vs the model's joints), which pins down
     which way the body faces and where the limbs are - silhouettes alone are nearly front/back symmetric;
  2) per-frame pose and position (arms, legs, small drift while turning), around shared values.
Shape (PCA of MPFB bodies) is shared by all frames. Height is fixed to the known height.
Usage: python fit_real2.py <run_dir> <subject_dir> [n_components]
"""
import sys, os, json, time
import numpy as np
import cv2
import h5py
from scipy import ndimage
from scipy.spatial import cKDTree
import fit as FT
from fit_gn import signed_dist, bilinear
from fit_real import part_labels, Rig, project
from prep_snapshot import SafeUnpickler

HERE = os.path.dirname(os.path.abspath(__file__))
# OpenPose COCO index -> MPFB joint (COCO "R" = the person's right = MPFB "r" = -x)
COCO = {1: "joint-neck", 2: "joint-r-shoulder", 3: "joint-r-elbow", 4: "joint-r-hand", 5: "joint-l-shoulder",
        6: "joint-l-elbow", 7: "joint-l-hand", 8: "joint-r-upper-leg", 9: "joint-r-knee", 10: "joint-r-ankle",
        11: "joint-l-upper-leg", 12: "joint-l-knee", 13: "joint-l-ankle", 14: "joint-r-eye", 15: "joint-l-eye"}
KP_WEIGHT = {8: 0.5, 11: 0.5}   # detector hips sit higher/wider than anatomical hip joints
N_LOCAL = int(os.environ.get("N_LOCAL", 0))                   # hybrid: local detail directions on top of the macro body
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "bodies400.npz")
PRI_LOCAL = float(os.environ.get("PRI_LOCAL", 2.0))
LOCAL_TARGETS = os.environ.get("LOCAL_TARGETS", "")             # e.g. measure_female.npz (blender/measure_targets.py)
T_STD = float(os.environ.get("T_STD", 0.4))                     # typical slider value of a measurement target


def joint_regressor(F):
    """Each joint = fixed mix of ~30 nearby surface vertices (sum to one), fitted on the default MPFB body."""
    d = np.load(os.path.join(HERE, "model", "joints.npz"))
    body, names, J = d["body"], list(d["names"]), d["joints"]
    tree = cKDTree(body)
    rows = []
    for coco, name in COCO.items():
        c = J[names.index(name)]
        _, idx = tree.query(c, k=30)
        P = body[idx]
        # min |w P - c|^2 + lam |w - 1/30|^2  s.t. sum w = 1
        lam = 1e-4
        A = np.vstack([P.T, np.sqrt(lam) * np.eye(30), np.ones((1, 30)) * 10])
        y = np.r_[c, np.sqrt(lam) * np.full(30, 1 / 30), 10]
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        rows.append((coco, idx, w))
    # nose: frontmost midline vertex in the face
    eye_z = J[names.index("joint-l-eye")][2]
    cand = np.nonzero((np.abs(body[:, 0]) < 0.006) & (body[:, 2] < eye_z) & (body[:, 2] > eye_z - 0.07))[0]
    rows.append((0, np.array([cand[np.argmin(body[cand, 1])]]), np.array([1.0])))
    return rows


def main():
    run, src = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    cam = json.load(open(os.path.join(run, "camera.json")))
    mean, comps, std, F, _ = FT.load_model(k)
    n = len(mean)
    lab, _, _ = part_labels(mean, F)
    mean = mean - np.r_[mean[lab == 0, :2].mean(0), 0.0]
    rig = Rig(mean, F, lab)
    B = (comps * std[:, None]).T.reshape(n, 3, k)
    k_macro = k
    reg = joint_regressor(F)
    nj = len(reg)
    Wreg = np.zeros((nj, n))
    for r, (_, idx, w) in enumerate(reg):
        Wreg[r, idx] = w
    kp_ids = [c for c, _, _ in reg]
    Bx = np.concatenate([B, np.einsum("jn,nik->jik", Wreg, B)])   # basis for vertices + joints
    crown = int(np.argmax(mean[:, 2]))
    Hk = cam["known_height"]
    nv = len(cam["angles"])
    K0 = np.array(cam["K"])
    pk = SafeUnpickler(open(os.path.join(src, "camera.pkl"), "rb"), encoding="latin1").load()
    dist = np.array(pk["camera_k"], float)
    kp_all = h5py.File(os.path.join(src, "keypoints.hdf5"), "r")["keypoints"][:].reshape(-1, 18, 3)
    KP = []
    for f in cam["frames"]:
        p = kp_all[f]
        und = cv2.undistortPoints(p[:, None, :2].astype(np.float64), K0, dist, P=K0)[:, 0]
        conf = p[:, 2] * np.array([KP_WEIGHT.get(i, 1.0) for i in range(18)])
        KP.append((und[kp_ids], conf[kp_ids] * (p[kp_ids, 2] > 0.2)))
    KP_NECK = []
    for f in cam["frames"]:
        p = kp_all[f]
        KP_NECK.append(cv2.undistortPoints(p[1:2, None, :2].astype(np.float64), K0, dist, P=K0)[0, 0] if p[1, 2] > 0.2 else None)
    masks_full = [cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), cv2.IMREAD_GRAYSCALE) > 127 for i in range(nv)]

    PX_H = [np.ptp(np.nonzero(m)[0]) for m in masks_full]
    # parameters: beta | T(3) tilt axis(2) pose0(6) | per view: dtheta, dT(3), dpose(6)
    G = k
    iT, iL, iO, iP = G, G + 3, G + 4, G + 6
    PV = G + 12
    npar = PV + 10 * nv

    def vslot(v):
        b = PV + 10 * v
        return b, b + 1, b + 4   # dtheta, dT, dpose

    def start():
        x = np.zeros(npar)
        ys, xs = np.nonzero(masks_full[0])
        d0 = K0[1, 1] * Hk / (ys.max() - ys.min())
        x[iT:iT + 3] = [(np.median(xs) - K0[0, 2]) / K0[0, 0] * d0, (ys.max() - K0[1, 2]) / K0[1, 1] * d0, d0]
        x[iP:iP + 2] = np.radians(-15)
        return x

    def view_model(x, v, Vs, angles0, pose_eps=None):
        a, t, p = vslot(v)
        pose = x[iP:iP + 6] + x[p:p + 6]
        if pose_eps is not None:
            pose = pose + pose_eps
        Vp = rig.apply(Vs, pose)
        X = np.concatenate([Vp, Wreg @ Vp]) - np.r_[x[iO:iO + 2], 0.0]
        return X, angles0[v] + x[a], x[iT:iT + 3] + x[t:t + 3], x[iL]

    def view_items(scale):
        size = (int(cam["W"] * scale), int(cam["H"] * scale))
        items = []
        for m in masks_full:
            ms = cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127
            sd = signed_dist(ms); gy, gx = np.gradient(sd)
            cs, _ = cv2.findContours(ms.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outline, onorm = [], []
            for c in cs:
                q = c[:, 0, :].astype(float)
                t = np.roll(q, -3, 0) - np.roll(q, 3, 0)                    # tangent along the contour
                nrm = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
                flip = bilinear(sd, q + 3 * nrm) < bilinear(sd, q - 3 * nrm)  # make it point out of the person
                nrm[flip] *= -1
                outline.append(q); onorm.append(nrm)
            outline = np.concatenate(outline)[::2]; onorm = np.concatenate(onorm)[::2]
            # clothing-aware weights (Balan & Black 2008): along clothing the body only has to stay inside
            # the outline; along bare skin it must touch it. Without skin masks every outline point is "skin".
            oskin = np.ones(len(outline), bool); otrue = np.ones(len(outline), bool)
            if W_IN < 1.0:
                sk = cv2.imread(os.path.join(run, "skin", f"{len(items):03d}.png"), cv2.IMREAD_GRAYSCALE)
                sk = cv2.resize(sk, size, interpolation=cv2.INTER_AREA) > 127
                sk = cv2.dilate(sk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                oi = np.clip(outline.astype(int), 0, [size[0] - 1, size[1] - 1])
                oskin = sk[oi[:, 1], oi[:, 0]]; otrue = oskin.copy()
                # fabric resting on top of the body (shoulders, trapezius) is pressed onto it by gravity:
                # an outline facing upward is as tight as skin. Above the neck it is hair, so not there.
                neck = KP_NECK[len(items)]
                below_head = (outline[:, 1] > (neck[1] - 0.05 * PX_H[len(items)]) * scale) if neck is not None else True
                oskin |= (onorm[:, 1] < -0.35) & below_head
            items.append((ms, sd, gx, gy, outline, oskin, otrue, onorm))
        return items, size

    WK = float(os.environ.get("WK", 1.0))
    W_IN = float(os.environ.get("W_IN", 1.0))   # <1: clothing-aware silhouette (needs <run>/skin from skin.py)
    # garment thickness per body part (metres), judged from the video frames; the body sits this far inside fabric
    gpath = os.path.join(run, "garments.json")
    G = json.load(open(gpath, encoding="utf-8")) if (W_IN < 1.0 and os.path.exists(gpath)) else {}
    thick_part = np.array([G.get("torso_mm", 0), 0.0, G.get("arms_mm", 0), G.get("arms_mm", 0),
                           G.get("legs_mm", 0), G.get("legs_mm", 0)], float) / 1000
    thick_v = thick_part[lab]
    thick_sh = G.get("shoulder_top_mm", G.get("torso_mm", 0)) / 1000   # fabric resting on the shoulders
    # fitted fabric follows the body (match the outline minus thickness); loose fabric only bounds it from outside
    W_LOOSE = float(os.environ.get("W_LOOSE", 0.03))
    fitw = lambda key: 1.0 if G.get(key, "loose" if W_IN < 1.0 else "fitted") == "fitted" else W_LOOSE
    wcloth_part = np.array([fitw("torso_fit"), W_LOOSE, fitw("arms_fit"), fitw("arms_fit"), fitw("legs_fit"), fitw("legs_fit")])
    if not G:
        wcloth_part[:] = W_IN
    wcloth_v = wcloth_part[lab]
    # hybrid: macro body + local detail, used only where the video shows the body's own shape (fitted clothing).
    # LOCAL_TARGETS: MPFB's measurement targets (bust/waist/hip/thigh circumference...), smooth whole-body
    # changes built to stay human; a target is free only if its region's clothing is fitted, else held at zero.
    # N_LOCAL (rejected 2026-12-07: hip wings, seams at part borders): mixed-sample PCA directions, masked by part.
    loc_free = None
    if LOCAL_TARGETS:
        dt = np.load(os.path.join(HERE, "model", LOCAL_TARGETS))
        Bl = dt["D"].transpose(1, 2, 0) * T_STD                 # one unit of x = T_STD of the slider
        reg_on = {"torso": wcloth_part[0] >= 1.0, "legs": wcloth_part[4] >= 1.0, "arms": wcloth_part[2] >= 1.0, "always": True}
        loc_free = np.array([bool(reg_on[str(r)]) for r in dt["region"]])
        n_loc = len(loc_free)
        B = np.concatenate([B, Bl], 2)
        k = k_macro + n_loc
        Bx = np.concatenate([B, np.einsum("jn,nik->jik", Wreg, B)])
        print("local targets free:", [str(nm) for nm, f in zip(dt["names"], loc_free) if f], flush=True)
        iT, iL, iO, iP = k, k + 3, k + 4, k + 6
        PV = k + 12
        npar = PV + 10 * nv
    elif N_LOCAL:
        _, Wl, stdl, _, _ = FT.load_model(N_LOCAL, LOCAL_MODEL)
        Wl = Wl - (Wl @ comps.T) @ comps                         # drop what the macro space already does
        Bl = (Wl * stdl[:, None]).T.reshape(n, 3, N_LOCAL)
        ev_part = np.array([float(wcloth_part[i] >= 1.0) for i in range(6)]); ev_part[1] = 0.0   # never the head
        mloc = ev_part[lab]
        nb_ = [[] for _ in range(n)]
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            for u_, w_ in zip(F[:, a_], F[:, b_]):
                nb_[u_].append(w_)
        nb_ = [np.unique(q) for q in nb_]
        for _ in range(15):                                      # soften the part borders
            mloc = 0.5 * mloc + 0.5 * np.array([mloc[q].mean() for q in nb_])
        B = np.concatenate([B, Bl * mloc[:, None, None]], 2)
        k = k_macro + N_LOCAL
        Bx = np.concatenate([B, np.einsum("jn,nik->jik", Wreg, B)])
        print(f"hybrid: {N_LOCAL} local directions, evidence parts {ev_part.tolist()}", flush=True)
        iT, iL, iO, iP = k, k + 3, k + 4, k + 6               # parameter layout with the extra shape terms
        PV = k + 12
        npar = PV + 10 * nv
    if G:
        print("garments:", {k: G[k] for k in G if k.endswith("_mm")}, G.get("note", ""), flush=True)

    def run_stage(x, angles0, scale, iters, freeze_shape, t0, tag):
        items, size = view_items(scale)
        Ks = K0 * [[scale], [scale], [1]]
        PRI = np.zeros(npar)
        PRI[:k] = 1e4 if freeze_shape else 0.5
        PRI[k_macro:k] = 1e4 if freeze_shape else PRI_LOCAL
        if loc_free is not None:
            PRI[k_macro:k][~loc_free] = 1e6                     # no evidence for that region: stays zero
        PRI[iP:iP + 6] = 0.5
        for v in range(nv):
            a, t, p = vslot(v)
            PRI[a] = 2.0
            PRI[t:t + 3] = 2e3     # drift: 1 cm costs 0.2
            PRI[p:p + 6] = 5.0     # per-frame pose wiggle around the shared pose
        mu, ious, kerr = 1.0, [], []
        for it in range(iters):
            Vs = mean + np.einsum("nik,k->ni", B, x[:k])
            JTJ = np.diag(PRI.copy()); JTr = PRI * x
            hrow = np.zeros(npar); hrow[:k] = B[crown, 2]
            Vp0 = rig.apply(Vs, x[iP:iP + 6])
            rh = (Vp0[crown, 2] - Vp0[:, 2].min()) - Hk
            JTJ += 2e5 * np.outer(hrow, hrow); JTr += 2e5 * hrow * rh
            ious, kerr = [], []
            for v, (ms, sd, gx, gy, outline, oskin, otrue, onorm) in enumerate(items):
                a, t, p = vslot(v)
                X, th, T, tilt = view_model(x, v, Vs, angles0)
                uv, duv = project(X, th, T, tilt, Ks)
                img = FT.draw_silhouette(uv[:n], F, size)
                ious.append(np.sum(img & ms) / max(1, np.sum(img | ms)))
                edge = img.astype(np.uint8) - cv2.erode(img.astype(np.uint8), np.ones((3, 3), np.uint8))
                b = np.nonzero(bilinear(ndimage.distance_transform_edt(edge == 0), uv[:n]) < 1.0)[0]
                S = np.r_[b, n + np.arange(nj)]
                J = np.zeros((len(S), 2, npar))
                J[:, :, :k] = np.einsum("nij,njk->nik", duv[S], Bx[S])
                def _view_geom(xx, v, angles0):
                    a_, t_, _ = vslot(v)
                    return angles0[v] + xx[a_], xx[iT:iT + 3] + xx[t_:t_ + 3], xx[iL]
                for col in [a, t, t + 1, t + 2, iT, iT + 1, iT + 2, iL]:
                    xx = x.copy(); xx[col] += 1e-4
                    th2, T2, tl2 = _view_geom(xx, v, angles0)
                    uv2, _ = project(X[S], th2, T2, tl2, Ks)
                    J[:, :, col] = (uv2 - uv[S]) / 1e-4
                for col in [iO, iO + 1]:
                    xx = x.copy(); xx[col] += 1e-4
                    X2 = X + np.r_[x[iO:iO + 2] - xx[iO:iO + 2], 0.0]
                    uv2, _ = project(X2[S], th, T, tilt, Ks)
                    J[:, :, col] = (uv2 - uv[S]) / 1e-4
                for j in range(6):
                    e = np.zeros(6); e[j] = 1e-3
                    X2, _, _, _ = view_model(x, v, Vs, angles0, pose_eps=e)
                    uv2, _ = project(X2[S], th, T, tilt, Ks)
                    J[:, :, iP + j] = J[:, :, p + j] = (uv2 - uv[S]) / 1e-3
                nb = len(b)
                Jb, Jk = J[:nb], J[nb:]
                # silhouette A and B
                if nb >= 10:
                    px_per_m = Ks[0, 0] / T[2]
                    _, near = cKDTree(outline).query(uv[b])
                    # fabric thickness: the body surface is that far inside the outline (not on bare skin)
                    up = onorm[:, 1] < -0.35
                    thA = np.where(up[near] & (lab[b] == 0), thick_sh, thick_v[b])
                    tA = np.where(otrue[near], 0.0, thA * px_per_m)
                    rA = bilinear(sd, uv[b]) + tA
                    g = np.stack([bilinear(gx, uv[b]), bilinear(gy, uv[b])], 1)
                    JA = np.einsum("ni,nik->nk", g, Jb)
                    dd, nn = cKDTree(uv[b]).query(outline)
                    keep = dd < 30 * scale * 4
                    thB = np.where(up[keep] & (lab[b][nn[keep]] == 0), thick_sh, thick_v[b][nn[keep]])
                    tB = np.where(otrue[keep], 0.0, thB * px_per_m)
                    rB = (uv[b][nn[keep]] - (outline[keep] - onorm[keep] * tB[:, None])).ravel()
                    JB = Jb[nn[keep]].reshape(-1, npar)
                    # A: a model edge inside the person along clothing is fine (weight W_IN); outside always costs
                    cA = np.where(oskin[near] | (rA > 0), 1.0, wcloth_v[b])
                    # B: clothing outline only weakly asks to be explained
                    cB = np.repeat(np.where(oskin[keep], 1.0, wcloth_v[b][nn[keep]]), 2)
                    wA, wB = 1.0 / nb, 1.0 / max(1, keep.sum())
                    JTJ += wA * (JA * cA[:, None]).T @ JA + wB * (JB * cB[:, None]).T @ JB
                    JTr += wA * JA.T @ (cA * rA) + wB * JB.T @ (cB * rB)
                # keypoints
                kp, conf = KP[v]
                okk = conf > 0
                if okk.sum() >= 4:
                    rK = (uv[n:][okk] - kp[okk] * scale)
                    wk = WK * conf[okk] / okk.sum() / scale ** 2 * 0.25
                    JK = Jk[okk]
                    JTJ += np.einsum("j,jak,jal->kl", wk, JK, JK)
                    JTr += np.einsum("j,jak,ja->k", wk, JK, rK)
                    kerr.append(np.median(np.linalg.norm(rK, axis=1)) / scale)
            x = x + np.linalg.solve(JTJ + mu * np.diag(np.diag(JTJ) + 1e-6), -JTr)
            mu = max(0.05, mu * 0.6)
            print(f"{tag} scale {scale:.2f} it {it:2d}  overlap {np.mean(ious)*100:5.1f}%  keypoint err {np.mean(kerr):5.1f}px  "
                  f"height {(rh+Hk)*100:5.1f}cm  {time.time()-t0:4.0f}s", flush=True)
        return x, float(np.mean(ious)), float(np.mean(kerr))

    t0 = time.time()
    a0 = np.array(cam["angles"])
    trials = []
    for sgn in (1, -1):
        xs_, ov, ke = run_stage(start(), sgn * a0, 0.25, 6, True, t0, f"dir{sgn:+d}")
        trials.append((ke, sgn, xs_))
    ke, sgn, x = min(trials, key=lambda t: t[0])   # keypoints tell front from back
    angles0 = sgn * a0
    print(f"turning direction {sgn:+d} (keypoint err {ke:.1f}px)", flush=True)
    x, _, _ = run_stage(x, angles0, 0.25, 6, True, t0, "frozen")
    for scale, iters in ((0.25, 10), (0.5, 8), (1.0, 5)):
        x, ov, ke = run_stage(x, angles0, scale, iters, False, t0, "fit")

    V = mean + np.einsum("nik,k->ni", B, x[:k])
    Vposed = [view_model(x, v, V, angles0)[0][:n] for v in range(nv)]
    V2 = V.copy(); V2[:, 2] -= V2[:, 2].min()
    np.savez(os.path.join(run, "fitted.npz"), V=V2, Vposed_views=np.array(Vposed), F=F, x=x, lab=lab)
    json.dump({"angles_deg": [float(np.degrees(angles0[v] + x[vslot(v)[0]])) for v in range(nv)],
               "T_views": [(x[iT:iT + 3] + x[vslot(v)[1]:vslot(v)[1] + 3]).tolist() for v in range(nv)],
               "tilt_deg": float(np.degrees(x[iL])), "overlap": ov, "keypoint_err_px": ke},
              open(os.path.join(run, "fit_params2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
