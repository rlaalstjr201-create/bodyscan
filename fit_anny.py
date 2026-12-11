"""Real-video body fit on the Anny body model (NAVER, Apache 2.0; MakeHuman/MPFB assets, CC0).
Same evidence as fit_real2.py (silhouette terms A/B, 2D keypoints, per-view pose and drift, known height,
clothing-aware weights and fabric thickness), but:
  - every shape parameter is bounded by construction (phenotypes in [0,1] through a sigmoid, local changes in
    [-1,1] through tanh), so the body cannot be pushed outside what MakeHuman builds (the 10-20 sigma blow-up
    that made the PCA bodies look like folded paper);
  - pose uses MakeHuman's own skeleton and skinning instead of the hand-made two-bone rig;
  - solved with PyTorch autograd (L-BFGS on fixed outline correspondences, re-matched every outer step).
Usage: python fit_anny.py <run_dir> <subject_dir> <female|male>
Needs anny on PYTHONPATH (local copy in .pylib, installed without warp).
"""
import sys, os, json, time
import numpy as np
import cv2
import h5py
import torch
import roma
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.linalg import eigsh
import anny
import fit as FT
from fit_gn import signed_dist
from fit_real import part_labels
from prep_snapshot import SafeUnpickler

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
HERE = os.path.dirname(os.path.abspath(__file__))
# OpenPose COCO index -> Anny bone whose head is that joint (COCO "R" = the person's right = Anny ".R" = -x)
COCO = {2: "upperarm01.R", 3: "lowerarm01.R", 4: "wrist.R", 5: "upperarm01.L", 6: "lowerarm01.L", 7: "wrist.L",
        8: "upperleg01.R", 9: "lowerleg01.R", 10: "foot.R", 11: "upperleg01.L", 12: "lowerleg01.L", 13: "foot.L",
        14: "eye.R", 15: "eye.L"}
KP_WEIGHT = {8: 0.5, 11: 0.5}   # detector hips sit higher/wider than anatomical hip joints
FREE_BONES = ["upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "upperleg01.L", "upperleg01.R",
              "lowerleg01.L", "lowerleg01.R", "spine03", "neck01"]
# local changes (MPFB measurement controls), each free only where the video shows the body's own shape
LOCAL = [("measure-bust-circ-incr", "torso"), ("measure-underbust-circ-incr", "torso"),
         ("measure-waist-circ-incr", "torso"), ("measure-frontchest-dist-incr", "torso"),
         ("measure-shoulder-dist-incr", "torso"), ("torso-scale-depth-incr", "torso"),
         ("stomach-pregnant-incr", "torso"), ("measure-hips-circ-incr", "legs"), ("buttocks-volume-incr", "legs"),
         ("measure-thigh-circ-incr", "legs"), ("measure-calf-circ-incr", "legs"),
         ("measure-upperarm-circ-incr", "arms"), ("measure-neck-circ-incr", "always")]
L_STD = float(os.environ.get("L_STD", 0.3))      # typical size of a local change
PH_STD = float(os.environ.get("PH_STD", 0.2))    # typical spread of a phenotype around its middle
W_SHAPE = float(os.environ.get("W_SHAPE", 0.5))  # prior weight per (value/typical)^2, like fit_real2's 0.5
A0 = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])


def rx(a):
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2)


def rz(a):
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def project(X, th, T, tilt, K):
    """X: (V,N,3) per view; th (V,), T (V,3), tilt scalar -> uv (V,N,2). Same camera as fit_real.project."""
    A = rx(tilt) @ A0 @ rz(th)                         # (V,3,3)
    P = torch.einsum("vij,vnj->vni", A, X) + T[:, None, :]
    return torch.stack([K[0, 0] * P[..., 0] / P[..., 2] + K[0, 2], K[1, 1] * P[..., 1] / P[..., 2] + K[1, 2]], -1)


def sample(img_t, uv):
    """Bilinear lookup of a (H,W) tensor at pixel coordinates uv (N,2), differentiable in uv."""
    h, w = img_t.shape
    g = torch.stack([uv[:, 0] / (w - 1) * 2 - 1, uv[:, 1] / (h - 1) * 2 - 1], -1)
    return torch.nn.functional.grid_sample(img_t[None, None], g[None, None], align_corners=True,
                                           padding_mode="border")[0, 0, 0]


def vnormals(V, Ft):
    """Area-weighted vertex normals of (...,N,3) vertices."""
    a, b, c = V[..., Ft[:, 0], :], V[..., Ft[:, 1], :], V[..., Ft[:, 2], :]
    fn = torch.cross(b - a, c - a, dim=-1)
    vn = torch.zeros_like(V)
    for k in range(3):
        vn = vn.index_add(-2, Ft[:, k], fn)
    return vn / vn.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def smooth_basis(F, n, k):
    """First k eigenvectors of the mesh's graph Laplacian: smooth fields on the surface, slowest first."""
    path = os.path.join(HERE, "model", f"anny_lbasis_{n}_{k}.npz")
    if os.path.exists(path):
        return np.load(path)["E"]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    L = sparse.diags(np.asarray(A.sum(1)).ravel()) - A
    _, E = eigsh(L.tocsc(), k=k, sigma=-1e-4, which="LM")
    np.savez(path, E=E)
    return E


def main():
    run, src, gender = sys.argv[1], sys.argv[2], sys.argv[3]
    female = gender == "female"
    cam = json.load(open(os.path.join(run, "camera.json")))
    nv = len(cam["angles"])
    K0 = np.array(cam["K"])
    Hk = cam["known_height"]
    W_IN = float(os.environ.get("W_IN", 0.2))
    WK = float(os.environ.get("WK", 1.0))

    model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
    F = np.asarray(model.faces)
    bones = list(model.bone_labels)
    ph_labels = list(model.phenotype_labels)
    lc_labels = list(model.local_change_labels)

    # ---- phenotypes: (name, low, high, start). Gender and race are given, not fitted.
    # Anny's gender runs male (0) -> female (1), the opposite of MPFB's slider
    fixed_ph = {"gender": 1.0 if female else 0.0, "african": 1 / 3, "asian": 1 / 3, "caucasian": 1 / 3}
    if not female:
        fixed_ph.update(cupsize=0.5, firmness=0.5)
    # Only what a silhouette can see is fitted (OBSERVABLE=1, default): overall size and build. Age, cup size and
    # firmness stay at the average; a sports top presses the breasts, so the video holds no evidence for them.
    # (Fitting them, plus local changes, gave sagging breasts, thick neck, flat torso: 2026-12-08.)
    OBS = os.environ.get("OBSERVABLE", "1") == "1"
    free_ph = [("muscle", 0.0, 1.0, 0.5), ("weight", 0.0, 1.0, 0.5), ("height", 0.0, 1.0, 0.5), ("proportions", 0.0, 1.0, 0.5)]
    fixed_ph["age"] = 2 / 3                          # Anny's "young" adult anchor
    if female:
        if OBS:
            fixed_ph.update(cupsize=0.5, firmness=0.5)
        else:
            free_ph += [("cupsize", 0.0, 1.0, 0.5), ("firmness", 0.0, 1.0, 0.5)]

    # ---- garments -> which local changes have evidence, fabric thickness, clothing weights
    gpath = os.path.join(run, "garments.json")
    G = json.load(open(gpath, encoding="utf-8")) if (W_IN < 1.0 and os.path.exists(gpath)) else {}
    W_LOOSE = float(os.environ.get("W_LOOSE", 0.03))
    fitw = lambda key: 1.0 if G.get(key, "loose" if W_IN < 1.0 else "fitted") == "fitted" else W_LOOSE
    wcloth_part = np.array([fitw("torso_fit"), W_LOOSE, fitw("arms_fit"), fitw("arms_fit"), fitw("legs_fit"), fitw("legs_fit")])
    if not G:
        wcloth_part[:] = W_IN
    reg_on = {"torso": wcloth_part[0] >= 1.0, "legs": wcloth_part[4] >= 1.0, "arms": wcloth_part[2] >= 1.0, "always": True}
    free_lc = [] if OBS else [n for n, r in LOCAL if reg_on[r] and n in lc_labels]
    print("garments:", {k: G[k] for k in G if k.endswith("_mm") or k.endswith("_fit")}, flush=True)
    print("local changes free:", free_lc, flush=True)
    i_lc = torch.tensor([lc_labels.index(n) for n in free_lc], dtype=torch.long)

    # ---- parameters
    def logit(p):
        p = min(max(p, 1e-4), 1 - 1e-4); return float(np.log(p / (1 - p)))
    P = {
        "ph": torch.tensor([logit((s - lo) / (hi - lo)) for _, lo, hi, s in free_ph]),
        "lc": torch.zeros(len(free_lc)),
        "pose0": torch.zeros(len(FREE_BONES), 3),
        "dpose": torch.zeros(nv, len(FREE_BONES), 3),
        "T": torch.zeros(3), "tilt": torch.zeros(()), "O": torch.zeros(2),
        "dth": torch.zeros(nv), "dT": torch.zeros(nv, 3),
    }
    ph_lo = torch.tensor([lo for _, lo, _, _ in free_ph]); ph_hi = torch.tensor([hi for _, _, hi, _ in free_ph])
    ph_mid = torch.tensor([s for _, _, _, s in free_ph])
    i_bones = [bones.index(b) for b in FREE_BONES]
    j_kp = [bones.index(b) for b in COCO.values()]
    kp_ids = list(COCO.keys())
    j_clav = [bones.index("clavicle.L"), bones.index("clavicle.R")]

    def phen_values(p):
        return ph_lo + (ph_hi - ph_lo) * torch.sigmoid(p["ph"])

    def snormals(V):
        """Vertex normals averaged over ~10 rings, so small features (fingers, nipples) do not fold when pushed."""
        n = vnormals(V, Ft)
        sh = n.shape
        x = n.reshape(-1, sh[-2], 3).permute(1, 0, 2).reshape(sh[-2], -1)
        for _ in range(10):
            x = torch.sparse.mm(A_avg, x)
        x = x.reshape(sh[-2], -1, 3).permute(1, 0, 2).reshape(sh)
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def disp(p):
        return Bd @ p["c"] if (Bd is not None and "c" in p) else None

    def body(p, poses=True, base=None):
        """Returns rest vertices (N,3) feet on floor, centred, and (if poses) posed vertices (nv,N,3), joints (nv,J,2..).
        base: cached (rest, Vp, J) without surface detail, to skip the model when only the detail changes."""
        if base is None:
            base = body_base(p, poses)
        rest, Vp, J = base
        d = disp(p)
        if d is not None:
            rest = rest + d[:, None] * snormals(rest)
            if Vp is not None:
                Vp = Vp + d[None, :, None] * snormals(Vp)
        return rest, Vp, J

    def body_base(p, poses=True):
        vals = phen_values(p)
        ph = torch.zeros(len(ph_labels))
        for k, v in fixed_ph.items():
            ph[ph_labels.index(k)] = v
        for (name, *_), v in zip(free_ph, vals):
            ph = ph.index_put((torch.tensor([ph_labels.index(name)]),), v[None])
        lc = torch.zeros(len(lc_labels)).index_put((i_lc,), torch.tanh(p["lc"]))
        nb = nv if poses else 1
        pose = torch.eye(4).repeat(nb, len(bones), 1, 1)
        if poses:
            rv = p["pose0"][None] + p["dpose"]
            R = roma.rotvec_to_rotmat(rv.reshape(-1, 3)).reshape(nv, len(FREE_BONES), 3, 3)
            pose = pose.clone()
            pose[:, i_bones, :3, :3] = R
        out = model(pose_parameters=pose, phenotype_kwargs=ph[None].expand(nb, -1),
                    local_changes_kwargs=lc[None].expand(nb, -1))
        rest = out["rest_vertices"][0]
        shift = torch.cat([rest[lab_t == 0, :2].mean(0), rest[:, 2].min()[None]])
        if not poses:
            return rest - shift, None, None
        Vp = out["vertices"] - shift
        jt = out["bone_poses"][:, :, :3, 3] - shift
        J = torch.cat([Vp[:, nose:nose + 1], (jt[:, j_clav[0]] + jt[:, j_clav[1]])[:, None] / 2, jt[:, j_kp]], 1)
        return rest - shift, Vp, J

    # ---- start height: the height slider is close to linear in standing height, so two bodies place it
    def rest_body(**over):
        ph = {**{k: torch.tensor([v]) for k, v in fixed_ph.items()}, **{n: torch.tensor([s]) for n, _, _, s in free_ph}}
        ph.update({k: torch.tensor([v]) for k, v in over.items()})
        with torch.no_grad():
            return model(pose_parameters=torch.eye(4).repeat(1, len(bones), 1, 1), phenotype_kwargs=ph)
    hz = lambda o: float(np.ptp(o["rest_vertices"][0, :, 2].numpy()))
    h3, h7 = hz(rest_body(height=0.3)), hz(rest_body(height=0.7))
    h_start = float(np.clip(0.3 + 0.4 * (Hk - h3) / (h7 - h3), 0.02, 0.98))
    free_ph = [(n, lo, hi, h_start if n == "height" else s) for n, lo, hi, s in free_ph]
    P["ph"] = torch.tensor([logit((s - lo) / (hi - lo)) for _, lo, hi, s in free_ph])
    ph_mid = torch.tensor([s for _, _, _, s in free_ph])
    print(f"start height slider {h_start:.3f} for {Hk*100:.1f} cm", flush=True)

    # ---- part labels on Anny's own mesh (from the starting body, fixed during the fit)
    o0 = rest_body()
    V0 = o0["rest_vertices"][0].numpy().astype(np.float64)
    V0[:, 2] -= V0[:, 2].min()
    lab, _, _ = part_labels(V0, F)
    lab_t = torch.tensor(lab)
    crown = int(np.argmax(V0[:, 2]))
    eye_z = o0["bone_poses"][0, bones.index("eye.L"), 2, 3].item() - o0["rest_vertices"][0, :, 2].min().item()
    cand = np.nonzero((np.abs(V0[:, 0]) < 0.006) & (V0[:, 2] < eye_z) & (V0[:, 2] > eye_z - 0.07))[0]
    nose = int(cand[np.argmin(V0[cand, 1])])
    print("part sizes", np.bincount(lab).tolist(), "crown", crown, "nose", nose, flush=True)
    kp_order = [0, 1] + kp_ids
    thick_part = np.array([G.get("torso_mm", 0), 0.0, G.get("arms_mm", 0), G.get("arms_mm", 0),
                           G.get("legs_mm", 0), G.get("legs_mm", 0)], float) / 1000
    thick_v = thick_part[lab]
    thick_sh = G.get("shoulder_top_mm", G.get("torso_mm", 0)) / 1000
    wcloth_v = wcloth_part[lab]

    # ---- surface detail (REFINE): a smooth push along the surface normal, d = mask * (B c), on top of the
    # phenotype body. B: slowest Laplacian modes (smooth by construction); mask: 1 where the garment is fitted
    # (the outline is the body's own), tapering to 0 at loose garments, head (hair) and nowhere else.
    REFINE_FROM = os.environ.get("REFINE_FROM", "")
    N_MODES = int(os.environ.get("N_MODES", 60))
    W_DET = float(os.environ.get("W_DET", 1.0))
    Ft = torch.tensor(F, dtype=torch.long)
    Bd = None
    if REFINE_FROM:
        lab = np.load(REFINE_FROM)["lab"]; lab_t = torch.tensor(lab)
        wcloth_v = wcloth_part[lab]; thick_v = thick_part[lab]
        E = smooth_basis(F, len(V0), N_MODES)
        # hands and feet are left alone: fingers and toes fold over when pushed, and the outline there is noise
        bz = o0["rest_vertices"][0, :, 2].min().item()
        bh = lambda b: o0["bone_poses"][0, bones.index(b), :3, 3].numpy() - [0, 0, bz]
        ext = np.zeros(len(V0), bool)
        for sd in ("L", "R"):
            w, la = bh(f"wrist.{sd}"), bh(f"lowerarm01.{sd}")
            u = (w - la) / np.linalg.norm(w - la)
            ext |= np.isin(lab, (2, 3)) & ((V0 - w) @ u > -0.02)
        ext |= np.isin(lab, (4, 5)) & (V0[:, 2] < bh("foot.L")[2] + 0.03)
        m0 = ((wcloth_part[lab] >= 1.0) & (lab != 1) & ~ext).astype(float)
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V0),) * 2).tocsr()
        A = ((A + A.T) > 0).astype(float); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        m = m0.copy()
        for _ in range(15):
            m = A @ m
        m = m0 * np.clip(2 * m - 1, 0, 1)        # taper inward only: zero on and beyond the region's edge
        Ac = A.tocoo()
        A_avg = torch.sparse_coo_tensor(np.stack([Ac.row, Ac.col]), Ac.data, Ac.shape, dtype=torch.float32).coalesce()
        # unit coefficient = 1 cm RMS over the whole body
        Bd = torch.tensor(m[:, None] * E * np.sqrt(len(V0)) * 0.01, dtype=torch.float32)
        print(f"refine: {N_MODES} modes, mask covers {np.mean(m > 0.5)*100:.0f}% of vertices", flush=True)

    # ---- keypoints (undistorted, like fit_real2)
    pk = SafeUnpickler(open(os.path.join(src, "camera.pkl"), "rb"), encoding="latin1").load()
    dist = np.array(pk["camera_k"], float)
    kp_all = h5py.File(os.path.join(src, "keypoints.hdf5"), "r")["keypoints"][:].reshape(-1, 18, 3)
    KP, KP_NECK = [], []
    for f in cam["frames"]:
        p = kp_all[f]
        und = cv2.undistortPoints(p[:, None, :2].astype(np.float64), K0, dist, P=K0)[:, 0]
        conf = p[:, 2] * np.array([KP_WEIGHT.get(i, 1.0) for i in range(18)])
        KP.append((und[kp_order], conf[kp_order] * (p[kp_order, 2] > 0.2)))
        KP_NECK.append(und[1] if p[1, 2] > 0.2 else None)
    masks_full = [cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), cv2.IMREAD_GRAYSCALE) > 127 for i in range(nv)]
    PX_H = [np.ptp(np.nonzero(m)[0]) for m in masks_full]

    def view_items(scale):
        size = (int(cam["W"] * scale), int(cam["H"] * scale))
        items = []
        for vi, m in enumerate(masks_full):
            ms = cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127
            sd = signed_dist(ms)
            cs, _ = cv2.findContours(ms.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outline, onorm = [], []
            for c in cs:
                q = c[:, 0, :].astype(float)
                t = np.roll(q, -3, 0) - np.roll(q, 3, 0)
                nrm = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
                qi = lambda z: sd[np.clip(z[:, 1].astype(int), 0, size[1] - 1), np.clip(z[:, 0].astype(int), 0, size[0] - 1)]
                flip = qi(q + 3 * nrm) < qi(q - 3 * nrm)
                nrm[flip] *= -1
                outline.append(q); onorm.append(nrm)
            outline = np.concatenate(outline)[::2]; onorm = np.concatenate(onorm)[::2]
            oskin = np.ones(len(outline), bool); otrue = np.ones(len(outline), bool)
            if W_IN < 1.0 and os.path.isdir(os.path.join(run, "skin")):
                sk = cv2.imread(os.path.join(run, "skin", f"{vi:03d}.png"), cv2.IMREAD_GRAYSCALE)
                sk = cv2.resize(sk, size, interpolation=cv2.INTER_AREA) > 127
                sk = cv2.dilate(sk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                oi = np.clip(outline.astype(int), 0, [size[0] - 1, size[1] - 1])
                oskin = sk[oi[:, 1], oi[:, 0]]; otrue = oskin.copy()
                neck = KP_NECK[vi]
                below_head = (outline[:, 1] > (neck[1] - 0.05 * PX_H[vi]) * scale) if neck is not None else True
                oskin |= (onorm[:, 1] < -0.35) & below_head
            items.append(dict(ms=ms, sd=torch.tensor(sd, dtype=torch.float32), outline=outline, onorm=onorm,
                              oskin=oskin, otrue=otrue))
        return items, size

    def start():
        p = {k: v.clone() for k, v in P.items()}
        ys, xs = np.nonzero(masks_full[0])
        d0 = K0[1, 1] * Hk / (ys.max() - ys.min())
        p["T"] = torch.tensor([(np.median(xs) - K0[0, 2]) / K0[0, 0] * d0, (ys.max() - K0[1, 2]) / K0[1, 1] * d0, d0],
                              dtype=torch.float32)
        return p

    def view_geom(p, angles0):
        th = torch.tensor(angles0, dtype=torch.float32) + p["dth"]
        return th, p["T"][None] + p["dT"], p["tilt"]

    def run_stage(p, angles0, scale, iters, freeze_shape, t0, tag, refine=False):
        items, size = view_items(scale)
        Ks = torch.tensor(K0 * [[scale], [scale], [1]], dtype=torch.float32)
        names = [k for k in p if not ((freeze_shape or refine) and k in ("ph", "lc")) and k != "c"]
        for k in p:
            p[k].requires_grad_(k in names)
        ious, kerr = [], []
        gn_mu = [0.1]
        for it in range(iters):
            # 1) render the current body, pick its outline vertices and match them to the video outlines
            with torch.no_grad():
                _, Vp, J = body(p)
                th, T, tilt = view_geom(p, angles0)
                off = torch.cat([p["O"], torch.zeros(1)])
                uv = project(Vp - off, th, T, tilt, Ks).numpy()
                uvj = project(J - off, th, T, tilt, Ks).numpy()
            match, ious, kerr = [], [], []
            for v, itm in enumerate(items):
                img = FT.draw_silhouette(uv[v], F, size)
                ious.append(np.sum(img & itm["ms"]) / max(1, np.sum(img | itm["ms"])))
                edge = img.astype(np.uint8) - cv2.erode(img.astype(np.uint8), np.ones((3, 3), np.uint8))
                dte = ndimage.distance_transform_edt(edge == 0)
                ui = np.clip(np.round(uv[v]).astype(int), 0, [size[0] - 1, size[1] - 1])
                b = np.nonzero(dte[ui[:, 1], ui[:, 0]] < 1.0)[0]
                px_per_m = Ks[0, 0].item() / T[v, 2].item()
                ol, on = itm["outline"], itm["onorm"]
                up = on[:, 1] < -0.35
                _, near = cKDTree(ol).query(uv[v][b])
                thA = np.where(up[near] & (lab[b] == 0), thick_sh, thick_v[b])
                tA = np.where(itm["otrue"][near], 0.0, thA * px_per_m)
                dd, nn = cKDTree(uv[v][b]).query(ol)
                keep = dd < 30 * scale * 4
                thB = np.where(up[keep] & (lab[b][nn[keep]] == 0), thick_sh, thick_v[b][nn[keep]])
                tB = np.where(itm["otrue"][keep], 0.0, thB * px_per_m)
                tgtB = ol[keep] - on[keep] * tB[:, None]
                kp, conf = KP[v]
                okk = conf > 0
                if okk.sum() >= 4:
                    kerr.append(np.median(np.linalg.norm(uvj[v][okk] - kp[okk] * scale, axis=1)) / scale)
                match.append(dict(b=torch.tensor(b), tA=torch.tensor(tA, dtype=torch.float32),
                                  skinA=torch.tensor(itm["oskin"][near]), wA=torch.tensor(wcloth_v[b], dtype=torch.float32),
                                  bB=torch.tensor(b[nn[keep]]), tgtB=torch.tensor(tgtB, dtype=torch.float32),
                                  cB=torch.tensor(np.where(itm["oskin"][keep], 1.0, wcloth_v[b][nn[keep]]), dtype=torch.float32),
                                  kp=torch.tensor(kp * scale, dtype=torch.float32), okk=torch.tensor(okk),
                                  wk=torch.tensor(WK * conf / max(1, okk.sum()) / scale ** 2 * 0.25, dtype=torch.float32),
                                  ok=len(b) >= 10, kok=okk.sum() >= 4))

            # 2) minimise with those matches fixed. Residual vector r, loss = 0.5 |r|^2.
            def res_fn(base=None):
                rest, Vp, J = body(p, base=base)
                th, T, tilt = view_geom(p, angles0)
                off = torch.cat([p["O"], torch.zeros(1)])
                R = []
                for v, mt in enumerate(match):
                    if mt["ok"]:
                        uvb = project((Vp[v, mt["b"]] - off)[None], th[v:v + 1], T[v:v + 1], tilt, Ks)[0]
                        rA = sample(items[v]["sd"], uvb) + mt["tA"]
                        cA = torch.where(mt["skinA"] | (rA > 0), torch.ones_like(rA), mt["wA"])
                        R.append(torch.sqrt(cA / len(rA)) * rA)
                        uvB = project((Vp[v, mt["bB"]] - off)[None], th[v:v + 1], T[v:v + 1], tilt, Ks)[0]
                        R.append((torch.sqrt(mt["cB"] / max(1, len(mt["cB"])))[:, None] * (uvB - mt["tgtB"])).ravel())
                    if mt["kok"]:
                        uvk = project((J[v] - off)[None], th[v:v + 1], T[v:v + 1], tilt, Ks)[0]
                        R.append((torch.sqrt(mt["wk"])[:, None] * (uvk - mt["kp"]))[mt["okk"]].ravel())
                # known height (standing rest body: crown above the soles)
                R.append((np.sqrt(2e5) * (rest[crown, 2] - Hk))[None])
                # priors (as fit_real2: 0.5 * w * x^2)
                R.append(np.sqrt(W_SHAPE) * (phen_values(p) - ph_mid) / PH_STD)
                R.append(np.sqrt(W_SHAPE) * torch.tanh(p["lc"]) / L_STD)
                if "c" in p:
                    R.append(np.sqrt(W_DET) * p["c"])
                R += [np.sqrt(0.5) * p["pose0"].ravel(), np.sqrt(5.0) * p["dpose"].ravel(),
                      np.sqrt(2.0) * p["dth"], np.sqrt(2e3) * p["dT"].ravel()]
                return torch.cat(R)

            def loss_fn():
                return 0.5 * (res_fn() ** 2).sum()

            # 2a) pose and camera: L-BFGS (many weakly coupled parameters)
            pc = [k for k in names if k not in ("ph", "lc")]
            for k in p:
                p[k].requires_grad_(k in pc)
            opt = torch.optim.LBFGS([p[k] for k in pc], lr=1.0, max_iter=int(os.environ.get("LBFGS_IT", 12)),
                                    line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                L = loss_fn()
                L.backward()
                return L
            L = opt.step(closure)
            for k in p:
                p[k].requires_grad_(False)
            # 2a') surface detail with the body type and pose fixed: the model runs once, only d changes
            if refine:
                with torch.no_grad():
                    base = body_base(p)
                p["c"].requires_grad_(True)
                optc = torch.optim.LBFGS([p["c"]], lr=1.0, max_iter=20, line_search_fn="strong_wolfe")

                def closure_c():
                    optc.zero_grad()
                    Lc = 0.5 * (res_fn(base) ** 2).sum()
                    Lc.backward()
                    return Lc
                L = optc.step(closure_c)
                p["c"].requires_grad_(False)
            # 2b) shape: damped Gauss-Newton on the ~20 shape parameters (finite-difference Jacobian). L-BFGS left
            # them at the start: its steps were set by the stiff camera/height directions (diagnosed 2026-12-08).
            if not (freeze_shape or refine):
                with torch.no_grad():
                    x0 = torch.cat([p["ph"], p["lc"]])
                    nph = len(p["ph"])

                    def setx(x):
                        p["ph"], p["lc"] = x[:nph].clone(), x[nph:].clone()
                    r0 = res_fn()
                    eps = 1e-2
                    Jc = []
                    for i in range(len(x0)):
                        x = x0.clone(); x[i] += eps; setx(x)
                        Jc.append((res_fn() - r0) / eps)
                    Jm = torch.stack(Jc, 1).double(); r0d = r0.double()
                    JTJ, JTr = Jm.T @ Jm, Jm.T @ r0d
                    f0 = 0.5 * (r0d ** 2).sum().item()
                    for mu in (gn_mu[0], gn_mu[0] * 10, gn_mu[0] * 100):
                        d = torch.linalg.solve(JTJ + mu * torch.diag(torch.diag(JTJ) + 1e-6), -JTr)
                        setx(x0 + d.float())
                        f1 = 0.5 * (res_fn().double() ** 2).sum().item()
                        if f1 < f0:
                            gn_mu[0] = max(1e-3, mu * 0.5)
                            break
                    else:
                        setx(x0); gn_mu[0] = mu
                    L = torch.tensor(min(f0, f1))
            with torch.no_grad():
                rest, _, _ = body(p, poses=False)
                vals = phen_values(p).numpy()
                dv = disp(p)
                dtxt = f"  detail rms {dv.pow(2).mean().sqrt().item()*100:.2f}cm max {dv.abs().max().item()*100:.1f}cm" if dv is not None else ""
            print(f"{tag} scale {scale:.2f} it {it:2d}  loss {L.item():8.3f}  overlap {np.mean(ious)*100:5.1f}%  "
                  f"keypoint err {np.mean(kerr):5.1f}px  height {rest[crown, 2].item()*100:5.1f}cm  "
                  f"ph {np.round(vals, 2).tolist()}  lc {np.round(torch.tanh(p['lc']).detach().numpy(), 2).tolist()}  "
                  f"{time.time()-t0:4.0f}s{dtxt}", flush=True)
        for k in p:
            p[k] = p[k].detach()
        return p, float(np.mean(ious)), float(np.mean(kerr))

    t0 = time.time()
    a0 = np.array(cam["angles"])
    if REFINE_FROM:
        # start from a finished phenotype fit and add only the surface detail
        d0 = np.load(REFINE_FROM)
        p = {k: torch.tensor(d0[k], dtype=torch.float32) for k in P}
        p["c"] = torch.zeros(N_MODES)
        prev = json.load(open(os.path.join(os.path.dirname(REFINE_FROM), "fit_params2.json")))
        sgn = 1 if np.corrcoef(prev["angles_deg"], a0)[0, 1] > 0 else -1
        angles0 = sgn * a0
        for scale, iters in ((0.5, 4), (1.0, 4)):
            p, ov, ke = run_stage(p, angles0, scale, iters, True, t0, "refine", refine=True)
    trials = []
    for sgn in ((1, -1) if not REFINE_FROM else ()):
        ps, ov, ke = run_stage(start(), sgn * a0, 0.25, 4, True, t0, f"dir{sgn:+d}")
        trials.append((ke, sgn, ps))
    if not REFINE_FROM:
        ke, sgn, p = min(trials, key=lambda t: t[0])
        angles0 = sgn * a0
        print(f"turning direction {sgn:+d} (keypoint err {ke:.1f}px)", flush=True)
        p, _, _ = run_stage(p, angles0, 0.25, 4, True, t0, "frozen")
        for scale, iters in ((0.25, 8), (0.5, 6), (1.0, 4)):
            p, ov, ke = run_stage(p, angles0, scale, iters, False, t0, "fit")

    with torch.no_grad():
        rest, Vp, _ = body(p)
        th, T, tilt = view_geom(p, angles0)
        off = torch.cat([p["O"], torch.zeros(1)])
    V = rest.numpy().astype(np.float64)
    dv = disp(p)
    np.savez(os.path.join(run, "fitted.npz"), V=V, Vposed_views=(Vp - off).numpy().astype(np.float64), F=F, lab=lab,
             detail=(dv.numpy() if dv is not None else np.zeros(len(V))), **{k: v.numpy() for k, v in p.items()})
    vals = phen_values(p).numpy()
    json.dump({"angles_deg": np.degrees(th.numpy()).tolist(), "T_views": T.numpy().tolist(),
               "tilt_deg": float(np.degrees(tilt.item())), "overlap": ov, "keypoint_err_px": ke,
               "phenotypes": {n: float(v) for (n, *_), v in zip(free_ph, vals)} | {k: v for k, v in fixed_ph.items()},
               "local_changes": {n: float(v) for n, v in zip(free_lc, torch.tanh(p["lc"]).numpy())}},
              open(os.path.join(run, "fit_params2.json"), "w"), indent=1)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
