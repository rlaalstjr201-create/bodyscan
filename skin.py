"""Skin vs clothing inside the person mask, for every kept view of a run.
Skin colour is learned from the person's own face (patch around the nose in views where the nose keypoint is
confident), as a Gaussian in the CrCb plane; pixels inside the person close to it count as skin.
Writes <run>/skin/NNN.png (255 = skin) and <run>/skin_check.png.
Usage: python skin.py <run_dir> <subject_dir>
"""
import sys, os, json
import numpy as np, cv2, h5py
from prep_snapshot import SafeUnpickler

run, src = sys.argv[1], sys.argv[2]
cam = json.load(open(os.path.join(run, "camera.json")))
K = np.array(cam["K"])
dist = np.array(SafeUnpickler(open(os.path.join(src, "camera.pkl"), "rb"), encoding="latin1").load()["camera_k"], float)
kp = h5py.File(os.path.join(src, "keypoints.hdf5"), "r")["keypoints"][:].reshape(-1, 18, 3)
vid = cv2.VideoCapture(os.path.join(src, os.path.basename(os.path.normpath(src)) + ".mp4"))
frames, masks = [], []
for i, f in enumerate(cam["frames"]):
    vid.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = vid.read()
    frames.append(cv2.undistort(fr, K, dist))
    masks.append(cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), 0) > 127)

# face samples
samp = []
for i, f in enumerate(cam["frames"]):
    p = kp[f]
    if min(p[0, 2], p[14, 2], p[15, 2]) < 0.5:
        continue
    pts = cv2.undistortPoints(p[[0, 14, 15], None, :2].astype(np.float64), K, dist, P=K)[:, 0]
    r = max(3, int(0.35 * np.linalg.norm(pts[1] - pts[2])))
    c = pts[0].astype(int)
    patch = cv2.cvtColor(frames[i][c[1] - r:c[1] + r, c[0] - r:c[0] + r], cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
    samp.append(patch)
samp = np.concatenate(samp).astype(float)
mu, C = samp[:, 1:].mean(0), np.cov(samp[:, 1:].T) + np.eye(2) * 4
Ci = np.linalg.inv(C)
print(f"skin colour from {len(samp)} face pixels: Cr {mu[0]:.0f} Cb {mu[1]:.0f}")

os.makedirs(os.path.join(run, "skin"), exist_ok=True)
tiles = []
for i, (fr, m) in enumerate(zip(frames, masks)):
    y = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb).astype(float)
    d = y[..., 1:] - mu
    md = np.einsum("hwi,ij,hwj->hw", d, Ci, d)
    s = (md < 9.0) & m & (y[..., 0] > 40)
    s = cv2.morphologyEx(s.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) & m.astype(np.uint8)
    cv2.imwrite(os.path.join(run, "skin", f"{i:03d}.png"), s * 255)
    if i % 6 == 0:
        vis = fr.copy(); vis[(s > 0)] = (0.4 * vis[s > 0] + [0, 0, 150]).astype(np.uint8)
        vis[m & (s == 0)] = (0.5 * vis[m & (s == 0)] + [120, 60, 0]).astype(np.uint8)
        ys, xs = np.nonzero(m); cx = int(np.median(xs)); x0 = int(np.clip(cx - 260, 0, fr.shape[1] - 520))
        tiles.append(cv2.resize(fr[:, x0:x0 + 520] * 0 + vis[:, x0:x0 + 520], (289, 600)))
cv2.imwrite(os.path.join(run, "skin_check.png"), np.hstack(tiles))
