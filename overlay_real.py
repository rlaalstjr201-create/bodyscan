"""Draw the model outline over the real video frames. Usage: python overlay_real.py <run> <subject_dir> <out.png> [initial]"""
import sys, os, json, pickle
import numpy as np, cv2
import fit as FT, fit_real as FR
from prep_snapshot import SafeUnpickler
run, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
initial = len(sys.argv) > 4
cam = json.load(open(os.path.join(run, "camera.json")))
K = np.array(cam["K"])
pk = SafeUnpickler(open(os.path.join(src, "camera.pkl"), "rb"), encoding="latin1").load()
dist = np.array(pk["camera_k"], float)
mean, comps, std, F, _ = FT.load_model(30)
d = np.load(os.path.join(run, "fitted.npz"))
nv = len(cam["angles"]); k = 30
if initial:
    m0 = cv2.imread(os.path.join(run, "frames", "000.png"), 0) > 127
    ys, xs = np.nonzero(m0); d0 = K[1, 1] * cam["known_height"] / (ys.max() - ys.min())
    V = mean; angs = np.array(cam["angles"]); T = np.array([(np.median(xs) - K[0, 2]) / K[0, 0] * d0, (ys.max() - K[1, 2]) / K[1, 1] * d0, d0]); tilt = 0.0
elif "Vposed_views" in d:
    p = json.load(open(os.path.join(run, "fit_params2.json")))
    Vviews = d["Vposed_views"]; angs = np.radians(p["angles_deg"]); Tviews = np.array(p["T_views"]); tilt = np.radians(p["tilt_deg"])
else:
    p = json.load(open(os.path.join(run, "fit_params.json")))
    V = d["Vposed"]; angs = np.radians(p["angles_deg"]); T = np.array(p["T"]); tilt = np.radians(p["tilt_deg"])
vid = cv2.VideoCapture(os.path.join(src, os.path.basename(os.path.normpath(src)) + ".mp4"))
tiles = []
for vi in range(0, nv, nv // 6):
    vid.set(cv2.CAP_PROP_POS_FRAMES, cam["frames"][vi]); ok, fr = vid.read()
    fr = cv2.undistort(fr, K, dist)
    if "Vposed_views" in d and not initial:
        V, T = Vviews[vi], Tviews[vi]
    uv, _ = FR.project(V, angs[vi], T, tilt, K)
    sil = FT.draw_silhouette(uv, F, (cam["W"], cam["H"])).astype(np.uint8)
    m = cv2.imread(os.path.join(run, "frames", f"{vi:03d}.png"), 0) > 127
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ms, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(fr, ms, -1, (0, 255, 255), 2)   # yellow: person in the video
    cv2.drawContours(fr, cs, -1, (255, 80, 0), 3)    # blue: model
    # same-size window centred on the person in every view, then one uniform scale: proportions stay true
    ys, xs = np.nonzero(m)
    cx = int(np.median(xs)); half = 260
    x0 = int(np.clip(cx - half, 0, fr.shape[1] - 2 * half))
    tile = fr[:, x0:x0 + 2 * half]
    tiles.append(cv2.resize(tile, (2 * half * 600 // fr.shape[0], 600)))
cv2.imwrite(out, np.hstack(tiles))
