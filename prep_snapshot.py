"""Turn one People Snapshot subject into our run format.
- undistorts the person masks with the given lens model
- estimates how far the person has turned in every frame from 2D body keypoints only
  (shoulder/hip spread ~ cos(angle), nose left/right of neck ~ sign of sin(angle)), assuming a steady turn
- keeps N frames spread evenly over one full turn
- 'known height' = height of the researchers' own reconstruction (stands in for the height a user would type)
Usage: python prep_snapshot.py <subject_dir> <out_run_dir> [n_views]
"""
import sys, os, json, pickle
import numpy as np
import cv2
import h5py


class SafeUnpickler(pickle.Unpickler):
    """camera.pkl holds only numpy arrays; refuse anything else."""
    def find_class(self, module, name):
        allowed = {("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
                   ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return allowed[(module, name)]


def main():
    src, out = sys.argv[1], sys.argv[2]
    n_views = int(sys.argv[3]) if len(sys.argv) > 3 else 36
    name = os.path.basename(os.path.normpath(src))
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    cam = SafeUnpickler(open(os.path.join(src, "camera.pkl"), "rb"), encoding="latin1").load()
    K = np.array([[cam["camera_f"][0], 0, cam["camera_c"][0]], [0, cam["camera_f"][1], cam["camera_c"][1]], [0, 0, 1]])
    dist = np.array(cam["camera_k"], float)
    W, H = int(cam["width"]), int(cam["height"])

    kp = h5py.File(os.path.join(src, "keypoints.hdf5"), "r")["keypoints"][:].reshape(-1, 18, 3)
    n = len(kp)
    # OpenPose COCO: 0 nose, 1 neck, 2 R-shoulder, 5 L-shoulder, 8 R-hip, 11 L-hip
    spread = ((kp[:, 5, 0] - kp[:, 2, 0]) + (kp[:, 11, 0] - kp[:, 8, 0])) / 2
    ok = (kp[:, [2, 5, 8, 11], 2].min(1) > 0.2)
    c = np.clip(spread / np.percentile(np.abs(spread[ok]), 95), -1, 1)
    nose_side = np.where(kp[:, 0, 2] > 0.3, np.sign(kp[:, 0, 0] - kp[:, 1, 0]), 0.0)
    # steady turn: angle_i = a0 + w*i; fit cos() to the spread, pick turning direction from the nose
    i = np.arange(n)
    best = None
    for w in np.linspace(0.005, 0.06, 800):
        for a0 in np.linspace(0, 2 * np.pi, 180, endpoint=False):
            for sgn in (1, -1):
                th = a0 + sgn * w * i
                err = np.sum(ok * (np.cos(th) - c) ** 2) - 0.5 * np.sum(nose_side * np.sin(th) * (np.abs(c) < 0.8))
                if best is None or err < best[0]:
                    best = (err, a0, sgn * w)
    _, a0, w = best
    theta = a0 + w * i
    per_turn = 2 * np.pi / abs(w)
    print(f"{name}: {n} frames, one turn ~ {per_turn:.0f} frames, direction {'+' if w > 0 else '-'}")

    masks = h5py.File(os.path.join(src, "masks.hdf5"), "r")["masks"]
    start = 0
    picks = [int(round(start + k * per_turn / n_views)) for k in range(n_views)]
    picks = [p for p in picks if p < n]
    for j, f in enumerate(picks):
        m = (masks[f] > 0).astype(np.uint8) * 255
        m = cv2.undistort(m, K, dist)
        cv2.imwrite(os.path.join(out, "frames", f"{j:03d}.png"), m)

    # Known height: from the researchers' reconstruction (SMPL, metres, y up).
    V = np.array([[float(t) for t in l.split()[1:4]] for l in open(os.path.join(src, "consensus.obj")) if l.startswith("v ")])
    height = float(np.ptp(V[:, 1]))
    if os.environ.get("KNOWN_HEIGHT"):  # same person, other outfit: use the height the user would type
        height = float(os.environ["KNOWN_HEIGHT"])
    json.dump({"K": K.tolist(), "W": W, "H": H, "angles": [float(theta[f] - theta[picks[0]]) for f in picks],
               "frames": picks, "known_height": height, "subject": name, "real": True},
              open(os.path.join(out, "camera.json"), "w"), indent=1)
    np.save(os.path.join(out, "turn_signal.npy"), np.stack([c, np.cos(theta)]))
    print(f"kept {len(picks)} views; known height {height*100:.1f} cm")


if __name__ == "__main__":
    main()
