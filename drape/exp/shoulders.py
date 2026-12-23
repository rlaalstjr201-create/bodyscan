"""The hanging pose with other shares of collarbone and arm, its outline over the worn photo, and its points for redress.py.
  python drape/exp/shoulders.py <run> <roll> <collarbone deg> <all deg> <job.npz> <worn.npz> <out.npz>      (PYTHONPATH=".pylib;drape")"""
import sys

import numpy as np

sys.path.insert(0, "drape")
import pose_set
import smooth_body

run, roll, collar, whole, job, worn, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), *sys.argv[5:8]
J, W = np.load(job), np.load(worn)
p = pose_set.Poser(run, roll)


def body(collar, whole):
    """as runs/<body>_s_down: one subdivision, a man's"""
    pose_set.SHARE.update(clavicle=collar, shoulder01=10, upperarm01=whole - collar - 18, upperarm02=8)
    t, elbow = p.hanging()
    return smooth_body.loop_closed(p.posed(t, elbow), p.F)[0], t


old, t0 = body(5, 39)
new, t = body(collar, whole)
B = J["body"][-1].astype(float)
at = J["body_idx"]
off = np.abs(old[at] - B).max()
print(f"the pose the job has, made again: {off * 1000:.1f} mm off at most; {t0:.2f} and {t:.2f} of the way down")
assert off < 0.012, "not the body of this job"      # the hands: ROOM was measured otherwise when the job was made
moved = B + new[at] - old[at]
np.savez_compressed(out, body=moved.astype(np.float32))
R = dict(W)
R["body"] = moved
np.savez(out.replace(".npz", "_look.npz"), **R)
arm = lambda X, s: np.ptp(X[np.abs(X[:, 2] - s) < 0.008][:, 0]) * 100
print("outline, cm, old -> new:", *(f"z {z:.2f}: {arm(B, z):.1f} -> {arm(moved, z):.1f}" for z in (1.50, 1.47, 1.44, 1.40, 1.15, 1.05, 0.9)))
