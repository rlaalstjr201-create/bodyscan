"""The hanging pose with the upper arms turned about the body's side-to-side axis, as the points a job uses.
  python drape/exp/arm_back.py <run> <roll> <deg backwards> <job.npz> <out.npz>      (PYTHONPATH=".pylib;drape")"""
import sys

import numpy as np

sys.path.insert(0, "drape")      # exp has an older pose_set.py of its own
import pose_set
import smooth_body

run, roll, deg, job, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
J = np.load(job)
p = pose_set.Poser(run, roll)


def down(back):
    """the pose_set's hanging pose, the upper arm turned `back` more"""
    shared = dict(pose_set.SHARE)
    turned = p.turned

    def more(turns):
        turns = dict(turns)
        if "upperarm01" in turns:
            turns["upperarm01"] = (back, *turns["upperarm01"][1:])
        return turned(turns)
    p.turned = more
    try:
        t, elbow = p.hanging()
        V = p.posed(t, elbow)
        return V, t, p.room(V)
    finally:
        p.turned = turned
        assert shared == pose_set.SHARE


def fine(V):
    """as runs/<body>_s: one subdivision (the bust step is left out: a man's)"""
    return smooth_body.loop_closed(V, p.F)[0]


old, t, room = down(0.0)
now = J["body"][-1]
X = fine(old)[J["body_idx"]]
off = np.linalg.norm(X - now, axis=1)
print(f"the old pose again: {t:.2f} down, room {room * 1000:.0f} mm, off the job's body by up to {off.max() * 1000:.1f} mm")
sign = 1 if fine(down(5.0)[0])[p.lab.size:, 1].mean() > fine(old)[p.lab.size:, 1].mean() else -1
new, t, room = down(sign * deg)
Y = fine(new)[J["body_idx"]]
moved = Y - X
print(f"turned {deg} deg back: {t:.2f} down, room {room * 1000:.0f} mm; the farthest point moves by {moved[np.linalg.norm(moved, axis=1).argmax()].round(3)} m")
np.savez_compressed(out, body=(now + (Y - X)).astype(np.float32))
