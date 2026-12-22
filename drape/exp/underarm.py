"""Where the under-arm point (sleeve seam, side seam and arm hole meet) lies against the arm and trunk, step by step:
sewn, dressed, before the crumpling, worn. Forward is -y.   python drape/exp/underarm.py <job.npz> <worn.npz>"""
import sys

import numpy as np

J, W = np.load(sys.argv[1]), np.load(sys.argv[2])
H = float(J["height"])


def meeting(pre):
    """per side the points of the four panels' corner: a sewn group with two sleeve panels and two of the trunk, the lower one"""
    sew, pid, uv = J[pre + "sew"], J[pre + "pid"], J[pre + "UV"]
    group = np.arange(len(pid))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for a, b in sew:
        group[root(a)] = root(b)
    roots = np.array([root(i) for i in np.unique(sew)])
    out = {}
    for g in np.unique(roots):
        m = np.unique(sew)[roots == g]
        if len(np.unique(pid[m])) >= 4:
            out.setdefault(np.sign(J[pre + "V"][m, 0].mean()), []).append((uv[m, 1].min(), m))
    return {s: min(v, key=lambda q: J[pre + "V"][q[1], 2].mean())[1] for s, v in out.items()}


def report(name, X, pre, body):
    for s, m in meeting(pre).items():
        p = X[m].mean(0)
        near = body[np.abs(body[:, 2] - p[2]) < 0.012]
        x = np.sort(near[near[:, 0] * s > 0.05][:, 0] * s)
        gap = np.diff(x)
        cut = x[gap.argmax()] if len(gap) and gap.max() > 0.006 else None
        arm = near[near[:, 0] * s > (cut or 9)] if cut else near[:0]
        trunk = near[np.abs(near[:, 0]) <= (cut or 9)]
        print(f"{name:8s} {'left ' if s > 0 else 'right'} under-arm x {p[0] * s * 100:5.1f} y {p[1] * 100:5.1f} z {p[2] * 100:5.1f} cm | trunk y {trunk[:, 1].min() * 100:5.1f}..{trunk[:, 1].max() * 100:5.1f} half width {np.abs(trunk[:, 0]).max() * 100:4.1f}"
              + (f" | arm x {(arm[:, 0] * s).min() * 100:4.1f}..{(arm[:, 0] * s).max() * 100:4.1f} y {arm[:, 1].min() * 100:5.1f}..{arm[:, 1].max() * 100:5.1f}" if len(arm) else " | arm not apart"))


B = J["body"]
report("start", J["c_V"], "c_", B[0])
report("sewn", W["sewn"], "c_", B[0])
report("dressed", W["coarse"], "c_", W["body"])
report("before", W["before"], "", W["body"])
report("worn", W["V"], "", W["body"])
