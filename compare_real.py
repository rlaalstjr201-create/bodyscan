"""Real subject: no tape measurements exist, so compare with the researchers' own reconstruction
(consensus.obj, SMPL + per-vertex offsets, reported ~5 mm accuracy), using the same girth definitions.
Usage: python compare_real.py <run_dir> <subject_dir>
"""
import sys, os, json
import numpy as np
import measure as M

run, src = sys.argv[1], sys.argv[2]
ours = np.load(os.path.join(run, "fitted.npz"))
V1, F1 = ours["V"], ours["F"]
vs, fs = [], []
for l in open(os.path.join(src, "consensus.obj")):
    if l.startswith("v "):
        vs.append([float(t) for t in l.split()[1:4]])
    elif l.startswith("f "):
        fs.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
V2 = np.array(vs); F2 = np.array(fs)
V2 = np.stack([V2[:, 0], -V2[:, 2], V2[:, 1]], 1)  # SMPL y-up -> z-up
V2[:, 2] -= V2[:, 2].min()
np.savez(os.path.join(run, "reference.npz"), V=V2, F=F2)


def measures(V, F):
    H = float(np.ptp(V[:, 2]))
    zs = np.arange(0.30 * H, 0.80 * H, M.STEP)
    return M.standard(zs, M.truth_profile(V, F, zs), H)


a, b = measures(V2, F2), measures(V1, F1)
rows = []
for k in a:
    print(f"{k:14s} researchers {a[k]*100:6.1f}   ours {b[k]*100:6.1f}   diff {(b[k]-a[k])*100:+5.1f} cm")
    rows.append({"measure": k, "ref_cm": round(a[k] * 100, 1), "ours_cm": round(b[k] * 100, 1)})
json.dump(rows, open(os.path.join(run, "real_result.json"), "w"), indent=1)
