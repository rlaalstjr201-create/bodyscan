"""Compare the fitted body with the true body (same mesh topology, so vertex-to-vertex).
Usage: python compare.py <run_dir>
"""
import sys, os, json
import numpy as np
import measure as M

run = sys.argv[1]
T = np.load(os.path.join(run, "surface.npz")); Vt, F = T["V"], T["F"]
Vf = np.load(os.path.join(run, "fitted.npz"))["V"]
err = np.linalg.norm(Vf - Vt, axis=1) * 1000
print(f"surface error: mean {err.mean():.1f} mm, 95% of points within {np.percentile(err, 95):.1f} mm, worst {err.max():.1f} mm")


def measures(V):
    H = float(V[:, 2].max() - V[:, 2].min())
    zs = np.arange(0.30 * H, 0.80 * H, M.STEP)
    return M.standard(zs, M.truth_profile(V, F, zs), H)


mt, mf = measures(Vt), measures(Vf)
rows = []
for k in mt:
    print(f"{k:14s} truth {mt[k]*100:6.1f}   fitted {mf[k]*100:6.1f}   err {(mf[k]-mt[k])*100:+5.1f} cm")
    rows.append({"measure": k, "truth_cm": round(mt[k] * 100, 1), "fit_cm": round(mf[k] * 100, 1)})
np.save(os.path.join(run, "vertex_error_mm.npy"), err)
json.dump({"mean_mm": float(err.mean()), "p95_mm": float(np.percentile(err, 95)), "measures": rows},
          open(os.path.join(run, "fit_result.json"), "w"), indent=1)
