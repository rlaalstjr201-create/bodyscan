"""Export what the silhouettes produced, so it can be looked at next to the true body:
  carved.obj  - the shape carved from the turntable frames (marching cubes)
  rings.json  - true and estimated tape lines at hip / waist / bust
Usage: python export_view.py <run_dir>
"""
import sys, os, json
import numpy as np
from skimage import measure as skm
from scipy.spatial import ConvexHull
from scipy import ndimage
import measure as M

run = sys.argv[1]
S = np.load(os.path.join(run, "surface.npz")); V, F = S["V"], S["F"]
Ht = float(V[:, 2].max() - V[:, 2].min())
zs = np.arange(0.30 * Ht, 0.76 * Ht, M.STEP)
tprof = M.truth_profile(V, F, zs)
truth = M.standard(zs, tprof, Ht)
tl = M.levels(zs, tprof, Ht, truth["crotch_height"])

M.GRID = 0.004
car = M.Carver(run)
eprof = car.profile(zs)
est = M.standard(zs, eprof, car.height())
el = M.levels(zs, eprof, Ht, est["crotch_height"])

# Full carved volume.
zv = np.arange(-0.01, Ht + 0.03, M.GRID)
vol = np.stack([car.slice(z) for z in zv], axis=2).astype(np.float32)
vol = np.pad(vol, 1)
verts, faces, _, _ = skm.marching_cubes(vol, 0.5)
verts = (verts - 1) * M.GRID
verts[:, 0] += -0.45; verts[:, 1] += -0.45; verts[:, 2] += zv[0]
with open(os.path.join(run, "carved.obj"), "w") as f:
    for v in verts:
        f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
    for t in faces + 1:
        f.write(f"f {t[0]} {t[1]} {t[2]}\n")


def true_ring(z):
    loops = M.mesh_slice(V, F, z)
    torso = loops[int(np.argmax([M.poly_area(l) for l in loops]))]
    h = torso[ConvexHull(torso).vertices]
    return h.tolist()


def est_ring(z):
    occ = car.slice(z)
    lab, k = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, lab, range(1, k + 1))
    ii, jj = np.nonzero(lab == 1 + int(np.argmax(sizes)))
    p = np.stack([ii, jj], 1) * M.GRID - 0.45
    return p[ConvexHull(p).vertices].tolist()


rings = {k: {"truth_z": tl[k], "est_z": el[k], "truth": true_ring(tl[k]), "est": est_ring(el[k]),
             "truth_cm": round(truth[k] * 100, 1), "est_cm": round(est[k] * 100, 1)} for k in tl}
json.dump(rings, open(os.path.join(run, "rings.json"), "w"))
print("carved", len(verts), "verts;", {k: (r["truth_cm"], r["est_cm"]) for k, r in rings.items()})
