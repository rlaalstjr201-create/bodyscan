"""How a worn tee sits, for comparing sizes and bodies: python drape/exp/sizes.py <name>=<job.npz>,<worn or draped .npz> ...
cm: hem over the floor (front, back middle), width at the chest (13 cm under the armpit seam) and the hem seen from the front, the arm-hole
seam's top from the middle, the sleeve's end over the floor, and the cloth's slack: its girth less the body's at the chest and at the waist"""
import sys

import numpy as np
import trimesh
from scipy.spatial import ConvexHull


def trunk(V, F, z):
    """the outline round the middle at height z: the trunk's, without the arms (a fixed half width cut a broad body off, and its tee seemed looser)"""
    cut = trimesh.Trimesh(V, F, process=False).section([0, 0, 1], [0, 0, z])
    return max((np.asarray(c)[:, :2] for c in cut.discrete), key=lambda c: (c[:, 0].min() < 0 < c[:, 0].max()) * np.ptp(c[:, 0]))


def girth(P):
    """tape measure: round the hull"""
    h = P[ConvexHull(P).vertices]
    return np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum()


print(f"{'':12}{'hem front':>10}{'back':>7}{'chest w':>9}{'hem w':>7}{'shoulder':>9}{'sleeve end':>11}{'ease chest (body)':>18}{'waist':>7}")
for a in sys.argv[1:]:
    name, files = a.split("=")
    J, W = (np.load(f) for f in files.split(","))
    V, B = W["V"].astype(float) * 100, J["body"][-1].astype(float) * 100
    sleeve = np.zeros(len(V), bool)
    sleeve[J["F"][J["sleeve"] != 0]] = True      # faces of the sleeves
    T, S = V[~sleeve], V[sleeve]
    mid = np.abs(T[:, 0]) < 4
    fr, bk = T[mid & (T[:, 1] < 0)][:, 2].min(), T[mid & (T[:, 1] > 0)][:, 2].min()
    pit = np.sort([T[(T[:, 0] * s > 0)][:, 0].__abs__().max() for s in (1, -1)])[0]
    sew = J["sew"]
    hole = V[sew[sleeve[sew[:, 0]] != sleeve[sew[:, 1]]][:, 0]]
    under = hole[:, 2].min()
    wide = lambda z: np.ptp(T[np.abs(T[:, 2] - z) < 0.6][:, 0])
    near = lambda z: T[np.abs(T[:, 2] - z) < 0.6][:, :2]
    top = hole[hole[:, 2] > hole[:, 2].max() - 1.5]
    h = B[:, 2].max()
    ease = [(girth(near(z)), girth(trunk(B, J["BF"], z))) for z in (under - 2, 0.61 * h)]
    print(f"{name:12}{fr:10.1f}{bk:7.1f}{wide(under - 2):9.1f}{wide(min(fr, bk) + 2):7.1f}{np.abs(top[:, 0]).mean():9.1f}{S[:, 2].min():11.1f}".rstrip() + "".join(f"{c - b:8.1f} ({b:.0f})" for c, b in ease))
