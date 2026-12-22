"""python tape.py <job.npz> <fabric> <worn.npz> <times>   ppf_crumple.py with the shoulder seam `times` as hard to stretch as the cloth:
a tee's shoulder seam is taped or sewn through several layers so that it does not grow; as plain jersey it grew 6-7 % (2026-12-23)"""
import sys

import numpy as np
import ppf_cloth as P
import ppf_crumple
from garment_steps import Cloth


def seam(J, f):
    """1 at the welded points of the seams between front and back above the armholes"""
    s, body = J["sew"], np.ones(len(J["V"]), bool)
    body[J["F"][J["sleeve"]].ravel()] = False
    v = J["UV"][:, 1]
    top = body[s].all(1) & (J["back"][s[:, 0]] != J["back"][s[:, 1]]) & (v[s] > v[body].max() - 0.12).all(1)
    out = np.zeros(f.inv.max() + 1)
    out[f.inv[s[top].ravel()]] = 1
    return out


if __name__ == "__main__":
    with np.load(sys.argv[1]) as z:
        J = dict(z)
    w, times, two = seam(J, Cloth(J, "")), float(sys.argv[4]), P.two_layers
    print("points on the shoulder seams:", int(w.sum()))

    def taped(ob, par, edge):
        two(ob, par, edge)
        ob.set_param_spatial("young-mod", w, times * par["young-mod"])
    P.two_layers = taped
    ppf_crumple.main(*sys.argv[1:4])
