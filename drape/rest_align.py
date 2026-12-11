# REST_ALIGN (sim_blender.py): each panel's flat pattern turned and moved rigidly onto where that panel starts.
import numpy as np


def align_panels(Fl, W, pid):
    """Fl: flat pattern points (n x 3, z = 0), W: the same points where they start round the body, pid: panel of
    each point. Returns Fl with every panel rotated (det +1) and moved to fit its start points best (least squares,
    Kabsch). Distances within a panel are unchanged, so the rest lengths and angles are the flat pattern's."""
    out = np.array(Fl, float, copy=True)
    for k in np.unique(pid):
        m = np.nonzero(pid == k)[0]; P = out[m]; Q = np.asarray(W, float)[m]
        pc, qc = P.mean(0), Q.mean(0); H = (P - pc).T @ (Q - qc)
        U, _, Vt = np.linalg.svd(H); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
        R = Vt.T @ D @ U.T; out[m] = (P - pc) @ R.T + qc
    return out
