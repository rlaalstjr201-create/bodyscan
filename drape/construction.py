# Where a pair of trousers is more than one layer of cloth, found on the pattern (box_mesh.npz):
#   hem: the bottom hem_cm of each leg panel (jeans: folded twice, three layers, stitched -> much stiffer)
#   fly: on the front panels, fly_w_cm from the centre seam, from the top down to fly_d_cm (fly facing, shield and
#        zip tape under the J stitch)
# sim_blender.py turns these into a stiffer bending group (HEM_BEND, FLY_BEND), as BAND_BEND does for the waistband.
import numpy as np
from details import panel_info, to_uv


def hem_points(M, hem_cm):
    out = np.zeros(len(M["V"]), bool)
    for k in np.unique(M["pid"]):
        m = M["pid"] == k; y = M["UV"][:, 1]
        out |= m & (y < y[m].min() + hem_cm / 100)
    return out


def fly_points(M, fly_w_cm, fly_d_cm):
    out = np.zeros(len(M["V"]), bool)
    for k, front, _, inw in panel_info(M):
        if not front:
            continue
        m = np.nonzero(M["pid"] == k)[0]; uv = M["UV"][m]; top = uv[:, 1].max()
        for i, (x, y) in zip(m, uv):
            d = (top - y) * 100
            if d > fly_d_cm:
                continue
            (x0, _), (x1, _) = to_uv(M, k, inw, [[0.0, d], [fly_w_cm, d]], "centre")
            if min(x0, x1) - 1e-4 <= x <= max(x0, x1) + 1e-4:
                out[i] = True
    return out



def side_tuck_pairs(M, tuck_cm, band_cm, dart_cm, step_cm=0.8):
    """Taking in a waist that is too big without alterations (two shorts, 2026-12-10: fold the waistband inward along
    each side seam and hold the fold with a Y pin): on each side, the front panel point tuck_cm/2 from the side seam is
    sewn to the back panel point tuck_cm/2 from it, so the band is tuck_cm shorter per side while the band's cloth
    keeps its length (it folds, it is not shrunk). Below the band the fold runs on down the seam and narrows to
    nothing over dart_cm, as the pinned fold does. Returns (n, 2) vertex pairs."""
    P = {(fr, sd): (k, inw) for k, fr, sd, inw in panel_info(M)}
    out = []
    for sd in ("left", "right"):
        if (True, sd) not in P or (False, sd) not in P:
            continue
        for d in np.arange(0.4, band_cm + dart_cm, step_cm):
            t = tuck_cm if d <= band_cm else tuck_cm * (1 - (d - band_cm) / dart_cm)
            if t < 0.4:
                continue
            pair = []
            for fr in (True, False):
                k, inw = P[(fr, sd)]
                (x, y), = to_uv(M, k, inw, [[t / 2, d]], "side")
                m = np.nonzero(M["pid"] == k)[0]
                pair.append(int(m[np.argmin(np.hypot(M["UV"][m, 0] - x, M["UV"][m, 1] - y))]))
            out.append(pair)
    return np.array(out, int).reshape(-1, 2)


def side_tuck_flap(M, tuck_cm, band_cm, dart_cm):
    """how far into each side tuck's flap each point lies: 1 on the side seam, 0 at the pin line and outside the
    flap. The flap has to fold inward (between the band and the body), as the pinned fold in the shorts does."""
    w = np.zeros(len(M["V"]))
    for k, fr, sd, inw in panel_info(M):
        m = np.nonzero(M["pid"] == k)[0]; uv = M["UV"][m]; top = uv[:, 1].max()
        for d in np.unique(np.round((top - uv[:, 1]) * 100, 1)):
            if d > band_cm + dart_cm:
                continue
            t = tuck_cm if d <= band_cm else tuck_cm * (1 - (d - band_cm) / dart_cm)
            if t <= 0:
                continue
            (x0, _), = to_uv(M, k, inw, [[0.0, d]], "side")
            row = np.abs((top - uv[:, 1]) * 100 - d) < 0.05
            a = np.abs(uv[row, 0] - x0) * 100                 # cloth from the side seam (cm)
            w[m[row]] = np.maximum(w[m[row]], np.clip(1 - a / (t / 2), 0, 1))
    return w


def seam_points(M, seam_cm):
    """points within seam_cm (on the pattern) of a sewn edge: where the seam allowance lies under the cloth (jeans:
    flat-felled inseam, 3-4 layers, and a doubled outseam), so the cloth there is stiffer."""
    out = np.zeros(len(M["V"]), bool); sv = np.unique(np.asarray(M["sew"]).ravel())   # numpy only (Blender's Python)
    for k in np.unique(M["pid"]):
        m = np.nonzero(M["pid"] == k)[0]; s = np.intersect1d(sv, m)
        if not len(s):
            continue
        S = M["UV"][s]
        for i in range(0, len(m), 2000):
            P = M["UV"][m[i:i + 2000]]
            d = np.sqrt(((P[:, None, :] - S[None, :, :]) ** 2).sum(-1)).min(1)
            out[m[i:i + 2000][d < seam_cm / 100]] = True
    return out
