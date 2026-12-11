"""Body measurements two ways, with identical definitions:
  truth    - slice the exact 3D surface (surface.npz)
  estimate - carve the shape from turntable silhouettes (frames/*.png + camera.json)
A tape measure skips hollows, so every girth is the convex-hull perimeter of the torso cross-section.
Usage: python measure.py <run_dir>
"""
import sys, json, os
import numpy as np
import cv2
from scipy.spatial import ConvexHull
from scipy import ndimage

STEP = 0.005          # vertical spacing of slices (m)
GRID = 0.002          # horizontal carving resolution (m)
BIG = 40e-4           # a cross-section counts as body (not hand) above 40 cm^2


def hull_perimeter(pts):
    if len(pts) < 3:
        return 0.0
    h = pts[ConvexHull(pts).vertices]
    return float(np.sum(np.linalg.norm(h - np.roll(h, 1, axis=0), axis=1)))


def poly_area(p):
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


# ---------- truth: plane slices of the mesh ----------
def mesh_slice(V, F, z):
    """Closed loops where the plane at height z cuts the surface; returns list of (N,2) arrays."""
    d = V[:, 2] - z
    d[np.abs(d) < 1e-9] = 1e-9
    s = np.sign(d)[F]
    cross = ~((s[:, 0] == s[:, 1]) & (s[:, 1] == s[:, 2]))
    tris = F[cross]
    pts, key_id, links = [], {}, []
    for t in tris:
        ends = []
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if np.sign(d[a]) != np.sign(d[b]):
                k = (min(a, b), max(a, b))
                if k not in key_id:
                    w = d[a] / (d[a] - d[b])
                    key_id[k] = len(pts)
                    pts.append(V[a, :2] + w * (V[b, :2] - V[a, :2]))
                ends.append(key_id[k])
        if len(ends) == 2:
            links.append(ends)
    if not pts:
        return []
    pts = np.array(pts)
    parent = list(range(len(pts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    adj = [[] for _ in pts]
    for a, b in links:
        parent[find(a)] = find(b)
        adj[a].append(b); adj[b].append(a)
    groups = {}
    for i in range(len(pts)):
        groups.setdefault(find(i), []).append(i)
    loops = []
    for g in groups.values():
        # walk the loop in order so its area is meaningful
        start, prev, cur, order = g[0], -1, g[0], []
        while True:
            order.append(cur)
            nxt = [n for n in adj[cur] if n != prev]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            if len(order) > len(g):
                break
        loops.append(pts[order])
    return loops


def truth_profile(V, F, zs):
    prof = []
    for z in zs:
        loops = mesh_slice(V, F, z)
        areas = [poly_area(l) for l in loops]
        big = [l for l, a in zip(loops, areas) if a > BIG]
        torso = loops[int(np.argmax(areas))] if loops else np.zeros((0, 2))
        gap = 1.0
        if len(big) == 2:  # two legs: horizontal gap between them (negative if the mesh's thighs pass through each other)
            a, b = sorted(big, key=lambda l: l[:, 0].mean())
            gap = float(b[:, 0].min() - a[:, 0].max())
        prof.append((len(big), hull_perimeter(torso), float(np.ptp(torso[:, 0])) if len(torso) else 0.0, gap))
    return prof


# ---------- estimate: visual hull, one horizontal slice at a time ----------
class Carver:
    def __init__(self, run):
        cam = json.load(open(os.path.join(run, "camera.json")))
        self.K = np.array(cam["K"]); self.w2c = np.array(cam["w2c"])
        self.angles = cam["angles"]
        self.masks = [cv2.imread(os.path.join(run, "frames", f"{i:03d}.png"), cv2.IMREAD_GRAYSCALE) > 127
                      for i in range(len(self.angles))]
        g = np.arange(-0.45, 0.45 + 1e-9, GRID)
        self.n = len(g)
        X, Y = np.meshgrid(g, g, indexing="ij")
        self.xy = np.stack([X.ravel(), Y.ravel()], 1)

    def slice(self, z):
        keep = np.ones(len(self.xy), bool)
        idx = np.arange(len(self.xy))
        for th, m in zip(self.angles, self.masks):
            p = self.xy[idx]
            c, s = np.cos(th), np.sin(th)
            wx, wy = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
            P = self.w2c @ np.stack([wx, wy, np.full(len(p), z), np.ones(len(p))])
            u = self.K[0, 0] * P[0] / P[2] + self.K[0, 2]
            v = self.K[1, 1] * P[1] / P[2] + self.K[1, 2]
            ui, vi = np.round(u).astype(int), np.round(v).astype(int)
            ok = (ui >= 0) & (ui < m.shape[1]) & (vi >= 0) & (vi < m.shape[0])
            inside = np.zeros(len(p), bool)
            inside[ok] = m[vi[ok], ui[ok]]
            keep[idx[~inside]] = False
            idx = idx[inside]
            if len(idx) == 0:
                break
        return keep.reshape(self.n, self.n)

    def profile(self, zs):
        prof = []
        for z in zs:
            occ = self.slice(z)
            lab, k = ndimage.label(occ, structure=np.ones((3, 3)))
            if k == 0:
                prof.append((0, 0.0, 0.0, 1.0)); continue
            sizes = ndimage.sum(occ, lab, range(1, k + 1)) * GRID * GRID
            big = int(np.sum(sizes > BIG))
            ii, jj = np.nonzero(lab == 1 + int(np.argmax(sizes)))
            pts = np.stack([ii, jj], 1) * GRID
            # occupied cells are squares: grow the hull by half a cell on every side
            pts = np.concatenate([pts + [dx, dy] for dx in (-GRID / 2, GRID / 2) for dy in (-GRID / 2, GRID / 2)])
            prof.append((big, hull_perimeter(pts), float(np.ptp(pts[:, 0])), 1.0))
        return prof

    def height(self):
        lo, hi = 1.0, 2.3
        for _ in range(20):
            mid = (lo + hi) / 2
            if self.slice(mid).any():
                lo = mid
            else:
                hi = mid
        return lo


# ---------- shared definitions ----------
def standard(zs, prof, H):
    zs = np.asarray(zs)
    n_big = np.array([p[0] for p in prof]); g = np.array([p[1] for p in prof])
    # crotch: first height (going up from mid-thigh) where the thighs touch or have merged into one body section
    gap = np.array([p[3] for p in prof])
    above = np.nonzero((zs > 0.35 * H) & ((n_big == 1) | (gap <= 0)))[0]
    crotch = float(zs[above[0]])
    pick = lambda lo, hi, fn: float(fn(g[(zs >= lo) & (zs <= hi)]))
    return {
        "height": H,
        "crotch_height": crotch,
        "hip": pick(crotch, crotch + 0.12 * H, np.max),
        "waist": pick(0.55 * H, 0.68 * H, np.min),
        "bust": pick(0.66 * H, max(armpit(zs, prof, H) - 0.01 * H, 0.67 * H), np.max),
    }


def armpit(zs, prof, H):
    """Lowest height above 0.66H where the arms join the torso section. A tape measure for the bust stays below it.
    Arms hanging down: separate loops merge into one. Arms held out: the section suddenly widens (>10% within 1 cm)."""
    zs = np.asarray(zs); n = np.array([p[0] for p in prof]); w = np.array([p[2] for p in prof])
    for i in range(1, len(zs)):
        if zs[i] <= 0.66 * H:
            continue
        below = np.interp(zs[i] - 0.01 * H, zs, w)
        if n[i] < n[i - 1] or w[i] > 1.10 * below:
            return float(zs[i])
    return 0.74 * H


def levels(zs, prof, H, crotch):
    """Heights at which hip, waist and bust were taken (same rules as standard)."""
    zs = np.asarray(zs); g = np.array([p[1] for p in prof])
    def at(lo, hi, fn):
        m = (zs >= lo) & (zs <= hi)
        return float(zs[m][fn(g[m])])
    return {"hip": at(crotch, crotch + 0.12 * H, np.argmax),
            "waist": at(0.55 * H, 0.68 * H, np.argmin),
            "bust": at(0.66 * H, max(armpit(zs, prof, H) - 0.01 * H, 0.67 * H), np.argmax)}


if __name__ == "__main__":
    run = sys.argv[1]
    S = np.load(os.path.join(run, "surface.npz"))
    V, F = S["V"], S["F"]
    Ht = float(V[:, 2].max() - V[:, 2].min())
    zs = np.arange(0.30 * Ht, 0.76 * Ht, STEP)
    truth = standard(zs, truth_profile(V, F, zs), Ht)
    carver = Carver(run)
    He = carver.height()
    est = standard(zs, carver.profile(zs), He)
    rows = []
    for k in truth:
        rows.append({"measure": k, "truth_cm": round(truth[k] * 100, 1), "est_cm": round(est[k] * 100, 1),
                     "err_cm": round((est[k] - truth[k]) * 100, 1)})
        print(f"{k:14s} truth {truth[k]*100:6.1f} cm   est {est[k]*100:6.1f} cm   err {(est[k]-truth[k])*100:+5.1f}")
    json.dump(rows, open(os.path.join(run, "result.json"), "w"), indent=1)


def landmark_girths(V, F, lab=None):
    """Girths at fixed body landmarks (model/landmarks.npz: a midline vertex per measure, chosen on the default
    MPFB body). Every fit shares the MPFB topology, so this needs no slicing rules: the level follows the body.
    With part labels, arm faces are dropped first, so the tape goes round the torso only even where arms touch it."""
    # MPFB mesh (13380 vertices) or Anny mesh (its own vertex order, landmarks mapped by anny_probe/landmarks_anny.py)
    lmf = "landmarks.npz" if len(V) == 13380 else "landmarks_anny.npz"
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", lmf))
    if lab is not None:
        F = F[~np.isin(lab[F], [2, 3]).any(1)]
    out = {"height": float(np.ptp(V[:, 2]))}
    for name, vid in zip(d["names"], d["ids"]):
        z = float(V[vid, 2])
        loops = mesh_slice(V, F, z)
        # torso: the cut pieces near the landmark (within 35 cm), arms/hands already removed
        pts = np.concatenate([l for l in loops if np.min(np.linalg.norm(l - V[vid, :2], axis=1)) < 0.35])
        out[str(name)] = hull_perimeter(pts)
    return out
