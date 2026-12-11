"""Bring an Anny body's feet closer together (stance), keeping its shape, as the shop's model stands.
Usage: python drape/pose_legs.py <run_dir> <out_run_dir> <ankle_gap_cm> [toe_out_deg]
  ankle_gap_cm: wanted distance between the two ankle centres (the default Anny stance is ~34 cm; a model standing
  with her shoes almost touching, ~13-16 cm). Each upper leg turns about its forward axis; solved by bisection.
  toe_out_deg: each foot turned out by this much (heel to toe, from straight ahead; the OHESHIO studio model ~9).
  Each upper leg also turns about the axis that swings the foot most with the ankle staying put.
Writes <out_run_dir>/fitted.npz (V, F, lab) and copies fit_params2.json, so pose_body.py can lower the arms after.
"""
import sys, os, json, shutil
import numpy as np, torch, roma, anny

run, out, gap = sys.argv[1], sys.argv[2], float(sys.argv[3]) / 100
TOE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
d = np.load(os.path.join(run, "fitted.npz")); fp = json.load(open(os.path.join(run, "fit_params2.json")))
model = anny.Anny(local_changes="default", phenotypes="all").to(dtype=torch.float32)
bones = list(model.bone_labels); phl = list(model.phenotype_labels); lcl = list(model.local_change_labels)
ph = torch.zeros(len(phl))
for k, v in fp["phenotypes"].items():
    ph[phl.index(k)] = v
lc = torch.zeros(len(lcl))
for k, v in fp.get("local_changes", {}).items():
    lc[lcl.index(k)] = v


def run_pose(rot):
    pose = torch.eye(4).repeat(1, len(bones), 1, 1)
    for b, rv in rot.items():
        rv = torch.tensor(np.asarray(rv), dtype=torch.float32)
        pose[0, bones.index(b), :3, :3] = rv if rv.shape == (3, 3) else roma.rotvec_to_rotmat(rv[None])[0]
    with torch.no_grad():
        o = model(pose_parameters=pose, phenotype_kwargs=ph[None], local_changes_kwargs=lc[None])
    return o["rest_vertices"][0].numpy().astype(float), o["vertices"][0].numpy().astype(float)


lab = d["lab"]
R0, _ = run_pose({})
ank = lambda V, s: V[(np.abs(V[:, 2] - (V[:, 2].min() + 0.08)) < 0.01) & (np.sign(V[:, 0] - V[lab == 0, 0].mean()) == s)].mean(0)


def posed(a):
    rot = {}
    for b, s in (("upperleg01.L", 1), ("upperleg01.R", -1)):
        rot[b] = [0.0, 0.0, 0.0]; rot[b][AX] = s * SG * a
    return run_pose(rot)[1]


# probe: which local axis and sign brings the left ankle inwards (towards x = 0)
best = None
for AX in range(3):
    for SG in (1, -1):
        V_ = posed(np.radians(5)); dx = ank(V_, 1)[0] - ank(R0, 1)[0]; dz = abs(ank(V_, 1)[2] - ank(R0, 1)[2])
        if dx < 0 and (best is None or dx < best[2]):
            best = (AX, SG, dx)
AX, SG, _ = best
lo, hi = 0.0, np.radians(20)
for _ in range(25):
    a = (lo + hi) / 2; V_ = posed(a)
    if ank(V_, 1)[0] - ank(V_, -1)[0] > gap:
        lo = a
    else:
        hi = a
def foot_angle(V, s):
    """heel-to-toe direction of foot s (+1 = +x side) in degrees from -y, positive = toes outward (away from x = 0)."""
    P = V[(V[:, 2] < V[:, 2].min() + 0.04) & (np.sign(V[:, 0] - V[lab == 0, 0].mean()) == s)][:, :2]
    c = P.mean(0); ax = np.linalg.svd(P - c)[2][0]; t = (P - c) @ ax
    A = ank(V, s)[:2]; e1, e2 = c + ax * t.max(), c + ax * t.min()
    d = e1 - A if np.linalg.norm(e1 - A) > np.linalg.norm(e2 - A) else e2 - A
    return s * np.degrees(np.arctan2(d[0], -d[1]))


def rotm(ax, ang):
    v = np.zeros(3); v[ax] = ang
    return roma.rotvec_to_rotmat(torch.tensor(v, dtype=torch.float32)[None])[0].numpy()


def posed2(a, b):
    rot = {}
    for bn, s in (("upperleg01.L", 1), ("upperleg01.R", -1)):
        rot[bn] = rotm(AX, s * SG * a) @ rotm(TAX, s * TSG * b)
    return run_pose(rot)[1]


if TOE:
    # probe: the axis that swings the left foot outward most per degree while the ankle moves least
    V0 = posed(a); f0 = foot_angle(V0, 1); best = None
    for TAX in range(3):
        if TAX == AX:
            continue
        for TSG in (1, -1):
            V_ = posed2(a, np.radians(5)); df = foot_angle(V_, 1) - f0; mv = np.linalg.norm(ank(V_, 1) - ank(V0, 1)) * 100
            if df > 0 and (best is None or df / (1 + mv) > best[2]):
                best = (TAX, TSG, df / (1 + mv))
    TAX, TSG, _ = best
    lo, hi = -np.radians(10), np.radians(40)
    for _ in range(25):
        b_ = (lo + hi) / 2
        if foot_angle(posed2(a, b_), 1) < TOE:
            lo = b_
        else:
            hi = b_
    Vp = posed2(a, b_)
    print(f"legs turned {np.degrees(b_):.1f} deg about axis {TAX}: feet out {foot_angle(Vp, 1):.1f} / {foot_angle(Vp, -1):.1f} deg")
else:
    Vp = posed(a)
# same placement as the fitted body (torso centred, soles on the floor); the rest of the body is the fitted one
sh = np.r_[R0[lab == 0, :2].mean(0), R0[:, 2].min()]; R0s = R0 - sh
Vp = Vp - np.r_[Vp[lab == 0, :2].mean(0), Vp[:, 2].min()]
V = d["V"] + (Vp - R0s)
print(f"legs turned {np.degrees(a):.1f} deg about axis {AX} sign {SG}: ankle gap {(ank(V, 1)[0] - ank(V, -1)[0]) * 100:.1f} cm")
os.makedirs(out, exist_ok=True)
np.savez(os.path.join(out, "fitted.npz"), V=V, F=d["F"], lab=lab)
shutil.copy(os.path.join(run, "fit_params2.json"), out)
if os.path.exists(os.path.join(run, "proxy.json")):
    shutil.copy(os.path.join(run, "proxy.json"), out)
