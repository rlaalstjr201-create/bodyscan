"""Re-pose a fitted Anny body (arms lowered), keeping its shape: same phenotypes, same surface detail.
Usage: python drape/pose_body.py <run_dir> <out_run_dir> <arm_down_deg>
Writes <out_run_dir>/fitted.npz (V, F, lab) -- usable wherever a run dir is expected (garment drapes).
ELBOW=<deg>: the elbows bent by that much. Without it they keep the model's own 42 deg: the forearms reach forward, and a
sleeve longer than the arm is heaped on the cuff with nothing to pull it down (the knit, 2026-12-15).
arm_down_deg "probe" prints which local axis lowers the left arm.
"""
import sys, os, json, shutil
import numpy as np, torch, roma, anny

run, out, deg = sys.argv[1], sys.argv[2], sys.argv[3]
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
        pose[0, bones.index(b), :3, :3] = roma.rotvec_to_rotmat(torch.tensor(rv, dtype=torch.float32)[None])[0]
    with torch.no_grad():
        o = model(pose_parameters=pose, phenotype_kwargs=ph[None], local_changes_kwargs=lc[None])
    run_pose.bones = o["bone_poses"][0].numpy().astype(float)
    return o["rest_vertices"][0].numpy().astype(float), o["vertices"][0].numpy().astype(float)


def bend(s):
    """how far the elbow of side s is bent in the pose last run, in deg"""
    a, e, w = (run_pose.bones[bones.index(f"{n}.{s}")][:3, 3] for n in ("upperarm01", "lowerarm01", "wrist")); u, f = e - a, w - e
    return float(np.degrees(np.arccos(u @ f / np.linalg.norm(u) / np.linalg.norm(f))))


def straighten(rot, s, want):
    """the turn of the forearm (a rotation vector in the model's own frame) that bends the elbow of side s by `want` deg: along the
    steepest way there, so that the arm opens in its own plane and does not twist"""
    k = "lowerarm01." + s; at = lambda v: (run_pose({**rot, k: list(v)}), bend(s))[1]; h = np.radians(5)
    g = np.array([at(h * x) - at(-h * x) for x in np.eye(3)]); g /= -np.linalg.norm(g); turns = np.radians(np.arange(0, 80, 2)); lo, hi = np.radians(-60), turns[int(np.argmin([at(t * g) for t in turns]))]      # past straight the elbow bends again
    for _ in range(20):
        m = (lo + hi) / 2; lo, hi = (m, hi) if at(m * g) > want else (lo, m)
    return list(m * g)


L = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "landmarks_fit.npz"))
wl = int(L["ids"][list(L["names"]).index("wrist_L")])
if deg == "probe":
    for ax in range(3):
        for sgn in (1, -1):
            rv = [0, 0, 0]; rv[ax] = sgn * np.radians(30)
            R0, Vp = run_pose({"upperarm01.L": rv})
            print(ax, sgn, "wrist from", R0[wl].round(3), "to", Vp[wl].round(3))
    sys.exit()
deg = float(deg); AX = json.loads(os.environ["ARM_AXES"])    # {"upperarm01.L": [axis, sign], "upperarm01.R": [axis, sign]}
rot = {}
for b, (ax, sgn) in AX.items():
    rv = [0.0, 0.0, 0.0]; rv[ax] = sgn * np.radians(deg); rot[b] = rv
as_is = run_pose({})[1]; R0, Vp = run_pose(rot)
if "ELBOW" in os.environ:
    want = float(os.environ["ELBOW"])
    rot.update({"lowerarm01." + s: straighten(rot, s, want) for s in "LR"})
    R0, Vp = run_pose(rot); got = [bend(s) for s in "LR"]; print("elbows bent by", np.round(got, 1)); assert np.abs(np.array(got) - want).max() < 1, "the elbows did not take the angle asked for"
# same placement as the fitted body: torso centred in x, y; soles on the floor
lab = d["lab"]; arms = np.isin(lab, [2, 3]) & (d["V"][:, 2] > 0.3 * np.ptp(d["V"][:, 2]))      # some points of the toes carry an arm's label
at_home = lambda X: X - np.r_[X[lab == 0, :2].mean(0), X[:, 2].min()]; sh = np.r_[R0[lab == 0, :2].mean(0), R0[:, 2].min()]
Vp = Vp - sh
# the pose the fitted body is in, the model's rest or its pose without any turn (pose_legs.py leaves that one): the arms are moved from there.
# Moved from the other one the forearm came out 8 mm short (outside review, 2026-12-15)
R0 = min((at_home(R0), at_home(as_is)), key=lambda X: np.median(np.linalg.norm((X - d["V"])[arms], axis=1)))
# surface detail: the fitted body minus the plain model, carried along the posed normals' direction by skinning
# (displacement vector rotated with its nearest bone is overkill; detail is ~0 on the arms)
disp = d["V"] - R0
F = d["F"]
print("detail max on arms (cm)", np.abs(disp[arms]).max() * 100, "elsewhere", np.abs(disp).max() * 100)
# only the arms and the skin around the shoulders take the new pose; everything else stays exactly the fitted body
# (the posed output has its own origin and drifts the legs ~1.5 cm, which pokes them through draped trousers)
from scipy.spatial import cKDTree
dist = cKDTree(R0[arms]).query(R0)[0]
w = np.where(arms, 1.0, np.clip(1 - dist / 0.08, 0, 1))
far = w == 0
delta = Vp - R0; delta -= np.median(delta[far], axis=0)
V = d["V"] + w[:, None] * delta
print("moved: arms", np.linalg.norm(delta[arms], axis=1).max().round(3), "torso max", np.linalg.norm((w[:, None] * delta)[~arms], axis=1).max().round(3))
os.makedirs(out, exist_ok=True)
np.savez(os.path.join(out, "fitted.npz"), V=V, F=F, lab=lab)
shutil.copy(os.path.join(run, "fit_params2.json"), out)
print("wrist z", V[wl].round(3), "saved", out)
