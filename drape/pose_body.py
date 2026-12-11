"""Re-pose a fitted Anny body (arms lowered), keeping its shape: same phenotypes, same surface detail.
Usage: python drape/pose_body.py <run_dir> <out_run_dir> <arm_down_deg>
Writes <out_run_dir>/fitted.npz (V, F, lab) -- usable wherever a run dir is expected (garment drapes).
"""
import sys, os, json, shutil
import numpy as np, torch, roma, anny

run, out, deg = sys.argv[1], sys.argv[2], float(sys.argv[3])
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
    return o["rest_vertices"][0].numpy().astype(float), o["vertices"][0].numpy().astype(float)


L = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "landmarks_fit.npz"))
wl = int(L["ids"][list(L["names"]).index("wrist_L")])
if deg == 0:      # probe: which local axis lowers the left arm
    for ax in range(3):
        for sgn in (1, -1):
            rv = [0, 0, 0]; rv[ax] = sgn * np.radians(30)
            R0, Vp = run_pose({"upperarm01.L": rv})
            print(ax, sgn, "wrist from", R0[wl].round(3), "to", Vp[wl].round(3))
    sys.exit()
AX = json.loads(os.environ["ARM_AXES"])    # {"upperarm01.L": [axis, sign], "upperarm01.R": [axis, sign]}
rot = {}
for b, (ax, sgn) in AX.items():
    rv = [0.0, 0.0, 0.0]; rv[ax] = sgn * np.radians(deg); rot[b] = rv
R0, Vp = run_pose(rot)
shift = d["V"].mean(0) * 0
# same placement as the fitted body: torso centred in x, y; soles on the floor
lab = d["lab"]
sh = np.r_[R0[lab == 0, :2].mean(0), R0[:, 2].min()]
Vp = Vp - sh; R0 = R0 - sh
# surface detail: the fitted body minus the plain model, carried along the posed normals' direction by skinning
# (displacement vector rotated with its nearest bone is overkill; detail is ~0 on the arms)
disp = d["V"] - R0
F = d["F"]
print("detail max on arms (cm)", np.abs(disp[np.isin(lab, [2, 3])]).max() * 100, "elsewhere", np.abs(disp).max() * 100)
arms = np.isin(lab, [2, 3])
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
