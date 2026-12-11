# Sample many random adult bodies from MPFB (same mesh topology), save their vertices.
# These become a body-shape space (PCA), like SMPL is built from scans.
# Run: blender -b -P sample_bodies.py -- <out.npz> <n> <seed> [female|male]
# With a gender: macro controls only (no local tweaks), which keeps every sample a plausible human
# (MakeHuman's macros were built from anthropometric data; random local tweaks made shapes no person has).
import bpy, sys, json
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
out, n, seed = argv[0], int(argv[1]), int(argv[2])
GENDER = argv[3] if len(argv) > 3 else None
rng = np.random.default_rng(seed)

from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
from bl_ext.user_default.mpfb.entities.objectproperties import HumanObjectProperties

TJ = json.load(open(TargetService.target_full_path("torso-scale-horiz-incr").split("targets")[0] + "targets/target.json"))
CONTROLS = []   # (incr names, decr names) for each body control; left/right moved together
for region in ("torso", "hip", "stomach", "buttocks", "breast", "legs", "arms", "neck"):
    for c in TJ[region]["categories"]:
        o = c["opposites"]
        if c["name"].startswith("nipple"):
            continue
        inc = [x for x in (o["positive-unsided"], o["positive-left"], o["positive-right"]) if x]
        dec = [x for x in (o["negative-unsided"], o["negative-left"], o["negative-right"]) if x]
        CONTROLS.append((c["name"], inc, dec))

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
human = HumanService.create_human(scale=0.1, feet_on_ground=False)

for _, inc, dec in CONTROLS:
    for t in inc + dec:
        TargetService.load_target(human, TargetService.target_full_path(t), weight=0.0, name=t)

MACROS = ("gender", "age", "muscle", "weight", "height", "proportions", "cupsize", "firmness")


def body_vertices():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = human.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    return co.reshape(-1, 3)


def set_body(macro, local):
    for k, v in macro.items():
        HumanObjectProperties.set_value(k, float(v), entity_reference=human)
    TargetService.reapply_macro_details(human, remove_zero_weight_targets=False)
    keys = human.data.shape_keys.key_blocks
    for (name, inc, dec), v in zip(CONTROLS, local):
        for t in inc:
            keys[t].value = max(v, 0.0)
        for t in dec:
            keys[t].value = max(-v, 0.0)


# topology of the masked body (vertex count is fixed by the mask group)
dg = bpy.context.evaluated_depsgraph_get()
me = human.evaluated_get(dg).to_mesh()
me.calc_loop_triangles()
F = np.array([t.vertices[:] for t in me.loop_triangles], np.int32)
human.evaluated_get(dg).to_mesh_clear()

Vs, P = [], []
for i in range(n):
    macro = {"gender": rng.uniform(0, 1), "age": 0.5, "muscle": rng.uniform(0.2, 0.8), "weight": rng.uniform(0.15, 0.95),
             "height": rng.uniform(0.2, 0.75), "proportions": rng.uniform(0.2, 0.8),
             "cupsize": rng.uniform(0.1, 0.9), "firmness": rng.uniform(0.2, 0.8)}
    local = rng.normal(0, 0.3, len(CONTROLS)).clip(-0.8, 0.8)
    if GENDER:
        macro["gender"] = rng.uniform(0.0, 0.1) if GENDER == "female" else rng.uniform(0.9, 1.0)
        macro["age"] = rng.uniform(0.4, 0.8)           # about 20 to 55 years
        if GENDER == "male":
            macro["cupsize"], macro["firmness"] = 0.5, 0.5
        local = np.zeros(len(CONTROLS))
    set_body(macro, local)
    Vs.append(body_vertices())
    P.append([macro[k] for k in MACROS] + list(local))
    if i % 20 == 0:
        print("sample", i, flush=True)

np.savez_compressed(out, V=np.stack(Vs), F=F, P=np.array(P, np.float32),
                    names=np.array(list(MACROS) + [c[0] for c in CONTROLS]))
print("DONE", len(Vs), Vs[0].shape)
