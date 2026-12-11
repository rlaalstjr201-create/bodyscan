# Vertex displacement of MPFB's measurement targets (bust, waist, hips, thigh circumference, ...) on the average
# body of one gender. Used as local detail on top of the macro body: each one is a smooth, whole-body-consistent
# change that MakeHuman made to stay human, unlike the PCA directions of randomly mixed local targets.
# Run: blender -b -P measure_targets.py -- <out.npz> female|male
import bpy, sys
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
out, GENDER = argv[0], argv[1]

from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
from bl_ext.user_default.mpfb.entities.objectproperties import HumanObjectProperties

# (control, which garment's fit decides whether the video shows it)
CONTROLS = [("measure-bust-circ", "torso"), ("measure-underbust-circ", "torso"), ("measure-waist-circ", "torso"),
            ("measure-frontchest-dist", "torso"), ("measure-shoulder-dist", "torso"), ("torso-scale-depth", "torso"),
            ("stomach-pregnant", "torso"), ("measure-hips-circ", "legs"), ("buttocks-volume", "legs"),
            ("measure-thigh-circ", "legs"), ("measure-calf-circ", "legs"), ("measure-upperarm-circ", "arms"),
            ("measure-neck-circ", "always")]

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
human = HumanService.create_human(scale=0.1, feet_on_ground=False)
for c, _ in CONTROLS:
    for s in ("incr", "decr"):
        TargetService.load_target(human, TargetService.target_full_path(f"{c}-{s}"), weight=0.0, name=f"{c}-{s}")

macro = {"gender": 0.05 if GENDER == "female" else 0.95, "age": 0.6, "muscle": 0.5, "weight": 0.5, "height": 0.5,
         "proportions": 0.5, "cupsize": 0.5, "firmness": 0.5}
for k, v in macro.items():
    HumanObjectProperties.set_value(k, float(v), entity_reference=human)
TargetService.reapply_macro_details(human, remove_zero_weight_targets=False)
keys = human.data.shape_keys.key_blocks


def verts():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = human.evaluated_get(dg); me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    return co.reshape(-1, 3).astype(np.float64)


V0 = verts()
D = []
for c, _ in CONTROLS:
    keys[f"{c}-incr"].value = 1.0; Vp = verts(); keys[f"{c}-incr"].value = 0.0
    keys[f"{c}-decr"].value = 1.0; Vm = verts(); keys[f"{c}-decr"].value = 0.0
    D.append((Vp - Vm) / 2)                       # per unit of the slider, averaged over both directions
    print(c, f"max move {np.abs(D[-1]).max()*1000:.1f} mm", flush=True)
np.savez_compressed(out, D=np.array(D), V0=V0, names=np.array([c for c, _ in CONTROLS]),
                    region=np.array([r for _, r in CONTROLS]))
print("DONE", np.array(D).shape)
