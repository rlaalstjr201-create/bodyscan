# Same person in two outfits: body from the sport video (orange) next to the body from the casual video (blue).
# Run: blender -b -P view_pairs.py -- <out_dir> "<runA>|<runB>" <label> ...
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
out, pairs = args[0], list(zip(args[1::2], args[2::2]))
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
scene = bpy.context.scene
font = bpy.data.fonts.load("C:/Windows/Fonts/malgunbd.ttf")
names = {"height": "키", "hip": "엉덩이", "waist": "허리", "bust": "가슴", "crotch_height": "다리 안쪽"}


def centred(V):
    V = np.array(V, float).copy(); H = np.ptp(V[:, 2])
    band = (V[:, 2] > 0.5 * H) & (V[:, 2] < 0.65 * H)
    band &= np.abs(V[:, 0] - np.median(V[band, 0])) < 0.12
    lo, hi = V[band].min(0), V[band].max(0)
    V[:, :2] -= (lo[:2] + hi[:2]) / 2
    return V


def add(name, V, F, dx, color):
    V = V.copy(); V[:, 0] += dx
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], np.asarray(F).tolist())
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); ob.color = color; ob["x0"] = dx
    scene.collection.objects.link(ob)


def label(text, x, z, size):
    cu = bpy.data.curves.new("t", 'FONT'); cu.body, cu.font, cu.size = text, font, size
    cu.align_x = 'CENTER'
    ob = bpy.data.objects.new("label", cu); ob.location = (x, -1.2, z); ob.rotation_euler = (math.pi / 2, 0, 0)
    ob.color = (0.92, 0.92, 0.92, 1); scene.collection.objects.link(ob)


STEP = 2.6
for i, (run, lab) in enumerate(pairs):
    x = (i - (len(pairs) - 1) / 2) * STEP
    A_, B_ = run.split("|"); R = np.load(os.path.join(A_, "fitted.npz")); O = np.load(os.path.join(B_, "fitted.npz"))
    add(f"ref{i}", centred(R["V"]), R["F"], x - 0.55, (0.86, 0.6, 0.45, 1))
    add(f"ours{i}", centred(O["V"]), O["F"], x + 0.55, (0.5, 0.66, 0.85, 1))
    G = json.load(open(os.path.join(out, "pairs_girths.json"))); ga, gb = G[A_], G[B_]   # from measure.landmark_girths
    label(lab, x, 2.05, 0.09)
    lines = [f"{names[k]}  {ga[k]*100:.1f} → {gb[k]*100:.1f}  ({(gb[k]-ga[k])*100:+.1f})" for k in ("hip", "waist", "bust")]
    label("\n".join(lines), x, -0.18, 0.06)
label("주황 = 운동복 영상에서   ·   파랑 = 평상복 영상에서   ·   같은 사람, 새 방식   ·   cm", 0, 2.35, 0.08)

scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light, sh.color_type = 'STUDIO', 'OBJECT'
scene.world = scene.world or bpy.data.worlds.new("W")
scene.world.color = (0.05, 0.055, 0.065)
scene.view_settings.view_transform = 'Standard'
scene.render.image_settings.color_mode = 'RGB'
scene.render.resolution_x, scene.render.resolution_y = 2400, 1250


def shoot(name):
    cd = bpy.data.cameras.new(name); cd.type, cd.ortho_scale = 'ORTHO', STEP * len(pairs) + 0.4
    cam = bpy.data.objects.new(name, cd); scene.collection.objects.link(cam)
    cam.location = (0, -10, 0.95)
    cam.rotation_euler = (Vector((0, 0, 0.95)) - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
    scene.render.filepath = os.path.join(out, f"pairs_{name}.png")
    bpy.ops.render.render(write_still=True)


shoot("front")
for ob in scene.objects:
    if ob.type == 'MESH':
        x0 = ob["x0"]; me = ob.data; V = np.array([v.co[:] for v in me.vertices]); V[:, 0] -= x0
        V = V @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float); V[:, 0] += x0
        me.vertices.foreach_set("co", V.ravel())
shoot("side")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "pairs_view.blend"))
print("DONE")
