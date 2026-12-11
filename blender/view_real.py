# Real subject: researchers' reconstruction (left), our fit from the video (middle), both overlapped (right).
# In the overlap, whichever surface is outside shows: orange = theirs bigger, blue = ours bigger.
# Run: blender -b -P view_real.py -- <run_dir>
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector

run = sys.argv[sys.argv.index("--") + 1]
R = np.load(os.path.join(run, "reference.npz")); O = np.load(os.path.join(run, "fitted.npz"))
res = json.load(open(os.path.join(run, "real_result.json")))
GAP = 1.9
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
scene = bpy.context.scene


def centred(V):
    V = np.array(V, float).copy(); H = np.ptp(V[:, 2])
    band = (V[:, 2] > 0.5 * H) & (V[:, 2] < 0.65 * H)  # torso band
    band &= np.abs(V[:, 0] - np.median(V[band, 0])) < 0.12  # drop hanging arms and hands
    lo, hi = V[band].min(0), V[band].max(0)
    V[:, :2] -= (lo[:2] + hi[:2]) / 2
    return V


def add(name, V, F, dx, color):
    V = V.copy(); V[:, 0] += dx
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], np.asarray(F).tolist())
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); ob.color = color
    scene.collection.objects.link(ob)


ORANGE, BLUE = (0.86, 0.6, 0.45, 1), (0.5, 0.66, 0.85, 1)
Vr, Vo = centred(R["V"]), centred(O["V"])
add("researchers", Vr, R["F"], -GAP, ORANGE)
add("ours", Vo, O["F"], 0.0, BLUE)
add("overlap_researchers", Vr, R["F"], GAP, ORANGE)
add("overlap_ours", Vo, O["F"], GAP, BLUE)

font = bpy.data.fonts.load("C:/Windows/Fonts/malgunbd.ttf")


def label(text, x, z, size=0.07):
    cu = bpy.data.curves.new("t", 'FONT'); cu.body, cu.font, cu.size = text, font, size
    cu.align_x = 'CENTER'
    ob = bpy.data.objects.new("label", cu); ob.location = (x, -0.9, z); ob.rotation_euler = (math.pi / 2, 0, 0)
    ob.color = (0.92, 0.92, 0.92, 1); scene.collection.objects.link(ob)


top = 1.9
label("연구진 복원 (3D 스캔급)", -GAP, top)
label("우리 결과 (영상에서)", 0, top)
label("겹쳐 보기", GAP, top)
label("주황이 보이면 연구진이 더 큼 · 파랑이면 우리가 더 큼", GAP, -0.12, 0.045)
names = {"height": "키", "hip": "엉덩이", "waist": "허리", "bust": "가슴", "crotch_height": "다리 안쪽 높이"}
lines = [f"{names[r['measure']]}  연구진 {r['ref_cm']}  ·  우리 {r['ours_cm']} cm  ({r['ours_cm']-r['ref_cm']:+.1f})" for r in res]
label("\n".join(lines), 0, -0.2, 0.055)

scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light, sh.color_type = 'STUDIO', 'OBJECT'
scene.world = scene.world or bpy.data.worlds.new("W")
scene.world.color = (0.05, 0.055, 0.065)
scene.view_settings.view_transform = 'Standard'
scene.render.image_settings.color_mode = 'RGB'
scene.render.resolution_x, scene.render.resolution_y = 2000, 1300


def shoot(name, loc, target, ortho):
    cd = bpy.data.cameras.new(name); cd.type, cd.ortho_scale = 'ORTHO', ortho
    cam = bpy.data.objects.new(name, cd); scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
    scene.render.filepath = os.path.join(run, f"real_{name}.png")
    bpy.ops.render.render(write_still=True)


shoot("front", (0, -8, 0.75), (0, 0, 0.75), 6.0)
# side view: turn every body 90 degrees in place
for ob in scene.objects:
    if ob.type == 'MESH':
        x0 = {"researchers": -GAP, "ours": 0.0}.get(ob.name, GAP)
        me = ob.data; V = np.array([v.co[:] for v in me.vertices]); V[:, 0] -= x0
        V = V @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float); V[:, 0] += x0
        me.vertices.foreach_set("co", V.ravel())
shoot("side", (0, -8, 0.75), (0, 0, 0.75), 6.0)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.abspath(run), "real_view.blend"))
print("DONE")
