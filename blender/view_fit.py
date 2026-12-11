# Side by side: true body (left), body fitted from silhouettes (middle), fitted body coloured by error (right).
# Run: blender -b -P view_fit.py -- <run_dir>
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector

run = sys.argv[sys.argv.index("--") + 1]
T = np.load(os.path.join(run, "surface.npz")); Ff = np.load(os.path.join(run, "fitted.npz"))
err = np.load(os.path.join(run, "vertex_error_mm.npy"))
res = json.load(open(os.path.join(run, "fit_result.json")))
F = T["F"].tolist()
GAP = 1.1
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
scene = bpy.context.scene


def add(name, V, dx, color):
    V = np.array(V, float).copy(); V[:, 0] += dx
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F)
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); ob.color = color
    a = me.color_attributes.new("err", 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set("color", np.tile(np.array(color, np.float32), len(V)))
    scene.collection.objects.link(ob)
    return ob


add("truth", T["V"], 0.0, (0.86, 0.68, 0.58, 1))
add("fitted", Ff["V"], GAP, (0.55, 0.68, 0.82, 1))
heat = add("error_map", Ff["V"], 2 * GAP, (1, 1, 1, 1))
# error colours: 0 mm blue -> 10 mm yellow -> 20+ mm red
attr = heat.data.color_attributes["err"]
t = np.clip(err / 20.0, 0, 1)
cols = np.stack([np.clip(2 * t, 0, 1), np.clip(2 - 2 * t, 0, 1) * np.clip(2 * t + 0.3, 0, 1), np.clip(1 - 3 * t, 0, 1), np.ones_like(t)], 1)
attr.data.foreach_set("color", cols.ravel().astype(np.float32))

font = bpy.data.fonts.load("C:/Windows/Fonts/malgunbd.ttf")


def label(text, x, z, size=0.05, color=(0.92, 0.92, 0.92, 1)):
    cu = bpy.data.curves.new("t", 'FONT'); cu.body, cu.font, cu.size = text, font, size
    cu.align_x = 'CENTER'
    ob = bpy.data.objects.new("label", cu); ob.location = (x, -0.4, z); ob.rotation_euler = (math.pi / 2, 0, 0)
    ob.color = color; scene.collection.objects.link(ob)


cx = float(np.mean(T["V"][:, 0]))
top = float(T["V"][:, 2].max()) + 0.12
label("정답 몸", cx, top)
label("실루엣으로 맞춘 몸", cx + GAP, top)
label(f"오차 지도 (평균 {res['mean_mm']:.1f}mm)", cx + 2 * GAP, top)
label("파랑 0mm · 노랑 10mm · 빨강 20mm 이상", cx + 2 * GAP, -0.12, 0.035)
names = {"height": "키", "hip": "엉덩이", "waist": "허리", "bust": "가슴", "crotch_height": "다리 안쪽"}
lines = [f"{names[r['measure']]}  정답 {r['truth_cm']}  ·  맞춘 몸 {r['fit_cm']} cm  ({r['fit_cm']-r['truth_cm']:+.1f})" for r in res["measures"]]
label("\n".join(lines), cx + GAP, -0.28, 0.04)

scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light, sh.color_type = 'STUDIO', 'OBJECT'
scene.world = scene.world or bpy.data.worlds.new("W")
scene.world.color = (0.05, 0.055, 0.065)
scene.view_settings.view_transform = 'Standard'
scene.render.image_settings.color_mode = 'RGB'
scene.render.resolution_x, scene.render.resolution_y = 1800, 1250


def shoot(name, loc, target, ortho=None, vertex_colors=False):
    sh.color_type = 'VERTEX' if vertex_colors else 'OBJECT'
    cd = bpy.data.cameras.new(name)
    if ortho:
        cd.type, cd.ortho_scale = 'ORTHO', ortho
    else:
        cd.lens = 45
    cam = bpy.data.objects.new(name, cd); scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
    scene.render.filepath = os.path.join(run, f"fit_{name}.png")
    bpy.ops.render.render(write_still=True)


shoot("front", (cx + GAP, -6, 0.85), (cx + GAP, 0, 0.85), ortho=3.9, vertex_colors=True)
shoot("angle", (cx - 2.2, -4.2, 1.5), (cx + GAP, 0, 0.8), vertex_colors=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(run, "fit_view.blend"))
