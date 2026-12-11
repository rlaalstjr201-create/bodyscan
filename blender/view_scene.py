# Side-by-side scene: the true body (left) and the shape carved from silhouettes (right),
# with tape lines at hip / waist / bust. Renders two stills and saves view.blend.
# Run: blender -b <run>/human.blend -P view_scene.py -- <run_dir>
import bpy, sys, os, json, math
from mathutils import Vector

run = sys.argv[sys.argv.index("--") + 1]
rings = json.load(open(os.path.join(run, "rings.json")))
GAP = 1.05
NAMES = {"bust": "가슴", "waist": "허리", "hip": "엉덩이"}

scene = bpy.context.scene
body = next(o for o in scene.objects if o.type == 'MESH')
body.rotation_euler = (0, 0, 0)
body.color = (0.86, 0.68, 0.58, 1)
for o in list(scene.objects):
    if o.type == 'CAMERA':
        bpy.data.objects.remove(o)

bpy.ops.wm.obj_import(filepath=os.path.join(run, "carved.obj"), forward_axis='Y', up_axis='Z')
carved = bpy.context.selected_objects[0]
carved.name = "carved_from_video"
carved.location.x = GAP
carved.color = (0.55, 0.68, 0.82, 1)
bpy.ops.object.shade_smooth()

font = bpy.data.fonts.load("C:/Windows/Fonts/malgunbd.ttf")


def ring(name, pts, z, dx, color):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 0.004
    sp = cu.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for p, (x, y) in zip(sp.points, pts):
        p.co = (x + dx, y, z, 1)
    sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu)
    ob.color = color
    scene.collection.objects.link(ob)


def label(text, x, z, color, size=0.045):
    cu = bpy.data.curves.new("t", 'FONT')
    cu.body, cu.font, cu.size = text, font, size
    ob = bpy.data.objects.new("label", cu)
    ob.location = (x, -0.3, z)
    ob.rotation_euler = (math.pi / 2, 0, 0)
    ob.color = color
    scene.collection.objects.link(ob)


RED, CYAN, WHITE = (0.95, 0.2, 0.2, 1), (0.1, 0.85, 0.95, 1), (0.92, 0.92, 0.92, 1)
for k, r in rings.items():
    ring("truth_" + k, r["truth"], r["truth_z"], 0.0, RED)
    ring("est_" + k, r["est"], r["est_z"], GAP, CYAN)
    err = r["est_cm"] - r["truth_cm"]
    label(f"{NAMES[k]}  정답 {r['truth_cm']}  ·  영상 {r['est_cm']} cm  ({err:+.1f})", 1.6, r["est_z"] - 0.015, WHITE)
label("정답 몸 (3D 원본)", -0.33, 1.78, RED, 0.06)
label("영상 실루엣으로 깎은 몸", GAP - 0.42, 1.78, CYAN, 0.06)

scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light, sh.color_type = 'STUDIO', 'OBJECT'
sh.show_cavity = True
scene.world = scene.world or bpy.data.worlds.new("W")
scene.world.color = (0.05, 0.055, 0.065)
scene.render.image_settings.color_mode = 'RGB'
scene.view_settings.view_transform = 'Standard'
scene.render.resolution_x, scene.render.resolution_y = 1800, 1100
scene.render.film_transparent = False


def shoot(name, loc, target, ortho=None):
    cd = bpy.data.cameras.new(name)
    if ortho:
        cd.type, cd.ortho_scale = 'ORTHO', ortho
    else:
        cd.lens = 50
    cam = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam
    scene.render.filepath = os.path.join(run, f"view_{name}.png")
    bpy.ops.render.render(write_still=True)


shoot("front", (1.15, -5, 0.95), (1.15, 0, 0.95), ortho=3.6)
shoot("angle", (-2.4, -3.6, 1.6), (0.75, 0, 0.9))
scene.camera = scene.objects["front"]
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(run, "view.blend"))
