# Build a virtual person with MPFB, save its exact surface (for ground-truth measurements),
# and render a turntable from a fixed phone-like camera: the person turns in place, the camera stays.
# Run: blender -b -P make_and_render.py -- <out_dir> <gender> <weight> <muscle> <height> <n_frames>
import bpy, sys, json, math, os
import numpy as np
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
out = argv[0]
gender, weight, muscle, height = (float(x) for x in argv[1:5])
n_frames = int(argv[5])
os.makedirs(os.path.join(out, "frames"), exist_ok=True)

from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

macro = TargetService.get_default_macro_info_dict()
macro.update(gender=gender, weight=weight, muscle=muscle, height=height)
human = HumanService.create_human(scale=0.1, macro_detail_dict=macro)

# Exact surface after the helper mask (body only), in metres, feet on z=0.
dg = bpy.context.evaluated_depsgraph_get()
ev = human.evaluated_get(dg)
mesh = ev.to_mesh()
mesh.calc_loop_triangles()
V = np.array([(human.matrix_world @ v.co)[:] for v in mesh.vertices], dtype=np.float64)
F = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int64)
ev.to_mesh_clear()
used = np.unique(F)
remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
V, F = V[used], remap[F]
np.savez(os.path.join(out, "surface.npz"), V=V, F=F)

# Camera: portrait phone, ~26 mm full-frame equivalent, 3 m away, at waist height, level.
W, H = 720, 1280
scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.resolution_percentage = 100
cam_data = bpy.data.cameras.new("Phone")
cam_data.lens, cam_data.sensor_width, cam_data.sensor_fit = 26.0, 36.0, 'AUTO'
cam = bpy.data.objects.new("Phone", cam_data)
scene.collection.objects.link(cam)
cam.location = (0.0, -3.0, 1.0)
cam.rotation_euler = (math.pi / 2, 0.0, 0.0)  # looks along +y, up = +z
scene.camera = cam
bpy.context.view_layer.update()

# Intrinsics (pixels) and world->camera (OpenCV convention: x right, y down, z forward).
f_px = cam_data.lens / cam_data.sensor_width * max(W, H)
K = [[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]]
c2w = np.array(cam.matrix_world)
flip = np.diag([1.0, -1.0, -1.0, 1.0])  # Blender camera (-z forward, +y up) -> OpenCV
w2c = np.linalg.inv(c2w @ flip)

# Silhouette render: flat white body on black.
scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light, sh.color_type, sh.single_color = 'FLAT', 'SINGLE', (1, 1, 1)
sh.show_object_outline = False
scene.world = scene.world or bpy.data.worlds.new("W")
scene.world.color = (0, 0, 0)
scene.display_settings.display_device = 'sRGB'
scene.view_settings.view_transform = 'Standard'
scene.render.film_transparent = False
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'BW'

angles = []
for i in range(n_frames):
    th = 2 * math.pi * i / n_frames
    human.rotation_euler = (0.0, 0.0, th)
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(out, "frames", f"{i:03d}.png")
    bpy.ops.render.render(write_still=True)
    angles.append(th)

json.dump({"K": K, "w2c": w2c.tolist(), "W": W, "H": H, "angles": angles,
           "macro": {k: macro[k] for k in ("gender", "weight", "muscle", "height")}},
          open(os.path.join(out, "camera.json"), "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "human.blend"))
print("DONE", len(V), "verts", len(F), "tris")
