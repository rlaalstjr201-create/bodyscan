# Render a turntable of a body given as vertices + triangles (npz with V, F; V may be a stack, pick index).
# Same phone camera as make_and_render.py. Also writes surface.npz (grounded) for ground truth.
# Run: blender -b -P render_turntable.py -- <bodies.npz> <index> <out_dir> <n_frames>
import bpy, sys, json, math, os
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, idx, out, n_frames = argv[0], int(argv[1]), argv[2], int(argv[3])
os.makedirs(os.path.join(out, "frames"), exist_ok=True)
d = np.load(src)
V = d["V"][idx].astype(np.float64) if d["V"].ndim == 3 else d["V"].astype(np.float64)
F = d["F"]
V[:, 2] -= V[:, 2].min()
np.savez(os.path.join(out, "surface.npz"), V=V, F=F)

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
me = bpy.data.meshes.new("body")
me.from_pydata(V.tolist(), [], F.tolist())
body = bpy.data.objects.new("body", me)
scene = bpy.context.scene
scene.collection.objects.link(body)

W, H = 720, 1280
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.resolution_percentage = 100
cd = bpy.data.cameras.new("Phone")
cd.lens, cd.sensor_width, cd.sensor_fit = 26.0, 36.0, 'AUTO'
cam = bpy.data.objects.new("Phone", cd)
scene.collection.objects.link(cam)
cam.location = (0.0, -3.0, 1.0)
cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
scene.camera = cam
bpy.context.view_layer.update()
f_px = cd.lens / cd.sensor_width * max(W, H)
K = [[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]]
w2c = np.linalg.inv(np.array(cam.matrix_world) @ np.diag([1.0, -1.0, -1.0, 1.0]))

scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light, sh.color_type, sh.single_color = 'FLAT', 'SINGLE', (1, 1, 1)
scene.world = scene.world or bpy.data.worlds.new("W")
scene.world.color = (0, 0, 0)
scene.view_settings.view_transform = 'Standard'
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'BW'

angles = []
for i in range(n_frames):
    th = 2 * math.pi * i / n_frames
    body.rotation_euler = (0.0, 0.0, th)
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(out, "frames", f"{i:03d}.png")
    bpy.ops.render.render(write_still=True)
    angles.append(th)
json.dump({"K": K, "w2c": w2c.tolist(), "W": W, "H": H, "angles": angles, "source": [src, idx]},
          open(os.path.join(out, "camera.json"), "w"), indent=1)
print("DONE")
