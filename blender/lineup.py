# Render a lineup of sample bodies and PCA extremes from a body set. Run: blender -b -P lineup.py -- <bodies.npz> <out.png>
import bpy, sys
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]
d = np.load(a[0]); V = d["V"].astype(float); F = d["F"].tolist()
V[:, :, 2] -= V[:, :, 2].min(1, keepdims=True)
mean = V.mean(0); X = (V - mean).reshape(len(V), -1)
ev, U = np.linalg.eigh(X @ X.T); o = np.argsort(ev)[::-1]; S = np.sqrt(np.clip(ev[o], 0, None)); U = U[:, o]
Wt = (U[:, :3].T @ X) / S[:3, None]
std = S / np.sqrt(len(V) - 1)
bodies = [V[i] for i in range(6)] + [mean + s * 2 * std[c] * Wt[c].reshape(-1, 3) for c in range(3) for s in (-1, 1)]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
for i, B in enumerate(bodies):
    B = B.copy(); B[:, 0] += (i - len(bodies) / 2) * 0.75
    me = bpy.data.meshes.new("b"); me.from_pydata(B.tolist(), [], F)
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new("b", me); ob.color = (0.55, 0.68, 0.82, 1) if i < 6 else (0.86, 0.6, 0.45, 1); sc.collection.objects.link(ob)
sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.color_type = 'OBJECT'
sc.world = sc.world or bpy.data.worlds.new("W"); sc.world.color = (0.05, 0.055, 0.065)
sc.view_settings.view_transform = 'Standard'; sc.render.resolution_x, sc.render.resolution_y = 2400, 600
cd = bpy.data.cameras.new("c"); cd.type, cd.ortho_scale = 'ORTHO', 0.75 * len(bodies) + 0.3
cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); cam.location = (0, -10, 0.9)
cam.rotation_euler = (Vector((0, 0, 0.9)) - cam.location).to_track_quat('-Z', 'Y').to_euler(); sc.camera = cam
sc.render.filepath = a[1]; bpy.ops.render.render(write_still=True)
