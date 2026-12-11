# Export MPFB's joint centres for the default body plus that body's surface vertices (body-masked order),
# so joints can be expressed as fixed mixes of surface vertices for any body in the shape space.
# Run: blender -b -P export_joints.py -- <out.npz>
import bpy, sys
import numpy as np
out = sys.argv[sys.argv.index("--") + 1]
from bl_ext.user_default.mpfb.services.humanservice import HumanService
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
h = HumanService.create_human(scale=0.1, feet_on_ground=False)
co = np.empty(len(h.data.vertices) * 3, np.float32); h.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
names = ["joint-neck", "joint-head", "joint-l-shoulder", "joint-r-shoulder", "joint-l-elbow", "joint-r-elbow",
         "joint-l-hand", "joint-r-hand", "joint-l-upper-leg", "joint-r-upper-leg", "joint-l-knee", "joint-r-knee",
         "joint-l-ankle", "joint-r-ankle", "joint-l-eye", "joint-r-eye"]
J = {}
for g in h.vertex_groups:
    if g.name in names:
        idx = [v.index for v in h.data.vertices if any(e.group == g.index for e in v.groups)]
        J[g.name] = co[idx].mean(0)
idx_attr = h.data.attributes.new("orig", 'INT', 'POINT'); idx_attr.data.foreach_set("value", np.arange(len(co)))
dg = bpy.context.evaluated_depsgraph_get(); me = h.evaluated_get(dg).to_mesh()
kept = np.empty(len(me.vertices), np.int32); me.attributes["orig"].data.foreach_get("value", kept)
h.evaluated_get(dg).to_mesh_clear()
np.savez(out, body=co[kept], names=np.array(list(J)), joints=np.array(list(J.values())))
print("DONE", {k: np.round(v, 3).tolist() for k, v in J.items()})
