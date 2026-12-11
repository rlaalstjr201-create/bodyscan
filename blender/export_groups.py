# Export which body vertices belong to arms / hands / head, for the masked MPFB body (same order as sample_bodies.py).
import bpy, sys, json
import numpy as np
out = sys.argv[sys.argv.index("--") + 1]
from bl_ext.user_default.mpfb.services.humanservice import HumanService
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
h = HumanService.create_human(scale=0.1, feet_on_ground=False)
print("GROUPS", sorted(g.name for g in h.vertex_groups)[:400])
# tag every vertex with its index, then see which survive the mask modifier
idx = h.data.attributes.new("orig", 'INT', 'POINT'); idx.data.foreach_set("value", np.arange(len(h.data.vertices)))
dg = bpy.context.evaluated_depsgraph_get(); me = h.evaluated_get(dg).to_mesh()
kept = np.empty(len(me.vertices), np.int32); me.attributes["orig"].data.foreach_get("value", kept)
h.evaluated_get(dg).to_mesh_clear()
groups = {}
for g in h.vertex_groups:
    mem = np.zeros(len(h.data.vertices), np.float32)
    for v in h.data.vertices:
        for e in v.groups:
            if e.group == g.index:
                mem[v.index] = e.weight
    groups[g.name] = mem[kept]
np.savez_compressed(out, **groups)
print("DONE", len(kept))
