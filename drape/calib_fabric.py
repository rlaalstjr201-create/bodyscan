# Blender cloth -> textile test numbers, by simulating the two standard tests on the same mesh spacing as the garments.
#  1. Cantilever (Peirce / ASTM D1388): a 3 cm strip pushed over a table edge; overhang O at which the tip line drops
#     41.5 deg -> bending length c = O / 2 (cm). Flexural rigidity G = w * g * c^3.
#  2. Cusick drape: 30 cm disc of fabric on an 18 cm support disc; drape coefficient DC = (A - Ad) / (As - Ad) from
#     the area of its shadow seen from above.
# Run: blender -b -P drape/calib_fabric.py -- <out.json> [bend,bend,...] [mass,mass,...] [spacing_cm]
import bpy, bmesh, sys, os, json, math, time
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
out = a[0]
BENDS = [float(x) for x in (a[1] if len(a) > 1 else "0.05,0.15,0.5,1.5,5,15").split(",")]
MASSES = [float(x) for x in (a[2] if len(a) > 2 else "0.3").split(",")]
SP = float(a[3]) / 100 if len(a) > 3 else 0.015
TENSION = float(os.environ.get("TENSION", 12)); SHEAR = float(os.environ.get("SHEAR", 8))
sc = bpy.context.scene


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)


def tri_grid(poly_fn, lo, hi):
    """Hex point grid with spacing SP inside a region + Delaunay-free triangulation (row pairs), like the garments."""
    xs = np.arange(lo[0], hi[0] + 1e-9, SP); ys = np.arange(lo[1], hi[1] + 1e-9, SP * 0.866)
    P, idx = [], {}
    for j, y in enumerate(ys):
        off = (j % 2) * SP / 2
        for i, x in enumerate(xs):
            p = (x + off, y)
            if poly_fn(*p):
                idx[(i, j)] = len(P); P.append(p)
    F = []
    for (i, j), k in idx.items():
        o = j % 2
        # neighbours in a hex grid: right, up-left/up-right depending on row parity
        r = idx.get((i + 1, j)); ur = idx.get((i + o, j + 1)); ul = idx.get((i + o - 1, j + 1))
        if r is not None and ur is not None:
            F.append((k, r, ur))
        if ur is not None and ul is not None:
            F.append((k, ur, ul))
    return np.array(P), np.array(F)


def cloth_obj(P2, F, z, bend, mass, pin=None):
    V = np.c_[P2, np.full(len(P2), z)]
    me = bpy.data.meshes.new("c"); me.from_pydata(V.tolist(), [], F.tolist())
    ob = bpy.data.objects.new("c", me); sc.collection.objects.link(ob)
    if pin is not None and len(pin):
        vg = ob.vertex_groups.new(name="pin"); vg.add([int(i) for i in pin], 1.0, 'REPLACE')
    m = ob.modifiers.new("cloth", 'CLOTH'); s = m.settings
    s.quality = int(os.environ.get("QUALITY", 15)); s.mass = mass; m.collision_settings.collision_quality = 4
    s.tension_stiffness = s.compression_stiffness = TENSION; s.shear_stiffness = SHEAR
    s.bending_stiffness = bend; s.air_damping = 5.0
    if pin is not None and len(pin):
        s.vertex_group_mass = "pin"; s.pin_stiffness = 1.0
    cs = m.collision_settings; cs.distance_min = 0.003; cs.use_self_collision = False
    return ob, m


def run(ob, m, frames):
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames
    sc.frame_start, sc.frame_end = 1, frames
    prev = None
    for f in range(1, frames + 1):
        sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); ev.to_mesh_clear()
    return co.reshape(-1, 3)


def cantilever(bend, mass, O):
    """Strip 3 cm wide, 12 cm on the table (pinned) + O metres over the edge at x = 0; returns the tip-line angle."""
    clear()
    W, ON = 0.03, 0.12
    P2, F = tri_grid(lambda x, y: -ON <= x <= O + 1e-9 and 0 <= y <= W, (-ON, 0), (O + SP, W))
    P2[:, 0] = np.minimum(P2[:, 0], O)
    pin = np.nonzero(P2[:, 0] < -0.005)[0]
    ob, m = cloth_obj(P2, F, 0.0, bend, mass, pin)
    V = run(ob, m, 90)
    tip = V[P2[:, 0] > O - SP * 0.6]
    t = tip.mean(0)
    return math.degrees(math.atan2(-t[2], max(t[0], 1e-6)))


def bending_length(bend, mass):
    """Overhang where the tip line reaches 41.5 deg (interpolated); c = O / 2 in cm."""
    Os = [0.015, 0.0225, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10, 0.125, 0.15, 0.20, 0.28]
    ang = []
    for O in Os:
        ang.append(cantilever(bend, mass, O))
        if ang[-1] > 41.5:
            break
    Os = Os[:len(ang)]
    if ang[-1] < 41.5:
        return None, list(zip(Os, ang))
    if ang[0] > 41.5:
        return Os[0] / 2 * 100, list(zip(Os, ang))
    O = float(np.interp(41.5, ang, Os))
    return O / 2 * 100, list(zip(Os, ang))


def drape(bend, mass):
    clear()
    R, Rd = 0.15, 0.09
    bpy.ops.mesh.primitive_cylinder_add(radius=Rd, depth=0.4, location=(0, 0, -0.2), vertices=96)
    cyl = bpy.context.active_object; cyl.modifiers.new("col", "COLLISION"); cyl.collision.cloth_friction = 5; cyl.collision.thickness_outer = 0.002
    P2, F = tri_grid(lambda x, y: x * x + y * y <= R * R, (-R, -R), (R, R))
    ob, m = cloth_obj(P2, F, 0.004, bend, mass)
    V = run(ob, m, 160)
    # shadow area: rasterise the projected triangles on a 2 mm grid
    g = 0.002; n = int(2 * R / g) + 2
    xs = (np.arange(n) - n / 2) * g
    X, Y = np.meshgrid(xs, xs); Q = np.c_[X.ravel(), Y.ravel()]
    cov = np.zeros(len(Q), bool)
    T = V[F][:, :, :2]
    for tr in T:
        lo, hi = tr.min(0), tr.max(0)
        sel = np.nonzero((Q[:, 0] >= lo[0]) & (Q[:, 0] <= hi[0]) & (Q[:, 1] >= lo[1]) & (Q[:, 1] <= hi[1]))[0]
        if not len(sel):
            continue
        a_, b_, c_ = tr; v0, v1 = b_ - a_, c_ - a_; v2 = Q[sel] - a_
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1; den = d00 * d11 - d01 * d01
        if abs(den) < 1e-14:
            continue
        d20, d21 = v2 @ v0, v2 @ v1
        v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
        cov[sel[(v >= 0) & (w >= 0) & (v + w <= 1)]] = True
    A = cov.sum() * g * g; As = math.pi * R * R; Ad = math.pi * Rd * Rd
    return (A - Ad) / (As - Ad) * 100, float(V[:, 2].min())


res = []
t0 = time.time()
for mass in MASSES:
    for bend in BENDS:
        c, curve = bending_length(bend, mass)
        dc, low = drape(bend, mass)
        r = dict(bend=bend, mass=mass, spacing_cm=SP * 100, c_cm=c, dc_pct=round(dc, 1), drape_low=low, cantilever=curve)
        res.append(r)
        print(f"bend {bend:7.3f} mass {mass:5.3f}  c {('%.2f' % c) if c else '>14'} cm  DC {dc:5.1f}% low {low:.3f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(res, open(out, "w"), indent=1)
print("DONE")
