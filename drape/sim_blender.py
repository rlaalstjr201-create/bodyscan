# Drape a prepared garment (drape/<name>_mesh.npz from prep_panels.py) on a fitted body with Blender's cloth.
# Sewing: loose edges between stitched vertices + sewing springs. Elastic waist: the band vertex group shrinks.
# Gravity is off while the seams close, then fades in.
# Run: blender -b -P drape/sim_blender.py -- <run_dir> <mesh.npz> <out_dir> <waist_target_cm> [frames]
import bpy, sys, os, math
import numpy as np
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
run, meshf, out, waist_target = a[0], a[1], a[2], float(a[3])
FR = int(a[4]) if len(a) > 4 else 120
os.makedirs(out, exist_ok=True)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene

B = np.load(os.path.join(run, "fitted.npz"))
G = np.load(meshf)


def mesh_obj(name, V, F, E=()):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [tuple(e) for e in E], F.tolist())
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    return ob


# BODY_ABOVE=<m>: collide only with the part of the body above that height (a top never meets the legs and feet, which
# hold a third of the body's triangles). The cut body is also what the sim's own preview pictures show.
BODY_ABOVE = float(os.environ.get("BODY_ABOVE", -1)); bidx = np.arange(len(B["V"])); BF_ = B["F"]
if BODY_ABOVE > 0:
    BF_ = BF_[(B["V"][BF_][:, :, 2] > BODY_ABOVE).any(1)]; bidx = np.unique(BF_)
    BF_ = np.searchsorted(bidx, BF_)
    print(f"body collider: {len(bidx)} of {len(B['V'])} points (above {BODY_ABOVE} m)", flush=True)
body = mesh_obj("body", B["V"][bidx], BF_)
# EXTRA: an already draped garment (draped.npz) worn underneath: a collider, rendered with its own look
EXTRA = os.environ.get("EXTRA", "")
extra = None
if EXTRA:
    Xd = np.load(EXTRA)
    # collision pushes cloth to the side the faces point to: per panel (connected piece), turn the faces so most
    # of them point away from the body axis
    XF = Xd["F"].copy(); XV = Xd["V"]
    par = np.arange(len(XV))
    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a0, b0, c0 in XF:
        ra, rb, rc = root(a0), root(b0), root(c0); par[rb] = ra; par[root(rc)] = ra
    comp = np.array([root(i) for i in XF[:, 0]]); ncomp = len(np.unique(comp))
    fn_ = np.cross(XV[XF[:, 1]] - XV[XF[:, 0]], XV[XF[:, 2]] - XV[XF[:, 0]])
    # "outward" = away from the nearest body point. The old test (away from the body's vertical axis, in plan) read a
    # front trouser panel as facing in and flipped it the wrong way: 98% of its faces then pointed into the leg and a
    # tee over the jeans was pushed through them and tore (2026-12-11, out_tee160s).
    BVn = B["V"][bidx]; cen_ = XV[XF].mean(1); near_c = np.empty(len(cen_), int)
    for i0 in range(0, len(cen_), 2000):
        near_c[i0:i0 + 2000] = ((cen_[i0:i0 + 2000, None, :] - BVn[None, :, :]) ** 2).sum(2).argmin(1)
    out_ = (fn_ * (cen_ - BVn[near_c])).sum(1)
    nfl = 0
    for c_ in np.unique(comp):
        m_ = comp == c_
        if (out_[m_] < 0).mean() > 0.5:
            XF[m_] = XF[m_][:, ::-1]; nfl += 1
    # EXTRA_GROW=f0,f1: the garment underneath starts pressed into the skin (each point 4 mm inside the nearest body
    # point) and grows out to its draped shape between frames f0 and f1, after the new garment's seams have closed
    # round the body. Standing there from frame 1 it crossed the new garment's starting panels (a tee's hem panels
    # began through the jeans' waist) and the tee tore and twisted (2026-12-11, out_tee160: seam gap 15.8 cm).
    GROW = os.environ.get("EXTRA_GROW", "")
    XV_start = XV
    if GROW:
        BV_ = B["V"][bidx]; near = np.empty(len(XV), int)
        for i0 in range(0, len(XV), 2000):
            d2 = ((XV[i0:i0 + 2000, None, :] - BV_[None, :, :]) ** 2).sum(2); near[i0:i0 + 2000] = d2.argmin(1)
        dv = XV - BV_[near]; dn = dv / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-6)
        XV_start = BV_[near] - 0.004 * dn
    extra = mesh_obj("under", XV_start, XF)
    if GROW:
        X0, X1 = (int(x) for x in GROW.split(","))
        extra.shape_key_add(name="pressed"); kx = extra.shape_key_add(name="worn", from_mix=False)
        kx.data.foreach_set("co", XV.ravel())
        kx.value = 0.0; kx.keyframe_insert("value", frame=X0); kx.value = 1.0; kx.keyframe_insert("value", frame=X1)
        print(f"under: grows from the skin to its draped shape over frames {X0}-{X1}", flush=True)
    print("under: panels turned outward", nfl, "of", ncomp, flush=True)
    extra.modifiers.new("col", 'COLLISION'); extra.collision.thickness_outer = 0.003; extra.collision.cloth_friction = float(os.environ.get("EXTRA_FRICTION", 5.0))
    ul = extra.data.uv_layers.new(name="UV")
    li_ = np.empty(len(extra.data.loops), int); extra.data.loops.foreach_get("vertex_index", li_)
    ul.data.foreach_set("uv", (Xd["UV"][li_] / 0.10).ravel())
# SHOES: a stiff shoe mesh (make_shoe.py): collider and rendered; the floor moves down under its sole
SHOES = os.environ.get("SHOES", "")
shoe_objs = []
if SHOES:
    Sd = np.load(SHOES)
    for pt in (0, 1):
        keep = Sd["part"] == pt; idx = -np.ones(len(keep), int); idx[keep] = np.arange(keep.sum())
        Fp = Sd["F"][keep[Sd["F"]].all(1)]
        # a collider pushes cloth to the side its faces point to. make_shoe.py's faces point into the shoe, so the
        # trouser hems were pushed inside the shoes, caught there and dragged the jeans off the hips (2026-12-10).
        # Turn each shoe's faces outwards (per foot, by its centre).
        for sd_ in (-1, 1):
            q_ = np.sign(Sd["V"][Fp].mean(1)[:, 0]) == sd_
            if not q_.any():
                continue
            c_ = Sd["V"][np.unique(Fp[q_])].mean(0); T_ = Sd["V"][Fp[q_]]
            n_ = np.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0])
            if (((T_.mean(1) - c_) * n_).sum(1) > 0).mean() < 0.5:
                Fp[q_] = Fp[q_][:, ::-1]
        ob = mesh_obj(["shoe_upper", "shoe_sole"][pt], Sd["V"][keep], idx[Fp])
        ob.modifiers.new("col", 'COLLISION'); ob.collision.thickness_outer = 0.003; ob.collision.cloth_friction = float(os.environ.get("SHOE_FRICTION", 10.0))
        ob.data.uv_layers.new(name="UV")
        shoe_objs.append(ob)
# BODY2: the same body in another pose (same vertex order); the body morphs into it during the sim, after the
# garment has settled (dress in the easy pose, then pose -- as garment CAD does)
BODY2 = os.environ.get("BODY2", "")
if BODY2:
    # one pose, or several separated by ";" visited in order (a shape-key morph moves points in straight lines, so a
    # big arm swing is cut into steps to keep the arm from shrinking on the way)
    b0 = body.shape_key_add(name="rest")
    keys = []
    for i, f_ in enumerate(BODY2.split(";")):
        kb = body.shape_key_add(name=f"pose{i + 2}", from_mix=False); kb.data.foreach_set("co", np.load(f_)["V"][bidx].ravel()); keys.append(kb)
    P0, P1 = (int(x) for x in os.environ.get("POSE_FRAMES", "110,200").split(","))
    cuts = np.linspace(P0, P1, len(keys) + 1).round().astype(int)
    for i, kb in enumerate(keys):
        kb.value = 0.0; kb.keyframe_insert("value", frame=int(cuts[i]))
        kb.value = 1.0; kb.keyframe_insert("value", frame=int(cuts[i + 1]))
        if i + 1 < len(keys):
            kb.value = 0.0; kb.keyframe_insert("value", frame=int(cuts[i + 2]))
col = body.modifiers.new("col", 'COLLISION')
body.collision.thickness_outer = float(os.environ.get("BODY_THICK", 0.004))   # stand-off of the cloth from the skin (adds to CLOTH_DIST)
body.collision.cloth_friction = float(os.environ.get("BODY_FRICTION", 10.0))   # 10 holds cloth where it first lands

bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -0.002 - (float(Sd['sole']) if SHOES else 0.0)))
floor = bpy.context.active_object; floor.name = "floor"
floor.modifiers.new("col", 'COLLISION'); floor.collision.cloth_friction = 20.0
floor.hide_render = True

V, F, sew = G["V"], G["F"], G["sew"]
# START=<draped.npz>: begin from a garment already draped on this body (run = the body it was draped on, arms down),
# and let BODY2 morph the body into another one of the same vertex order (another build or height). The seams are
# already closed and the arms already down, so only the change of body is simulated. Gravity is on from the start.
START = os.environ.get("START", "")
if START:
    V = np.load(START)["V"]
# REST_FLAT=1: the cloth's rest shape really is the flat pattern. Blender 5.3 ignores rest_shape_key (checked on a
# test sheet: a start stretched 30% stayed stretched 30%), so the cloth took the wrapped starting shape as its rest:
# lengths AND bending. Wherever the wrap distorted the pattern (the crotch blend of the trousers: +13% and 24 deg of
# shear) the cloth kept it to the end, and it "remembered" the round tube it was wrapped into. With Dynamic Mesh the
# rest shape follows the base mesh, so the base mesh is morphed from the wrapped shape to the flat pattern while the
# seams close (REST_FRAMES, default 1..18); positions stay simulated. Pinned points would follow the base mesh to the
# flat pattern, so each is replaced by an anchor point (same place in every shape key) sewn to it.
REST_FLAT = os.environ.get("REST_FLAT", "0") == "1" and not START
nV = len(V); band_ = np.asarray(G["band"], int)
if REST_FLAT:
    if "pin" in G.files and len(G["pin"]):
        raise SystemExit("REST_FLAT with moving pins (cuff hold) is not done yet")
    anc = np.arange(nV, nV + len(band_))
    Vm = np.vstack([V, V[band_]]) if len(band_) else V
    E_ = np.vstack([sew, np.c_[band_, anc]]) if len(band_) else sew
else:
    anc = band_; Vm = V; E_ = sew
# TUCK_CM (jeans): the waist taken in by a pinned fold along each side seam, TUCK_CM per side, running TUCK_DART_CM
# down the seam below the band (construction.side_tuck_pairs). Sewn like a seam: the band folds, it does not shrink.
TUCK_CM = float(os.environ.get("TUCK_CM", 0))
if TUCK_CM > 0:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from construction import side_tuck_pairs
    TUCK = side_tuck_pairs(G, TUCK_CM, float(os.environ.get("BAND_CM", 4)), float(os.environ.get("TUCK_DART_CM", 10)))
    E_ = np.vstack([E_, TUCK]); print(f"side tucks {TUCK_CM:g} cm a side: {len(TUCK)} pairs", flush=True)
    # start each flap already folded in: its points move toward the body's axis, the side seam the most
    # (TUCK_IN_CM), so the sewing pulls the flap in between band and body instead of out (it folded out otherwise)
    from construction import side_tuck_flap
    wf_ = side_tuck_flap(G, TUCK_CM, float(os.environ.get("BAND_CM", 4)), float(os.environ.get("TUCK_DART_CM", 10)))
    ax_ = Vm[:nV, :2] - np.median(Vm[:nV, :2], 0); ax_ /= np.linalg.norm(ax_, axis=1, keepdims=True) + 1e-9
    Vm = Vm.copy(); Vm[:nV, :2] -= ax_ * (wf_ * float(os.environ.get("TUCK_IN_CM", 2.5)) / 100)[:, None]
    print(f"tuck flaps: {int((wf_ > 0).sum())} points start folded in", flush=True)
cloth = mesh_obj("garment", Vm, F, E_)
import bmesh
bm_ = bmesh.new(); bm_.from_mesh(cloth.data)
bmesh.ops.recalc_face_normals(bm_, faces=bm_.faces[:])   # mirrored panels came in inside-out
bm_.to_mesh(cloth.data); bm_.free()
# rest lengths from the flat pattern (Blender cloth otherwise takes the starting, wrapped shape as its rest shape)
Fl = np.zeros((len(Vm), 3)); Fl[:nV, :2] = G["UV"]; Fl[nV:] = Vm[nV:]     # anchors: where they start, in every key
# REST_ALIGN=1: each panel's flat pattern is turned and moved (rigidly: rest lengths and angles unchanged) to lie as
# close as it can to where that panel starts round the body. With the pattern left at the origin (z = 0), the morph
# from the wrapped start to the flat rest dragged unpinned trousers up: the OHESHIO jeans on the plus body shrank
# 30 cm upwards in the first 10 frames, before gravity, and kept the folds at the shins when they fell back down
# (snapshots, 2026-12-10). Pinned elastic pants did not show it (their top is held).
if os.environ.get("REST_ALIGN", "0") == "1" and REST_FLAT:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rest_align import align_panels                     # tested: drape/test_rest_align.py
    Fl[:nV] = align_panels(Fl[:nV], Vm[:nV], G["pid"])
    print("flat rest pattern aligned to the start, panel by panel", flush=True)
basis = cloth.shape_key_add(name="flat")                  # basis = flat pattern (rest lengths)
basis.data.foreach_set("co", Fl.ravel())
wr = cloth.shape_key_add(name="wrapped", from_mix=False)  # starting shape around the body, fully on
wr.data.foreach_set("co", Vm.ravel()); wr.value = 1.0
if REST_FLAT:
    R0, R1 = (int(x) for x in os.environ.get("REST_FRAMES", "1,18").split(","))
    wr.keyframe_insert("value", frame=R0); wr.value = 0.0; wr.keyframe_insert("value", frame=R1)
cloth.data.vertices.foreach_set("co", Fl.ravel())
uvl = cloth.data.uv_layers.new(name="UV")
UV = G["UV"]
li = np.empty(len(cloth.data.loops), int); cloth.data.loops.foreach_get("vertex_index", li)
uvl.data.foreach_set("uv", (UV[li] / 0.10).ravel())          # one plaid repeat every 10 cm
vg = cloth.vertex_groups.new(name="band")
vg.add(anc.tolist(), 1.0, 'REPLACE')
# cuff edge held at the wrist (prep_tee_box.py): pinned points follow the cloth's own shape keys. PIN_FRAMES: by the
# first the edge has been drawn back past the hand, by the second it is a wide ring round the wrist, by the third it
# is let go onto the hand. After that it goes to the ring's place in each later body pose, in step with the
# body's own morph.
if "pin" in G.files and len(G["pin"]):
    pin = G["pin"]; vg.add(pin.tolist(), 1.0, 'REPLACE'); pk = []
    for j, T_ in enumerate(G["pin_pos"]):
        co_ = Fl.copy(); co_[pin] += T_ - V[pin]
        kb = cloth.shape_key_add(name=f"pin{j}", from_mix=False); kb.data.foreach_set("co", co_.ravel()); pk.append(kb)
    if START:      # one stage: from where the held points are now to the same place on the new body (rigid motion of the body points around them)
        Bn = np.load(BODY2.split(";")[-1])["V"]; T_ = V[pin].copy()
        for sg_ in (1, -1):
            q_ = sg_ * V[pin, 0] > 0; ref_ = np.linalg.norm(B["V"] - V[pin][q_].mean(0), axis=1) < 0.06
            A_, B_ = B["V"][ref_], Bn[ref_]; ma, mb = A_.mean(0), B_.mean(0)
            U_, _, Vt_ = np.linalg.svd((A_ - ma).T @ (B_ - mb)); D_ = np.diag([1, 1, np.sign(np.linalg.det(Vt_.T @ U_.T))])
            T_[q_] = (V[pin][q_] - ma) @ (Vt_.T @ D_ @ U_.T).T + mb
        for kb in pk:
            cloth.shape_key_remove(kb)
        co_ = Fl.copy(); co_[pin] += T_ - V[pin]
        kb = cloth.shape_key_add(name="pin_new", from_mix=False); kb.data.foreach_set("co", co_.ravel()); pk = [kb]
    pf = [int(x) for x in os.environ.get("PIN_FRAMES", "10,22,32").split(",")]
    span = [(1, pf[0]), (pf[0], pf[1]), (pf[1], pf[2])] + ([(int(cuts[i]), int(cuts[i + 1])) for i in range(len(cuts) - 1)] if BODY2 else [])
    if START:
        span = [(int(cuts[0]), int(cuts[-1]))]
    for j, kb in enumerate(pk):
        kb.value = 0.0; kb.keyframe_insert("value", frame=span[j][0])
        kb.value = 1.0; kb.keyframe_insert("value", frame=span[j][1])
        if j + 1 < len(pk):
            kb.keyframe_insert("value", frame=span[j + 1][0])
            kb.value = 0.0; kb.keyframe_insert("value", frame=span[j + 1][1])
    print(f"cuff edge: {len(pin)} points pinned, round the wrist by frame {pf[1]}, let go onto the hand by {pf[2]}", flush=True)

# current band circumference ~ pattern waist; shrink it to the target (elastic pulled in)
top = G["top"]
# pattern length of the top edges (rest length of the band)
UVt = UV[top]
rest_len = 0.0
for k in range(len(top) - 1):
    d = np.linalg.norm(UVt[k + 1] - UVt[k])
    if d < 0.05:
        rest_len += d
shrink = float(np.clip(1 - waist_target / (rest_len * 100), 0, 0.6)) if rest_len > 0 else 0.0
print(f"band rest length {rest_len*100:.1f} cm -> target {waist_target:.1f} cm, shrink {shrink:.2f}", flush=True)

m = cloth.modifiers.new("cloth", 'CLOTH')
s = m.settings
s.quality = int(os.environ.get("QUALITY", 8))   # solver steps per frame; fewer = faster, but the hang changes
s.mass = float(os.environ.get("MASS", 0.3))
# in-plane stiffness. Only the ratios mass : tension : bending set the hanging shape. At 12 with MASS 0.25 the cloth
# stretched 28% at the shoulders under its own weight (neck edge 55 -> 88 cm); raise TENSION instead of lowering MASS
# so the bending/drape calibration (BEND, MASS) stays as measured.
s.tension_stiffness = s.compression_stiffness = float(os.environ.get("TENSION", 12))
# COMPRESSION: resistance to being squeezed in-plane, if not the same as TENSION. Real cloth buckles instead of
# shortening; with the same stiffness as stretching, cloth gathered by an elastic waist pushed outward into a shelf.
if os.environ.get("COMPRESSION"):
    s.compression_stiffness = float(os.environ["COMPRESSION"])
# GATHER_COMP: compression stiffness only where prep_panels.py marked cloth gathered by an elastic (G["stiff"] < 1);
# the rest keeps full stiffness, so it buckles into folds and hangs. (COMPRESSION=0.1 on the whole garment made the
# legs shrink in-plane into smooth tubes with no folds.)
if float(os.environ.get("GATHER_COMP") or 0) > 0 and "stiff" in G.files and G["stiff"].min() < 1:
    vgs = cloth.vertex_groups.new(name="stiff")
    for i_, w_ in enumerate(G["stiff"]):
        vgs.add([i_], float(w_), 'REPLACE')
    s.vertex_group_structural_stiffness = "stiff"
    s.tension_stiffness_max = s.tension_stiffness
    s.compression_stiffness_max = s.compression_stiffness
    s.compression_stiffness = float(os.environ["GATHER_COMP"])
    print(f"gathered zone: {int((G['stiff'] < 1).sum())} points, compression {s.compression_stiffness} -> {s.compression_stiffness_max}", flush=True)
# the waistband's points (prep_panels.py bandv; older meshes: the points that shrink, above the knee)
BANDV = G["bandv"] if "bandv" in G.files else ((G["shrink"] > 0) & (G["V"][:, 2] > 0.5) if "shrink" in G.files else None)
# BAND_TENSION=<x>: the waistband stretches x times less (structural stiffness group on G["bandv"]). A jeans
# waistband is doubled and interfaced: the sewn loop holds the garment's weight on the hips instead of a pin, and at the
# body fabric's tension it stretched 7% and slid over them (2026-12-10).
if float(os.environ.get("BAND_TENSION") or 0) > 1 and BANDV is not None and BANDV.any():
    assert not (float(os.environ.get("GATHER_COMP") or 0) > 0), "BAND_TENSION and GATHER_COMP share the stiffness group"
    vgt = cloth.vertex_groups.new(name="bandtension")
    vgt.add(np.nonzero(BANDV)[0].tolist(), 1.0, 'REPLACE')
    s.vertex_group_structural_stiffness = "bandtension"
    s.tension_stiffness_max = s.tension_stiffness * float(os.environ["BAND_TENSION"])
    s.compression_stiffness_max = s.compression_stiffness * float(os.environ["BAND_TENSION"])
    print(f"band tension x{os.environ['BAND_TENSION']} on {int(BANDV.sum())} points", flush=True)
s.shear_stiffness = float(os.environ.get("SHEAR", 8))
s.bending_stiffness = float(os.environ.get("BEND", 1.5))   # 1.5 polyester fleece (some body); cotton jersey ~0.3
# BAND_BEND=<x>: the waistband (points that shrink, G["shrink"] > 0) bends x times stiffer: a separate band of
# doubled fleece round an elastic, which stays a smooth ring while the cloth below it gathers and falls.
# HEM_BEND / FLY_BEND=<x> (jeans): the twice-folded hem (bottom HEM_CM of each leg) and the fly (FLY_CM wide from
# the front centre seam, FLY_DEPTH_CM down) bend x times stiffer, in the same bending group (drape/construction.py).
# One group, so each part's weight is (x - 1) / (largest x - 1).
BEND_PARTS = []
if float(os.environ.get("BAND_BEND") or 0) > 0 and BANDV is not None and BANDV.any():
    BEND_PARTS.append(("band", np.asarray(BANDV, bool), float(os.environ["BAND_BEND"])))
if float(os.environ.get("HEM_BEND") or 0) > 1 or float(os.environ.get("FLY_BEND") or 0) > 1 or float(os.environ.get("SEAM_BEND") or 0) > 1:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from construction import hem_points, fly_points, seam_points
    if float(os.environ.get("SEAM_BEND") or 0) > 1:      # SEAM_BEND: seams (allowance under the cloth) bend x stiffer
        BEND_PARTS.append(("seams", seam_points(G, float(os.environ.get("SEAM_CM", 1.0))), float(os.environ["SEAM_BEND"])))
    if float(os.environ.get("HEM_BEND") or 0) > 1:
        BEND_PARTS.append(("hem", hem_points(G, float(os.environ.get("HEM_CM", 2.5))), float(os.environ["HEM_BEND"])))
    if float(os.environ.get("FLY_BEND") or 0) > 1:
        BEND_PARTS.append(("fly", fly_points(G, float(os.environ.get("FLY_CM", 4.0)), float(os.environ.get("FLY_DEPTH_CM", 21.0))),
                           float(os.environ["FLY_BEND"])))
if float(os.environ.get("RIB_BEND") or 0) > 1 and "shrink" in G.files and (G["shrink"] > 0).any():
    # RIB_BEND: ribbed hem and cuffs (the shrinking points) bend x stiffer: a knit rib is a firm tube. Soft, the
    # cuff of a sleeve longer than the arm crumples at the wrist into a ruffle (2026-12-11)
    BEND_PARTS.append(("rib", G["shrink"] > 0, float(os.environ["RIB_BEND"])))
if BEND_PARTS:
    xmax = max(x for _, _, x in BEND_PARTS); vgb = cloth.vertex_groups.new(name="bandbend")
    wb_ = np.zeros(len(G["V"]))                         # where parts overlap (fly under the band) the stiffer wins
    for name_, m_, x_ in BEND_PARTS:
        assert x_ >= 1, f"{name_}: a bending factor below 1 cannot be weighted in the group"
        wb_[m_] = np.maximum(wb_[m_], 1.0 if xmax <= 1 else (x_ - 1) / (xmax - 1))
        print(f"{name_} bending x{x_:g} on {int(m_.sum())} points", flush=True)
    for i_ in np.nonzero(wb_ > 0)[0]:
        vgb.add([int(i_)], float(wb_[i_]), 'REPLACE')
    s.vertex_group_bending = "bandbend"
    s.bending_stiffness_max = s.bending_stiffness * xmax
s.use_sewing_springs = True
s.rest_shape_key = cloth.data.shape_keys.key_blocks["flat"]
s.sewing_force_max = float(os.environ.get("SEW_FORCE", 8.0))   # 8: pinned garments; an unpinned one (jeans) hangs on its sewn waist loop
# elastic waist: the band is gathered onto the body in prep_panels.py and pinned there
s.vertex_group_mass = "band"
s.use_dynamic_mesh = REST_FLAT
s.pin_stiffness = 1.0
s.air_damping = float(os.environ.get("AIR_DAMP", 2.0))
if "shrink" in G.files and G["shrink"].max() > 0:      # ribbed hem / cuffs: those points' rest lengths shrink
    smax = float(G["shrink"].max()); vgr = cloth.vertex_groups.new(name="ribshrink")
    for i_, w_ in enumerate(G["shrink"] / smax):
        if w_ > 0:
            vgr.add([i_], float(w_), 'REPLACE')
    s.vertex_group_shrink = "ribshrink"; s.shrink_min = 0.0; s.shrink_max = smax
    print(f"rib shrink on {int((G['shrink'] > 0).sum())} points, up to {smax:.2f}", flush=True)
cs = m.collision_settings
cs.distance_min = float(os.environ.get("CLOTH_DIST", 0.004))
SELF = float(os.environ.get("SELF_COLL", 0))     # cloth-cloth collision distance in m (0 = off: cloth passes through itself)
cs.use_self_collision = SELF > 0
if SELF > 0:
    cs.self_distance_min = SELF; cs.self_friction = 5.0
    # Sewn points sit on top of each other, and the neck rib lies on the body panel: cloth-cloth collision would push
    # exactly those apart (it held a shoulder seam open and ruffled it). Leave seams and rib out of self-collision.
    skip = set(int(i) for i in np.asarray(sew).ravel())
    if "rib" in G.files:
        skip |= set(int(i) for i in G["rib"])
    # SELF_SKIP=points: leave out only the sewn points themselves, not their neighbours too. With the ring left out the
    # armpit (sleeve seam, side seam, armhole all within 3 cm) had no cloth-cloth collision at all and the sleeve went
    # through the body panel there (quality_gate crossing 254-356, 2026-12-12).
    if os.environ.get("SELF_SKIP", "ring") == "ring":
        ring = set()
        for f_ in F:
            if skip & set(int(i) for i in f_):
                ring |= set(int(i) for i in f_)
        skip |= ring
    vgs = cloth.vertex_groups.new(name="selfc"); vgs.add([i for i in range(len(V)) if i not in skip], 1.0, 'REPLACE')
    cs.vertex_group_self_collisions = "selfc"
    print(f"self-collision on {len(V) - len(skip)} of {len(V)} points (seams, rib and their neighbours left out)", flush=True)
    # SELF_FROM=<frame>: cloth-cloth collision only from that frame on, so the seams (and the layered neck rib) close
    # first; switched on from the start it held one shoulder seam open and crumpled it.
    SELF_FROM = int(os.environ.get("SELF_FROM", 0))
    if SELF_FROM > 1:
        try:
            cs.use_self_collision = False; cs.keyframe_insert("use_self_collision", frame=1)
            cs.keyframe_insert("use_self_collision", frame=SELF_FROM - 1)
            cs.use_self_collision = True; cs.keyframe_insert("use_self_collision", frame=SELF_FROM)
            print("self-collision keyed on from frame", SELF_FROM, flush=True)
        except Exception as e_:
            cs.use_self_collision = True
            print("self-collision cannot be keyed:", e_, flush=True)
cs.collision_quality = int(os.environ.get("COLL_QUALITY", 4))
m.point_cache.frame_start, m.point_cache.frame_end = 1, FR
s.effector_weights.gravity = float(os.environ.get("GRAV", "1")) if START else 0.0
s.effector_weights.keyframe_insert("gravity", frame=1)
G0, G1 = (int(x) for x in os.environ.get("GRAV_FRAMES", "35,70").split(","))   # gravity off until G0 (seams close), full at G1
s.effector_weights.keyframe_insert("gravity", frame=G0)
s.effector_weights.gravity = float(os.environ.get("GRAV", "1"))
s.effector_weights.keyframe_insert("gravity", frame=G1)

sc.frame_start, sc.frame_end = 1, FR


def garment_now():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = cloth.evaluated_get(dg); me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); ev.to_mesh_clear()
    return co.reshape(-1, 3)[:nV]       # without the anchor points


import time
t0 = time.time()
NOSIM_PRINT = 0
SNAP = [int(x) for x in os.environ.get("SNAP", "").split(",") if x]     # SNAP=12,20,45: save the cloth at those frames (snap_<frame>.npy) to see where dressing goes wrong
for f in range(1, FR + 1):
    sc.frame_set(f)
    if f in SNAP:
        np.save(os.path.join(out, f"snap_{f:03d}.npy"), garment_now())
    if f % 10 == 0 or f == 1:
        P = garment_now()
        gap = np.linalg.norm(P[sew[:, 0]] - P[sew[:, 1]], axis=1)
        print(f"frame {f:4d}  seam gap median {np.median(gap)*100:.2f} cm max {gap.max()*100:.1f}  "
              f"lowest {P[:,2].min():.3f} top {P[:,2].max():.3f} m  {time.time()-t0:.0f}s", flush=True)
P = garment_now()
np.savez(os.path.join(out, "draped.npz"), V=P, F=F, UV=UV, sew=sew)

# ---- look: workbench, plaid texture from the pattern coordinates
W = 256
x = np.arange(W) / W
def stripes(x):
    c = np.zeros((W, 3)) + [0.25, 0.33, 0.62]                      # blue base
    for c0, w, rgb in ((0.12, 0.05, [0.55, 0.12, 0.25]), (0.45, 0.025, [0.25, 0.45, 0.3]),
                       (0.62, 0.05, [0.55, 0.12, 0.25]), (0.85, 0.02, [0.85, 0.85, 0.75]), (0.3, 0.1, [0.15, 0.2, 0.42])):
        mk = np.abs(x - c0) < w / 2
        c[mk] = rgb
    return c
cx, cy = stripes(x), stripes(x)
img = (cx[None, :, :] + cy[:, None, :]) / 2
rgba = np.concatenate([img, np.ones((W, W, 1))], 2).astype(np.float32)
im = bpy.data.images.new("plaid", W, W); im.pixels.foreach_set(rgba.ravel())
mat = bpy.data.materials.new("plaid"); mat.use_nodes = True
nt = mat.node_tree; tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = im
nt.links.new(tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
LOOK = os.environ.get("LOOK", "plaid")      # "plaid" or "r,g,b"
if LOOK == "plaid":
    cloth.data.materials.append(mat)
else:
    col_ = [float(v) for v in LOOK.split(",")] if LOOK[:1].isdigit() else [0.03, 0.06, 0.16]   # named looks (denim) are the render's
    im2 = bpy.data.images.new("solid", 4, 4); im2.pixels.foreach_set(np.tile(col_ + [1.0], 16).astype(np.float32))
    mat2 = bpy.data.materials.new("solid"); mat2.use_nodes = True
    t2 = mat2.node_tree.nodes.new("ShaderNodeTexImage"); t2.image = im2
    mat2.node_tree.links.new(t2.outputs["Color"], mat2.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    cloth.data.materials.append(mat2)
def solid_mat(name, rgb):
    imx = bpy.data.images.new(name, 4, 4); imx.pixels.foreach_set(np.tile(list(rgb) + [1.0], 16).astype(np.float32))
    mx = bpy.data.materials.new(name); mx.use_nodes = True
    tx = mx.node_tree.nodes.new("ShaderNodeTexImage"); tx.image = imx
    mx.node_tree.links.new(tx.outputs["Color"], mx.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    mx.diffuse_color = list(rgb) + [1.0]
    return mx
for ob, rgb in zip(shoe_objs, [(0.66, 0.56, 0.42), (0.40, 0.32, 0.25)]):   # beige suede, gum crepe
    ob.data.materials.append(solid_mat(ob.name + "_m", rgb))
if extra is not None:
    extra.data.materials.append(mat)
    for p_ in extra.data.polygons:
        p_.use_smooth = True
# render a welded copy of the final shape: the two sides of every seam become one vertex (no seam lines)
me_f = bpy.data.meshes.new("garment_final"); me_f.from_pydata(P.tolist(), [], F.tolist())
fin = bpy.data.objects.new("garment_final", me_f); sc.collection.objects.link(fin)
ulf = me_f.uv_layers.new(name="UV"); lf = np.empty(len(me_f.loops), int); me_f.loops.foreach_get("vertex_index", lf)
ulf.data.foreach_set("uv", (UV[lf] / 0.10).ravel())
bw = bmesh.new(); bw.from_mesh(me_f); bw.verts.ensure_lookup_table()
sv = sorted(set(sew.ravel().tolist()))
bmesh.ops.remove_doubles(bw, verts=[bw.verts[i] for i in sv], dist=0.012)
bmesh.ops.recalc_face_normals(bw, faces=bw.faces[:])
bw.to_mesh(me_f); bw.free()
for p_ in me_f.polygons:
    p_.use_smooth = True
for m_ in cloth.data.materials:
    me_f.materials.append(m_)
cloth.hide_render = True
cloth = fin
sol = cloth.modifiers.new("thick", 'SOLIDIFY'); sol.thickness = 0.003
body.color = (0.86, 0.72, 0.62, 1)

sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light, sh.color_type = 'STUDIO', 'TEXTURE'
sc.world = sc.world or bpy.data.worlds.new("W"); sc.world.color = (0.9, 0.9, 0.9)
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x, sc.render.resolution_y = 900, 1400
# body has no texture: give it a plain material color through the object color fallback
bm = bpy.data.materials.new("skin"); bm.diffuse_color = (0.86, 0.72, 0.62, 1); body.data.materials.append(bm)
sh.color_type = 'MATERIAL'
mat.diffuse_color = (0.3, 0.38, 0.65, 1)


def shoot(tag, az, color_type, scale=1.95, cz=0.9, res=(900, 1400)):
    sh.color_type = color_type
    cd = bpy.data.cameras.new(tag); cd.type, cd.ortho_scale = 'ORTHO', scale
    sc.render.resolution_x, sc.render.resolution_y = res
    cam = bpy.data.objects.new(tag, cd); sc.collection.objects.link(cam)
    cam.location = (8 * math.sin(az), -8 * math.cos(az), cz + (2.5 if tag == 'feet' else 0))
    cam.rotation_euler = (Vector((0, 0, cz)) - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sc.render.filepath = os.path.join(out, f"{tag}.png")
    bpy.ops.render.render(write_still=True)


shoot("front", 0.0, 'TEXTURE')
shoot("side", math.pi / 2, 'TEXTURE')
shoot("back", math.pi, 'TEXTURE')
if SHOES:
    shoot("feet", -0.55, 'TEXTURE', scale=0.75, cz=0.12, res=(1200, 900))
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "drape.blend"))
print("DONE", time.time() - t0)
