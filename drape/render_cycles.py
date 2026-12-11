# Photo-style render of already draped garments (no simulation): Cycles, fabric shading, studio light.
# Run: blender -b -P drape/render_cycles.py -- <body fitted.npz> <out_dir> <garment.npz:look> [<garment.npz:look> ...]
#   look: "plaid" (check fabric) or "r,g,b" (plain); garment npz = draped.npz (V, F, UV, sew).
# Env: SHOES=<make_shoe npz>, SAMPLES (default 96), RES ("900,1400"), VIEWS ("front,side,back,feet"; also "photo").
import bpy, bmesh, sys, os, math
import numpy as np
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
bodyf, out, garments = a[0], a[1], a[2:]
os.makedirs(out, exist_ok=True)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene


def mesh_obj(name, V, F, UV=None, weld=None, mat_idx=None, attr=None, out=None):
    """out: per-vertex outward vectors; faces are then turned to face them (recalc_face_normals picks a side of an
    open sheet by itself, and the render thickens patches and layers against their normals)."""
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F.tolist())
    for an, av in (attr or {}).items():                 # per-vertex float attributes, set before welding moves them
        me.attributes.new(an, 'FLOAT', 'POINT').data.foreach_set("value", np.asarray(av, np.float32))
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_idx, np.int32))
    if UV is not None:
        ul = me.uv_layers.new(name="UV"); li = np.empty(len(me.loops), int); me.loops.foreach_get("vertex_index", li)
        ul.data.foreach_set("uv", UV[li].ravel())
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    if weld is not None and len(weld):
        bmesh.ops.remove_doubles(bm, verts=[bm.verts[i] for i in sorted(set(weld.ravel().tolist()))], dist=0.012)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if out is not None:
        bm.faces.ensure_lookup_table()
        wrong = [f for f in bm.faces if sum((Vector(out[v.index]) for v in f.verts), Vector()).dot(f.normal) < 0]
        if wrong:
            bmesh.ops.reverse_faces(bm, faces=wrong)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    return ob


def node_mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    return m, nt, bsdf


def set_in(bsdf, key, v):
    if key in bsdf.inputs:
        bsdf.inputs[key].default_value = v


def plaid_image():
    W = 512; x = np.arange(W) / W
    c = np.zeros((W, 3)) + [0.25, 0.33, 0.62]
    for c0, w, rgb in ((0.12, 0.05, [0.55, 0.12, 0.25]), (0.45, 0.025, [0.25, 0.45, 0.3]),
                       (0.62, 0.05, [0.55, 0.12, 0.25]), (0.85, 0.02, [0.85, 0.85, 0.75]), (0.3, 0.1, [0.15, 0.2, 0.42])):
        c[np.abs(x - c0) < w / 2] = rgb
    img = (c[None] + c[:, None]) / 2
    # twill-ish weave: fine diagonal modulation
    yy, xx = np.mgrid[0:W, 0:W]
    img *= (0.92 + 0.08 * (((xx + yy) // 2) % 4 < 2))[..., None]
    im = bpy.data.images.new("plaid", W, W)
    im.pixels.foreach_set(np.concatenate([img, np.ones((W, W, 1))], 2).astype(np.float32).ravel())
    return im


def fabric(name, look, uv_scale, fuzz):
    """Cloth shading: very rough, little specular, sheen at grazing angles, fine fibre bump."""
    m, nt, bsdf = node_mat(name)
    set_in(bsdf, "Roughness", 0.92); set_in(bsdf, "Specular IOR Level", 0.15)
    set_in(bsdf, "Sheen Weight", 0.5); set_in(bsdf, "Sheen Roughness", 0.45)
    uv = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    if look == "denim":
        # indigo twill (2026-12-10, OHESHIO denim photos): dark indigo, worn lighter where the "fade" attribute
        # (details.fade_map, from the pattern) says, with the warp's vertical slub streaks and a fine diagonal twill
        at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "fade"
        sl = nt.nodes.new("ShaderNodeTexNoise"); sl.inputs["Scale"].default_value = 1.0; sl.inputs["Detail"].default_value = 6
        ms = nt.nodes.new("ShaderNodeMapping"); ms.inputs["Scale"].default_value = (700.0, 14.0, 1)
        nt.links.new(uv.outputs["UV"], ms.inputs["Vector"]); nt.links.new(ms.outputs["Vector"], sl.inputs["Vector"])
        mo = nt.nodes.new("ShaderNodeTexNoise"); mo.inputs["Scale"].default_value = 14.0; mo.inputs["Detail"].default_value = 3
        mo.inputs["Roughness"].default_value = 0.4
        nt.links.new(uv.outputs["UV"], mo.inputs["Vector"])
        f1 = nt.nodes.new("ShaderNodeMath"); f1.operation = 'MULTIPLY_ADD'
        mm = nt.nodes.new("ShaderNodeMath"); mm.operation = 'MULTIPLY_ADD'      # mottle 0.55..1.05, not 0..1 (clouds)
        nt.links.new(mo.outputs["Fac"], mm.inputs[0]); mm.inputs[1].default_value = 1.0; mm.inputs[2].default_value = 0.55
        # worn on the folds' ridges, dark in their creases (abrasion): ambient occlusion over 2.5 cm adds to the fade
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.025; ao.samples = 8
        ak = nt.nodes.new("ShaderNodeMath"); ak.operation = 'MULTIPLY_ADD'
        nt.links.new(ao.outputs["AO"], ak.inputs[0]); ak.inputs[1].default_value = float(os.environ.get("DENIM_AO", 0.35))
        ak.inputs[2].default_value = -0.75 * float(os.environ.get("DENIM_AO", 0.35))
        nt.links.new(at.outputs["Fac"], f1.inputs[0]); nt.links.new(mm.outputs["Value"], f1.inputs[1]); nt.links.new(ak.outputs["Value"], f1.inputs[2])
        f2 = nt.nodes.new("ShaderNodeMath"); f2.operation = 'MULTIPLY_ADD'; f2.use_clamp = True
        nt.links.new(sl.outputs["Fac"], f2.inputs[0]); f2.inputs[1].default_value = float(os.environ.get("DENIM_SLUB", 0.34)); nt.links.new(f1.outputs["Value"], f2.inputs[2])
        f3 = nt.nodes.new("ShaderNodeMath"); f3.operation = 'SUBTRACT'; f3.use_clamp = True
        nt.links.new(f2.outputs["Value"], f3.inputs[0]); f3.inputs[1].default_value = 0.11
        # ramp from the studio photos' own denim pixels (2026-12-10, linear): deep indigo 0.007/0.025/0.05 in the creases,
        # median 0.02/0.05/0.10, the palest wear 0.2/0.27/0.33; the old ramp (grey-teal) came out 1.7x too light
        cr = nt.nodes.new("ShaderNodeValToRGB"); cr.color_ramp.elements[0].color = (0.004, 0.015, 0.040, 1)
        cr.color_ramp.elements[1].position = 0.95; cr.color_ramp.elements[1].color = (0.17, 0.24, 0.32, 1)
        for p_, c_ in ((0.30, (0.012, 0.040, 0.082)), (0.62, (0.055, 0.105, 0.165))):     # the photo's p50 and p75
            e_ = cr.color_ramp.elements.new(p_); e_.color = c_ + (1,)
        nt.links.new(f3.outputs["Value"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
        set_in(bsdf, "Sheen Weight", 0.12); set_in(bsdf, "Sheen Tint", (0.7, 0.75, 0.85, 1))
        tw = nt.nodes.new("ShaderNodeTexWave"); tw.wave_type = 'BANDS'; tw.bands_direction = 'DIAGONAL'
        tw.inputs["Scale"].default_value = 420.0
        nt.links.new(uv.outputs["UV"], tw.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = fuzz; bump.inputs["Distance"].default_value = 0.0006
        nt.links.new(tw.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return m
    if look == "plaid":
        tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = plaid_image()
        nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"]); nt.links.new(tx.outputs["Color"], bsdf.inputs["Base Color"])
        set_in(bsdf, "Sheen Tint", (0.8, 0.8, 0.9, 1))
    else:
        rgb = [float(v) for v in look.split(",")]
        bsdf.inputs["Base Color"].default_value = rgb + [1]
        set_in(bsdf, "Sheen Tint", (1, 1, 1, 1))
    # fibres / knit loops: noise bump at two scales (in pattern metres)
    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 900.0; n1.inputs["Detail"].default_value = 4
    n2 = nt.nodes.new("ShaderNodeTexWave"); n2.inputs["Scale"].default_value = 260.0; n2.wave_type = 'BANDS'
    n2.bands_direction = 'Y'
    nt.links.new(uv.outputs["UV"], n1.inputs["Vector"]); nt.links.new(uv.outputs["UV"], n2.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMath"); mix.operation = 'ADD'
    nt.links.new(n1.outputs["Fac"], mix.inputs[0]); nt.links.new(n2.outputs["Fac"], mix.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = fuzz; bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(mix.outputs["Value"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def plain(name, rgb, rough=0.5, spec=0.5, sss=0.0):
    m, nt, bsdf = node_mat(name)
    bsdf.inputs["Base Color"].default_value = list(rgb) + [1]
    set_in(bsdf, "Roughness", rough); set_in(bsdf, "Specular IOR Level", spec)
    if sss:
        set_in(bsdf, "Subsurface Weight", sss); set_in(bsdf, "Subsurface Radius", (0.01, 0.004, 0.002))
    return m


B = np.load(bodyf)
body = mesh_obj("body", B["V"], B["F"])
body.data.materials.append(plain("skin", (0.62, 0.42, 0.32), rough=0.55, spec=0.35, sss=0.15))
# DETAILS="<box_mesh.npz>;<draped.npz>;<chart.json>": the sewn details of the first garment that its chart lists
# ("details": pockets, band_lining, hem_cord; drape/details.py and drape/cords.py)
DET = {}; DM = None
if os.environ.get("DETAILS"):
    import json
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cords, details
    mf_, df_, cf_ = os.environ["DETAILS"].split(";")[:3]
    DET = json.load(open(cf_, encoding="utf-8")).get("details", {}); DM = np.load(mf_)


def lining(name, rgb):
    """shirred lining: woven, dull, fine gathers across the band (bump of vertical waves along the band)."""
    m, nt, bsdf = node_mat(name)
    bsdf.inputs["Base Color"].default_value = list(rgb) + [1]
    set_in(bsdf, "Roughness", 0.6); set_in(bsdf, "Specular IOR Level", 0.3)
    uv = nt.nodes.new("ShaderNodeTexCoord"); wv = nt.nodes.new("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 180.0
    wv.bands_direction = 'X'; wv.inputs["Distortion"].default_value = 3.0
    nt.links.new(uv.outputs["UV"], wv.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.8; bump.inputs["Distance"].default_value = 0.002
    nt.links.new(wv.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def tube(name, pts, rad, mat):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = rad; cu.bevel_resolution = 3
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    sp.points.foreach_set("co", np.c_[pts, np.ones(len(pts))].ravel().astype(np.float32))
    ob = bpy.data.objects.new(name, cu); sc.collection.objects.link(ob); ob.data.materials.append(mat)


for gi, g in enumerate(garments):
    f, look = g.rsplit(":", 1)
    G = np.load(f)
    lin = gi == 0 and "band_lining" in DET
    # with a lined band, slots: 0 / 1 cloth on the original faces (the outside, checked in a render: the solidify
    # shell is the inside), 2 cloth / 3 lining on the shell; the rim (top edge of the band) shows the lining too
    if lin:
        assert np.array_equal(G["F"], DM["F"]), "DETAILS box_mesh faces differ from the draped garment's"
    mi = details.band_faces(DM).astype(int) if lin else None
    fd = None
    if look == "denim":
        assert gi == 0 and DM is not None and len(DM["V"]) == len(G["V"]), "denim needs DETAILS (the fade comes from the pattern)"
        fd = {"fade": details.fade_map(DM)}
    ob = mesh_obj(f"garment{gi}", G["V"], G["F"], UV=G["UV"], weld=G["sew"] if "sew" in G else None, mat_idx=mi, attr=fd)
    # face the cloth away from the body. recalc_face_normals picks a side of an open garment by itself, and on the
    # plus body it picked the inside: the solidify shell (offset +1, along the normals) then grew outwards and the
    # waistband showed its lining on the outside (2026-12-10). Majority vote: folds and the crotch face both ways.
    me_ = ob.data; pn_ = np.zeros(len(me_.polygons) * 3); me_.polygons.foreach_get("normal", pn_); pn_ = pn_.reshape(-1, 3)
    pc_ = np.zeros(len(me_.polygons) * 3); me_.polygons.foreach_get("center", pc_); pc_ = pc_.reshape(-1, 3)
    zs_ = np.round(pc_[:, 2], 2); axz_ = {}
    for z_ in np.unique(zs_):
        sl_ = np.abs(B["V"][:, 2] - z_) < 0.02      # majority vote over all faces: the arms in the slice do not matter
        axz_[z_] = B["V"][sl_, :2].mean(0) if sl_.any() else B["V"][:, :2].mean(0)
    ax_ = np.array([axz_[z_] for z_ in zs_])
    out_ = (((pc_[:, :2] - ax_) * pn_[:, :2]).sum(1) > 0).mean()
    if out_ < 0.5:
        bm_ = bmesh.new(); bm_.from_mesh(me_); bmesh.ops.reverse_faces(bm_, faces=bm_.faces[:]); bm_.to_mesh(me_); bm_.free()
    print(f"garment {gi}: {out_:.2f} of the faces faced outwards" + (", flipped" if out_ < 0.5 else ""), flush=True)
    fab = fabric(f"fab{gi}", look, 10.0, 0.25 if look == "plaid" else 0.35)
    if gi == 0:
        FAB0 = fab
    ob.data.materials.append(fab)
    if lin:
        for mt in (fab, fab, lining("lining", DET["band_lining"])):
            ob.data.materials.append(mt)
    s = ob.modifiers.new("sub", 'SUBSURF'); s.levels = s.render_levels = 1
    t = ob.modifiers.new("thick", 'SOLIDIFY'); t.thickness = 0.0025; t.offset = 1
    if lin:
        t.material_offset = 2; t.material_offset_rim = 2
if DET:
    Vd_ = np.load(df_)["V"]
    if DET.get("hem_cord"):
        fl_ = -float(np.load(os.environ["SHOES"])["sole"]) if os.environ.get("SHOES") else 0.0
        for ci, (pts, rad, rgb) in enumerate(cords.all_cords(mf_, Vd_, B["V"], "loop", fl_)):
            tube(f"cord{ci}", pts, rad, plain(f"cordm{ci}", rgb, rough=0.7, spec=0.3))
    if "pockets" in DET:
        pm = plain("piping", DET["pockets"].get("rgb", [0.03, 0.04, 0.09]), rough=0.75, spec=0.25)
        for ci, pts in enumerate(details.pocket_pipings(DM, Vd_[:len(DM["V"])], B["V"], DET["pockets"])):
            tube(f"piping{ci}", pts, 0.0025, pm)
    if "jeans" in DET:
        st_, pa_, su_ = details.jeans_parts(DM, Vd_[:len(DM["V"])], B["V"], DET["jeans"])
        tm = {}
        def tmat(rgb, kind="thread"):
            key = (kind,) + tuple(rgb)
            if key not in tm:
                tm[key] = plain(f"{kind}{len(tm)}", rgb, rough=0.6 if kind == "thread" else 0.25, spec=0.3 if kind == "thread" else 0.9)
                if kind == "metal":
                    set_in(tm[key].node_tree.nodes["Principled BSDF"], "Metallic", 1.0)
            return tm[key]
        for ci, (pts, rad, rgb) in enumerate(st_):
            tube(f"stitch{ci}", pts, rad, tmat(rgb))
        for ci, (Pp, Fp, rgb) in enumerate(pa_):
            Vg0_ = Vd_[:len(DM["V"])]
            out_p = np.array([np.r_[q[:2] - details.slice_centre(Vg0_, q[2]), 0.0] for q in Pp])
            ob = mesh_obj(f"patch{ci}", Pp, Fp, attr={"fade": np.full(len(Pp), 0.12)}, out=out_p)     # denim patches: lightly worn
            ob.data.materials.append(FAB0 if rgb is None else plain(f"leather{ci}", rgb, rough=0.55, spec=0.35))
            t = ob.modifiers.new("thick", 'SOLIDIFY'); t.thickness = 0.0015; t.offset = -1
        for ci, (pos, n, rad, rgb) in enumerate(su_):
            metal = min(rgb) > 0.5
            bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=rad, location=tuple(pos))
            ob = bpy.context.active_object; ob.name = f"stud{ci}"; ob.scale = (1, 1, 0.35)
            ob.rotation_euler = Vector(tuple(n)).to_track_quat('Z', 'Y').to_euler()
            ob.data.materials.append(tmat(rgb, "metal" if metal else "thread"))
            for p_ in ob.data.polygons:
                p_.use_smooth = True
        # layers (chart "jeans": {"layers": {"band": mm, "fly": mm, "hem": mm}}): where the trousers are more than one
        # cloth thick, a second sheet of the same denim over the draped cloth, lifted by that much, so the waistband,
        # the fly's overlap and the folded hem show their edge as a step (drape/construction.py finds them).
        LY = DET["jeans"].get("layers", {})
        if LY:
            import construction
            Vg_ = Vd_[:len(DM["V"])]; Fg_ = DM["F"]
            vn_ = np.zeros_like(Vg_); fn_ = np.cross(Vg_[Fg_[:, 1]] - Vg_[Fg_[:, 0]], Vg_[Fg_[:, 2]] - Vg_[Fg_[:, 0]])
            for c_ in range(3):
                np.add.at(vn_, Fg_[:, c_], fn_)
            vn_ /= np.linalg.norm(vn_, axis=1, keepdims=True) + 1e-12
            zr_ = np.round(Vg_[:, 2], 2); ax_r = {z_: details.slice_centre(Vg_, z_) for z_ in np.unique(zr_)}
            ctr_ = np.array([np.r_[ax_r[z_], 0.0] for z_ in zr_]); ctr_[:, 2] = Vg_[:, 2]
            vn_ *= np.sign(((Vg_ - ctr_)[:, :2] * vn_[:, :2]).sum(1) + 1e-9)[:, None]     # outwards
            fade_ = details.fade_map(DM)
            masks_ = {"band": np.asarray(DM["bandv"], bool) if "bandv" in DM.files else None,
                      "fly": construction.fly_points(DM, float(os.environ.get("FLY_CM", 4.0)), float(os.environ.get("FLY_DEPTH_CM", 21.0))),
                      "hem": construction.hem_points(DM, float(os.environ.get("HEM_CM", 2.5)))}
            for nm_, mm_ in LY.items():
                m_ = masks_.get(nm_)
                if m_ is None or not m_.any():
                    continue
                Fm_ = Fg_[m_[Fg_].all(1)]; idx_ = np.unique(Fm_); remap_ = -np.ones(len(Vg_), int); remap_[idx_] = np.arange(len(idx_))
                ob = mesh_obj(f"layer_{nm_}", Vg_[idx_] + vn_[idx_] * (0.0025 + mm_ / 1000), remap_[Fm_], UV=DM["UV"][idx_], attr={"fade": fade_[idx_]}, out=vn_[idx_])
                ob.data.materials.append(FAB0)
                s_ = ob.modifiers.new("sub", 'SUBSURF'); s_.levels = s_.render_levels = 1
                t = ob.modifiers.new("thick", 'SOLIDIFY'); t.thickness = 0.0015; t.offset = -1
                print(f"layer {nm_}: {len(Fm_)} faces, {mm_} mm out", flush=True)
        print(f"jeans: {len(st_)} stitch lines, {len(pa_)} patches, {len(su_)} studs", flush=True)
    print("details drawn:", ", ".join(DET), flush=True)
SHOES = os.environ.get("SHOES", "")
sole = 0.0
if SHOES:
    S = np.load(SHOES); sole = float(S["sole"])
    upper_ = (plain("leather", tuple(float(c) for c in os.environ["SHOE_LEATHER"].split(",")), rough=0.45, spec=0.5)
              if os.environ.get("SHOE_LEATHER") else fabric("suede", os.environ.get("SHOE_LOOK", "0.40,0.29,0.16"), 10.0, 0.6))
    derby_ = int(S["part"].max()) >= 2          # make_shoe SHOE_STYLE=derby: rubber sole, welt, laces
    sole_ = plain("rubber", (0.025, 0.018, 0.014), rough=0.7, spec=0.3) if derby_ else plain("crepe", (0.17, 0.11, 0.06), rough=0.85, spec=0.2)
    for pt, mat in ((0, upper_), (1, sole_), (2, plain("welt", (0.03, 0.014, 0.008), rough=0.6, spec=0.35)),
                    (3, plain("lace", (0.035, 0.02, 0.012), rough=0.8, spec=0.2))):
        keep = S["part"] == pt
        if not keep.any():
            continue
        idx = -np.ones(len(keep), int); idx[keep] = np.arange(keep.sum())
        Fp = S["F"][keep[S["F"]].all(1)]; Vp = S["V"][keep]
        ob = mesh_obj(f"shoe{pt}", Vp, idx[Fp], UV=Vp[:, [0, 1]] * 3 + Vp[:, [2, 2]])
        ob.data.materials.append(mat)
        if pt == 0:          # only the leather is rounded; sole, welt and laces keep their edges
            s = ob.modifiers.new("sub", 'SUBSURF'); s.levels = s.render_levels = 1
        if pt == 0 and derby_:   # leather has thickness at the open collar
            t_ = ob.modifiers.new("thick", 'SOLIDIFY'); t_.thickness = 0.003; t_.offset = 1

# studio: seamless floor, big soft key + fill + rim, dim studio world for reflections
# cyclorama: floor curving up into a back wall, so the background is a seamless light studio sweep
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
fl = bpy.context.active_object; me = fl.data
prof = [(y, -sole - 0.001) for y in np.linspace(-6, 1.5, 16)] +        [(1.5 + 1.2 * math.sin(t), -sole - 0.001 + 1.2 * (1 - math.cos(t))) for t in np.linspace(0.1, math.pi / 2, 10)] +        [(2.7, z) for z in np.linspace(1.4, 6, 8)]
Vc, Fc = [], []
for i, (y, z) in enumerate(prof):
    Vc += [(-8, y, z), (8, y, z)]
    if i:
        Fc.append((2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i))
bpy.data.objects.remove(fl, do_unlink=True)
mc = bpy.data.meshes.new("cyc"); mc.from_pydata(Vc, [], Fc)
for p_ in mc.polygons:
    p_.use_smooth = True
fl = bpy.data.objects.new("cyc", mc); sc.collection.objects.link(fl)
fl.data.materials.append(plain("floor", (0.80, 0.80, 0.79), rough=0.9, spec=0.1))
# the backdrop and the lights hang on one rig that turns with the camera, so side and back views get the same studio
# (before, the back camera sat behind the backdrop wall and the side view looked past its edge into black)
rig = bpy.data.objects.new("rig", None); sc.collection.objects.link(rig); fl.parent = rig
def area(name, loc, size, power, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, 'AREA'); ld.size = size; ld.energy = power; ld.color = color
    ob = bpy.data.objects.new(name, ld); sc.collection.objects.link(ob); ob.location = loc
    ob.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    ob.parent = rig
area("key", (-2.2, -3.0, 2.6), 2.5, 900)
area("fill", (2.8, -2.2, 1.4), 3.0, 350, (0.95, 0.97, 1.0))
area("rim", (0.5, 3.2, 2.4), 1.5, 450)
w = sc.world or bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
env = w.node_tree.nodes.new("ShaderNodeTexEnvironment")
hdr = os.path.join(os.path.dirname(bpy.app.binary_path), f"{bpy.app.version[0]}.{bpy.app.version[1]}", "datafiles", "studiolights", "world", "studio.exr")
if os.path.exists(hdr):
    env.image = bpy.data.images.load(hdr)
    w.node_tree.links.new(env.outputs["Color"], w.node_tree.nodes["Background"].inputs["Color"])
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35

sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = int(os.environ.get("SAMPLES", 96))
sc.cycles.use_denoising = True
sc.view_settings.view_transform = os.environ.get('VT', 'AgX')
sc.view_settings.exposure = float(os.environ.get("EXPOSURE", -0.6))
for lk in (os.environ.get("LOOK", "AgX - Punchy"), "Punchy", "None"):
    try:
        sc.view_settings.look = lk; break
    except TypeError:
        pass
print("view look", sc.view_settings.look)
rx, ry = (int(v) for v in os.environ.get("RES", "900,1400").split(","))


def shoot(tag, az, lens=85, cz=0.88, dist=5.6, res=(rx, ry)):
    cd = bpy.data.cameras.new(tag); cd.lens = lens
    cam = bpy.data.objects.new(tag, cd); sc.collection.objects.link(cam)
    cam.location = (dist * math.sin(az), -dist * math.cos(az), cz + 0.15)
    cam.rotation_euler = (Vector((0, 0, cz)) - Vector(cam.location)).to_track_quat('-Z', 'Y').to_euler()
    rig.rotation_euler = (0, 0, az)
    sc.camera = cam; sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = os.path.join(out, f"{tag}.png")
    bpy.ops.render.render(write_still=True)


V = os.environ.get("VIEWS", "front,side,back,feet").split(",")
if "front" in V: shoot("front", 0.0)
if "side" in V: shoot("side", math.pi / 2)
if "back" in V: shoot("back", math.pi)
for v_ in V:                # az<deg>: turned by deg (the shop's three-quarter shots); legs<deg>: hip to floor
    if v_.startswith("az"):
        shoot(v_, math.radians(float(v_[2:])))
    if v_.startswith("legs"):
        shoot(v_, math.radians(float(v_[4:] or 0)), lens=85, cz=0.5, dist=2.9)
if "feet" in V and SHOES: shoot("feet", -0.5, lens=85, cz=0.12, dist=2.4, res=(1200, 900))
if "photo" in V:      # head to mid-thigh, like a shop's front product shot (same distance, longer lens)
    shoot("photo", 0.0, lens=float(os.environ.get("PHOTO_LENS", 180)), cz=float(os.environ.get("PHOTO_CZ", 1.15)), res=(rx, round(rx * 1060 / 900)))
print("DONE")
