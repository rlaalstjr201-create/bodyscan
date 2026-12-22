"""Cloth on ZOZO's penetration-free solver (st-tech/ppf-contact-solver, Apache-2.0). Runs on the GPU host (Colab), from
the solver's folder, with the solver's own python. Everything in metres, z up. Measured fabric (fabrics.json) -> the
solver's parameters: its membrane energy is, per area and divided by the areal weight rho,
    mu/2 ((|Fu|-1)^2 + (|Fv|-1)^2) + lam/2 (Fu.Fv)^2,   mu = E/(2(1+nu)),  lam = E nu/((1+nu)(1-2nu)),
so mu rho is the stretch stiffness along the threads (N/m) and lam rho the shear stiffness. It has one stretch stiffness
for both threads: the mean of Ew and Ef goes in. Bending: hinges of stiffness 1.28e-5 bend rho |e|^2/(A1+A2);
B = BEND_B * bend * rho, BEND_B found once on a strip against Peirce's cantilever formula (ppf_tests.py fit), never on
a garment (2026-12-12: five strips gave 1.50-1.54 times the first guess 6.4e-6, the same factor for all: 9.6e-6)."""
import json, os, sys
import numpy as np
G = 9.81
BEND_B = float(os.environ.get("BEND_B", 9.6e-6))      # the environment is for the runs that found these two numbers; a garment is


# SEDDI's hinge coefficient k -> textbook bending rigidity B. The three ways its sources write the hinge energy give
# B = 0.75 k (Bridson: k |e|^2/(A1+A2) (angle)^2 / 2), 2.25 k (Grinspun with 1/2) or 4.5 k (Grinspun as printed).
# Which one: ppf_tests.py units, on 13 SEDDI jerseys that are NOT in fabrics.json (2026-12-12): mean |error| of the drape
# coefficient 8.8, 7.1 and 1.4 points. So 4.5.
SEDDI_B = float(os.environ.get("SEDDI_B", 4.5))
SET_BY_HAND = [k for k in ("BEND_B", "SEDDI_B") if k in os.environ]      # not made, and no evidence printed, with either


def params(fab, friction=0.4, conv=None):
    """fab: a dict of fabrics.json (with Bb: SEDDI's coefficients), or textbook values (no Bb). UV x = across
    (courses), UV y = lengthwise (wales). The solver cannot bend softer at 45 deg than between its two threads, so the
    measured 45 deg value goes into the mean over all directions."""
    K, rho = (fab["Ew"] + fab["Ef"]) / 2, fab["rho"]; Gs = 1 / max(4 / fab["Eb"] - 1 / fab["Ew"] - 1 / fab["Ef"], 1 / K)
    r = Gs / K; nu = r / (2 * (1 + r)); E = 2 * (1 + nu) * K / rho
    lo, dif, q = min(fab["Bw"], fab["Bf"]), abs(fab["Bw"] - fab["Bf"]), 1 / (BEND_B * rho)
    if "Bb" in fab:
        lo = max((fab["Bw"] + fab["Bf"] + 2 * fab["Bb"]) / 4 - dif / 2, 0.0); q *= SEDDI_B if conv is None else conv
    return {"model": "baraff-witkin", "young-mod": E, "poiss-rat": nu, "density": rho, "bend": lo * q,
            "bend-warp": max(fab["Bf"] - fab["Bw"], 0) * q, "bend-weft": max(fab["Bw"] - fab["Bf"], 0) * q, "friction": friction}


def two_layers(ob, par, w):
    """the cloth `ob` is two layers held together where w (0..1 at each point) is 1: twice the weight and pull, 8 times the bending, as
    any plate twice as thick. The solver's pull and bending are per weight, so twice the weight is twice of both (ppf_tests.py: hem)"""
    ob.set_param_spatial("density", w, 2 * par["density"])
    for k in ("bend", "bend-warp", "bend-weft"):
        if par[k] > 0:
            ob.set_param_spatial(k, w, 4 * par[k])


def patched():
    """the solver here is ours (build_solver.py): a cloth's rest shape is its UV, not where it stands at the start"""
    import build_solver, subprocess
    exe = "target/cuda/release/ppf-contact-solver"; mark = "target/cuda/release/rest_from_uv.txt"
    assert os.path.exists(mark) and open(mark).read() == build_solver.mark(exe), "run build_solver.py first (or again: its changes are not the ones this solver was built with): the release's solver forgets the pattern at every start"
    usable(subprocess.run([exe, "--probe"], capture_output=True, text=True))


def usable(probe):
    """the GPU program can run here. If not, the solver quietly takes its CPU program, which is the release's, not ours (on
    Kaggle, 2026-12-12: LD_LIBRARY_PATH set without what was in it, nvidia-smi no longer ran)"""
    assert probe.returncode == 0 and "backend: cuda" in probe.stdout and "unusable" not in probe.stdout, "the GPU program cannot run here, and the solver would take the unpatched CPU one: " + (probe.stdout + probe.stderr).strip()[-300:]


def strip(L, W, h):
    nx, ny = int(round(L / h)) + 1, int(round(W / h)) + 1
    g = np.stack(np.meshgrid(np.linspace(0, L, nx), np.linspace(0, W, ny), indexing="ij"), 2).reshape(-1, 2); i = np.arange(nx * ny).reshape(nx, ny); F = []
    for a in range(nx - 1):
        for b in range(ny - 1):
            p, q, r, s = i[a, b], i[a + 1, b], i[a + 1, b + 1], i[a, b + 1]
            F += [(p, q, r), (p, r, s)] if (a + b) % 2 else [(p, q, s), (q, r, s)]
    return g, np.array(F, np.int32)


def solve(name, objs, frames, dt=0.01, setup=None, session_params=(), gravity=G):
    """objs: {name: dict(V, F, UV (per point, or per face corner), pin, par, ref, two)} -> {name: settled points, in the order given}"""
    from frontend import App
    app = App.create(name); sc = app.scene.create()
    for k, o in objs.items():
        app.asset.add.tri(k, np.asarray(o["V"], float), np.asarray(o["F"], np.int32)); ob = sc.add(k); o["ob"] = ob
        if o.get("UV") is not None:
            uv = np.asarray(o["UV"], np.float32); uv = uv[o["F"]] if uv.ndim == 2 else uv; ob.set_uv([u for u in uv])
        if o.get("ref") is not None:      # the shape whose fold angles, times bend_memory.txt, are the unbent ones
            ob.set_bend_rest_vert(np.asarray(o["ref"], float))
        if o.get("pin") is not None:
            o["hold"] = ob.pin([int(i) for i in np.nonzero(o["pin"])[0]]) if np.ndim(o["pin"]) else ob.pin()
        for a, b in o.get("par", {}).items():
            ob.param.set(a, b)
        if o.get("two") is not None:
            two_layers(ob, o["par"], o["two"])
    if setup:
        setup(app, sc, objs)
    sc = sc.build(); se = app.session.create(sc); se.param.set("frames", frames).set("dt", dt).set("fps", round(1 / dt)).set("gravity", [0.0, 0.0, -gravity])
    for a, b in session_params:
        se.param.set(a, b)
    fs = se.build(); fs.start(blocking=True); got = fs.get.vertex(); assert got is not None, "no result"; X = np.asarray(got[0], float)
    return {k: X[np.asarray(sc._map_by_name[k])] for k in objs}, fs
