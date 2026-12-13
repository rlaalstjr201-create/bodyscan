"""The garment is the size that was ordered, whatever breaks on the way (outside code review, 2026-12-13: a step of fit.sh crashed, fit.sh ended in 0, and the mesh of the size
before went on as the new garment; the quality gate did not look at the chart at all).
(1) quality_gate.size_off: on a made-up garment of random size each of the chart's six sizes and the neck's two is read to 0.3 cm; left and right unequal by as much is seen; one of them changed on the chart by 1.5 cm or more is named, with how far; a chart of
two sizes, or of none, is no answer (999).
(2) fit.sh, with every program it calls played by a stand-in: when one of them crashes, whichever it is and whatever it printed first, with the files of an earlier run lying there, it does not end in 0; when none does, it ends in 0.
Run: PYTHONPATH=".pylib;drape" python drape/test_size_chain.py [seed]     FAULT=blind|mean|nopipe|deafblender|goeson plants a fault"""
import sys, os, json, pathlib, shutil, subprocess, tempfile
import numpy as np
here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here)); import quality_gate as q
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
if FAULT == "mean":      # left and right averaged
    q.worst = lambda v, want: float(np.mean(v))
for case in range(20):
    r = np.random.default_rng(1000 * seed + case); L, sh, ch, hem, sl, ah, cu, nw, nd = r.uniform(50, 80), r.uniform(38, 60), r.uniform(40, 66), r.uniform(40, 66), r.uniform(16, 60), r.uniform(18, 26), r.uniform(8, 20), r.uniform(12, 20), r.uniform(3, 5.5); chart = {"총장": L, "어깨너비": sh, "가슴단면": ch, "밑단단면": hem, "소매길이": sl, "소매통단면": cu}; neck = {"width_cm": nw, "front_depth_cm": nd}; odd = r.uniform(2, 8); UV, pid, names, sew = [], [], [], []
    for s in (1, -1):
        for p in ("ftorso", "btorso"):
            t = np.linspace(0, 1, 20)[:, None]; tip, arm = np.array([s * sh / 2, L - 5]), np.array([s * ch / 2, L - 5 - ah]); hole = tip + t * (arm - tip); hole[-2] = arm - [s * 0.9, 0.02]; inn = np.c_[s * r.uniform(0, min(sh, hem, ch) / 2 - 1, 60), r.uniform(0, L - 6, 60)]; pts = np.r_[hole, [[0, 0], [s * hem / 2, 0], [s * nw / 2, L], [0, L - (nd if p[0] == "f" else 1)]], inn]; a0 = len(np.concatenate(UV)) if UV else 0
            c = np.c_[s * (sl - t[:, 0] * 6), -t[:, 0] * ah]; sleeve = np.r_[c, [[0, 0], [0, -cu]]]; o = r.permutation(len(pts)); back = np.argsort(o); UV += [pts[o], sleeve]; pid += [np.full(len(pts), len(names)), np.full(len(sleeve), len(names) + 1)]; names += [("left_" if s > 0 else "right_") + p, ("left_" if s > 0 else "right_") + "sleeve_" + p[0]]
            k = np.c_[a0 + back[:20], a0 + len(pts) + np.arange(20)]; sew += [k if r.random() < 0.5 else k[:, ::-1]]
    g = (np.concatenate(UV) / 100, np.concatenate(pid), np.concatenate(sew), names); f = (lambda *a: (0.0, "")) if FAULT == "blind" else q.size_off; got = f(*g, {"sizes": {"M": chart}, "neck": neck})
    if got[0] > 0.3:
        bad.append(f"(1) seed {seed} case {case}: cut to the chart, read as {got}")
    k = [*chart][case % 6]; by = r.choice([-1, 1]) * r.uniform(1.5, 12); got = f(*g, {"sizes": {"M": {**chart, k: chart[k] + by}}})
    if abs(got[0] - abs(by)) > 0.3 or not got[1].startswith(k):
        bad.append(f"(1) seed {seed} case {case}: {k} {by:+.1f} cm on the chart, read as {got}")
    k = [*neck][case % 2]; got = f(*g, {"sizes": {"M": chart}, "neck": {**neck, k: neck[k] + by}})
    if abs(got[0] - abs(by)) > 0.3 or not got[1].startswith("neck " + k.split("_")[-2]):
        bad.append(f"(1) seed {seed} case {case}: {k} {by:+.1f} cm, read as {got}")
    X = g[0].copy(); part = "sleeve" if case % 2 else "torso"; was_ = sl if case % 2 else min(hem, sh, ch)      # one side larger by what the other is smaller
    for n_, nm in enumerate(names):
        if part in nm:
            X[g[1] == n_, 0] *= 1 + (1 if nm[0] == "l" else -1) * odd / was_
    if f(X, *g[1:], {"sizes": {"M": chart}, "neck": neck})[0] < 0.9 * odd:
        bad.append(f"(1) seed {seed} case {case}: left {part} {odd:.1f} cm larger, right as much smaller: read as {f(X, *g[1:], {'sizes': {'M': chart}, 'neck': neck})}")
    if min(f(*g, c)[0] for c in ({}, {"sizes": {"S": chart, "M": chart}}, {"sizes": {"M": {}}})) < 999:
        bad.append(f"(1) seed {seed} case {case}: a chart without one size was taken")
bash = next((b for b in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if b and os.path.exists(b)), "bash"); real = pathlib.Path(sys.executable).as_posix()
STAND = '#!/bin/bash\ncase "$1" in -c) exec "%s" "$@";; esac\nprintf "measure\\nstart: raised\\nneck edge\\n"\n[ "$(basename "$1")" = "$CRASH" ] && { echo "Traceback"; exit 1; }\n[ "$(basename "$1")" = prep_tee.py ] && echo new > drape/x_mesh.npz\n[ "$(basename "$1")" = make_tee.py ] && echo new > drape/x.json\n[ -n "$BOX_OUT" ] && echo new > "$BOX_OUT"\nexit 0\n' % real
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t); (t / "drape/out_x").mkdir(parents=True); (t / "bin").mkdir(); src = (here / "fit.sh").read_text(encoding="utf-8"); was = src
    if FAULT == "nopipe":
        src = src.replace("set -o pipefail", "true", 1); assert src != was
    for f, a in {"deafblender": " --python-exit-code 1", "goeson": " || exit 1"}.items():
        if FAULT == f:
            src = src.replace(a, ""); assert src != was
    (t / "drape/fit.sh").write_text(src, encoding="utf-8", newline="\n"); (t / "bin/python").write_text(STAND, encoding="utf-8", newline="\n"); (t / "c.json").write_text(json.dumps({"sizes": {"M": {"총장": 70}}}), encoding="utf-8"); [(t / "drape" / n).write_text("") for n in ("make_tee.py", "prep_tee.py", "prep_tee_box.py")]
    (t / "bin/blender").write_text('#!/bin/bash\nc=0; for a in "$@"; do [ "$was" = --python-exit-code ] && c=$a; was=$a; case "$a" in *.py) s=$(basename "$a");; esac; done\n[ "$s" = "$CRASH" ] && { echo Traceback; exit $c; }\necho "DONE Saved"; exit 0\n', encoding="utf-8", newline="\n")      # as the real one: a script that raises ends in 0 unless told otherwise
    for crash, how in [(c, "MESH_ONLY=1") for c in ("", "make_tee.py", "prep_tee.py", "prep_tee_box.py")] + [(c, "SHOES=auto") for c in ("", "make_shoe.py", "prep_tee_box.py", "sim_blender.py", "measure_drape.py", "diag_seams.py", "render_cycles.py", "side_by_side.py")]:
        [(t / n).write_text("old") for n in ("drape/x.json", "drape/x_mesh.npz", "drape/out_x/box_mesh.npz")]
        p = subprocess.run([bash, "-c", 'export PATH="$(pwd)/bin:$PATH"; chmod +x bin/*; export BLENDER="$(pwd)/bin/blender"; FORCE=1 ' + how + ' bash drape/fit.sh c.json M x'], cwd=t, env=dict(os.environ, CRASH=crash), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if (p.returncode != 0) != bool(crash) or not crash and (t / "drape/out_x/box_mesh.npz").read_text().strip() != "new":
            bad.append(f"(2) {crash or 'no program'} crashed: fit.sh ended in {p.returncode}; {p.stdout[-200:]} {p.stderr[-200:]}")
    (t / "c.json").write_text(json.dumps({"sizes": {"M": {"총장": 70, "밑단립": [7, 40]}}}), encoding="utf-8"); p = subprocess.run([bash, "-c", 'export PATH="$(pwd)/bin:$PATH"; FORCE=1 MESH_ONLY=1 bash drape/fit.sh c.json M x'], cwd=t, env=dict(os.environ, CRASH=""), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode == 0:
        bad.append("(2) a chart with a hem rib but no hem width was dressed without the rib")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
