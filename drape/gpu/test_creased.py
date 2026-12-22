"""creased.py and host.sh, without a GPU: python drape/gpu/test_creased.py [seed]
(1) a share in worn.json, 0 among them, is what the job must say; none written, none said; a knit's hem is 0 deep; nonsense is refused;
(2) a job that says anything else than the product does now is out of date, whichever of the two changed;
(3) product_build.py gives pack_job.py the product's worn.json and its kind, and looks before the GPU, before a second upload and before
    a result is taken over;
(4) host.sh with made-up programs: a garment whose crumple fails is not handed over and the answer is not 0; an older one is gone; one
    that succeeds is handed over; a solver on the machine built with other changes than build_solver.py names is replaced by the one that came
    along, one with the same changes is left alone; the share of another run is not touched by setup.
FAULT=zero|hem|blind|open|kept plants a fault: must fail."""
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import creased

FAULT = os.environ.get("FAULT", "")
BASH = os.environ.get("GIT_BASH", r"C:\Program Files\Git\bin\bash.exe")      # not WSL's; as product_build.py


def shares(r, d, bad):
    """(1) and (2)"""
    real = creased.asked
    if FAULT == "zero":
        creased.asked = lambda w, k: {a: b for a, b in real(w, k).items() if b or a == "hem"}
    if FAULT == "hem":
        creased.asked = lambda w, k: {a: b for a, b in real(w, k).items() if a != "hem"}
    if FAULT == "blind":
        creased.old = lambda *_: ""
    says = [(share, kind) for share in (None, 0, 1, round(float(r.uniform(0.01, 0.99)), 3)) for kind in ("tee", "knit")]
    for n, (share, kind) in enumerate(says):
        f = d / f"w{n}.json"
        f.write_text(json.dumps({"worn": []} if share is None else {"creases": share}))
        want = {**({"hem": 0.0} if kind == "knit" else {}), **({} if share is None else {"memory": float(share)})}
        if creased.asked(str(f), kind) != want:
            bad.append(f"(1) {share}, {kind}: {creased.asked(str(f), kind)}")
        np.savez(d / f"j{n}.npz", V=np.zeros(3), **want)
    for a in range(len(says)):
        for b, (_, kind) in enumerate(says):
            if bool(creased.old(d / f"j{a}.npz", d / f"w{b}.json", kind)) != (a != b):
                bad.append(f"(2) a job of {says[a]}, the product says {says[b]}")
    for x in (-0.1, 1.1, "0.3", True, [0.3]):
        (d / "x.json").write_text(json.dumps({"creases": x}))
        try:
            creased.asked(str(d / "x.json"), "tee")
            bad.append(f"(1) creases {x!r} taken")
        except AssertionError:
            pass


def way(bad):
    """(3)"""
    text = (HERE.parent / "product_build.py").read_text(encoding="utf-8")
    pack = next(line for line in text.splitlines() if "pack_job.py {out}" in line)
    if "{shlex.quote(str(d / 'worn.json'))} {kind}\"" not in pack or text.count("creased.old(") != 3 or text.count("if not rep.check(TOLD, not late, late):") != 2:
        bad.append("(3) the product's worn.json and kind do not reach the job, or the job is not looked at again")


def late_job(d, bad):
    """(3) the job of before the share was written: its cloth is not taken over"""
    import product_build as pb
    name, out, told = "m1", "drape/out_m1", []
    for p in (f"products/{name}", out, "drape/gpu/jobs", "viewer"):
        (d / p).mkdir(parents=True)
    (d / out / "box_mesh.npz").write_bytes(b"mesh")
    pb.ROOT, pb.sh = d, lambda cmd, log: (told.append(cmd), (1, "stopped here"))[1]
    old = {"mesh": pb.file_hash(d / out / "box_mesh.npz"), "fabric": "SED-1044"}
    rep = type("Rep", (), {"p": d / f"products/{name}/report.json", "check": lambda self, n, ok, why="": ok})()
    for share, packed in ((0.35, None), (None, 0.35), (0.35, 0.35), (None, None)):
        np.savez(d / f"drape/gpu/jobs/{name}.npz", V=np.zeros(3), **({} if packed is None else {"memory": packed}))
        (d / f"products/{name}/worn.json").write_text(json.dumps({} if share is None else {"creases": share}))
        told.clear()
        pb.steps(rep, name, out, "body.npz", "x", "result.npz", old)
        if bool(told) != (share == packed):
            bad.append(f"(3) the product says {share}, the job {packed}: {'taken over' if told else 'refused'}")


def host(d, bad):
    """(4)"""
    d = pathlib.Path(d)
    here, content, out = d / "j", d / "content", d / "working"
    rel = content / "ppf/ppf-contact-solver-2026-12-11-12-23-linux-x86_64"
    built = rel / "target/cuda/release"
    for p in (here, out, built, rel / "python/bin", d / "bin"):
        p.mkdir(parents=True)
    unix = lambda p: subprocess.run([BASH, "-c", 'cygpath -u "$1" 2>/dev/null || echo "$1"', "_", str(p)], capture_output=True, text=True).stdout.strip()
    text = (HERE / "host.sh").read_text(encoding="utf-8").replace("/content", unix(content)).replace("/kaggle/working", unix(out))
    if FAULT == "open":
        text = text.replace("|| { tail -5 $out/log_$2.txt; cp $2_worn_*film.npz $out/ || true; exit 1; }\n  grep", "|| true\n  grep")
    if FAULT == "kept":
        text = text.replace("!= \"$(cd $here", "= \"$(cd $here")
    (here / "host.sh").write_text(text, encoding="utf-8", newline="\n")
    sh = lambda p, s: (p.write_text("#!/bin/bash\n" + s, encoding="utf-8", newline="\n"), p.chmod(0o755))
    sh(d / "bin/nvidia-smi", "echo GPU-1\n")
    sh(d / "bin/python3", "echo new\n")      # the changes build_solver.py names now
    sh(rel / "python/bin/python3", 'case $1 in *garment.py) echo cloth > $4; echo film > ${4%.npz}_film.npz;; *) [ "$BREAK" ] && exit 1; echo creased > $4;; esac; echo done\n')
    sh(built / "ppf-contact-solver", "echo old\n")
    (d / "new").mkdir()
    sh(d / "new/ppf-contact-solver", "echo new\n")
    (d / "new/rest_from_uv.txt").write_text("rest new", newline="\n")
    with tarfile.open(here / "solver_rest_from_uv.tgz", "w:gz") as z:
        for f in ("ppf-contact-solver", "rest_from_uv.txt"):
            z.add(d / "new" / f, f)
    env = {**os.environ, "PATH": f"{d / 'bin'}{os.pathsep}{os.environ['PATH']}"}
    run = lambda *a, **e: subprocess.run([BASH, str(here / "host.sh"), *a], env={**env, **e}, capture_output=True, text=True)
    solver, share, worn = built / "ppf-contact-solver", rel / "bend_memory.txt", out / "m1_worn.npz"
    for mark, want in (("rest old", "echo new"), ("rest new", "echo mine")):
        (built / "rest_from_uv.txt").write_text(mark, newline="\n")
        sh(solver, "echo mine\n")
        share.write_text("0.35")
        p = run("setup")
        if p.returncode or want not in solver.read_text() or share.read_text() != "0.35":
            bad.append(f"(4) setup over a solver marked {mark}: exit {p.returncode}, {solver.read_text()!r}, share {share.read_text()!r} {p.stderr[-200:]}")
    worn.write_text("older")
    p = run("garment", "m1", "F", BREAK="1")
    if p.returncode == 0 or worn.exists():
        bad.append(f"(4) the crumple failed: exit {p.returncode}, handed over: {worn.exists()}")
    p = run("garment", "m1", "F")
    if p.returncode or not worn.exists() or worn.read_text().strip() != "creased":
        bad.append(f"(4) a good garment: exit {p.returncode}, {p.stderr[-200:]}")


def main(seed):
    bad = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = pathlib.Path(d)
        shares(np.random.default_rng(seed), d, bad)
        way(bad)
        host(d, bad)
        late_job(d / "late", bad)
    print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:8]))
    sys.exit(1 if bad else 0)


main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
