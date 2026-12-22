"""Property test of import_result.py: a result of this mesh, fabric, body and code is taken over as it is; one that differs in any
of them, is still moving or has an open seam is refused, and then what was there before is left untouched.
Run: PYTHONPATH=".pylib;drape" python drape/gpu/test_import_result.py [seed]     FAULT=<name of a case> sends the good result instead: must fail"""
import sys, os, json, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]; import garment_steps as gs
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); r = np.random.default_rng(seed); bad = []; d = tempfile.mkdtemp(); out = d + "/out"; tab = json.load(open(os.path.join(HERE, "..", "fabrics.json"), encoding="utf-8")); fabs = [k for k, v in tab.items() if isinstance(v, dict) and not k.startswith("_")]
name, other = r.choice(fabs, 2, replace=False); n = int(r.integers(4, 8)); g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) * 0.01; q = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel(); T = np.r_[np.c_[q, q + n, q + 1], np.c_[q + n, q + n + 1, q + 1]]
V0 = np.r_[np.c_[g[:, 0], 0 * g[:, 0] - 0.1, g[:, 1]], np.c_[g[:, 0], 0 * g[:, 0] + 0.1, g[:, 1]]]; m = n * n; edge = np.arange(n); G = dict(V=V0, F=np.r_[T, T + m], UV=np.r_[g, g + [1, 0]], sew=np.c_[edge, edge + m], shrink=np.zeros(2 * m), pid=np.repeat([0, 1], m)); np.savez(d + "/box.npz", **G)
import ppf_crumple as pc
says = [{}, {"memory": 0.3, "hem": 0.0}][seed % 2]; given = {"memory": pc.MEMORY, "hem": pc.HEM, **says}      # a job that names no share: ppf_crumple.py's own
body = r.normal(size=(50, 3)); np.savez(d + "/body.npz", V=body); V = V0 + r.normal(size=V0.shape) * 0.01; V[edge + m] = V[edge]
good = dict(V=V.astype(np.float32), body=body[:30].astype(np.float32), fabric=json.dumps(dict(tab[name], name=str(name))), code=gs.code_stamp(HERE), steps=gs.code_stamp(HERE, gs.STEPS), mesh=gs.mesh_stamp(G), worn_on="x", moving=1e-5, crumple=json.dumps(given)); np.savez(d + "/job.npz", **says, body=np.stack([body[:30] - 1, body[:30]])); good["job"] = gs.file_stamp(d + "/job.npz")
opened = V.copy(); opened[edge[0]] += 0.01; moved = body[:30] + [0, 0, r.uniform(0.01, 10)]
CASES = {"good": {}, "mesh": {"mesh": "0" * 16}, "code": {"code": "0" * 16}, "steps": {"steps": "0" * 16}, "no steps": {"steps": None}, "job": {"job": "0" * 16}, "moving": {"moving": 0.01}, "fabric": {"fabric": json.dumps(dict(tab[other], name=str(other)))}, "body": {"body": moved}, "part of the body": {"body": good["body"][:int(r.integers(1, 30))]}, "one point of the body": {"body": np.repeat(good["body"][:1], 30, 0)}, "seam": {"V": opened},
         "no creases": {"crumple": None}, "share of creases": {"crumple": json.dumps({**given, "memory": given["memory"] + 0.05})}, "smaller share": {"crumple": json.dumps({**given, "memory": given["memory"] - 0.05})}, "depth of the hem": {"crumple": json.dumps({**given, "hem": 0.022 - given["hem"]})}}
for c in ["good"] + [str(x) for x in r.permutation(list(CASES)[1:])]:
    np.savez(d + "/r.npz", **{k: v for k, v in {**good, **({} if c == FAULT else CASES[c])}.items() if v is not None}); files = [out + "/draped.npz", out + "/fabric_used.json"]; old = [open(f, "rb").read() for f in files if os.path.exists(f)]
    p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "import_result.py"), d + "/r.npz", d + "/box.npz", out, str(name), d + "/body.npz", d + "/job.npz"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if c == "good":
        if p.returncode or np.abs(np.load(files[0])["V"] - V).max() > 1e-6 or json.load(open(files[1]))["body_stamp"] != gs.stamp(body):
            bad.append("a good result was not taken over as it is: " + p.stderr[-300:]); break
    elif p.returncode == 0 or [open(f, "rb").read() for f in files if os.path.exists(f)] != old:
        bad.append(f"seed {seed}: a result with another {c} was " + ("accepted" if p.returncode == 0 else "refused, but the files there were changed"))
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad)); sys.exit(1 if bad else 0)
