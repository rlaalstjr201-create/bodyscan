"""The GPU host's result -> draped.npz where the rest of the pipeline looks for it.
python drape/gpu/import_result.py <result.npz> <box_mesh.npz> <out dir> [<fabric it must have been made with> <fitted.npz of the body it must be worn on> <job.npz it must come from>]
The file says what it was made from (mesh, fabric values, solver files); anything else than what is here is refused.
The two sides of a seam are one line of points in the solver; the result must still have them on one point."""
import sys, os, json
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]; import quality_gate as q
from garment_steps import stamp, mesh_stamp, code_stamp, file_stamp, STEPS
import gate_stamp, ppf_crumple
R, G, out = np.load(sys.argv[1]), dict(np.load(sys.argv[2])), sys.argv[3]; V = R["V"].astype(float); assert "mesh" in R.files and str(R["mesh"]) == mesh_stamp(G), "made from another pattern or mesh"; assert str(R["code"]) == code_stamp(HERE), "made with another solver file or fabric table than the ones here"; assert "steps" in R.files and str(R["steps"]) == code_stamp(HERE, STEPS), "put on by other steps (ppf_garment.py, garment_steps.py) than the ones here"; assert float(R["moving"]) < 5e-4, "not at rest yet"
fab = json.loads(str(R["fabric"])); name = fab["name"]; assert len(sys.argv) < 5 or name == sys.argv[4], f"made with {name}, not {sys.argv[4]}"
if len(sys.argv) > 5:
    far = cKDTree(np.load(sys.argv[5])["V"]).query(R["body"])[0].max(); assert far < 1e-4, f"worn on another body or pose: {far * 100:.1f} cm off"
if len(sys.argv) > 6:
    late = gate_stamp.old(sys.argv[6])
    assert not late, late
    assert "job" in R.files and str(R["job"]) == file_stamp(sys.argv[6]), "made from another job file than " + sys.argv[6]; B = np.load(sys.argv[6])["body"][-1]; assert R["body"].shape == B.shape and np.abs(R["body"] - B).max() < 1e-4, "worn on another body than the job's, or on a part of it"
creased = json.loads(str(R["crumple"])) if "crumple" in R.files else None; assert creased is not None, "not creased: the last step (ppf_crumple.py) did not run"
if len(sys.argv) > 6:
    with np.load(sys.argv[6]) as J:
        ask = {k: float(J[k]) if k in J.files else v for k, v in (("memory", ppf_crumple.MEMORY), ("hem", ppf_crumple.HEM))}
    assert all(k in creased and abs(creased[k] - v) < 1e-9 for k, v in ask.items()), f"creased with {creased}, the job says {ask}"
inv = q.weld_pairs(len(V), G["sew"]); inv = inv[0] if isinstance(inv, tuple) else inv; n = inv.max() + 1; C = np.zeros((n, 3)); np.add.at(C, inv, V); C /= np.maximum(np.bincount(inv, minlength=n), 1)[:, None]
mv = np.linalg.norm(C[inv] - V, axis=1).max(); assert mv < 1e-4, f"a seam is open: {mv * 2000:.0f} mm"
os.makedirs(out, exist_ok=True); [os.remove(p) for p in (out + "/draped.npz", out + "/fabric_used.json") if os.path.exists(p)]; np.savez(out + "/draped.npz", V=C[inv], F=G["F"], UV=G["UV"], sew=G["sew"]); np.savez(out + "/box_mesh.npz", **G)
json.dump({"fabric": fab, "solver": "ppf-contact-solver 2026-12-11", "code": str(R["code"]), "worn_on": str(R["worn_on"]), "body": sys.argv[5] if len(sys.argv) > 5 else "", "body_stamp": stamp(np.load(sys.argv[5])["V"]) if len(sys.argv) > 5 else ""}, open(out + "/fabric_used.json", "w"), indent=1)
print(f"{out}/draped.npz: {len(V)} points, fabric {name}, seams closed by up to {mv * 1000:.1f} mm a side")
