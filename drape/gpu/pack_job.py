"""Panels + body poses -> one small file for the GPU host.
python drape/gpu/pack_job.py <box_mesh.npz> <coarse box_mesh.npz> <pose;pose;pose fitted.npz> <job.npz> [<worn.json> <kind>]
worn.json and kind (tee, knit): how creased the garment is and how its edges end (creased.py).
Both are the same pattern: the coarse one (names c_...) is sewn and dressed, the fine one takes its shape over and settles.
The solver refuses a start with anything touching: left and right panels meet at the centre line, so each side is moved
out by 2 mm (a panel is moved whole: its shape is untouched); the body's mouth and toes cross themselves, so only the
body from the knees to the chin goes along (no tee or sweater reaches further). The cut is at 0.92 of the height: on none of the
26 shop and proxy bodies does the mesh cross itself more often below it than below the 0.912 used before (2026-12-23).
A sleeve starts off the torso panels: where it lay over them, the torso's side stood between the sleeve's front and back
and the under-arm seam could only close by crushing it (cloth here cannot pass through cloth). It begins beside them, rolled round the arm (wrap_sleeve.py)."""
import sys, os, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; from garment_steps import stamp, mesh_stamp, small_hands; import wrap_sleeve, gate_stamp, creased

fine, G = np.load(sys.argv[1]), np.load(sys.argv[2]); B = [np.load(p) for p in sys.argv[3].split(";")]; nm = [str(n) for n in G["names"]]; sl = np.array(["sleeve" in n for n in nm])[G["pid"]]
V = G["V"].copy(); V[:, 0] += np.array([0.002 if n.startswith("left") else -0.002 if n.startswith("right") else 0 for n in nm])[G["pid"]]
b0, F = B[0]["V"], B[0]["F"]; H = np.ptp(b0[:, 2]); top = 0.92 * H; hand = np.abs(b0[:, 0]) > 0.2; keep = ((b0[:, 2] > 0.279 * H) & (b0[:, 2] < top)) | hand
# The arm as it is while the seams close: with the hand drawn together.
arm = small_hands(np.stack([b["V"] for b in B]), H)[0]
for side in ("left", "right"):
    panels_ = [np.nonzero(G["pid"] == i)[0] for e in "fb" for i, n in enumerate(nm) if n.startswith(side) and n.endswith("sleeve_" + e)]
    if not panels_:
        continue
    uppers = [G["UV"][p, 1] > G["UV"][p, 1].max() - 1e-6 for p in panels_]      # the straight edge over the arm
    placed, said = wrap_sleeve.place(V, panels_, uppers, arm, np.abs(V[~sl, 0]).max() + 0.01)
    for p, X in zip(panels_, placed):
        V[p] = X
    print(f"{side} sleeve {said}")
F = F[keep[F].all(1)]; u, inv = np.unique(F, return_inverse=True); F = inv.reshape(F.shape)
assert V[:, 2].max() < top - 0.03, "the garment reaches the cut at the chin"


def panels(G, V, pre):
    names = [str(n) for n in G["names"]]; pid = np.array([nm.index(n) for n in names])[G["pid"]]      # one numbering for both: the order of the panels changes from run to run
    sl = np.array(["sleeve" in n for n in names])
    return {pre + k: v for k, v in dict(V=V, F=G["F"], UV=G["UV"], sew=G["sew"], pid=pid, sleeve=sl[G["pid"][G["F"][:, 0]]], shrink=G["shrink"], back=np.array([n.endswith(("btorso", "sleeve_b")) for n in names])[G["pid"]]).items()}


fn = [str(n) for n in fine["names"]]; assert sorted(fn) == sorted(nm), "the two meshes are not of the same pattern"
for i in range(len(nm)):                              # the same pattern: every panel's box in the flat is the same
    a, b = fine["UV"][fine["pid"] == fn.index(nm[i])], G["UV"][G["pid"] == i]; assert np.abs(np.r_[a.min(0) - b.min(0), a.max(0) - b.max(0)]).max() < 0.002, "the two meshes are not of the same pattern: " + nm[i]
told = creased.asked(sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else {}
np.savez_compressed(sys.argv[4], **told, **panels(fine, fine["V"], ""), **panels(G, V, "c_"), body=np.stack([b["V"][u] for b in B]), BF=F, body_idx=u, mesh=mesh_stamp(fine), worn_on=stamp(B[-1]["V"][u]), height=H, geometry=gate_stamp.stamp())
