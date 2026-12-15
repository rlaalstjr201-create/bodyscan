"""Panels + body poses -> one small file for the GPU host.
python drape/gpu/pack_job.py <box_mesh.npz> <coarse box_mesh.npz> <pose;pose;pose fitted.npz> <job.npz>
Both are the same pattern: the coarse one (names c_...) is sewn and dressed, the fine one takes its shape over and settles.
The solver refuses a start with anything touching: left and right panels meet at the centre line, so each side is moved
out by 2 mm (a panel is moved whole: its shape is untouched); the body's mouth and toes cross themselves, so only the
body from the knees to the chin goes along (no tee or sweater reaches further).
A sleeve starts off the torso panels: where it lay over them, the torso's side stood between the sleeve's front and back
and the under-arm seam could only close by crushing it (cloth here cannot pass through cloth). It is slid out along the arm."""
import sys, os, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; from garment_steps import stamp, mesh_stamp, small_hands
fine, G = np.load(sys.argv[1]), np.load(sys.argv[2]); B = [np.load(p) for p in sys.argv[3].split(";")]; nm = [str(n) for n in G["names"]]; sl = np.array(["sleeve" in n for n in nm])[G["pid"]]
V = G["V"].copy(); V[:, 0] += np.array([0.002 if n.startswith("left") else -0.002 if n.startswith("right") else 0 for n in nm])[G["pid"]]
b0, F = B[0]["V"], B[0]["F"]; H = np.ptp(b0[:, 2]); top = 0.912 * H; hand = np.abs(b0[:, 0]) > 0.2; keep = ((b0[:, 2] > 0.279 * H) & (b0[:, 2] < top)) | hand
sleeve = sl.copy()
# The arm as it is while the seams close: with the hand drawn together. The open hand hangs lower and drew the
# sleeve down with it, until its upper seam closed below the arm (176 cm body, 2026-12-15).
arm = small_hands(np.stack([b["V"] for b in B]), H)[0]
for sd, side in ((1, "left"), (-1, "right")):
    k = sleeve & np.array([n.startswith(side) for n in nm])[G["pid"]]
    if not k.any():
        continue
    c = [b0[np.abs(b0[:, 0] - sd * x) < 0.01].mean(0) for x in (0.30, 0.50)]; d = (c[1] - c[0]) / abs(c[1][0] - c[0][0]); d[1] = 0      # along the arm, 1 m sideways
    out = max((V[~sleeve, 0] * sd).max() + 0.01 - (V[k, 0] * sd).min(), 0); V[k] += out * d
    front = k & (V[:, 1] < 0); near = b0[(b0[:, 0] * sd > (V[k, 0] * sd).min() - 0.03) & (b0[:, 0] * sd < (V[k, 0] * sd).max() + 0.03) & (b0[:, 2] > 1.0), 1]
    V[front, 1] = min(V[front, 1].min(), near.min() - 0.025); V[k & ~front, 1] = max(V[k & ~front, 1].max(), near.max() + 0.025)      # the forearm reaches forward
    S = G["sew"]; S = S[k[S].all(1) & (G["pid"][S[:, 0]] != G["pid"][S[:, 1]])][:, 0]; x, z = V[S, 0] * sd, V[S, 2]; up = z - V[k, 2].mean() > d[2] * (x - (V[k, 0] * sd).mean()); A_, B_ = [-1], [-1]
    for a in np.arange(max(x[up].min(), x[~up].min()), min(x[up].max(), x[~up].max()), 0.02):      # the arm must lie between the two seams of the sleeve
        q_ = arm[(np.abs(arm[:, 0] * sd - a) < 0.012) & (arm[:, 2] > 1.0), 2]
        if len(q_):
            lo, hi = (np.interp(a, x[u_][np.argsort(x[u_])], z[u_][np.argsort(x[u_])]) for u_ in (~up, up)); A_.append(lo - q_.min()); B_.append(q_.max() - hi)
    lift = (max(B_) - max(A_)) / 2; V[k, 2] += lift; miss = (max(A_) + max(B_)) / 2      # up or down until the arm is in the middle
    print(f"{side} sleeve {out * 100:.1f} cm out, {lift * 100:+.1f} up, y {V[front, 1].min():+.2f}..{V[k & ~front, 1].max():+.2f}; arm inside its seams by {-miss * 100:.1f} cm"); assert miss < 0, "the arm is outside the sleeve"
F = F[keep[F].all(1)]; u, inv = np.unique(F, return_inverse=True); F = inv.reshape(F.shape)
assert V[:, 2].max() < top - 0.03, "the garment reaches the cut at the chin"


def panels(G, V, pre):
    names = [str(n) for n in G["names"]]; pid = np.array([nm.index(n) for n in names])[G["pid"]]      # one numbering for both: the order of the panels changes from run to run
    sl = np.array(["sleeve" in n for n in names])
    return {pre + k: v for k, v in dict(V=V, F=G["F"], UV=G["UV"], sew=G["sew"], pid=pid, sleeve=sl[G["pid"][G["F"][:, 0]]], shrink=G["shrink"]).items()}


fn = [str(n) for n in fine["names"]]; assert sorted(fn) == sorted(nm), "the two meshes are not of the same pattern"
for i in range(len(nm)):                              # the same pattern: every panel's box in the flat is the same
    a, b = fine["UV"][fine["pid"] == fn.index(nm[i])], G["UV"][G["pid"] == i]; assert np.abs(np.r_[a.min(0) - b.min(0), a.max(0) - b.max(0)]).max() < 0.002, "the two meshes are not of the same pattern: " + nm[i]
np.savez_compressed(sys.argv[4], **panels(fine, fine["V"], ""), **panels(G, V, "c_"), body=np.stack([b["V"][u] for b in B]), BF=F, body_idx=u, mesh=mesh_stamp(fine), worn_on=stamp(B[-1]["V"][u]), height=H)
