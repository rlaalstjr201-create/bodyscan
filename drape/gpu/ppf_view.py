"""A result seen without a texture, on the GPU host: shaded views + how much the cloth is stretched or crushed.
python ppf_view.py <job.npz> <result.npz> <out.png>"""
import sys, numpy as np
from PIL import Image
J, R = np.load(sys.argv[1]), np.load(sys.argv[2]); V, F, UV, B, BF = R["V"].astype(float), J["F"], J["UV"], R["body"].astype(float), J["BF"]
D = np.stack([UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]], 2); X = np.stack([V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]], 2); A = X @ np.linalg.inv(D)
m = np.maximum(*[np.abs(np.linalg.norm(A[:, :, i], axis=1) - 1) for i in (0, 1)]) * 100; print("stretch % p50 p90 p99 max", np.percentile(m, [50, 90, 99, 100]).round(1), "triangles over 10 %:", int((m > 10).sum()), "of", len(F))
SL = J["sleeve"].astype(bool); UV_ = [np.linalg.norm(A[:, :, i], axis=1) - 1 for i in (0, 1)]
for n_, k_ in (("torso", ~SL), ("sleeves", SL)):
    along, around = (UV_[0], UV_[1]) if n_ == "sleeves" else (UV_[1], UV_[0]); print(n_, "length p1 p50 p99 %", (100 * np.percentile(along[k_], [1, 50, 99])).round(1), " round p1 p50 p99 %", (100 * np.percentile(around[k_], [1, 50, 99])).round(1))
back = J["V"][F][:, :, 1].mean(1) > 0; F = F.copy(); F[back] = F[back][:, [0, 2, 1]]      # the back panels are inside out in the job (see ppf_garment)
P = np.r_[V, B]; T = np.r_[F, BF + len(V)]; isb = np.arange(len(T)) >= len(F)
N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); vn = np.zeros_like(P)
for i in range(3):
    np.add.at(vn, T[:, i], N)
for a, b in J["sew"]:
    vn[a] = vn[b] = vn[a] + vn[b]
vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-12


def view(deg, c, h, S=620):
    n = int(S / h * 0.018) + 3; t_ = np.linalg.norm(P[T].mean(1) - c, axis=1) < h; T_, k_ = T[t_], isb[t_]
    r = np.radians(deg); ax = np.array([np.cos(r), np.sin(r), 0]); to = np.array([np.sin(r), -np.cos(r), 0])      # deg 0: from the front
    s = S / h; b = np.linspace(0, 1, n); uv = np.array([(x, y) for x in b for y in b if x + y <= 1]); w_ = np.c_[1 - uv.sum(1), uv]
    q = np.einsum("kj,fjd->fkd", w_, P[T_]).reshape(-1, 3); nn = np.einsum("kj,fjd->fkd", w_, vn[T_]).reshape(-1, 3); k = np.repeat(k_, len(w_))
    u = ((q - c) @ ax * s + S / 2).astype(int); v = (S / 2 - (q[:, 2] - c[2]) * s).astype(int); d = q @ to; ok = (u >= 0) & (u < S) & (v >= 0) & (v < S); u, v, d, nn, k = u[ok], v[ok], d[ok], nn[ok], k[ok]
    o = np.argsort(d); nn = nn / (np.linalg.norm(nn, axis=1)[:, None] + 1e-12); nn *= np.where(nn @ to < 0, -1, 1)[:, None]; L = to * 0.5 + ax * -0.6 + np.array([0, 0, 0.62])
    sh = 0.25 + 0.75 * np.clip(nn @ L / np.linalg.norm(L), 0, 1); col = np.where(k[:, None], [205, 180, 165], [190, 60, 75]) * sh[:, None]; im = np.full((S, S, 3), 235.0); im[v[o], u[o]] = col[o]; return im
c = np.array([0, 0, 1.08]); rows = [[view(a, c, 0.85) for a in (0, 90, 180)], [view(35, np.array([0.17, 0, 1.12]), 0.35), view(-90, c, 0.85), view(-145, np.array([-0.17, 0, 1.12]), 0.35)]]
Image.fromarray(np.vstack([np.hstack(r) for r in rows]).astype(np.uint8)).save(sys.argv[3], quality=88)
