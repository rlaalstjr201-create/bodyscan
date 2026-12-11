# Property test for drape/dress_body.py on random synthetic bodies and trousers.
# Run: PYTHONPATH=".pylib;drape" python drape/test_dress_body.py [N] [seed0]
# Body: a closed vertical tube (torso, label 0) with a random dent at the back (a "cleft") and random bulges; the arm
# label (2) on a band of columns. Trousers: an open tube round it, a random stand-off 0.5..3 cm, that bridges the dent.
# Properties (property 4 is in legs()):
#   1. no covered point (torso/legs, 2 cm or more from the trousers' open top and bottom) ends inside the trousers:
#      its radius is at least the trousers' radius at the same height and angle (exact, from the trousers' formula)
#      minus 1 mm; the full GAP is property 3
#   3. no trousers point stands outside the dressed body: along the horizontal ray from the axis through each trousers
#      point (600 sampled), the dressed body's outermost crossing is at least the trousers' radius + 1 mm (the
#      dressed surface between two body points can cut a narrow ridge's GAP, but never the ridge itself); the trousers carry a
#      random ridge (a side seam 0.5..2.5 cm proud, 2..3 trousers columns wide)
#   2. arm/head points and points above the trousers' top do not move; all numbers are finite
# A failing case prints its seed; rerun with that seed to reproduce.
import sys
import numpy as np
import dress_body as db


def grid(R, z, nt=64):
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False); Z, T = np.meshgrid(z, t, indexing="ij")
    Rv = R(Z, T); V = np.c_[(Rv * np.cos(T)).ravel(), (Rv * np.sin(T)).ravel(), Z.ravel()]
    nz = len(z); idx = np.arange(nz * nt).reshape(nz, nt); F = []
    for i in range(nz - 1):
        for j in range(nt):
            a, b, c, d = idx[i, j], idx[i, (j + 1) % nt], idx[i + 1, (j + 1) % nt], idx[i + 1, j]
            F += [(a, b, c), (a, c, d)]
    return V, np.array(F), T.ravel()


def case(rng):
    R0 = rng.uniform(0.08, 0.16); dent = rng.uniform(0, 0.03); dw = rng.uniform(0.1, 0.4)
    bul = rng.uniform(-0.01, 0.02); zt = rng.uniform(0.5, 0.9); off = rng.uniform(0.005, 0.03)
    body_R = lambda Z, T: R0 + bul * np.sin(3 * T + Z * 7) - dent * np.exp(-((T - np.pi / 2) / dw) ** 2)
    BV, BF, T = grid(body_R, np.linspace(0, 1.2, 70))
    lab = np.zeros(len(BV), int); lab[(np.abs(T - 3 * np.pi / 2) < 0.2) & (BV[:, 2] > 0.3)] = 2   # an "arm" strip
    rh = rng.uniform(0.005, 0.025); rt = rng.uniform(0, 2 * np.pi); ntj = int(rng.integers(48, 96))
    rw = rng.uniform(2, 3) * 2 * np.pi / ntj          # 2..3 trousers columns wide: the mesh holds what the formula says
    ridge = lambda T: rh * np.exp(-((np.angle(np.exp(1j * (T - rt)))) / rw) ** 2)
    jr = lambda Z, T: R0 + bul * np.sin(3 * T + Z * 7) + off + ridge(T)      # bridges the dent; a side-seam ridge
    J, JF, _ = grid(jr, np.linspace(0, zt, 60), nt=ntj)
    return BV, BF, lab, J, JF, jr


def check(seed):
    rng = np.random.default_rng(seed); BV, BF, lab, J, JF, jr = case(rng)
    D, mv = db.dress(BV, BF, lab, J, JF)
    X = BV + D
    if not np.isfinite(X).all():
        return "non-finite"
    import trimesh
    from scipy.spatial import cKDTree
    Jn = trimesh.Trimesh(J, JF, process=False).vertex_normals.copy()
    _, ib = cKDTree(BV).query(J); Jn *= np.sign(((J - BV[ib]) * Jn).sum(1))[:, None]
    th = np.arctan2(X[:, 1], X[:, 0]); s = np.hypot(X[:, 0], X[:, 1]) - jr(X[:, 2], th)
    cov = np.isin(lab, [0, 4, 5]) & (X[:, 2] < J[:, 2].max() - 0.02) & (X[:, 2] > J[:, 2].min() + 0.02)
    bad = cov & (s < -0.001)
    if bad.any():
        k = np.nonzero(bad)[0][np.argmin(s[bad])]
        return f"{bad.sum()} covered points inside: worst {s[k] * 1000:.1f} mm at z {BV[k, 2]:.2f}"
    # dressed body's radius along the horizontal ray from the axis through each trousers point (ray-triangle test)
    nt = 64; armc = (lab == 2).reshape(-1, nt).any(0)                  # columns with the arm strip: not pushed
    Jl = J[(J[:, 2] < J[:, 2].max() - 0.02) & (J[:, 2] > 0.02)]
    tj = np.arctan2(Jl[:, 1], Jl[:, 0]) % (2 * np.pi); cj = (tj / (2 * np.pi / nt)).astype(int)
    near_arm = np.zeros(nt, bool)
    for sh in range(-3, 4):
        near_arm |= np.roll(armc, sh)                                  # faces touching the arm strip are left out
    Jl = Jl[~near_arm[cj] & ~near_arm[(cj + 1) % nt]]
    Jl = Jl[np.random.default_rng(seed).choice(len(Jl), min(len(Jl), 600), replace=False)]
    keepF = np.isin(lab, [0, 4, 5])[BF].all(1); Tr = X[BF[keepF]]
    rad = np.full(len(Jl), -np.inf)
    for q, p0 in enumerate(Jl):
        o = np.array([0, 0, p0[2]]); dvec = np.r_[p0[:2], 0]; dvec /= np.linalg.norm(dvec)
        e1 = Tr[:, 1] - Tr[:, 0]; e2 = Tr[:, 2] - Tr[:, 0]; h = np.cross(dvec, e2); a_ = (e1 * h).sum(1)
        ok = np.abs(a_) > 1e-12; fa = np.where(ok, 1 / np.where(ok, a_, 1), 0); sv = o - Tr[:, 0]
        u = fa * (sv * h).sum(1); qv = np.cross(sv, e1); v = fa * (qv @ dvec); tt = fa * (qv * e2).sum(1)
        hit = ok & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (tt > 0)   # rays along an edge count
        if hit.any():
            rad[q] = tt[hit].max()
    sj = np.hypot(Jl[:, 0], Jl[:, 1]) - rad
    if (sj > -0.001).any():
        w = np.argmax(sj)
        return f"{(sj > -0.001).sum()} trousers points outside the dressed body: worst {sj[w] * 1000:+.1f} mm at z {Jl[w, 2]:.2f}"
    still = ~np.isin(lab, [0, 4, 5]) | (BV[:, 2] > J[:, 2].max() + 0.01)
    if np.abs(D[still]).max() > 0:
        return f"uncovered points moved {np.abs(D[still]).max() * 1000:.1f} mm"
    return None


def legs(seed):
    """property 4: two legs, each in its own trouser leg (0.3..3 cm between the trouser legs): no leg point is pushed more than its own
    trouser leg's stand-off + GAP + 1 cm (the inside of one trouser leg must not push the other leg across)"""
    rng = np.random.default_rng(10_000 + seed)
    R = rng.uniform(0.05, 0.08); off = rng.uniform(0.005, 0.03)
    gapx = 2 * off + rng.uniform(0.003, 0.03)          # the two trouser legs do not overlap each other
    Vs, Fs, labs, Js, JFs, k = [], [], [], [], [], 0; kj = 0
    for sx in (-1, 1):
        cx = sx * (R + gapx / 2)
        V, F, _ = grid(lambda Z, T: R + 0 * Z, np.linspace(0, 0.8, 40), nt=40); V[:, 0] += cx
        J, JF, _ = grid(lambda Z, T: R + off + 0 * Z, np.linspace(0, 0.7, 40), nt=48); J[:, 0] += cx
        Vs.append(V); Fs.append(F + k); labs.append(np.full(len(V), 4 if sx < 0 else 5)); k += len(V)
        Js.append(J); JFs.append(JF + kj); kj += len(J)
    BV, BF, lab, J, JF = np.vstack(Vs), np.vstack(Fs), np.concatenate(labs), np.vstack(Js), np.vstack(JFs)
    D, _ = db.dress(BV, BF, lab, J, JF)
    worst = np.linalg.norm(D, axis=1).max()
    if worst > off + db.GAP + 0.01:
        return f"a leg point pushed {worst * 100:.1f} cm (stand-off {off * 100:.1f} cm, legs {gapx * 100:.1f} cm apart)"
    return None


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    fails = [(s, r) for s in range(s0, s0 + N) if (r := check(s) or legs(s))]
    for s, r in fails[:5]:
        print(f"FAIL seed {s}: {r}")
    print(f"{N - len(fails)}/{N} passed")
    sys.exit(1 if fails else 0)
