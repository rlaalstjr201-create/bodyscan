# Property test for drape/cords.py on random synthetic cloth (a vertical tube with a bulge, round an inner "body").
# Run: PYTHONPATH=".pylib;drape" python drape/test_cords.py [N]
# Properties, for every point of a cord that hang() walks down from the cloth:
#   1. outside the cloth: no cloth point within 1.2 cm sideways has the cord closer than r - 1 mm in front of it
#      (points more than 1 cm behind the cord are other layers and do not count)
#   2. on or above the floor: z >= floor + r - 1e-6
#   3. a cord: every step is at most 1.5 x DS long, and all numbers are finite
#   rope() (a hem loop that falls and settles): 1 and 2, every segment at most 2 x DS, and its length within 10%
#   (run with ROPE=1; slower)
# A failing case prints its seed; rerun with that seed to reproduce. No shrinking library is installed, so a failure
# is retried with the cord made shorter until it no longer fails, to report the shortest failing length.
import sys
import numpy as np
import cords


def tube(rng):
    R = rng.uniform(0.05, 0.2); b = rng.uniform(-0.03, 0.06); zc = rng.uniform(0.1, 0.9); sw = rng.uniform(0.03, 0.2)
    floor = rng.uniform(-0.05, 0.05)
    nz, nt = 90, 72
    z = np.linspace(floor + rng.uniform(0.0, 0.15), 1.0, nz); t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    Z, T = np.meshgrid(z, t, indexing="ij"); Rz = R + b * np.exp(-((Z - zc) / sw) ** 2)
    V = np.c_[(Rz * np.cos(T)).ravel(), (Rz * np.sin(T)).ravel(), Z.ravel()]
    idx = np.arange(nz * nt).reshape(nz, nt); F = []
    for i in range(nz - 1):
        for j in range(nt):
            a, b_, c, d = idx[i, j], idx[i, (j + 1) % nt], idx[i + 1, (j + 1) % nt], idx[i + 1, j]
            F += [(a, b_, c), (a, c, d)]
    BV = np.c_[(0.6 * R * np.cos(T)).ravel(), (0.6 * R * np.sin(T)).ravel(), Z.ravel()]
    return V, np.array(F), BV, floor


def violations(S, P, r):
    bad = []
    for k, p in enumerate(P):
        if not np.isfinite(p).all():
            return [(k, "not finite")]
        if p[2] < S.floor + r - 1e-6:
            bad.append((k, f"below floor by {(S.floor + r - p[2]) * 1000:.2f} mm"))
        near = np.nonzero(((S.V - p) ** 2).sum(1) < 0.03 ** 2)[0]
        if len(near):
            h = ((p - S.V[near]) * S.out[near]).sum(1)
            lat = np.linalg.norm((p - S.V[near]) - h[:, None] * S.out[near], axis=1)
            m = (lat < 0.012) & (h > -0.01)
            if m.any() and h[m].min() < r - 0.001:
                bad.append((k, f"inside the cloth: {(r - h[m].min()) * 1000:.2f} mm too close"))
    st = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if len(st) and st.max() > cords.DS * 1.5:
        bad.append((int(st.argmax()), f"step {st.max() * 1000:.2f} mm"))
    return bad


def case(seed, length=None):
    rng = np.random.default_rng(seed)
    V, F, BV, floor = tube(rng)
    S = cords.Surface(V, BV, F, floor)
    r = rng.uniform(0.0012, 0.005); L = length if length is not None else rng.uniform(0.05, 0.6)
    a = rng.uniform(0, 2 * np.pi); side = np.array([np.cos(a), np.sin(a), 0.0])
    i0 = rng.integers(len(V)); p0 = S.push(V[i0] + S.out[i0] * r, r)
    P = cords.hang(S, p0, L, r, side)
    return violations(S, P, r), L


def rope_case(seed):
    rng = np.random.default_rng(seed)
    V, F, BV, floor = tube(rng)
    S = cords.Surface(V, BV, F, floor)
    r = 0.0016; L = rng.uniform(0.06, 0.2); n = int(L / cords.DS)
    i0 = rng.integers(len(V)); p = S.push(V[i0] + S.out[i0] * r, r)
    t = np.linspace(0, 2 * np.pi, n); R = L / (2 * np.pi)
    P0 = p + np.c_[R * np.sin(t), 0 * t, -R * (1 - np.cos(t))]
    P = cords.rope(S, P0, [0, n - 1], r, iters=300)
    bad = [b for b in violations(S, P, r) if not b[1].startswith("step")]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L0 = np.linalg.norm(np.diff(P0, axis=0), axis=1).sum()
    if seg.max() > 2 * cords.DS:
        bad.append((int(seg.argmax()), f"segment {seg.max() * 1000:.1f} mm"))
    if abs(seg.sum() - L0) > 0.1 * L0:
        bad.append((0, f"length {seg.sum() * 100:.1f} cm of {L0 * 100:.1f}"))
    return bad


if __name__ == "__main__" and __import__("os").environ.get("ROPE") == "1":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    f = 0
    for sd in range(N):
        b = rope_case(sd)
        if b:
            f += 1; print(f"FAIL rope seed {sd}: {b[:3]}")
    print(f"{N} rope cases, {f} failing"); sys.exit(1 if f else 0)

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seeds = [int(sys.argv[2])] if len(sys.argv) > 2 else range(N)
    fails = 0
    for sd in seeds:
        bad, L = case(sd)
        if bad:
            fails += 1
            lo = L
            for L2 in np.linspace(cords.DS * 2, L, 12):      # shortest failing length
                if case(sd, L2)[0]:
                    lo = L2; break
            print(f"FAIL seed {sd}: cord {L * 100:.1f} cm (fails from {lo * 100:.1f} cm): {bad[:3]}")
            if fails >= 5:
                break
    print(f"{len(list(seeds)) if not isinstance(seeds, range) else N} cases, {fails} failing")
    sys.exit(1 if fails else 0)
