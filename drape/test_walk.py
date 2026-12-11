# Property test for drape/details.py walk() / on_cloth() / to_uv(): jeans parts are placed in cloth as sewn, so
# measuring in from a seam steps over the open darts of the flat pattern.
# Run: PYTHONPATH=".pylib;drape" python drape/test_walk.py [N]
# Properties:
#   1. walk measures cloth: on a random row with random gaps, the cloth from the start end up to the returned x is
#      a (within one sample), the returned x is on cloth, and it never goes back as a grows.
#   2. on the real jeans pattern (drape/out_oheshio_denim_v1/box_mesh.npz, back panels with two darts): at a random
#      depth, a point a in from the side seam is on the cloth, and it is the same point as (cloth width - a) out from
#      the centre seam (within 3 mm, or the two lie on the two edges of one dart: only open pattern between them,
#      which is one point once the dart is sewn).
#   3. a = 0 from the side is on the side seam (sewn front to back), not the centre seam.
# A failure prints the seed and the case.
import sys
import numpy as np
import details

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
fails = 0
dx = 0.001
for sd in range(N):
    rng = np.random.default_rng(sd)
    xs = np.arange(rng.uniform(-0.3, 0), rng.uniform(0.05, 0.3), dx)
    cloth = np.ones(len(xs), bool)
    for _ in range(rng.integers(0, 4)):                     # random gaps (darts)
        i = rng.integers(1, len(xs) - 1); cloth[i:i + rng.integers(5, 40)] = False
    cloth[0] = True
    sgn = rng.choice([-1, 1]); total = cloth.sum() * dx
    prev = None
    for a in np.sort(rng.uniform(0, total - 2 * dx, 5)):
        x = details.walk(xs, cloth, a, sgn)
        i = int(np.argmin(np.abs(xs - x)))
        got = (cloth[:i + 1].sum() if sgn > 0 else cloth[i:].sum()) * dx - dx
        bad = abs(got - a) > dx * 1.01 or not cloth[i] or (prev is not None and sgn * (x - prev) < -1e-12)
        if bad:
            fails += 1; print(f"FAIL seed {sd} walk: sgn {sgn} a {a:.4f} -> x {x:.4f}, cloth walked {got:.4f}, on cloth {cloth[i]}")
            break
        prev = x

M = dict(np.load("drape/out_oheshio_denim_v1/box_mesh.npz"))
for sd in range(N):
    rng = np.random.default_rng(10_000 + sd)
    k, inw = details.panels_for(M, rng.choice(["back", "front"]))[rng.integers(2)]
    uv = M["UV"][M["pid"] == k]; top = uv[:, 1].max()
    d = rng.uniform(1, 25); y = top - d / 100
    xs = np.arange(uv[:, 0].min(), uv[:, 0].max(), 0.001)
    W = details.on_cloth(M, k, xs, y).sum() * 0.001 * 100            # cloth width at that depth, cm
    a = rng.uniform(0, W - 0.5)
    ps = details.to_uv(M, k, inw, [[a, d]], "side")[0]
    pc = details.to_uv(M, k, inw, [[W - a, d]], "centre")[0]
    on = details.on_cloth(M, k, np.array([ps[0]]), ps[1])[0]
    lo, hi = sorted((ps[0], pc[0])); between = details.on_cloth(M, k, np.arange(lo + 0.002, hi - 0.002, 0.001), y)
    if not on or (abs(ps[0] - pc[0]) > 0.003 and between.any()):
        fails += 1; print(f"FAIL seed {10_000 + sd} to_uv: panel {k} d {d:.1f} a {a:.1f} W {W:.1f} side {ps.round(4)} centre {pc.round(4)} on cloth {on}")
    # 3. the side is the side seam: a = 0 from the side lands by points sewn to a panel of the other half (front to
    #    back) at that height. (2 alone is the same with side and centre swapped.)
    fr = {kk: f for kk, f, _, _ in details.panel_info(M)}
    S = M["sew"]; pa, pb = M["pid"][S[:, 0]], M["pid"][S[:, 1]]
    cross = np.array([fr[int(i)] != fr[int(j)] for i, j in zip(pa, pb)])
    sv = np.r_[S[cross & (pa == k), 0], S[cross & (pb == k), 1]]
    sv = sv[np.abs(M["UV"][sv, 1] - y) < 0.02]
    p0 = details.to_uv(M, k, inw, [[0.0, d]], "side")[0]
    if len(sv) and np.linalg.norm(M["UV"][sv] - p0, axis=1).min() > 0.015:
        fails += 1; print(f"FAIL seed {10_000 + sd} side seam: panel {k} d {d:.1f} a=0 at {p0.round(4)}, nearest side-seam point {np.linalg.norm(M['UV'][sv] - p0, axis=1).min():.3f} m away")
print(f"{2 * N} cases, {fails} failing"); sys.exit(1 if fails else 0)
