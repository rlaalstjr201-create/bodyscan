"""Property test for ai_fit_check_outfit.outline_cm: random blobs (ellipses, with or without an 'arm' bar and holes),
moved by s px, must read p95 within s +- 1.5 px; a bar shortened by a few px (a sleeve ending higher) must read
a few px at most, never the arm's length. Usage: python drape/test_outline.py [n]"""
import sys
import numpy as np
src = open(__file__.replace("test_outline.py", "ai_fit_check_outfit.py"), encoding="utf-8").read()
i = src.index("def outline_cm("); j = src.index("\n\n\n", i)
ns = {"np": np, "PX_PER_CM": 1.0}; exec(src[i:j], ns); oc = ns["outline_cm"]
outline_cm = lambda a, b: np.concatenate(oc(a, b))
p95_each = lambda a, b: max(np.percentile(d, 95) for d in oc(a, b))     # how ai_fit_check_outfit decides
n = int(sys.argv[1]) if len(sys.argv) > 1 else 200; bad = 0
for t in range(n):
    rng = np.random.default_rng(t); H, W = 200, 200
    yy, xx = np.mgrid[:H, :W]
    cy, cx, ry, rx = rng.uniform(70, 130), rng.uniform(70, 130), rng.uniform(25, 50), rng.uniform(25, 50)
    m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    if rng.random() < 0.5:                                  # an arm hanging off the side
        x0 = int(cx + rx * 0.8); m[int(cy):int(cy) + 60, x0:x0 + 12] = True
        q_short = m.copy(); q_short[int(cy) + 60 - 4:int(cy) + 60, x0:x0 + 12] = False     # sleeve ends 4 px higher
        d = outline_cm(m, q_short)
        if np.percentile(d, 95) > 2 or d.max() > 5:
            bad += 1; print("seed", t, "short sleeve reads", np.percentile(d, 95), d.max())
    s = int(rng.integers(0, 7)); q = np.roll(m, s, axis=1)
    if rng.random() < 0.5:     # a highlight the AI mask's colour test misses, inside the cloth: must not count
        q[int(cy) - 8:int(cy) + 8, int(cx) - 8:int(cx) + 8] = False
    p95 = np.percentile(outline_cm(m, q), 95)
    if not (s - 1.5 <= p95 <= s + 1.5):
        bad += 1; print("seed", t, "shift", s, "reads p95", p95)
    # one-way mismatch: a 10 x 8 px flap on the sim outline only (8% of its outline, 4% of both) must fail a 3 px gate
    m2 = ((yy - 100) / 40) ** 2 + ((xx - 100) / 40) ** 2 < 1; q2 = m2.copy(); m2[95:105, 139:147] = True
    if p95_each(m2, q2) <= 3:      # read each way 5.3 px; pooled with the matching AI outline it would read 2.2
        bad += 1; print("seed", t, "one-way flap passes:", p95_each(m2, q2))
print(f"{n - bad}/{n} passed")
