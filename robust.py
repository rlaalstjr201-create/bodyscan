# How fast does accuracy fall with fewer views and with wrongly assumed turning angles?
import sys, numpy as np, measure as M
run = sys.argv[1]
S = np.load(run + "/surface.npz"); V, F = S["V"], S["F"]
Ht = float(V[:, 2].max() - V[:, 2].min())
zs = np.arange(0.30 * Ht, 0.76 * Ht, M.STEP)
truth = M.standard(zs, M.truth_profile(V, F, zs), Ht)
base = M.Carver(run)
rng = np.random.default_rng(0)
keys = ["hip", "waist", "bust"]
print("views  angle_noise  " + "  ".join(f"{k:>6s}" for k in keys) + "   (error cm)")
for every in (1, 3, 9):
    for sd in (0, 3, 6):
        c = M.Carver.__new__(M.Carver); c.__dict__ = dict(base.__dict__)
        sel = list(range(0, len(base.angles), every))
        c.masks = [base.masks[i] for i in sel]
        c.angles = [base.angles[i] + np.radians(rng.normal(0, sd)) if sd else base.angles[i] for i in sel]
        est = M.standard(zs, c.profile(zs), Ht)
        print(f"{len(sel):5d}  {sd:9d}deg  " + "  ".join(f"{(est[k]-truth[k])*100:+6.1f}" for k in keys))
