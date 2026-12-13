"""What lies on the cloth, on random made-up cases whose truth is known:
(1) turned_edge.stand_out: every point moves outwards along its normal by what the height picture says there (0.15 mm), a seam's two sides stay together, nothing moves inwards;
(2) cloth_pieces.grain: cloth lighter in places is higher there, 0.1 mm between low and high whatever the contrast, stripes of light 2 cm wide and more make little (under 0.04 mm), even cloth none;
(3) cloth_pieces.stiff_patch: on cloth pulled askew, stretched and turned any way in space the patch has its own lengths (1 %) and its centre stays;
(4) cloth_pieces.clean_rim: a light label photographed blurred on dark cloth has its own colour up to its edge, and the edge stays where it was (0.6 px);
(5) pair.count: views won, lost and drawn are counted from the new one's side, and who says one side to all is not counted; pair.answer files an answer once, and only to the set of pictures it was given for;
(6) cloth_pieces.gaussian_filter: scipy's numbers (1e-9), whatever the blur, the picture's kind and its size;
(7) cloth_pieces.nearest: the nearest point and its distance as by trying them all, inf beyond `within`;
(8) cloth_pieces.label_piece: a plain label in a patch of shade 4 to 7 cm wide is as bright against its cloth as against the cloth right beside it (8 %).
Run: PYTHONPATH=".pylib;drape" python drape/test_stand_out.py [seed]     FAULT=inward|gap|deep|light|stuck|haze|swap|anyset|short|far|wide plants a fault"""
import sys, os, json, pathlib, tempfile
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import turned_edge as te, cloth_pieces as cp, pair
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
for case in range(30):
    r = np.random.default_rng(1000 * seed + case); s = f"seed {seed} case {case}: "
    # (1) a sheet of two panels sewn at x = 0, each with its own place in the picture
    n = int(r.integers(15, 30)); y, x = (q.ravel() for q in np.mgrid[:n, :n] / (n - 1)); H = gaussian_filter(r.normal(0, 1, (200, 300)), 12); H = H / H.std() * 0.08; uv = np.r_[np.c_[0.05 + 0.4 * x, 0.1 + 0.8 * y], np.c_[0.55 + 0.4 * x, 0.1 + 0.8 * y]]
    V = np.r_[np.c_[-0.3 * x, 0.2 * np.sin(3 * x) * 0, 0.3 * y], np.c_[0.3 * x, 0 * x, 0.3 * y]]; N = np.tile([0.0, 1.0, 0.0], (len(V), 1)); W = te.stand_out(V, N, uv, H); m = (W - V) @ [0, 1, 0]
    if FAULT == "inward": m = m - 0.001
    if FAULT == "gap": m = m + 0.0002 * (np.arange(len(m)) >= n * n)
    i = np.clip(np.round(np.c_[(1 - uv[:, 1]) * 200 - 0.5, uv[:, 0] * 300 - 0.5]).astype(int), 0, [199, 299]); want = np.maximum(H[i[:, 0], i[:, 1]], 0) / 100; seam = np.r_[x, x] == 0; a, b = m[:n * n][x == 0], m[n * n:][x == 0]
    if np.abs(m - want)[~seam].max() > 1.5e-4 or m.min() < 0 or np.abs(a - b).max() > 1e-9 or np.abs(a - (want[:n * n][x == 0] + want[n * n:][x == 0]) / 2).max() > 1.5e-4:
        bad.append(s + f"(1) up to {1000 * np.abs(m - want)[~seam].max():.2f} mm off, {1000 * m.min():.2f} mm inwards, the seam open by {1000 * np.abs(a - b).max():.2f}")
    # (2)
    col = r.uniform(30, 200, 3); g = gaussian_filter(r.normal(0, 1, (240, 240)), 1.2); g /= g.std(); k = r.uniform(0.04, 0.15); wave = 1 + 0.15 * np.sin(2 * np.pi * np.arange(240) / r.uniform(48, 120)); h = cp.grain((1 + k * g)[..., None] * col, 24) * (3 if FAULT == "deep" else 1); hw = cp.grain((wave * (1 + 0.05 * g))[..., None] * col, 24) + (0.005 * (wave - 1) / 0.15 if FAULT == "light" else 0)
    along = np.abs(np.median(hw, 0)).max(); p = np.ptp(np.quantile(h, [0.05, 0.95]))
    if np.corrcoef(h.ravel(), g.ravel())[0, 1] < 0.8 or not 0.0085 < p < 0.0115 or along > 0.004 or np.abs(cp.grain(np.ones((60, 60, 1)) * col, 24)).max() > 1e-9:
        bad.append(s + f"(2) {10 * p:.2f} mm between low and high, {10 * along:.2f} mm from the light alone")
    # (3)
    at = r.uniform(-20, 20, 2); uv3 = at + r.uniform(-4, 4, (80, 2)); U = np.array([[r.uniform(0.95, 1.1), r.uniform(-0.3, 0.3)], [0, r.uniform(0.95, 1.1)]]); Q = np.linalg.qr(r.normal(0, 1, (3, 3)))[0][:, :2]; worn = lambda q: (q - at) @ U.T @ Q.T + [3, 1, 2]
    q = at + r.uniform(-3, 3, (40, 2)); X, Y = (q[:, 0], q[:, 1]) if FAULT == "stuck" else cp.stiff_patch(q[:, 0], q[:, 1], at, uv3, worn(uv3)); on = np.c_[X, Y]; d1, d2 = np.linalg.norm(on[1:] - on[:-1], axis=1), np.linalg.norm(worn(q)[1:] - worn(q)[:-1], axis=1); c = np.hypot(*(np.array(cp.stiff_patch(at[0], at[1], at, uv3, worn(uv3))) - at))
    if np.abs(d1 / d2 - 1).max() > 0.01 or c > 1e-6:
        bad.append(s + f"(3) lengths on the patch {100 * np.abs(d1 / d2 - 1).max():.0f} % off, its centre moved {c:.2f} cm")
    # (4)
    hh, ww = int(r.integers(30, 60)), int(r.integers(50, 90)); z = np.zeros((100, 130), bool); z[20:20 + hh, 20:20 + ww] = True; own, dark = r.uniform(180, 250, 3), r.uniform(10, 60, 3); bl = r.uniform(0.8, 1.6); m4 = gaussian_filter(z.astype(float), bl)[..., None]; b = own * m4 + dark * (1 - m4)
    o, solid = (b, m4[..., 0]) if FAULT == "haze" else cp.clean_rim(b, m4[..., 0], 3 * bl); seen = solid > 0.5; off = (seen != z).sum() / (2 * (hh + ww)); shade = np.abs(o[seen] - own).max()
    if off > 0.6 or shade > 6 or np.quantile(solid[z], 0.01) < 0.4:
        bad.append(s + f"(4) the label's colour {shade:.0f} off at its rim, the rim {off:.2f} px off")
    # (5)
    side = [str(q) for q in r.permutation(["left"] * 3 + ["right"] * 3)]; res = r.choice(["won", "lost", "same"], 6); res[:2] = ["won", "same"]; oth = {"left": "right", "right": "left"}; ans = {str(k + 1): (v if e == "won" else oth[v] if e == "lost" else "same") for k, (v, e) in enumerate(zip(side, res))}; got = pair.count(side, ans); got = got[::-1] if FAULT == "swap" else got
    if tuple(got) != tuple(int((res == e).sum()) for e in ("won", "lost", "same")):
        bad.append(s + f"(5) {list(res)} counted as {got}")
    try:
        with tempfile.TemporaryDirectory() as t5:
            pair.EV = pathlib.Path(t5); (pair.EV / "pair_x_key.json").write_text(json.dumps({"new": side, "page": "x", "set": "a1"})); filed = 0
            for id_ in ("b2", None, "a1", "a1"):
                (pair.EV / "a.json").write_text(json.dumps({**ans, "set": id_}))
                if FAULT == "anyset":
                    (pair.EV / "pair_x_key.json").write_text(json.dumps({"new": side, "page": "x", "set": id_ or "c"})); (pair.EV / "a.json").write_text(json.dumps({**ans, "set": id_ or "c"}))
                try:
                    pair.answer("x", str(pair.EV / "a.json")); filed += 1
                except SystemExit:
                    pass
            if filed != 1 or len(json.loads((pair.EV / "pairs.json").read_text(encoding="utf-8"))) != 1:
                bad.append(s + f"(5) {filed} of four answers filed, one was to this set and new")
        pair.count(side, {str(k + 1): "left" for k in range(6)}); bad.append(s + "(5) six times left was counted as a judgement")
    except SystemExit:
        pass
    # (6)
    a6 = r.normal(0, 1, tuple(int(v) for v in r.integers(5, 90, 2))).astype(r.choice([np.float64, np.float32])); sg = r.uniform(0.3, 12); g6 = cp.gaussian_filter(a6, sg * (0.97 if FAULT == "short" else 1)); e6 = np.abs(g6 - gaussian_filter(a6, sg)).max()
    if e6 > (1e-9 if a6.dtype == np.float64 else 1e-5) or g6.dtype != a6.dtype:
        bad.append(s + f"(6) blur {sg:.1f} on {a6.shape} {a6.dtype}: {e6:.1e} off scipy's")
    # (8)
    c8 = r.uniform(60, 200, 3); k8 = r.uniform(0.6, 0.85); px8 = 20; yy, xx = np.mgrid[:260, :300]; t8 = (abs(yy - 130) < 28) & (abs(xx - 150) < 34); sh = 1 - r.uniform(0.15, 0.35) * np.exp(-((np.hypot(yy - 130, xx - 150) / (px8 * r.uniform(4, 7))) ** 4)); p8 = np.where(t8[..., None], k8 * c8, c8) * sh[..., None] * (1 + r.normal(0, 0.02, (260, 300, 1)))
    z8, _ = cp.label_piece(p8 * (np.where(t8, 0.8, 1)[..., None] if FAULT == "wide" else 1), t8, np.ones(t8.shape, bool), c8, px8); got8 = np.median(z8[t8], 0).mean() / (k8 * c8.mean())
    if abs(got8 - 1) > 0.08:
        bad.append(s + f"(8) the label is {got8:.2f} times as bright as it should be")
    # (7)
    pts = r.uniform(0, 10, (40, 2)); X7, Y7 = r.uniform(-5, 15, (2, 12, 17)); reach = r.uniform(1, 4); d7, i7 = cp.nearest(pts, X7, Y7, reach * (2 if FAULT == "far" else 1)); all7 = np.hypot(X7[..., None] - pts[:, 0], Y7[..., None] - pts[:, 1]); ok7 = all7.min(2) < reach
    if np.abs(d7 - all7.min(2))[ok7].max(initial=0) > 1e-9 or (i7 != all7.argmin(2))[ok7].any() or np.isfinite(d7[~ok7]).any() or i7.max() >= len(pts):
        bad.append(s + f"(7) nearest within {reach:.1f}: {np.isfinite(d7[~ok7]).sum()} found beyond it")
print("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad[:6])); sys.exit(1 if bad else 0)
