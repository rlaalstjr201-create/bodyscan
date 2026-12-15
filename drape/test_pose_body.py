"""pose_body.py on the body the garments are shown on (even seeds; in the model's un-turned pose) and on one in its rest pose (odd), for a random lowering of the arm and bend of the elbow:
(1) both elbows are bent by what was asked for (1 deg), left and right the same; (2) no bone of the arm gets longer or shorter (1 mm);
(3) the forearm opens in its own plane: the hand does not swing out sideways (5 deg off the plane the bent arm lay in);
(4) nothing but the arms and the skin about the shoulders moves, the toes neither; (5) without ELBOW the pose is what it was: 42 deg;
(6) the body that is saved, not only its bones: each forearm with its hand is carried whole (2 mm) and, against the upper arm, turned by
what the elbow opened (2 deg), and it has the shape the model has in that pose (1.5 mm; these bodies are the plain model). (Two outside reviews, 2026-12-15: a saved body with the old elbows passed, and the forearm was 8 mm short.)
(7) a straight arm, 1.5 deg, can be asked for; (8) the arm sits on the trunk where the model has it (8 mm; even seeds only: from
its rest to a pose the model leans its trunk by 2 cm, the body keeps its own).
Run: PYTHONPATH=".pylib;drape" python drape/test_pose_body.py [seed]     FAULT=none|twist|one|stale|half|rest|toes|wrap|lift plants a fault"""
import sys, os, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; FAULT = os.environ.get("FAULT", ""); bad = []
RUN = "runs/model160" if seed % 2 else "runs/model160t"; AXES = '{"upperarm01.L":[1,1],"upperarm01.R":[1,-1]}'


def pose(deg, elbow=None):
    """the script as it is run, and its bones: they are printed by a line put after it"""
    src = open(os.path.join(HERE, "pose_body.py"), encoding="utf-8").read()
    if FAULT == "none":
        src = src.replace('if "ELBOW" in os.environ:', "if False:")
    if FAULT == "twist":
        src = src.replace("g /= -np.linalg.norm(g);", "g /= -np.linalg.norm(g); g = g + 0.8 * np.cross(g, [0, 1, 0]);")
    if FAULT == "one":
        src = src.replace('for s in "LR"})', 'for s in "L"})').replace("assert np.abs(np.array(got) - want).max() < 1", "assert True")
    if FAULT == "stale":       # the mesh of the pose before the elbows
        src = src.replace("Vp = run_pose(rot); got =", "run_pose(rot); got =")
    if FAULT == "half":
        src = src.replace("V = d[\"V\"] + w[:, None] * delta", "V = d[\"V\"] + 0.5 * w[:, None] * delta")
    if FAULT == "rest":        # moved from the model's rest, whatever pose the body was in
        src = src.replace("R0 = min(", "R0 = max(")
    if FAULT == "lift":
        src = src.replace("* delta\n", "* (delta + [0, 0, 0.03])\n")
    if FAULT == "toes":
        src = src.replace(" & (d[\"V\"][:, 2] > 0.3 * np.ptp(d[\"V\"][:, 2]))", "")
    if FAULT == "wrap":
        src = src.replace("turns[int(np.argmin([at(t * g) for t in turns]))]", "np.radians(60)")
    assert bool(FAULT) == (src != open(os.path.join(HERE, "pose_body.py"), encoding="utf-8").read()), "the fault was not planted"
    with tempfile.TemporaryDirectory() as t:
        env = dict(os.environ, ARM_AXES=AXES); env.pop("ELBOW", None)
        if elbow is not None:
            env["ELBOW"] = str(elbow)
        code = src.replace("os.path.abspath(__file__)", repr(os.path.join(HERE, "pose_body.py"))) + "\nnp.savez(os.path.join(out, 'bones.npz'), sh=sh, posed=Vp, **{n: run_pose.bones[bones.index(n)][:3, 3] for n in bones})\n"
        r = subprocess.run([sys.executable, "-W", "ignore", "-", RUN, os.path.join(t, "o"), str(deg)], input=code, env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            print(r.stderr[-400:]); return None
        with np.load(os.path.join(t, "o", "fitted.npz")) as d, np.load(os.path.join(t, "o", "bones.npz")) as b:
            return d["V"], d["lab"], {k: b[k] for k in b.files}


def arm(B, s):
    a, e, w = (B[f"{n}.{s}"] for n in ("upperarm01", "lowerarm01", "wrist")); u, f = e - a, w - e
    return u, f, float(np.degrees(np.arccos(u @ f / np.linalg.norm(u) / np.linalg.norm(f))))


def turn(P, Q):
    """the rotation that carries the points P to Q, and how far the worst of them is from being carried whole"""
    p, q = P - P.mean(0), Q - Q.mean(0); U, _, W = np.linalg.svd(p.T @ q); D = np.diag([1, 1, np.sign(np.linalg.det(U @ W))]); R = U @ D @ W; return R, np.linalg.norm(p @ R - q, axis=1).max()


rng = np.random.default_rng(seed); deg, want = round(float(rng.uniform(-30, 32)), 1), round(float(rng.uniform(5, 38)), 1); print(f"seed {seed}: arm {deg}, elbow {want}")
old, new, body, asis = pose(deg), pose(deg, want), np.load(RUN + "/fitted.npz")["V"], pose(0.0)
if seed == 0 and pose(deg, 1.5) is None: bad.append("(7) a straight arm is refused")
if old is None or new is None or asis is None:
    bad.append("(1) the script stopped")
else:
    for s in "LR":
        (u0, f0, b0), (u1, f1, b1) = arm(old[2], s), arm(new[2], s); n = np.cross(u0, f0); n /= np.linalg.norm(n); out = float(np.degrees(np.arcsin(abs(f1 @ n) / np.linalg.norm(f1))))
        print(f"  {s}: {b0:.1f} -> {b1:.1f} deg, upper arm {np.linalg.norm(u1 - u0) * 1000:.2f} mm off, forearm {abs(np.linalg.norm(f1) - np.linalg.norm(f0)) * 1000:.2f} mm longer, {out:.1f} deg out of its plane")
        if abs(b1 - want) > 1: bad.append(f"(1) {s} elbow {b1:.1f}, asked for {want}")
        if abs(np.linalg.norm(f1) - np.linalg.norm(f0)) > 1e-3 or np.linalg.norm(u1 - u0) > 1e-3: bad.append(f"(2) {s} arm changed its length")
        if out > 5: bad.append(f"(3) {s} forearm {out:.1f} deg out of its plane")
        if abs(b0 - 42) > 0.5: bad.append(f"(5) {s} elbow {b0:.1f} without ELBOW")
        a, e, w = (asis[2][f"{n}.{s}"] - asis[2]["sh"] for n in ("upperarm01", "lowerarm01", "wrist")); on = np.isin(new[1], [2, 3]) & (body[:, 0] * a[0] > 0) & (body[:, 2] > 0.5)
        up, fore = (body - a) @ (e - a) / ((e - a) @ (e - a)), (body - e) @ (w - e) / ((w - e) @ (w - e)); U, H = on & (up > 0.45) & (up < 0.7), on & (up > 1.02) & (fore > 0.4)
        (Ru, du), (Rh, dh) = turn(asis[0][U], new[0][U]), turn(asis[0][H], new[0][H])      # against the body saved without any turn: from rest to that pose the fingers move by themselves
        c = float(np.degrees(np.arccos(np.clip((np.trace(Ru.T @ Rh) - 1) / 2, -1, 1))))
        print(f"     saved body: {U.sum()} and {H.sum()} points, forearm and hand whole to {dh * 1000:.1f} mm, upper arm to {du * 1000:.1f}, elbow opened by {c:.1f} deg (asked {42 - want:.1f})")
        gap = new[0][H] - new[2]["posed"][H]; off = np.linalg.norm(gap - gap.mean(0), axis=1).max()
        if off > 1.5e-3: bad.append(f"(6) {s}: the saved forearm is {off * 1000:.1f} mm from the model's in that pose")
        trunk = (new[1] == 0) & (np.abs(body[:, 0]) < 0.08)
        loose = np.linalg.norm(gap.mean(0) - np.median((new[0] - new[2]["posed"])[trunk], axis=0)); print(f"     arm against trunk: {loose * 1000:.1f} mm")
        if loose > 8e-3 and not seed % 2: bad.append(f"(8) {s}: the arm hangs {loose * 1000:.0f} mm off its shoulder")
        if dh > 2e-3 or du > 8e-3 or abs(c - abs(b0 - want)) > 2: bad.append(f"(6) {s}: the saved arm is not the one asked for")
    V, lab, _ = new; arms = np.isin(lab, [2, 3]) & (body[:, 2] > 0.5); from scipy.spatial import cKDTree
    far = cKDTree(body[arms]).query(body)[0] > 0.12; mv = np.linalg.norm(V - body, axis=1)[far].max()
    if mv > 1e-4: bad.append(f"(4) the body moved by {mv * 1000:.1f} mm away from the arms")
print("FAIL " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
