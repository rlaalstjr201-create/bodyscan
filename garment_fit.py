"""Size chart vs captured body: how a garment will fit, per size and per part (step 1 of the virtual fitting).
Body: a fitted Anny body (fitted.npz, rest pose, metres). Garment: a JSON size chart as Korean shops list it
(flat measurements in cm: 단면 = half circumference).
Usage: python garment_fit.py <run_dir> <chart.json> [size]
Chart JSON: {"name": ..., "category": "top" | "bottom", "stretch": "none" | "some" | "high",
             "sizes": {"M": {"총장": 62, "어깨너비": 40, "가슴단면": 50, "소매길이": 20}, ...}}
Bottoms use 허리단면, 엉덩이단면, 허벅지단면, 밑위, 총장 (and optionally 밑단단면).
Optional: "waist": "elastic" (banding waist, listed relaxed; stretches ~40%), "rise_guess": cm used when 밑위 is
missing (marked 추정 in the output).
"""
import sys, os, json
import numpy as np
import measure as M

HERE = os.path.dirname(os.path.abspath(__file__))


def body_dims(V, F, lab):
    d = np.load(os.path.join(HERE, "model", "landmarks_fit.npz"))
    L = {str(n): V[i] for n, i in zip(d["names"], d["ids"])}
    g = M.landmark_girths(V, F, lab)
    lm = np.load(os.path.join(HERE, "model", "landmarks_anny.npz"))
    zl = {str(n): float(V[i, 2]) for n, i in zip(lm["names"], lm["ids"])}
    Ft = F[~np.isin(lab[F], [2, 3]).any(1)]          # torso + legs, arms removed

    def torso_girth(z):
        loops = M.mesh_slice(V, Ft, z)
        pts = [l for l in loops if np.min(np.abs(l[:, 0])) < 0.12]
        return M.hull_perimeter(np.concatenate(pts)) if pts else np.nan

    crotch = float(L["crotch"][2])
    # one leg, just below the crotch (where shops measure 허벅지단면)
    zt = crotch - 0.03
    legs = [l for l in M.mesh_slice(V, Ft, zt) if l[:, 0].mean() > 0.02]
    thigh = M.hull_perimeter(max(legs, key=len)) if legs else np.nan
    # front midline from the crotch upward: path length -> height, to place a waistband from the garment's rise
    # (from horizontal slices: the mesh has too few vertices exactly on the midline)
    mid = np.nonzero(np.abs(V[:, 0]) < 0.006)[0]
    prof = [(crotch, float(L["crotch"][1]))]
    for z in np.arange(crotch + 0.01, zl["waist"] + 0.12, 0.01):
        pts = np.concatenate([l for l in M.mesh_slice(V, Ft, z)] or [np.zeros((0, 2))])
        c = pts[np.abs(pts[:, 0]) < 0.015]
        if len(c):
            prof.append((z, c[:, 1].min()))                  # front-most (front faces -y)
    prof = np.array(prof)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    # back neck point (C7 region): midline back vertex level with the shoulder-neck points
    zh = (L["hps_L"][2] + L["hps_R"][2]) / 2
    back = mid[V[mid, 1] > np.median(V[:, 1])]
    c7 = V[back[np.argmin(np.abs(V[back, 2] - zh))]]
    arm = lambda s: float(np.linalg.norm(L[f"acromion_{s}"] - L[f"wrist_{s}"]))
    return dict(height=float(np.ptp(V[:, 2])), bust=g["bust"], waist=g["waist"], hip=g["hip"], thigh=thigh,
                shoulder=float(np.linalg.norm(L["acromion_L"] - c7) + np.linalg.norm(c7 - L["acromion_R"])),
                arm=(arm("L") + arm("R")) / 2, hps_z=float(zh), crotch_z=crotch, waist_z=zl["waist"],
                hip_z=zl["hip"], bust_z=zl["bust"], rise_z=prof[:, 0], rise_arc=arc, torso_girth=torso_girth)


def band(x, edges, words):
    for e, w in zip(edges, words):
        if x < e:
            return w
    return words[-1]


STRETCH = {"none": 0.0, "some": 0.06, "high": 0.15}   # how far below body size the fabric can still go (fraction)


def girth_verdict(ease, body, stretch, kind):
    s = STRETCH[stretch] * body * 100
    if ease < -s:
        return "안 맞음(입기 어려움)"
    if ease < 0:
        return "늘어나며 몸에 붙음"
    edges = {"chest": [4, 10, 18, 30], "hip": [4, 10, 16, 99], "thigh": [4, 10, 18, 99], "waist": [2, 6, 10, 99]}[kind]
    words = {"chest": ["꽉 낌", "딱 맞음", "여유(레귤러)", "넉넉(오버핏)", "매우 큼"],
             "hip": ["꽉 낌", "딱 맞음", "여유", "넉넉", "넉넉"],
             "thigh": ["몸에 붙음(스키니)", "슬림", "일자(레귤러)", "와이드", "와이드"],
             "waist": ["꽉 낌", "딱 맞음", "여유(벨트 필요)", "큼", "큼"]}[kind]
    return band(ease, edges, words)


def where(z, B):
    """Name a height on the body (for hems)."""
    marks = [(B["bust_z"], "가슴선"), (B["waist_z"], "허리선"), (B["hip_z"], "엉덩이 가장 나온 곳"),
             (B["crotch_z"], "샅(가랑이)"), (B["crotch_z"] - 0.5 * (B["crotch_z"] - 0.27 * B["height"]), "허벅지 중간"),
             (0.27 * B["height"], "무릎"), (0.045 * B["height"], "발목")]
    best = min(marks, key=lambda m: abs(m[0] - z))
    dz = (z - best[0]) * 100
    return best[1] if abs(dz) < 1.5 else f"{best[1]} {'위' if dz > 0 else '아래'} {abs(dz):.0f}cm"


def judge(B, cat, stretch, s, waist="fixed", rise_guess=None):
    rows = []
    cm = lambda m: m * 100
    if cat == "top":
        if "가슴단면" in s:
            e = 2 * s["가슴단면"] - cm(B["bust"])
            rows.append(("가슴", f"옷 {2*s['가슴단면']:.0f} / 몸 {cm(B['bust']):.0f}", e, girth_verdict(e, B["bust"], stretch, "chest")))
        drop = 0.0
        if "어깨너비" in s:
            e = s["어깨너비"] - cm(B["shoulder"]); drop = max(e, 0) / 2
            rows.append(("어깨", f"옷 {s['어깨너비']:.0f} / 몸 {cm(B['shoulder']):.0f}", e,
                         band(e, [-2, 2, 5], ["어깨 낌", "어깨선 맞음", "어깨선 살짝 내려옴", "드롭 숄더(어깨선이 팔로 내려옴)"])))
        if "소매길이" in s:
            e = s["소매길이"] + drop - cm(B["arm"])
            txt = band(e, [-25, -6, -2, 3], ["반팔/짧은 소매", "칠부 정도", "손목 위", "손목", "손등 덮음"])
            rows.append(("소매", f"옷 {s['소매길이']:.0f} / 어깨끝~손목 {cm(B['arm']):.0f}", e, txt))
        if "총장" in s:
            z = B["hps_z"] - s["총장"] / 100
            rows.append(("기장", f"옷 {s['총장']:.0f}", np.nan, f"밑단이 {where(z, B)}"))
    else:
        rise = s.get("밑위") or rise_guess
        rtag = "" if s.get("밑위") else " (밑위 표기 없음, 추정)"
        zw = float(np.interp(rise / 100, B["rise_arc"], B["rise_z"])) if rise else B["waist_z"]
        if "허리단면" in s:
            bg = B["torso_girth"](zw)
            e = 2 * s["허리단면"] - cm(bg)
            pos = (where(zw, B) + rtag) if rise else "허리선"
            if waist == "elastic":
                full = 2 * s["허리단면"] * 1.4
                v = ("밴딩이 늘어나 맞음" if cm(bg) <= full - 3 else "밴딩이 끝까지 늘어나 조임" if cm(bg) <= full else "밴딩이 모자람") if e < 0 else girth_verdict(e, bg, stretch, "waist")
                det = f"밴딩 {2*s['허리단면']:.0f}~약 {full:.0f} / 몸 {cm(bg):.0f} (허리밴드 위치: {pos})"
            else:
                v, det = girth_verdict(e, bg, stretch, "waist"), f"옷 {2*s['허리단면']:.0f} / 몸 {cm(bg):.0f} (허리밴드 위치: {pos})"
            rows.append(("허리", det, e, v))
        if "엉덩이단면" in s:
            e = 2 * s["엉덩이단면"] - cm(B["hip"])
            rows.append(("엉덩이", f"옷 {2*s['엉덩이단면']:.0f} / 몸 {cm(B['hip']):.0f}", e, girth_verdict(e, B["hip"], stretch, "hip")))
        if "허벅지단면" in s:
            e = 2 * s["허벅지단면"] - cm(B["thigh"])
            rows.append(("허벅지", f"옷 {2*s['허벅지단면']:.0f} / 몸 {cm(B['thigh']):.0f}", e, girth_verdict(e, B["thigh"], stretch, "thigh")))
        if "총장" in s:
            # 총장 runs down the side from the waistband: the hem hangs that far below it. (Not 총장 - 밑위 from the
            # body's crotch: a relaxed pair's crotch seam hangs below the body's.)
            z = zw - s["총장"] / 100
            rows.append(("기장", f"옷 {s['총장']:.0f} (허리밴드에서 아래로)", np.nan,
                         f"바닥까지 닿고 {-z*100:.0f}cm 남아 발등에 쌓임" if z < 0 else f"밑단이 {where(z, B)}"))
    return rows


def main():
    run, chart = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8"))
    only = sys.argv[3] if len(sys.argv) > 3 else None
    d = np.load(os.path.join(run, "fitted.npz"))
    B = body_dims(d["V"], d["F"], d["lab"])
    print(f"몸: 키 {B['height']*100:.0f}  가슴 {B['bust']*100:.0f}  허리 {B['waist']*100:.0f}  엉덩이 {B['hip']*100:.0f}  "
          f"허벅지 {B['thigh']*100:.0f}  어깨(등 표면) {B['shoulder']*100:.0f}  어깨끝~손목 {B['arm']*100:.0f}  "
          f"샅 높이 {B['crotch_z']*100:.0f} cm")
    print(f"옷: {chart['name']} ({chart['category']}, 신축성 {chart.get('stretch', 'none')})")
    out = {}
    for size, s in chart["sizes"].items():
        if only and size != only:
            continue
        rows = judge(B, chart["category"], chart.get("stretch", "none"), s, chart.get("waist", "fixed"), chart.get("rise_guess"))
        out[size] = [{"part": p, "detail": t, "ease_cm": None if np.isnan(e) else round(float(e), 1), "verdict": v} for p, t, e, v in rows]
        print(f"\n[{size}]")
        for p, t, e, v in rows:
            print(f"  {p:4s} {v:22s} {'' if np.isnan(e) else f'여유 {e:+.1f}cm':12s} {t}")
    json.dump(out, open(os.path.splitext(sys.argv[2])[0] + "_fit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
