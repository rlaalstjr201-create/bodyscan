"""Same person, two outfits: does the estimated body stay the same when the clothes change?
For each person and method, prints the measurements (at fixed body landmarks, arms excluded) from the sport and
the casual recording and their gap, plus the researchers' sport reconstruction (their mesh includes the clothes;
measured with the slicing rules, so only a rough reference).
Usage: python outfit_check.py
"""
import os, json
import numpy as np
import measure as M

PEOPLE = [("female-3", "real_f3s"), ("female-4", "real_female_4_sport"),
          ("male-2", "real_male_2_sport"), ("male-4", "real_male_4_sport")]
KEYS = ["hip", "waist", "bust"]
NAMES = {"hip": "엉덩이", "waist": "허리", "bust": "가슴"}


def meas(run):
    p = os.path.join("runs", run, "fitted.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return M.landmark_girths(d["V"], d["F"], d["lab"])


METH = {"old": "옛 방식", "new": "옷 인식(섞인 모양공간)", "mx": "옷 인식 + 성별별 매크로 모양공간", "hy": "하이브리드(매크로 + 섞인 PCA 국소, 버림)", "mt": "매크로 + 측정 타깃(붙는 옷 부위만)", "an3": "Anny, 보이는 값만(키·체중·근육·비율)", "an4": "an3 + 붙는 옷 부위 표면 보정"}
rows, gaps = [], {m: [] for m in METH}
for person, old_sport in PEOPLE:
    runs = {("old", "sport"): old_sport, ("old", "casual"): f"old_{person}-casual",
            ("new", "sport"): f"cw_{person}-sport", ("new", "casual"): f"cw_{person}-casual",
            ("mx", "sport"): f"mx_{person}-sport", ("mx", "casual"): f"mx_{person}-casual",
            ("hy", "sport"): f"hy_{person}-sport", ("hy", "casual"): f"hy_{person}-casual",
            ("mt", "sport"): f"mt_{person}-sport", ("mt", "casual"): f"mt_{person}-casual",
            ("an3", "sport"): f"an3_{person}-sport", ("an3", "casual"): f"an3_{person}-casual"}
    for o in ("sport", "casual"):   # an4 exists only where some garment is fitted; elsewhere it is the an3 body
        r4 = f"an4_{person}-{o}"
        runs[("an4", o)] = r4 if os.path.exists(os.path.join("runs", r4, "fitted.npz")) else f"an3_{person}-{o}"
    m = {k: meas(r) for k, r in runs.items()}
    ref = json.load(open(os.path.join("runs", old_sport, "real_result.json")))
    ref = {r["measure"]: r["ref_cm"] for r in ref}
    print(f"\n== {person}   (연구진 sport 복원: " + ", ".join(f"{NAMES[k]} {ref[k]}" for k in KEYS) + ")")
    for meth in METH:
        a, b = m[(meth, "sport")], m[(meth, "casual")]
        if a is None or b is None:
            print(f"  {meth}: 결과 없음"); continue
        cells = []
        for k in KEYS:
            g = (b[k] - a[k]) * 100; gaps[meth].append(abs(g))
            cells.append(f"{NAMES[k]} {a[k]*100:5.1f}/{b[k]*100:5.1f} ({g:+.1f})")
            rows.append({"person": person, "method": meth, "measure": k, "sport_cm": round(a[k] * 100, 1),
                         "casual_cm": round(b[k] * 100, 1), "ref_sport_cm": ref[k]})
        print(f"  {METH[meth]} sport/casual: " + " | ".join(cells))
for meth in METH:
    if gaps[meth]:
        print(f"{METH[meth]}: 옷 바뀔 때 평균 차이 {np.mean(gaps[meth]):.1f} cm (최대 {np.max(gaps[meth]):.1f})")
json.dump(rows, open(os.path.join("runs", "outfit_check.json"), "w"), indent=1, ensure_ascii=False)
