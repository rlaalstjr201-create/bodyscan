"""Leg girth of a pants pattern (front + back panel width, one leg) at heights from the top, next to the flat-lay
photo's (chart flat_lay.one_leg_cm_from_top x 2). Usage: python drape/pattern_girths.py <pattern.json> <chart.json>"""
import sys, json
import numpy as np
pat = json.load(open(sys.argv[1])); C = json.load(open(sys.argv[2], encoding="utf-8"))


def samp(V, e, n=200):
    a, b = V[e["endpoints"][0]], V[e["endpoints"][1]]; t = np.linspace(0, 1, n)[:, None]; cu = e.get("curvature"); ab = b - a
    nrm = np.array([-ab[1], ab[0]])
    if cu and cu["type"] == "quadratic":
        x = np.asarray(cu["params"][0]); c = a + ab * x[0] + nrm * x[1]; return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b
    if cu and cu["type"] == "cubic":
        c1, c2 = [a + ab * np.asarray(x)[0] + nrm * np.asarray(x)[1] for x in cu["params"]]
        return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * b
    return a + (b - a) * t


ref = {float(k): 2 * v for k, v in C.get("flat_lay", {}).get("one_leg_cm_from_top", {}).items()}
worst = 0
for d in sorted(ref):
    g = 0
    for n in ("pant_f_r", "pant_b_r"):
        P = pat["panels"][n]; V = np.array(P["vertices"], float); top = V[:, 1].max() if n == "pant_f_r" else top; y = top - d; xs = []
        for e in P["edges"]:
            s = samp(V, e)
            for k in range(len(s) - 1):
                if (s[k, 1] - y) * (s[k + 1, 1] - y) <= 0 and s[k, 1] != s[k + 1, 1]:
                    xs.append(s[k, 0] + (y - s[k, 1]) / (s[k + 1, 1] - s[k, 1]) * (s[k + 1, 0] - s[k, 0]))
        g += max(xs) - min(xs)
    worst = max(worst, abs(g - ref[d])); print(f"{d:5.0f} cm from the top: pattern {g:5.1f}  flat lay {ref[d]:5.1f}  ({g - ref[d]:+.1f})")
print(f"worst {worst:.1f} cm")
