"""Which vision models may read garment photos: each is asked for the truth points in products/*/landmarks_truth.json
and passes when every point is within 0.5 cm (only y for points marked "check": "y"). Writes drape/vision_models.json
(the allow list vision.py uses, best first).

    python drape/vision_bench.py gemini:gemini-3.5-flash nvidia:meta/llama-4-maverick-17b-128e-instruct ...
    (a bare id uses VISION, default gemini; providers and their keys: vision.PROVIDERS, drape/FREE_VISION_KEYS.md)
"""
import sys, os, json, glob, time, pathlib
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import vision

TOL_CM = 0.5
ROOT = pathlib.Path(__file__).resolve().parent.parent
TRUTH = sorted(glob.glob(str(ROOT / "products" / "*" / "landmarks_truth.json")))
if not TRUTH:
    sys.exit("no products/*/landmarks_truth.json: nothing to check a model against")
import test_truth_points as ttp                        # truth read on the shadow failed a right model (2026-12-11)
for f in TRUTH:
    pr = ttp.problems(*ttp.load(f))
    if pr:
        sys.exit(f"{f}: truth points off the garment's outline, fix them first: " + "; ".join(pr))
out_p = pathlib.Path(__file__).with_name("vision_models.json")
allow = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"models": [], "results": {}}
for m in sys.argv[1:]:
    errs = {}; ok = True; t = time.time(); n_checked = 0
    for f in TRUTH:
        T = json.load(open(f, encoding="utf-8")); base = os.path.dirname(f)
        what = {k: v["desc"] for k, v in T["points"].items()}
        try:
            r = vision.ask_points(os.path.join(base, T["image"]), what, T["context"], model=m)
        except Exception as e:
            errs[f] = "error: " + str(e)[:120]; ok = None; break
        for k, v in T["points"].items():
            p = r.get(k)
            if p is None:
                e = None
            else:
                d = np.subtract(p, v["xy"]); e = abs(d[1]) if v.get("check") == "y" else float(np.linalg.norm(d))
                e = round(float(e) / T["ppc"], 2)
            errs[f"{os.path.basename(base)}:{k}"] = e
            ok = ok and e is not None and e <= TOL_CM; n_checked += 1
    if ok and n_checked == 0:
        ok = False                                   # no evidence is not a pass
    key = ":".join(vision.split_model(m))                        # '<provider>:<model>', as vision.allowed() gives them
    if ok is None:                                  # busy or out of quota: not a verdict, keep any earlier one
        print(key, "UNAVAILABLE", errs, flush=True); continue
    allow["results"][key] = {"pass": bool(ok), "errors_cm": errs, "seconds": round(time.time() - t), "date": time.strftime("%Y-%m-%d")}
    print(key, "PASS" if ok else "FAIL", errs, flush=True)
    cur = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"results": {}}   # other runs may write too
    cur["results"][key] = allow["results"][key]
    cur["models"] = [k for k, v in sorted(cur["results"].items(), key=lambda kv: max(
        [e for e in kv[1]["errors_cm"].values() if isinstance(e, (int, float))] or [99])) if v["pass"]]
    out_p.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8"); allow = cur
