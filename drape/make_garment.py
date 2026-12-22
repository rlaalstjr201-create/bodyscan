"""One command from a product's photos to its garment on the body: stage 1 (pattern and mesh), the cloth on Kaggle's GPU,
stage 3 (looks, checks, viewer). Several garments share one GPU run, as a machine's start is paid once.

  python drape/make_garment.py products/m<id>:<size> [products/m<id>:<size> ...] [--body runs/model176a_s] [--minutes <limit>]

A garment stops where its own report says to (status not "waiting for the GPU" after stage 1); the others go on.
When today's Kaggle share is too small (kaggle_run exit 3) nothing is computed: the jobs are ready for Colab (HARNESS.md).
Each stage is the same command one would type (product_build.py, kaggle_run.py), so its checks and gates all still run."""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "drape", "gpu"))
import kaggle_run      # noqa: E402

WORN = os.path.join(ROOT, "drape", "gpu", "results", "worn")


def build(d, size, body, result=None):
    """product_build.py for one garment; (its exit code, its report)"""
    cmd = [sys.executable, "drape/product_build.py", d, size, "--hybrid", "--body", body] + (["--result", result] if result else [])
    code = subprocess.run(cmd, cwd=ROOT).returncode
    rep = os.path.join(ROOT, d, "report.json")
    return code, (json.load(open(rep, encoding="utf-8")) if os.path.exists(rep) else {})


def fresh(name, since):
    """this garment's GPU result, if it was fetched (and passed its stamp checks) after `since`"""
    p = os.path.join(WORN, name + "_worn.npz")
    return p if os.path.exists(p) and os.path.getmtime(p) >= since - 2 else None      # the file clock is coarser than time.time()


def gpu(jobs, minutes):
    """kaggle_run.main, its failures (no answer, a failed upload or push) turned into an outcome: they raised before
    any garment's outcome was printed (outside review, 2026-12-19)"""
    try:
        return kaggle_run.main(jobs, minutes), ""
    except Exception as e:      # whatever stopped it, each garment says so
        return None, f"{type(e).__name__}: {e}"


def main(items, body, minutes):
    names = [os.path.basename(d.rstrip("/\\")) for d, _ in items]
    if len(set(names)) < len(names):      # one product's files (report, job, result) hold one size at a time
        print("one product given twice: " + ", ".join(sorted({n for n in names if names.count(n) > 1})) + "; give one size each run")
        return 2
    jobs, sizes, done = [], {}, {}
    for d, size in items:
        code, rep = build(d, size, body)
        name = os.path.basename(d.rstrip("/\\"))
        if code != 0 or rep.get("status") != "waiting for the GPU" or not rep.get("fabric"):
            done[name] = f"stopped after stage 1: {rep.get('status', 'no report')} (see {d}/report.json)"
            continue
        jobs.append((name, rep["fabric"]))
        sizes[name] = (d, size)
    if jobs:
        start = time.time()
        code, err = gpu(jobs, minutes)
        if code == 3 or err:
            for n, _ in jobs:
                done[n] = (f"the GPU run failed ({err})" if err else "ready for Colab (today's Kaggle share is used)") + ": drape/gpu/_up/" + n + ".zip"
            jobs = []
        for n, _ in jobs:
            got = fresh(n, start)
            if not got:
                done[n] = "the GPU result was not accepted (see the lines above)"
                continue
            code, rep = build(*sizes[n], body, got)
            done[n] = f"stage 3: {rep.get('status', 'no report')}" + ("" if code == 0 else f" (exit {code})")
    for n, why in done.items():
        print(f"{n}: {why}")
    return 0 if all(w == "stage 3: ok" for w in done.values()) else 1      # "ok (exit 1)": a report left "ok" by a stage stopped short


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="products/m<id>:<size>")
    ap.add_argument("--body", default="runs/model176a_s")
    ap.add_argument("--minutes", type=float, default=0, help="when Kaggle stops the run; 0: by the number of garments")
    a = ap.parse_args()
    sys.exit(main([tuple(i.rsplit(":", 1)) for i in a.items], a.body, a.minutes))
