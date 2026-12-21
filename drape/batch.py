"""Stage 1 of product_build.py over many garments, one after the other, never stopping at one that fails: why each stopped is
written down, and the reasons are counted at the end. Nothing is mended on the way (user, 2026-12-21: run them in a row, go on).

    python drape/batch.py <name> m1234567 m2345678 ...  [--body runs/model176a_s]      results: products/batch_<name>.json

The size is the chart's middle one (the lower of two middles), so that nobody chooses it for the result.
"""
import argparse, collections, json, pathlib, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import claude_read

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASKS = 3        # pick, points, and the build after them


def middle(names):
    return names[(len(names) - 1) // 2] if names else "FREE"


def failed(rep):
    """the checks that did not pass, as "name: value" """
    return [f"{c['name']}: {c['detail']}"[:200] for c in rep.get("checks", []) if not c["ok"]]


def one(name, body):
    from product_build import parse_sizes
    d = ROOT / "products" / name; page = json.loads((d / "page.json").read_text(encoding="utf-8"))
    size = middle(list(parse_sizes(page))); start = time.time(); rep = {}
    for _ in range(ASKS):
        r = subprocess.run([sys.executable, "drape/product_build.py", f"products/{name}", size, "--body", body, "--hybrid"], cwd=ROOT, capture_output=True, timeout=3600)
        log = (r.stdout + r.stderr).decode("utf-8", "replace"); (d / "batch.log").write_text(log, encoding="utf-8")
        rep = json.loads((d / "report.json").read_text(encoding="utf-8")) if r.returncode == 0 else {"checks": [{"name": "crashed", "ok": False, "detail": log.strip()[-200:]}]}
        if not claude_read.fill(d):
            break
    bad = failed(rep)
    return {"id": name, "title": page["title"], "size": size, "made": not bad, "stopped_at": bad, "minutes": round((time.time() - start) / 60, 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("ids", nargs="+"); ap.add_argument("--body", default="runs/model176a_s")
    A = ap.parse_args(); out = []
    for n in A.ids:
        try:
            out.append(one(n, A.body))
        except Exception as e:      # a garment that breaks the runner is a failed garment, not the end of the row
            out.append({"id": n, "made": False, "stopped_at": [f"{type(e).__name__}: {e}"[:200]]})
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
        (ROOT / f"products/batch_{A.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(o['made'] for o in out)} of {len(out)} ready for the GPU")
    for why, n in collections.Counter(o["stopped_at"][0].split(":")[0] for o in out if not o["made"]).most_common():
        print(f"  {n}  {why}")


if __name__ == "__main__":
    main()
