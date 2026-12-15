"""fetch_result.fetch, with made-up downloads in a random order of age:
(1) this job's result is found, whatever else lies there and whichever is the newest;
(2) an older job's result, a broken file or nothing at all ends in 1 when the time is up, never in a path;
(3) a new file with only a log in it ends in 1 at once, with the log's last line; one that was there before is told of when
    the time is up;
(4) a result of this job made with other GPU programs is not taken, and one that cannot be opened yet is tried again.
Run: PYTHONPATH=".pylib;drape;drape/gpu" python drape/gpu/test_fetch_result.py [seed]     FAULT=newest|patient|oldprograms|once|mute plants a fault"""
import io
import os
import sys
import tempfile
import threading
import time
import zipfile
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import fetch_result as fr

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
FAULT = os.environ.get("FAULT", "")
real = fr.look
if FAULT == "newest":       # the newest file of that name is taken, as on 2026-12-16
    fr.look = lambda p, name, job: (zipfile.ZipFile(p).read(f"{name}_worn.npz"), "") if f"{name}_worn.npz" in zipfile.ZipFile(p).namelist() else real(p, name, job)
if FAULT == "patient":      # a stopped computation is waited for like a running one
    fr.look = lambda *a: (real(*a)[0], real(*a)[1].replace("stopped", "ended"))


if FAULT == "oldprograms":      # known by the job's stamp alone (code review, 2026-12-16)
    real_wanted = fr.wanted
    fr.wanted = lambda f: {"job": real_wanted(f)["job"]}
if FAULT == "once":         # a file that is locked when first seen is never looked at again (the same review)
    fr.look = lambda *a: (real(*a)[0], real(*a)[1].replace("busy", "unreadable"))
if FAULT == "mute":         # a stopped computation that was there before the wait is not told of
    fr.look = lambda *a: (real(*a)[0], "another" if "stopped" in real(*a)[1] and "before" in a[0] else real(*a)[1])


def pack(path, job=None, log="done", age=0, steps=None):
    with zipfile.ZipFile(path + ".part", "w") as z:
        z.writestr("log_g.txt", "a\nb\n" + log)
        if job:
            b = io.BytesIO()
            np.savez(b, job=job, V=np.zeros(3), steps=steps or NOW["steps"], code=NOW["code"])
            z.writestr("g_worn.npz", b.getvalue())
    os.utime(path + ".part", (time.time() - age,) * 2)
    os.replace(path + ".part", path)


NOW = dict(steps=fr.code_stamp(fr.HERE, fr.STEPS), code=fr.code_stamp(fr.HERE))
bad = []
for case in range(6):
    r = np.random.default_rng(100 * seed + case)
    with tempfile.TemporaryDirectory() as d:
        jf = os.path.join(d, "job.npz")
        np.savez(jf, a=r.normal(size=5))
        job, out = fr.file_stamp(jf), os.path.join(d, "out")
        ask = lambda minutes=0.003: fr.fetch("g", minutes, d, jf, out, pause=0.03)
        code, said = ask()
        if code != 1 or "NO RESULT" not in said:
            bad.append(f"(2) case {case}: nothing there, said {code}, {said}")
        for i in range(r.integers(1, 4)):
            pack(os.path.join(d, f"g_out ({i}).zip"), job=f"old{i}", age=r.uniform(0, 5000))
        with open(os.path.join(d, "g_out (9).zip"), "wb") as f:
            f.write(b"half a file")
        code, said = ask()
        if code != 1:
            bad.append(f"(2) case {case}: only other jobs' results there, said {code}, {said}")
        late = threading.Timer(0.1, pack, (os.path.join(d, "g_out (7).zip"),), dict(log="AssertionError: a seam has closed on the body"))
        late.start()
        t = time.time()
        code, said = ask(0.05)
        late.join()
        if code != 1 or "closed on the body" not in said or time.time() - t > 2:
            bad.append(f"(3) case {case}: a log alone, said {code} after {time.time() - t:.1f} s, {said}")
        pack(os.path.join(d, "g_out before.zip"), log="AssertionError: a seam is open")
        code, said = ask()
        if code != 1 or "a seam is open" not in said:
            bad.append(f"(3) case {case}: a log that was there before, said {code}, {said}")
        pack(os.path.join(d, "g_out (2).zip"), job=job, steps="mended since")
        code, said = ask()
        if code != 1:
            bad.append(f"(4) case {case}: made with other programs, said {code}, {said}")
        right = os.path.join(d, "g_out (8).zip")
        pack(right, job=job, age=r.uniform(0, 9000))
        free, real_zip = time.time() + 0.2, zipfile.ZipFile

        def locked(p, *a, **k):
            if p == right and time.time() < free:
                raise PermissionError("in use")
            return real_zip(p, *a, **k)
        fr.zipfile.ZipFile = locked
        code, said = ask(0.02)
        fr.zipfile.ZipFile = real_zip
        if code != 0:
            bad.append(f"(4) case {case}: locked for 0.2 s, said {code}, {said}")
        code, said = ask()
        if code != 0 or str(np.load(said)["job"]) != job:
            bad.append(f"(1) case {case}: the result is there, said {code}, {said}")
print("PASS" if not bad else f"FAIL {len(bad)}\n  " + "\n  ".join(bad[:5]))
sys.exit(1 if bad else 0)
