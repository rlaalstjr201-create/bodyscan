"""Waits for the GPU host's result and says which file it is: the one supported way to get from the download to --result.

On 2026-12-16 a wait ended in "no file after 15 minutes", nobody read it, and the newest file of that name, an hour old,
was taken for the result, while the computation hung. A file is therefore known by the stamps of the job and of the GPU's
programs it was made with, never by its name or age, and whatever else there is ends in exit code 1.

python drape/gpu/fetch_result.py <name> [minutes to wait = 12] [folder = ~/Downloads]
  exit 0   last line: the path of <name>_worn.npz, to be given to product_build.py --result
  exit 1   the computation stopped (its last lines are shown), or nothing came: look at the GPU host now
"""
import io
import os
import sys
import time
import zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import gate_stamp
from garment_steps import STEPS, code_stamp, file_stamp


def wanted(job_file):
    """the stamps this result must carry: the job's, and the GPU programs' as they are now. (The same job is sent again
    after a program is mended: the old result was then taken for the new one, code review 2026-12-16)"""
    return {"job": file_stamp(job_file), "steps": code_stamp(HERE, STEPS), "code": code_stamp(HERE)}


def look(path, name, want):
    """(bytes of this job's result, "") or (None, why not); "busy" when it could not be opened and may be later"""
    try:
        with zipfile.ZipFile(path) as z:
            inside = z.namelist()
            if f"{name}_worn.npz" not in inside:
                log = [n for n in inside if n.startswith("log_")]
                tail = z.read(log[0]).decode("utf-8", "replace").strip().splitlines()[-6:] if log else ["no log either"]
                return None, "the computation stopped without a result:\n  " + "\n  ".join(tail)
            data = z.read(f"{name}_worn.npz")
        R = np.load(io.BytesIO(data))
        other = [k for k in want if k not in R.files or str(R[k]) != want[k]]
    except PermissionError as e:
        return None, f"busy ({e})"
    except (zipfile.BadZipFile, OSError, EOFError, KeyError, ValueError) as e:
        return None, f"unreadable ({type(e).__name__}: {e})"
    return (None, "made with another " + " and ".join(other)) if other else (data, "")


def fetch(name, minutes, folder, job_file, out, pause=5.0):
    """(0, path) or (1, what is wrong). Files that were there before the wait count only as this job's result"""
    late = gate_stamp.old(job_file)
    if late:
        return 1, late
    want, start, seen = wanted(job_file), time.time(), {}
    here = lambda: [os.path.join(folder, f) for f in os.listdir(folder) if f.startswith(f"{name}_out") and f.endswith(".zip")]
    old = set(here())
    while True:
        for p in here():
            key = (p, os.path.getmtime(p), os.path.getsize(p))
            if not seen.get(key, "busy").startswith("busy"):
                continue
            data, seen[key] = look(p, name, want)
            if data:
                os.makedirs(out, exist_ok=True)
                to = os.path.join(out, f"{name}_worn.npz")
                with open(to, "wb") as f:
                    f.write(data)
                return 0, to
            if p not in old and "stopped" in seen[key]:
                return 1, seen[key]
        if time.time() - start > 60 * minutes:
            new = [f"{os.path.basename(k[0])}: {w}" for k, w in seen.items() if k[0] not in old]
            stopped = max((k for k, w in seen.items() if k[0] in old and "stopped" in w), key=lambda k: k[1], default=None)
            if not new and stopped:
                new = [f"no new file came; there before the wait: {os.path.basename(stopped[0])}: {seen[stopped]}"]
            return 1, f"NO RESULT after {minutes:g} minutes: look at the GPU host now, it may hang. " + ("; ".join(new) or "no new file came")
        time.sleep(pause)


if __name__ == "__main__":
    name = sys.argv[1]
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    folder = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.expanduser("~"), "Downloads")
    code, said = fetch(name, minutes, folder, os.path.join(HERE, "jobs", name + ".npz"), os.path.join(HERE, "results", "worn"))
    print(said)
    sys.exit(code)
