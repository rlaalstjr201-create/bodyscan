"""GPU jobs on Kaggle, from this PC, no browser: the job files up as a private dataset, the GPU host's script run on a
T4 with a time limit, the jobs one after another after one setup, the output down, and each result checked by its stamps
(fetch_result.py), as from Colab.

The week's hours are shared out by gpu_budget.py: jobs that do not fit what is left of today's share are not started
and go to Colab (exit 3). Every run is logged there, from the push until it ends, whatever its end.

python drape/gpu/kaggle_run.py <name>:<fabric> [<name>:<fabric> ...] [minutes, else by the number of garments: limit()]
  Send jobs together: the machine's start and the setup (about 1.5 min) are paid once.
  exit 0   each job's line ends with the path of <name>_worn.npz, for product_build.py --result
  exit 1   a run failed or its result is refused: what was said, and the log's last lines
  exit 3   not started: today's Kaggle share does not hold them, run them on Colab
The token is read from ~/.config/bodyscan/keys.env (KAGGLE_API_TOKEN) and never printed.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import fetch_result
import gpu_budget

WORK = os.path.join(HERE, "_kaggle")
DATA, KERNEL, DOWN = (os.path.join(WORK, k) for k in ("data", "kernel", "down"))
NOTEBOOK = "bodyscan-gpu"
START, PER_JOB = 0.03, 0.24      # hours: a machine's start and setup, and a job (14.8 min for one in all, creased and worn again, 2026-12-22)
RUN = '''import glob, os, shutil, subprocess, sys, time, zipfile
jobs = {jobs!r}
for n, _ in jobs:      # each job in its own folder (Kaggle may unpack a zip put in a dataset)
    shutil.rmtree(f"/content/j_{{n}}", ignore_errors=True)
    z = glob.glob(f"/kaggle/input/**/{{n}}.zip", recursive=True)
    if z:
        zipfile.ZipFile(z[0]).extractall(f"/content/j_{{n}}")
    else:
        found = glob.glob(f"/kaggle/input/**/{{n}}.npz", recursive=True)
        if not found:
            sys.exit(f"{{n}} is not in the input: {{sorted(glob.glob('/kaggle/input/**', recursive=True))[:40]}}")
        shutil.copytree(os.path.dirname(found[0]), f"/content/j_{{n}}")
assert subprocess.run(f"cd /content/j_{{jobs[0][0]}} && bash host.sh setup", shell=True).returncode == 0, "setup failed"
bad = 0
for n, f in jobs:      # one after another: run two at once on the T4 x2's two GPUs, one was refused "another solver" (3 of 3)
    bad += subprocess.run(f"cd /content/j_{{n}} && bash host.sh garment {{n}} {{f}}", shell=True).returncode != 0
sys.exit(1 if bad else 0)
'''


def kaggle(*args):
    """(exit code, output) of the Kaggle command line, with the token from keys.env"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    keys = os.path.join(os.path.expanduser("~"), ".config", "bodyscan", "keys.env")
    for line in open(keys, encoding="utf-8"):
        if line.startswith("KAGGLE_API_TOKEN="):
            env["KAGGLE_API_TOKEN"] = line.split("=", 1)[1].strip()
    p = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True, encoding="utf-8", env=env)
    return p.returncode, (p.stdout + p.stderr).strip()


def user():
    code, out = kaggle("kernels", "list", "--mine", "--csv", "--page-size", "20")      # the newest may come back without a name while it waits (2026-12-22)
    rows = [r for r in out.splitlines()[1:] if "/" in r]
    assert code == 0 and rows, f"Kaggle did not answer: {out[-300:]}"
    return rows[0].split("/")[0]


def upload(owner, names):
    """the jobs' zips as a new private dataset of their own, ready on Kaggle. Not a new version of one dataset: a run
    started right after a version was made was given the version before it, and missed the second job (2026-12-19)"""
    shutil.rmtree(DATA, ignore_errors=True)
    os.makedirs(DATA)
    for name in names:
        shutil.copy(os.path.join(HERE, "_up", f"{name}.zip"), DATA)
    ref = f"{owner}/bodyscan-job-{int(time.time())}"
    with open(os.path.join(DATA, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"title": ref.split("/")[1], "id": ref, "licenses": [{"name": "other"}]}, f)
    code, out = kaggle("datasets", "create", "-p", DATA)
    assert code == 0, f"the upload failed: {out[-300:]}"
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", ref)[1]:
            return ref
        time.sleep(10)
    raise AssertionError("the dataset was not ready after 10 minutes")


def push(owner, data, jobs, minutes):
    shutil.rmtree(KERNEL, ignore_errors=True)
    os.makedirs(KERNEL)
    ref = f"{owner}/{NOTEBOOK}"
    meta = {"id": ref, "title": NOTEBOOK, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [data]}
    with open(os.path.join(KERNEL, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    with open(os.path.join(KERNEL, "run.py"), "w", encoding="utf-8") as f:
        f.write(RUN.format(jobs=jobs))
    code, out = kaggle("kernels", "push", "-p", KERNEL, "--accelerator", "NvidiaTeslaT4", "-t", str(int(minutes * 60)))
    assert code == 0 and "error" not in out.lower(), f"the run was not started: {out[-300:]}"
    return ref


def wait(ref, minutes, queue_minutes=120):
    """(the run's last status, when it began to run or None, whether it ended). The wait for a machine is not GPU time
    (10 of 23 minutes once, 2026-12-19): it may last queue_minutes; once running, Kaggle stops the run at its own limit.
    An end is taken only in Kaggle's own words and only after this version was seen queued or running, or 3 minutes on:
    the first answer after a push may still be the last version's"""
    push, said, began, seen, lost = time.time(), "", None, False, None
    while time.time() < (began + 60 * (minutes + 5) if began else push + 60 * queue_minutes):
        code, said = kaggle("kernels", "status", ref)
        state = said.split("KernelWorkerStatus.")[1].split('"')[0].strip() if code == 0 and "KernelWorkerStatus." in said else ""
        seen = seen or state in ("QUEUED", "RUNNING")
        lost = None if state == "QUEUED" else lost if lost or state or not seen else time.time()      # polls failing after it was queued:
        if began is None and state == "RUNNING":      # it may have begun then (outside review: a run unseen was charged 0)
            began = time.time()
        if (state in ("COMPLETE", "ERROR") or state.startswith("CANCEL")) and (seen or time.time() - push > 180):
            return said, began or lost, True
        time.sleep(10)
    return said + " (still not finished: look at it on kaggle.com)", began or lost, False


def download(ref):
    """the run's output into DOWN, emptied first (the folder itself may be held open: only its files go)"""
    os.makedirs(DOWN, exist_ok=True)
    for f in os.listdir(DOWN):
        os.remove(os.path.join(DOWN, f))
    kaggle("kernels", "output", ref, "-p", DOWN)


def result(name):
    """this job's part of the run's output as <name>_out.zip, checked by fetch_result like a download from Colab"""
    files = [f for f in os.listdir(DOWN) if f.startswith((f"{name}_worn", f"log_{name}.")) and not f.endswith(".zip")]
    with zipfile.ZipFile(os.path.join(DOWN, f"{name}_out.zip"), "w") as z:
        for f in files:
            z.write(os.path.join(DOWN, f), f)
    return fetch_result.fetch(name, 0.05, DOWN, os.path.join(HERE, "jobs", name + ".npz"), os.path.join(HERE, "results", "worn"), 0.5)


def limit(n):
    """minutes after which Kaggle stops a run of n garments: half as long again as they should take"""
    return 60 * 1.5 * (START + n * PER_JOB)


def main(jobs, minutes=None):
    """jobs: [(name, fabric)], computed in one run"""
    minutes = minutes or limit(len(jobs))
    log = gpu_budget.load()
    need = START + len(jobs) * PER_JOB
    if gpu_budget.where(time.time(), log["runs"], log["week_hours"], log["reset"], need) != "kaggle":
        left = gpu_budget.share(time.time(), log["runs"], log["week_hours"], log["reset"])[2]
        print(f"today's Kaggle share does not hold {need:.2f} h ({left:.2f} h left): run them on Colab")
        return 3
    owner = user()
    data = upload(owner, [n for n, _ in jobs])
    run = [time.time(), time.time() + 60 * minutes, " ".join(n for n, _ in jobs), data]      # charged in full at first: if this program
    # is killed before it learns the end, the share holds the run's limit and no more (a run left open blocked Kaggle for good)
    gpu_budget.record(run)
    ended = False
    try:
        ref = push(owner, data, jobs, minutes)
        said, began, ended = wait(ref, minutes)
        if ended:      # what the GPU ran: from when it was seen running (10 s polls), nothing if never seen running
            run[:2] = [began, time.time()] if began else [time.time(), time.time()]
    finally:
        gpu_budget.record(run)      # into the log as it is now: another run may have written to it meanwhile
        if ended:
            kaggle("datasets", "delete", data, "-y")      # the jobs' files are not kept on Kaggle; kept while it may still run
    print(f"Kaggle: {said} ({(run[1] - run[0]) / 60:.1f} min for {len(jobs)})")
    download(ref)
    worst = 0
    for name, _ in jobs:
        code, out = result(name)
        print(f"{name}: {out}")
        worst = max(worst, code)
    return worst


if __name__ == "__main__":
    pairs = [tuple(a.split(":", 1)) for a in sys.argv[1:] if ":" in a]
    sys.exit(main(pairs, float(next((a for a in sys.argv[1:] if ":" not in a), 0))))
