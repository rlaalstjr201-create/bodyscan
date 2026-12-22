"""An experiment on Kaggle's free T4: files up as a private dataset, one shell line run, everything it leaves in
/kaggle/working down. The time is written into gpu_budget's log like a garment's.
  python drape/exp/run.py <name> <minutes> "<shell line run in the folder of the files>" <file> [<file> ...]
Results: drape/out_exp/<name>/ (git-ignored). More than one may be queued: each has its own notebook name."""
import json
import os
import re
import shutil
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "gpu")]
import gpu_budget
import kaggle_run as K

RUN = '''import glob, os, subprocess, sys, zipfile
z = glob.glob("/kaggle/input/**/files.zip", recursive=True)
os.makedirs("/content/x", exist_ok=True)
if z:
    zipfile.ZipFile(z[0]).extractall("/content/x")
else:
    d = os.path.dirname(glob.glob("/kaggle/input/**/marker.txt", recursive=True)[0])
    subprocess.run(f"cp -r {{d}}/. /content/x/", shell=True)
sys.exit(subprocess.run({line!r}, shell=True, cwd="/content/x", executable="/bin/bash").returncode)
'''


def claim(name, files):
    """the results folder, made now: from here on the same name is refused, also while this run is still going"""
    names = [os.path.basename(f) for f in files]
    out_dir = os.path.join(os.path.dirname(HERE), "out_exp", name)
    # code review, 2026-12-22: an empty name emptied the folders of runs still going, of two files of one name only the last
    # arrived, and a name used again emptied the results before the new ones had come
    assert re.fullmatch(r"[a-z0-9-]+", name), "the name: small letters, digits and -"
    assert len(set(names)) == len(names), "two files of the same name"
    assert not os.path.exists(out_dir), f"{out_dir} is there already: take another name"
    os.makedirs(out_dir)
    return out_dir


def main(name, minutes, line, files, out_dir):
    work = os.path.join(HERE, "_work", name)
    K.DATA, K.KERNEL, K.DOWN = (os.path.join(work, k) for k in ("data", "kernel", "down"))
    K.NOTEBOOK = f"bodyscan-exp-{name}"
    K.DOWN = out_dir
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(K.DATA)
    with zipfile.ZipFile(os.path.join(K.DATA, "files.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("marker.txt", name)
        for f in files:
            z.write(f, os.path.basename(f))
    owner = K.user()
    data = f"{owner}/bodyscan-exp-{int(time.time())}"
    with open(os.path.join(K.DATA, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"title": data.split("/")[1], "id": data, "licenses": [{"name": "other"}]}, f)
    code, out = K.kaggle("datasets", "create", "-p", K.DATA)
    assert code == 0, out[-300:]
    K.RUN = RUN.replace("{line!r}", repr(line).replace("{", "{{").replace("}", "}}"))
    run, ended = None, False
    try:
        for _ in range(75):
            if "ready" in K.kaggle("datasets", "status", data)[1]:
                break
            time.sleep(8)
        else:
            raise SystemExit("the files were not ready after 10 minutes")
        while True:      # two runs at once is Kaggle's limit: the files stay up while waiting for a place
            try:
                ref = K.push(owner, data, [], minutes)
                break
            except AssertionError as e:
                if "maximum batch" not in str(e).lower():
                    raise
                time.sleep(60)
        with open(os.path.join(out_dir, "started.txt"), "w") as f:      # keeps the name taken until the run is seen to end
            f.write(data)
        run = [time.time(), time.time() + 60 * minutes, "exp " + name, data]
        gpu_budget.record(run)
        said, began, ended = K.wait(ref, minutes)
        if ended:
            run[:2] = [began or time.time(), time.time()]
    finally:
        if run:
            gpu_budget.record(run)
        if ended or not run:      # kept only while a run may still need it
            K.kaggle("datasets", "delete", data, "-y")
    if not ended:
        raise SystemExit(f"{said}: not seen to end; {out_dir} is kept, look on Kaggle")
    K.download(f"{owner}/{K.NOTEBOOK}")
    print(f"{said} ({(run[1] - run[0]) / 60:.1f} min) -> {K.DOWN}: {sorted(os.listdir(K.DOWN))}")


if __name__ == "__main__":
    folder = claim(sys.argv[1], sys.argv[4:])
    try:
        main(sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4:], folder)
    finally:
        if not os.listdir(folder):      # nothing came: the name is free again
            os.rmdir(folder)
