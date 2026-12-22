"""The six views of a viewer page one at a time, only those still missing: when memory is short three at once fail.
  python shoot.py <look name> [seconds to spend, 100]      run again until it says 6 of 6; delete view_*.png to start anew"""
import hashlib
import pathlib
import subprocess
import sys
import time
import urllib.request

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
sys.path[:0] = ["."]
import gates      # its frame() is viewer_frame.py: by the figure's height

page = pathlib.Path(f"viewer/_{sys.argv[1]}.html")
assert page.exists(), f"{page} is not there"


def served():
    """whether the page can be had now: a server gone for one view left the picture of an error among good ones"""
    try:
        return urllib.request.urlopen(f"http://localhost:8765/_{sys.argv[1]}.html", timeout=10).status == 200
    except OSError:
        return False


name, end = sys.argv[1], time.time() + float(sys.argv[2] if len(sys.argv) > 2 else 100)
d = pathlib.Path(f"drape/out_exp/look_{name}").resolve()
for k, (az, el, z, dist) in enumerate(gates.frame().views(page.read_text(encoding="utf-8"), gates.VIEWS)):
    f = d / f"view_{k + 1}.png"
    if f.exists() or time.time() > end - 25:
        continue
    if not served():
        sys.exit("the page is not served on port 8765")
    url = f"http://localhost:8765/_{name}.html#t=0,{z},0&az={az}&el={el}&d={dist}&ui=0"
    p = subprocess.Popen([CHROME, "--headless=new", "--use-angle=d3d11", "--ignore-gpu-blocklist", f"--user-data-dir={d / '_one'}",
                          "--window-size=900,1100", "--hide-scrollbars", "--virtual-time-budget=20000", f"--screenshot={f}", url],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        err = p.communicate(timeout=60)[1]
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)      # this one only
        err = "over 60 s"
    if f.exists() and not served():
        f.unlink()
    print(k + 1, f.exists(), "" if f.exists() else err[-300:], flush=True)
made = {hashlib.md5(f.read_bytes()).digest() for f in d.glob("view_*.png")}
print(len(made), "of 6", "" if len(made) == len(list(d.glob("view_*.png"))) else "- some are the same picture: the page did not load, delete them")
