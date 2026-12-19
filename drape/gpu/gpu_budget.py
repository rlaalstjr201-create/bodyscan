"""How much of Kaggle's weekly GPU hours may be used today, so that the whole week is used and none is left over.

Hours not used on a day roll forward and are spread over the days left (user, 2026-12-19): today's share is what was left
when the day began, divided by the days left counting today. Hours used today do not shrink today's share; the last day
before the reset may use all that is left. A job that does not fit today's share goes to Colab instead.
A share can grow past what one day holds (one machine at a time) when most of the week stood idle: then hours are left
over however they are spent; in a third of random weeks with a day in three idle, the last day's share was above 20 h.

The log lives outside the repository: ~/.config/bodyscan/kaggle_hours.json
  {"week_hours": 30, "reset": [weekday 0=Monday, hour UTC], "runs": [[start epoch s, end epoch s, name], ...]}
python drape/gpu/gpu_budget.py               today's share, used, left, where the next job goes
"""
import json
import math
import os
import sys
import time

LOG = os.path.join(os.path.expanduser("~"), ".config", "bodyscan", "kaggle_hours.json")
DAY = 86400.0


def week_start(now, reset):
    """epoch s of the last reset at or before now"""
    weekday, hour = reset
    t = math.floor(now / DAY) * DAY + hour * 3600
    while time.gmtime(t).tm_wday != weekday or t > now:
        t -= DAY
    return t


def used(runs, a, b):
    """hours of the runs that fall between a and b (a run still going counts up to b)"""
    return sum(max(0.0, min(e if e else b, b) - max(s, a)) for s, e, *_ in runs) / 3600


def share(now, runs, week_hours, reset):
    """(today's share, used today, left today, left this week), hours"""
    start = week_start(now, reset)
    day0 = start + math.floor((now - start) / DAY) * DAY
    days_left = round((start + 7 * DAY - day0) / DAY)
    left_at_dawn = max(0.0, week_hours - used(runs, start, day0))
    today = left_at_dawn / days_left
    spent = used(runs, day0, now)
    return today, spent, max(0.0, today - spent), max(0.0, left_at_dawn - spent)


def where(now, runs, week_hours, reset, job_hours=0.25, margin=0.1):
    """'kaggle' when the job fits what is left of today's share, else 'colab'"""
    return "kaggle" if share(now, runs, week_hours, reset)[2] >= job_hours + margin else "colab"


def load(path=LOG):
    if not os.path.exists(path):
        return {"week_hours": 30, "reset": [5, 0], "runs": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def record(run, path=LOG):
    """puts this run [start, end, names, id] into the log as it is on disk now, replacing its earlier entry of the same
    id; two programs that each saved the log they loaded at their start lost each other's runs"""
    d = load(path)
    d["runs"] = [r for r in d["runs"] if len(r) < 4 or r[3] != run[3]] + [run]
    save(d, path)


def save(d, path=LOG):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".new"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, path)


if __name__ == "__main__":
    d = load()
    now = time.time()
    t, s, left, week = share(now, d["runs"], d["week_hours"], d["reset"])
    print(f"today's share {t:.2f} h, used {s:.2f} h, left today {left:.2f} h, left this week {week:.2f} h")
    print("next job:", where(now, d["runs"], d["week_hours"], d["reset"]))
    sys.exit(0)
