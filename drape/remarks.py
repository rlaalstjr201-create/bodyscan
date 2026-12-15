"""What the judges keep saying about a garment, counted, so that it cannot be passed over (user, 2026-12-16: twelve
judgings out of twelve said the knit's sleeves were swollen; the answers were filed and nobody counted them).

  python drape/remarks.py list <name>       every remark that stands: how many judgings in a row of answers made it, and
                                            whether its cause has been measured since
  python drape/remarks.py cause <name> <remark> "<what was measured>" <photo> <before> <after>
                                            the cause in numbers: what the photo (or the chart) has, what the garment had
                                            and what it has now. It holds until a judge makes the remark again

Only what a judge calls serious is counted. A remark stands until the last two judgings, each answered by both judges,
do not make it: nobody can write "solved" by hand, and no judge is asked about it, for that would tell them what to look
for. When it comes back the count goes on where it was. From the second judging on:
  before the GPU           one of them needs a cause measured since the last judging (one attempt, one cause), unless
                           all of them have theirs
  before the two judges    every one of them does: until then they would only say the same again
Nothing else is held up and nothing is made or tested again. Remarks whose words fit no kind are held as one, "other".
"""
import json
import pathlib
import re
import sys
import time

EV = pathlib.Path(__file__).resolve().parent.parent / "evidence"
TWICE = 2
CLEAR = 2        # judgings without it, one after another, before a remark counts as solved
LABEL = r"\blabel|\bbadge|decal"
# remark: (what its place says, what its words say); both must be found. The first two are looked for in place + words
KINDS = {
    "label": (LABEL + r"|rectang", r""),
    "swollen sleeve": (r"sleeve|cuff", r"balloon|puff|inflat|bloat|bulg|barrel|bagg|pouch|gathered at the wrist|"
                       r"swollen"),
    "crumpled cuff": (r"cuff", r"crumpl|crush|folded (sharply )?over|jagged|ragged|spike|notch|twisted|stacked folds"),
    "flared cuff": (r"cuff", r"\bflar|\bbell\b|wedge|trumpet|funnel"),
    "neck": (r"neck|collar", r""),
    "hem": (r"(?<!sleeve )\bhem\b", r""),
    "under the arm": (r"under-?arm|armpit", r""),
    "shoulder": (r"shoulder|armhole|sleeve head", r""),
    "side seam": (r"side seam", r""),
    "body's outline": (r"chest|torso|body", r"corner|angular|stiff|tube|straight slope|boxy"),
    "cloth's surface": (r"surface|whole body", r"scratch|mottled|fleck|noise|saturated|blotch|fuzzy"),
}
ANYWHERE = ("label", "swollen sleeve")
WIDE = r"\b(too|far|much) (too )?(wide|large|big|full)|oversize"      # said of a sleeve only where it is the place


def kinds(fault):
    """the remarks one fault makes; {"other"} when the words fit none, so that it is seen and not lost"""
    place, words = fault.get("where", "").lower(), fault.get("what", "").lower()
    got = set()
    for k, (where, what) in KINDS.items():
        at = place + " | " + words if k in ANYWHERE else place
        if re.search(where, at) and re.search(what, words):
            got.add(k)
    if re.search(r"sleeve(?! head)|cuff", place) and re.search(WIDE, words):
        got.add("swollen sleeve")
    if re.search(r"\bpatch\b(?!es)", place):
        got.add("label")
    if "label" in got:      # "below the back collar", "the chest label": where the label is, not a second remark
        got -= {"neck", "shoulder", "body's outline", "cloth's surface"}
    if "swollen sleeve" in got:
        got -= {"body's outline"}
    return got or {"other"}


def judgings(verdict):
    """[(pack, how many answered, {serious remark: a judge's words})], oldest first"""
    out = {}
    for a in verdict.get("answers", []):
        n, words = out.get(a["pack"], (0, {}))
        for f in a["answer"].get("faults", []):
            for k in kinds(f) if f.get("serious") else ():
                words.setdefault(k, f.get("what", ""))
        out[a["pack"]] = (n + 1, words)
    return [(p, *v) for p, v in out.items()]


def counted(verdict):
    """{remark: {"times", "last", "words", "stands", "said"}}; last: the last judging that made it; said: how many answers
    there were when a judge last did"""
    out, all_ = {}, judgings(verdict)
    said = {}
    for i, a in enumerate(verdict.get("answers", [])):
        for f in a["answer"].get("faults", []):
            said.update({k: i + 1 for k in kinds(f) if f.get("serious")})
    for i, (pack, _, words) in enumerate(all_):
        since = sum(n >= 2 for _, n, _ in all_[i + 1:])
        for k in words:
            times = out.get(k, {"times": 0})["times"]
            out[k] = {"times": times + 1, "last": pack, "words": words[k], "stands": since < CLEAR, "said": said[k]}
    return out


def standing(verdict):
    return {k: v for k, v in counted(verdict).items() if v["stands"]}


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def holds(note, now):
    """whether a filed cause is younger than the last time a judge made its remark, the second judge of one judging too"""
    return note["after_judging"] == now["last"] and note.get("answers", now["said"]) >= now["said"]


def state(name, ev=None):
    """(the remarks that stand, those of them made twice or more whose cause has not been measured since)"""
    ev = ev or EV
    now = standing(load(ev / f"verdict_{name}.json"))
    notes = load(ev / f"causes_{name}.json")
    fresh = {k for k in now if any(holds(c, now[k]) for c in notes.get(k, []))}
    return now, {k for k in now if now[k]["times"] >= TWICE} - fresh


def measured_since(name, ev=None):
    """whether a remark made twice, which had no cause, was given one after the last judging. A cause of a remark made once,
    or a second cause of one that had its own, opens nothing (code review, 2026-12-16)"""
    ev = ev or EV
    verdict = load(ev / f"verdict_{name}.json")
    notes = load(ev / f"causes_{name}.json")
    for k, v in standing(verdict).items():
        own = [c.get("latest", c["after_judging"]) for c in notes.get(k, []) if holds(c, v)]
        if v["times"] >= TWICE and own and own[0] == judgings(verdict)[-1][0]:
            return True
    return False


def why(name, now, missing):
    said = "; ".join(f"{k} ({now[k]['times']} judgings: \"{now[k]['words'][:90]}\")" for k in sorted(missing))
    return (f"the judges have said it before and its cause has not been measured since: {said}. Measure it on the photo "
            f"and on the garment: python drape/remarks.py cause {name} \"<remark>\" \"<what>\" <photo> <before> <after>")


def before_gpu(name, ev=None):
    """None, or why the cloth is not to be computed yet"""
    now, missing = state(name, ev)
    return why(name, now, missing) if missing and not measured_since(name, ev) else None


def before_judges(name, ev=None):
    """None, or why the two judges are not to be asked yet"""
    now, missing = state(name, ev)
    return why(name, now, missing) if missing else None


def cause(name, remark, what, photo, before, after, ev=None):
    """file a measured cause of a remark that stands"""
    ev = ev or EV
    verdict = load(ev / f"verdict_{name}.json")
    now = standing(verdict)
    if remark not in now:
        raise SystemExit(f"no judge's remark '{remark}' stands; those that do: {', '.join(sorted(now)) or 'none'}")
    photo, before, after = float(photo), float(before), float(after)
    if not abs(after - photo) < abs(before - photo):
        raise SystemExit(f"{what}: {after} is no nearer the photo's {photo} than {before} was: that is not mended yet")
    p = ev / f"causes_{name}.json"
    notes = load(p)
    old = notes.setdefault(remark, [])
    if any(c["what"].strip().lower() == what.strip().lower() and c["after_judging"] != now[remark]["last"] for c in old):
        raise SystemExit(f"'{what}' was mended before and the judges said it again: the cause is another, measure that")
    old.append({"what": what, "photo": photo, "before": before, "after": after,
                "after_judging": now[remark]["last"], "latest": judgings(verdict)[-1][0],
                "answers": len(verdict["answers"]), "when": time.strftime("%Y-%m-%d %H:%M")})
    p.write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")


def table(name, ev=None):
    now, missing = state(name, ev)
    ever = set(counted(load((ev or EV) / f"verdict_{name}.json")))
    for k, v in sorted(now.items(), key=lambda x: -x[1]["times"]):
        mark = "cause not measured" if k in missing else "said once" if v["times"] < TWICE else "cause measured"
        print(f"  {k}: {v['times']} judgings, {mark}. \"{v['words'][:110]}\"")
    if ever - set(now):
        print("  solved (not said in the last two judgings): " + ", ".join(sorted(ever - set(now))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        table(sys.argv[2])
    elif sys.argv[1:2] == ["cause"]:
        cause(*sys.argv[2:8])
        table(sys.argv[2])
    else:
        print(__doc__)
