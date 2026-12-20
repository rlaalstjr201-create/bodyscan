"""What a blind judge saw and said, read from the judge's own conversation record, and the worn photos put before it
(drape/JUDGING.md, rules 2 to 4). Earlier judges were all handed the project's notes before they opened a picture:
an answer is only taken from a record that shows the brief, no notes, and one model."""
import json
import pathlib
import re

LEAST = 30          # characters: a line of the notes this long found in the record means the judge had them
FAMILIES = ("opus", "sonnet")
NONE_WHY = 20       # characters: "no worn photo" needs a reason this long
PHOTO = (".jpg", ".jpeg", ".png", ".webp")


def worn(root, name, flat):
    """(the worn photos of products/<name>/worn.json, its note). flat: the flat-lay photos, which are not worn ones"""
    d = root / f"products/{name}"
    f = d / "worn.json"
    if not f.exists():
        raise SystemExit(f"the worn photos are not picked: write {f.as_posix()} as "
                         '{"worn": ["src/..."], "_by": "who looked, when"} or {"worn": [], "_none": "why there is none"}')
    try:
        w = json.loads(f.read_text(encoding="utf-8"))
        paths = [d / p.replace("\\", "/") for p in w["worn"]]
        why = w.get("_none") or ""
        why = why.strip() if isinstance(why, str) else None      # a number is no reason (review)
        if why is None:
            raise TypeError("_none is not words")
    except (ValueError, TypeError, KeyError, AttributeError) as e:      # a broken list stopped release with a crash (review, 2026-12-20)
        raise SystemExit(f"{f.as_posix()} is not a list of worn photos: {type(e).__name__} {e}")
    if not paths and len(why) < NONE_WHY:
        raise SystemExit(f"{f.as_posix()} lists no worn photo and does not say why ({NONE_WHY} characters at least)")
    for p in paths:
        if not p.is_file() or d.resolve() not in p.resolve().parents or p.suffix.lower() not in PHOTO:
            raise SystemExit(f"worn photo {p.as_posix()} is not a photo of this product")
    seen = {pathlib.Path(q).read_bytes() for q in flat}
    if len({p.read_bytes() for p in paths}) < len(paths) or any(p.read_bytes() in seen for p in paths):
        raise SystemExit("a worn photo is given twice or is a flat-lay photo")
    return paths, str(w.get("_by") or why).strip()


def key(path):
    """the folder name Claude Code keeps a project's records and notes under"""
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def memo_lines(root, home):
    """the lines of the project's notes that give them away: CLAUDE.md of the repository and the memory of the project and
    of the folder it lies in"""
    files = [root / "CLAUDE.md"]
    for k in {key(root), key(root.parent)}:
        files += sorted((home / ".claude/projects" / k / "memory").glob("*.md"))
    lines = {s.strip() for f in files if f.is_file() for s in f.read_text(encoding="utf-8", errors="replace").splitlines()}
    return sorted(s for s in lines if len(s) >= LEAST)


def strings(x):
    """every string in a record's entry, however deep"""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def text_of(msg):
    """what a message says: its text, or what an agent hands back to the session that called it"""
    c = (msg or {}).get("content")
    if isinstance(c, str):
        return c
    said = [b.get("text", "") if b.get("type") == "text" else str((b.get("input") or {}).get("message", ""))
            for b in c or [] if isinstance(b, dict) and (b.get("type") == "text" or b.get("name") == "SubagentHandback")]
    return "\n".join(said)


def family(model):
    return next((f for f in FAMILIES if f in (model or "")), None)


def answer_in(text):
    """the JSON object the judge answered with, fenced or not"""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < i:
        raise SystemExit("the judge's last message holds no JSON answer")
    try:
        v = json.loads(s[i:j + 1])
    except json.JSONDecodeError as e:
        raise SystemExit(f"the judge's answer is not JSON: {e}")
    faults = v.get("faults")
    if not (isinstance(v.get("would_you_show_it_to_a_customer"), bool) and isinstance(v.get("looks_like_real_cloth"), (int, float))
            and isinstance(faults, list) and all(isinstance(x, dict) for x in faults)):      # a missing key crashed the filing (review)
        raise SystemExit("the judge's answer lacks would_you_show_it_to_a_customer (true/false), looks_like_real_cloth or faults")
    return v


def first_words(msg):
    """the first message, which must be the brief and nothing else. The desktop app puts a note of linked sessions in front
    of it in a session started from another; that note was let through and coaching hidden in its names and states
    passed (review, 2026-12-20): a judge is a session of its own, linked to none"""
    return text_of(msg).strip()


def rows_of(path):
    """the record's entries, or a refusal that says why it cannot be read"""
    try:
        rows = [json.loads(s) for s in pathlib.Path(path).read_text(encoding="utf-8").split("\n") if s.strip()]      # not splitlines: U+2028 in a string split it
    except (OSError, ValueError) as e:
        raise SystemExit(f"the record cannot be read: {type(e).__name__} {e}")
    if not all(isinstance(r, dict) for r in rows):
        raise SystemExit("the record holds a line that is not an entry")
    return rows


def read(path, brief_of, memo):
    """{"answer", "model", "void"} of a judge's record. brief_of(judge): the brief that judge was given, word for word; memo:
    the lines of the notes. Refused when the record does not start with that brief. void says why the answer cannot count
    for the garment: a line of the notes in the record, more or fewer than one model, or words to the judge after the brief. A void "no" still counts against
    it: dropping it let the same judge be asked until it said yes (review, 2026-12-20)"""
    rows = rows_of(path)
    said = [r for r in rows if r.get("type") in ("user", "assistant") and isinstance(r.get("message"), dict)]
    if not said or said[0].get("type") != "user":
        raise SystemExit("the record does not start with a message to the judge")
    replies = [r for r in said if r["type"] == "assistant" and text_of(r.get("message")).strip()]
    if not replies:
        raise SystemExit("the judge did not answer")
    v = answer_in(text_of(replies[-1]["message"]))
    if first_words(said[0].get("message")) != brief_of(v.get("judge")).strip():
        raise SystemExit(f"the record of judge {v.get('judge')} does not start with that judge's brief, word for word")
    every = "\n".join(s for r in rows for s in strings(r))
    void = []
    hit = next((s for s in memo if s in every), None)
    if hit:
        void.append(f"the judge had the project's notes ({hit[:60]}...) (JUDGING.md rule 3)")
    models = {r["message"].get("model") for r in said if r["type"] == "assistant"} - {None, "<synthetic>"}
    if len(models) != 1:
        void.append(f"the record shows {len(models)} models, not one: {sorted(models)}")
    told = [text_of(r["message"]).strip() for r in said[1:]      # isMeta: the program's own lines, as an image's size after Read (review)
            if r["type"] == "user" and not r.get("isMeta") and text_of(r["message"]).strip()]
    if told:      # after the brief only tools speak to the judge: words from anyone else coach it (review, 2026-12-20)
        void.append(f"the judge was told more after the brief: {told[0][:60]}")
    return {"answer": v, "model": ", ".join(sorted(models)), "void": "; ".join(void)}
