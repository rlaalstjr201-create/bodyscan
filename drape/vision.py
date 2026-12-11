"""Asks a vision model to point at things in a photo. Gemini's API (free tier key) by default; OpenRouter's free models
with VISION=openrouter (only ids ending in ':free' may be called, so nothing is billed). Without an explicit model,
the models that passed drape/vision_bench.py (drape/vision_models.json) are tried in order: a busy or rate-limited
one hands over to the next. Keys come from
the environment, ~/.config/bodyscan/keys.env, or (OpenRouter, user's choice 2026-12-11) ~/agentjrny/.env; never
from this repo, never printed.

    pts = ask_points(img_path, {"hps_left": "the left shoulder-neck point ...", ...})
      -> {"hps_left": [x, y] in image pixels or None, ...}

Gemini gives points as [y, x] on a 0-1000 grid; here they come back in pixels. Callers must check the points against
measurements they can make another way (outline, size chart): a model's point is a candidate, not a fact.
"""
import os, json, base64, time, pathlib
import requests

MODEL = os.environ.get("VISION_MODEL", "gemini-3.5-flash")
OR_MODEL = os.environ.get("VISION_MODEL", "google/gemma-4-31b-it:free")
KEY_FILES = [pathlib.Path.home() / ".config" / "bodyscan" / "keys.env", pathlib.Path.home() / ".config" / "bodyscan" / "gemini.env",
             pathlib.Path.home() / "agentjrny" / ".env"]


# OpenAI-compatible providers with a free tier (drape/FREE_VISION_KEYS.md says how to get each key). Model ids are
# "<provider>:<model>", e.g. "nvidia:meta/llama-4-maverick-17b-128e-instruct"; a bare id uses VISION (default gemini).
# Nothing here can stop a provider from billing an account that has a card on it: the keys must come from accounts
# without one (OpenRouter: only ':free' ids are sent).
PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "zai": ("https://api.z.ai/api/paas/v4/chat/completions", "ZAI_API_KEY"),
    "hf": ("https://router.huggingface.co/v1/chat/completions", "HF_TOKEN"),
    "cloudflare": ("https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions", "CLOUDFLARE_API_TOKEN"),
    "cohere": ("https://api.cohere.ai/compatibility/v1/chat/completions", "COHERE_API_KEY"),
}


def split_model(model):
    """'nvidia:meta/llama...' -> ('nvidia', 'meta/llama...'); 'gemini:x' -> ('gemini', 'x'); bare -> (VISION, model)"""
    if model and ":" in model and model.split(":", 1)[0] in set(PROVIDERS) | {"gemini"}:
        return tuple(model.split(":", 1))
    return os.environ.get("VISION", "gemini"), model


class NoKey(RuntimeError):
    pass


def key(name="GEMINI_API_KEY"):
    k = os.environ.get(name)
    if k:
        return k.strip()
    # agentjrny/.env is read for the OpenRouter key only: a Gemini key there may have billing on
    for f in (KEY_FILES if name == "OPENROUTER_API_KEY" else KEY_FILES[:2]):
        if f.exists():
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                if line.strip().startswith(name + "="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise NoKey(f"no {name}: put {name}=... in {KEY_FILES[0]}")


def ask_json_or(img, prompt, model=None, retries=3, max_side=1600, provider="openrouter"):
    """OpenAI-compatible chat completion with the image (OpenRouter: free models only). Returns (parsed JSON, (W, H))."""
    model = model or OR_MODEL
    if provider == "openrouter" and not model.endswith(":free"):
        raise ValueError(f"{model}: only ':free' models may be called (no billing)")
    url, kname = PROVIDERS[provider]
    if "{CLOUDFLARE_ACCOUNT_ID}" in url:
        url = url.replace("{CLOUDFLARE_ACCOUNT_ID}", key("CLOUDFLARE_ACCOUNT_ID"))
    data, size = _png_bytes(img, max_side)
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}},
                {"type": "text", "text": prompt + "\nAnswer with the JSON object only."}]}]}
    for i in range(retries):
        r = requests.post(url, timeout=180, json=body,
                          headers={"Authorization": "Bearer " + key(kname), "Content-Type": "application/json"})
        if r.status_code == 200:
            try:
                t = r.json()["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError, ValueError):
                raise RuntimeError(f"{provider} 200 without an answer: {r.text[:300]}")
            a, b = t.find("{"), t.rfind("}")
            if a >= 0 and b > a:
                try:
                    return json.loads(t[a:b + 1]), size
                except json.JSONDecodeError:
                    pass
            if i < retries - 1:
                continue
            raise RuntimeError(f"{model}: no JSON in answer: {t[:200]}")
        if r.status_code in (429, 500, 502, 503) and i < retries - 1:
            time.sleep(15 * (i + 1)); continue
        raise RuntimeError(f"{provider} {r.status_code}: {r.text[:300]}")


def _png_bytes(img, max_side=1600):
    from PIL import Image
    import io
    im = Image.open(img).convert("RGB") if isinstance(img, (str, pathlib.Path)) else img.convert("RGB")
    s = min(1.0, max_side / max(im.size)); W, H = im.size
    if s < 1:
        im = im.resize((round(W * s), round(H * s)))
    b = io.BytesIO(); im.save(b, "PNG")
    return b.getvalue(), (W, H)


def ask_json(img, prompt, schema=None, retries=int(os.environ.get("VISION_RETRIES", 5)), model=None, max_side=1600):
    prov, model = split_model(model)
    if prov != "gemini":
        return ask_json_or(img, prompt, model, max_side=max_side, provider=prov)
    data, size = _png_bytes(img, max_side)
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/png", "data": base64.b64encode(data).decode()}},
                                    {"text": prompt}]}],
            "generationConfig": {"temperature": 0, "response_mime_type": "application/json"}}
    if schema:
        body["generationConfig"]["response_schema"] = schema
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model or MODEL}:generateContent"
    for i in range(retries):
        r = requests.post(url, headers={"x-goog-api-key": key(), "Content-Type": "application/json"}, json=body, timeout=120)
        if r.status_code == 200:
            try:
                return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"]), size
            except (KeyError, IndexError, TypeError, ValueError):
                raise RuntimeError(f"Gemini 200 without a JSON answer: {r.text[:300]}")
        if r.status_code in (429, 500, 503) and i < retries - 1:
            time.sleep(30 * (i + 1)); continue
        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:300]}")


def allowed():
    """the benchmarked models, best first, as '<provider>:<model>' (every provider: failover crosses providers)"""
    f = pathlib.Path(__file__).with_name("vision_models.json")
    return json.loads(f.read_text(encoding="utf-8"))["models"] if f.exists() else []


def ask_points(img, what, context="", model=None, max_side=1600):
    """what: {name: description}. Returns {name: [x, y] pixels or None}. model None: the benchmarked models in
    order; raises if none passed the benchmark (no unvetted model reads garments)."""
    if model is None:
        ms = allowed()
        if not ms:
            raise RuntimeError("no vision model has passed drape/vision_bench.py")
        return _each_allowed(lambda m_: ask_points(img, what, context, m_, max_side))
    names = list(what)
    prompt = (context + "\nPoint at each of these in the image. Answer JSON: {name: [y, x]} with y and x on a 0-1000 "
              "grid of the image (0,0 top left), or null if it is not visible. Be exact to the pixel.\n" +
              "\n".join(f"- {n}: {d}" for n, d in what.items()))
    schema = {"type": "OBJECT", "properties": {n: {"type": "ARRAY", "items": {"type": "NUMBER"}, "nullable": True} for n in names},
              "required": names}
    prov, _ = split_model(model)
    js, (W, H) = ask_json(img, prompt, schema if prov == "gemini" else None, model=model, max_side=max_side)
    if not isinstance(js, dict):
        raise RuntimeError(f"{model}: answer is not a JSON object: {str(js)[:200]}")
    out = {}
    for n in names:
        v = js.get(n)
        ok = (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(c, (int, float)) for c in v)
              and all(0 <= c <= 1000 for c in v))
        out[n] = [v[1] / 1000 * W, v[0] / 1000 * H] if ok else None   # malformed = not found (the caller checks)
    return out


def _each_allowed(call):
    """call(model) with each benchmarked model in order; any failure of one (busy, quota, a bad answer) hands over to
    the next. No benchmarked model: raise (no unvetted model reads garments). Missing key or a paid model: raise."""
    ms = allowed()
    if not ms:
        raise RuntimeError("no vision model has passed drape/vision_bench.py")
    err = None
    for m_ in ms:
        try:
            return call(m_)
        except (NoKey, ValueError):
            raise
        except Exception as e:
            err = e; print(f"  vision {m_} failed ({str(e)[:80]}): next model", flush=True)
    raise RuntimeError(f"every benchmarked model failed; last: {err}")


def ask_json_vetted(img, prompt, max_side=1600):
    """ask_json with the benchmarked models only, in order, handing over on failure"""
    return _each_allowed(lambda m_: ask_json(img, prompt, model=m_, max_side=max_side))


if __name__ == "__main__":
    import sys
    try:
        key("OPENROUTER_API_KEY" if os.environ.get("VISION", "gemini") == "openrouter" else "GEMINI_API_KEY"); print("key found")
    except NoKey as e:
        print(e); sys.exit(1)


def refine_point(img, name, desc, est, half, context="", model=None, offsets=((0, 0), (0.3, -0.25))):
    """Sharper point: ask again on crops (side 2*half px) around the estimate, shifted by `offsets` (fractions of
    half) so the answer does not just echo the crop's centre. Returns (mean point, spread px) or (None, None)."""
    from PIL import Image
    im = Image.open(img).convert("RGB") if isinstance(img, (str, pathlib.Path)) else img
    pts = []
    for ox, oy in offsets:
        cx, cy = est[0] + ox * half, est[1] + oy * half
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        crop = im.crop((x0, y0, int(min(im.size[0], cx + half)), int(min(im.size[1], cy + half))))
        try:
            p = ask_points(crop, {name: desc}, context + " (zoomed crop of the photo)", model=model)[name]
        except Exception:
            p = None
        if p is not None:
            pts.append((p[0] + x0, p[1] + y0))
    if len(pts) < len(offsets):
        return None, None
    import numpy as np
    P = np.array(pts)
    return P.mean(0).tolist(), float(np.linalg.norm(P - P.mean(0), axis=1).max() * 2)


def refine_group(img, what, est, ppc, context="", model=None, margin_cm=6.0, offsets=((0, 0), (0.25, -0.2)), up=1400):
    """Sharper points for a small group close together (one cuff: its two corners and the rib top): ask again on a
    crop around the group, enlarged to `up` px, once per offset (fractions of the half side, so the answer cannot
    just echo the crop's centre). what: {name: description}; est: {name: [x, y]} from the whole photo. Returns
    {name: ([x, y] mean of the crops, spread px)} for the points every crop found; the caller decides on the spread.
    Whole-photo answers of a 1500 px picture put the cuff ~1 cm off where the rest was within 0.5 (2026-12-11)."""
    from PIL import Image
    im = Image.open(img).convert("RGB") if isinstance(img, (str, pathlib.Path)) else img.convert("RGB")
    E = [v for v in est.values() if v is not None]
    if not E:
        return {}
    xs, ys = [e[0] for e in E], [e[1] for e in E]
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + margin_cm * ppc
    got = {n: [] for n in what}
    for ox, oy in offsets:
        cx, cy = (max(xs) + min(xs)) / 2 + ox * half, (max(ys) + min(ys)) / 2 + oy * half
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(im.size[0], cx + half)), int(min(im.size[1], cy + half))
        crop = im.crop((x0, y0, x1, y1)); s = up / max(crop.size)
        crop = crop.resize((round(crop.size[0] * s), round(crop.size[1] * s)), Image.LANCZOS)
        r = ask_points(crop, what, context + " (enlarged crop of the photo around this part)", model=model, max_side=up)
        for n, p in r.items():
            if p is not None:
                got[n].append((x0 + p[0] / s, y0 + p[1] / s))
    out = {}
    for n, ps in got.items():
        if len(ps) == len(offsets):
            P = [[sum(c) / len(ps) for c in zip(*ps)]][0]
            sp = max(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a in ps for b in ps)
            out[n] = (P, sp)
    return out
