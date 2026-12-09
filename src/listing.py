"""Generate a complete listing (title, bullet points, description, attributes) from a product photo.

Two engines:
  gemini    - a vision-language model writes the copy. It is GROUNDED on what our own CNN+NLP model
              confidently detected (type / colour / gender) and told not to contradict it or invent facts.
              Needs a free key from https://aistudio.google.com  ->  set GEMINI_API_KEY.
  template  - offline fallback when no key is set: builds the listing from our model's predictions only.

Either way, the generated title is then checked by our own model against the photo ("closing the loop"),
so a listing we generate is held to the same standard as a seller's.
"""
import io
import json
import os
import re
import threading

from PIL import Image

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "Marketplace product title, under 100 characters"},
        "bullets": {"type": "array", "items": {"type": "string"}, "description": "4-5 key feature bullet points"},
        "description": {"type": "string", "description": "60-110 word product description"},
        "attributes": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in
                           ("brand", "product_type", "colour", "gender", "material", "pattern", "fit_or_style", "occasion")},
        },
        "search_keywords": {"type": "array", "items": {"type": "string"}},
        "uncertain": {"type": "array", "items": {"type": "string"},
                      "description": "details that cannot be confirmed from the photo and the seller must verify"},
        "disagreement": {"type": "string",
                         "description": "empty, or what in the photo clearly contradicts the detected attributes"},
    },
    "required": ["title", "bullets", "description", "attributes", "search_keywords", "uncertain", "disagreement"],
}

PROMPT = """You write product listings for Indian fashion e-commerce marketplaces (Myntra, Flipkart, Amazon.in).
Write a listing for the product in this photo.

Verified by our image model (do not contradict these):
{facts}
Seller's notes (may be empty): {hints}

Rules:
- Describe only what is visible in the photo or stated by the seller. Never invent the brand, size, price,
  certifications, care instructions or performance claims.
- Brand: use the seller's brand if given, else a brand clearly printed on the product, else leave it empty
  and do not put any brand in the title.
- Material and other details you can't be sure of: write them as "appears to be ..." and list them in "uncertain".
- Title pattern: [Brand] [Gender] [Colour] [one or two key features] [Product type]. Under 100 characters,
  Title Case, no emojis, no ALL CAPS, no promotional words like "best" or "premium quality".
- Bullets: 4-5, each under 20 words, concrete and scannable.
- Description: 60-110 words, plain and accurate.
- If the photo clearly contradicts a verified attribute, still follow it in the copy but explain in "disagreement".
"""

_client = None
_model = None
_lock = threading.Lock()


class ListingError(Exception):
    pass


def gemini_available():
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _get_client():
    global _client
    with _lock:
        if _client is None:
            from google import genai
            _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return _client


def pick_model(client):
    """GEMINI_MODEL if set; otherwise the newest stable 'flash' model the key can use (names change often)."""
    global _model
    if os.getenv("GEMINI_MODEL"):
        return os.getenv("GEMINI_MODEL")
    if _model:
        return _model
    found = []
    try:
        for m in client.models.list():
            n = (m.name or "").split("/")[-1]
            acts = m.supported_actions or []
            if "generateContent" not in acts or "flash" not in n:
                continue
            if any(b in n for b in ("lite", "image", "tts", "live", "audio", "embed", "exp", "thinking", "8b")):
                continue
            v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
            found.append((("preview" not in n), float(v.group(1)) if v else 0.0, -len(n), n))
    except Exception:
        pass
    _model = max(found)[3] if found else "gemini-2.5-flash"
    return _model


def _facts(attrs):
    lines = []
    for key, name in (("articleType", "Product type"), ("baseColour", "Colour"), ("gender", "Gender")):
        a = attrs[key]
        if a.get("label"):
            lines.append(f"- {name}: {a['label']} ({a['confidence'] if key != 'articleType' else a['family_confidence']:.0%} sure)")
    return "\n".join(lines) or "- (nothing confident; describe what you see)"


STATUS = {"text": None, "image": None, "checked": None}   # last known Gemini state, shown in the app's status light


def _classify(msg):
    m = msg.lower()
    if "api key" in m or "api_key" in m or "401" in m or "403" in m and "permission" in m:
        return "bad_key"
    if "limit: 0" in m:
        return "not_in_free_tier"
    if "429" in m or "quota" in m or "resource_exhausted" in m:
        return "rate_limited"
    if "503" in m or "unavailable" in m or "overloaded" in m or "500" in m or "deadline" in m or "timed out" in m:
        return "busy"
    if "404" in m or "not found" in m:
        return "no_model"
    return "other"


FRIENDLY = {
    "bad_key": "Gemini rejected the API key. Check GEMINI_API_KEY.",
    "rate_limited": "Gemini's free-tier limit was reached for now. Wait a minute and try again, or use the offline writer.",
    "busy": "Gemini is busy right now (high demand on Google's side). Try again in a minute, or use the offline writer.",
    "no_model": "That Gemini model isn't available to this key.",
    "not_in_free_tier": "This Gemini model isn't included in the free tier. It needs billing turned on for the key.",
    "other": "Gemini couldn't answer this time. Try again, or use the offline writer.",
}


def _fallback_models(client, first):
    """The chosen model, then lighter ones (usually less busy), without repeats."""
    out = [first]
    for m in (os.getenv("GEMINI_FALLBACK_MODEL"), "gemini-2.5-flash-lite", "gemini-2.0-flash"):
        if m and m not in out:
            out.append(m)
    return out


def _fast_config(types, model, schema, temperature, timeout_s, max_tokens=None, thinking=True):
    """Generation settings tuned for speed: minimal 'thinking' (it adds 10-40 s on newer flash models) and a hard
    per-request timeout so a slow call falls back instead of hanging."""
    kw = dict(response_mime_type="application/json", response_json_schema=schema, temperature=temperature,
              http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
    if max_tokens:
        kw["max_output_tokens"] = max_tokens
    if thinking:
        if re.search(r"gemini-2\.5-flash", model):
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif re.search(r"gemini-[3-9]", model):
            kw["thinking_config"] = types.ThinkingConfig(thinking_level="low")
    return types.GenerateContentConfig(**kw)


def gemini_json(prompt, schema, image=None, temperature=0.4, on_retry=None, deadline_s=45, timeout_s=25,
                fast=False, max_tokens=None):
    """One structured-JSON call to Gemini with a time budget, retries and lighter-model fallback.
    fast=True starts with a Flash-Lite model (used by the chat assistant). Raises ListingError with a
    plain-language message (and .kind) when every attempt fails or the time budget runs out."""
    import time
    if not gemini_available():
        raise ListingError("This needs a Gemini API key. Get a free one at https://aistudio.google.com and set GEMINI_API_KEY.")
    from google.genai import types
    client = _get_client()
    contents = [prompt]
    if image is not None:
        im = image.convert("RGB").copy(); im.thumbnail((768, 768))          # smaller upload, same understanding
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
        contents.insert(0, types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
    t0, last = time.time(), "other"
    models = _fallback_models(client, pick_model(client))
    if fast:
        lite = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash-lite")
        models = [lite] + [m for m in models if m != lite]
    for model in models:
        thinking = True
        for attempt, wait in enumerate((0, 2)):
            left = deadline_s - (time.time() - t0)
            if left < 4:
                break
            if wait:
                if on_retry:
                    on_retry(model, attempt)
                time.sleep(min(wait, max(0, left - 4)))
            try:
                cfg = _fast_config(types, model, schema, temperature, min(timeout_s, left), max_tokens, thinking)
                resp = client.models.generate_content(model=model, contents=contents, config=cfg)
                STATUS.update(text="connected", checked=time.time())
                return json.loads(resp.text), model
            except json.JSONDecodeError:
                last = "other"; break
            except Exception as e:
                msg = str(e)
                if thinking and "thinking" in msg.lower():           # this model doesn't accept the setting: retry without
                    thinking = False
                    try:
                        cfg = _fast_config(types, model, schema, temperature, min(timeout_s, left), max_tokens, False)
                        resp = client.models.generate_content(model=model, contents=contents, config=cfg)
                        STATUS.update(text="connected", checked=time.time())
                        return json.loads(resp.text), model
                    except Exception as e2:
                        msg = str(e2)
                last = "busy" if "timed out" in msg.lower() or "timeout" in msg.lower() else _classify(msg)
                if last == "bad_key":
                    STATUS.update(text="bad_key", checked=time.time())
                    err = ListingError(FRIENDLY[last]); err.kind = last; raise err
                if last in ("no_model", "not_in_free_tier") or last not in ("busy", "rate_limited"):
                    break
        if deadline_s - (time.time() - t0) < 4:
            break
    if time.time() - t0 >= deadline_s - 4 and last in ("busy", "other"):
        last = "busy"
    STATUS.update(text="busy" if last in ("busy", "rate_limited") else STATUS.get("text"), checked=time.time())
    err = ListingError(FRIENDLY.get(last, FRIENDLY["other"])); err.kind = last
    raise err


def check_status():
    """Cheap check (lists models, no generation): is a key set and does Google accept it?"""
    import time
    if not gemini_available():
        STATUS.update(text="no_key", image="no_key", checked=time.time()); return STATUS
    try:
        names = [m.name for m in _get_client().models.list()]
        STATUS.update(text=STATUS["text"] if STATUS["text"] == "busy" else "connected", checked=time.time())
        if STATUS["image"] is None:
            STATUS["image"] = "unknown" if any("image" in n for n in names) else "unavailable"
    except Exception as e:
        STATUS.update(text="bad_key" if _classify(str(e)) == "bad_key" else "offline", checked=time.time())
    return STATUS


def generate_gemini(image: Image.Image, attrs, hints=""):
    data, model = gemini_json(PROMPT.format(facts=_facts(attrs), hints=hints.strip() or "(none)"), SCHEMA, image)
    data["engine"], data["model"] = "gemini", model
    return _clean(data)


def generate_template(attrs, hints=""):
    """Offline listing from our model's confident predictions only. Plain, but never makes things up."""
    t, c, g = attrs["articleType"], attrs["baseColour"], attrs["gender"]
    known_type = t.get("label")
    typ = known_type or "Product"
    colour = c.get("label") or ""
    gender = g.get("label") if g.get("label") not in (None, "Unisex") else ""
    brand = _brand_from_hints(hints)
    title = " ".join(x for x in (brand, gender, colour, typ) if x)
    who = {"Men": "men", "Women": "women", "Boys": "boys", "Girls": "girls", "Unisex": "everyone"}.get(g.get("label") or "", "")
    bullets = [b for b in (
        f"Product type: {typ}" if known_type else "",
        f"Colour: {colour}" if colour else "",
        f"Designed for {who}" if who else "",
        "Photographed on a clean background so the product is shown as it is",
        "Check the size chart and material details before buying") if b]
    lead = " ".join(x for x in (colour, typ.lower() if known_type else "product") if x)
    desc = (f"{lead[:1].upper() + lead[1:]}{' for ' + who if who else ''}{' from ' + brand if brand else ''}. "
            "Add material, fit, size and care details here: they can't be confirmed from a photo alone.")
    return _clean({"title": title, "bullets": bullets, "description": desc,
                   "attributes": {"brand": brand, "product_type": known_type or "", "colour": colour, "gender": gender,
                                  "material": "", "pattern": "", "fit_or_style": "", "occasion": ""},
                   "search_keywords": [w for w in {typ.lower(), f"{colour} {typ}".lower().strip(),
                                                  f"{gender} {typ}".lower().strip()} if w],
                   "uncertain": (["product type"] if not known_type else []) +
                                ["material", "size", "fit", "care instructions"], "disagreement": "",
                   "engine": "template", "model": None})


def _brand_from_hints(hints):
    m = re.search(r"brand\s*[:=-]\s*([A-Za-z0-9&'. -]{1,30})", hints or "", re.I)
    return m.group(1).strip().title() if m else ""


def _clean(d):
    d["title"] = re.sub(r"\s+", " ", d.get("title", "")).strip()[:120]
    d["bullets"] = [b.strip().lstrip("•-* ").strip() for b in d.get("bullets", []) if b and b.strip()][:6]
    d["description"] = d.get("description", "").strip()
    d.setdefault("attributes", {}); d.setdefault("search_keywords", []); d.setdefault("uncertain", [])
    d.setdefault("disagreement", "")
    return d


def generate(image: Image.Image, attrs, hints="", engine="auto"):
    """engine: auto (Gemini, falling back to the offline writer if Gemini is busy), gemini, or template."""
    if engine == "gemini" or (engine == "auto" and gemini_available()):
        if not gemini_available():
            raise ListingError("No GEMINI_API_KEY set. Get a free key at https://aistudio.google.com and set it.")
        try:
            return generate_gemini(image, attrs, hints)
        except ListingError as e:
            if engine == "gemini" or getattr(e, "kind", "") == "bad_key":
                raise
            d = generate_template(attrs, hints)
            d["fallback_note"] = f"Written offline because Gemini couldn't answer: {e}"
            return d
    return generate_template(attrs, hints)


def listing_text(d):
    """Plain-text version for copying/downloading."""
    lines = [d["title"], "", *[f"• {b}" for b in d["bullets"]], "", d["description"]]
    attrs = {k: v for k, v in d.get("attributes", {}).items() if v}
    if attrs:
        lines += ["", "Attributes:", *[f"  {k.replace('_', ' ').title()}: {v}" for k, v in attrs.items()]]
    if d.get("search_keywords"):
        lines += ["", "Keywords: " + ", ".join(d["search_keywords"])]
    return "\n".join(lines)
