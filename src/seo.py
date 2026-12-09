"""Title, description and keyword analysis: length, structure, stuffing, readability and keyword coverage."""
import re
from collections import Counter

STOP = set("""a an the and or for with of in on to by from at as is are this that these those your you our it its be
            made new men women mens womens boys girls kids unisex""".split())
PROMO = {"best", "cheapest", "free", "sale", "offer", "discount", "deal", "hot", "trending", "latest", "premium", "top",
         "quality", "amazing", "awesome", "superb", "luxury"}
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F000-\U0001F2FF☀-⛿]")


def words(text):
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text or "")


def syllables(word):
    w = word.lower().strip("'-")
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def flesch(text):
    ws = words(text)
    sents = max(1, len(re.findall(r"[.!?]+(\s|$)", text or "")) or 1)
    if not ws:
        return None
    s = sum(syllables(w) for w in ws)
    return round(206.835 - 1.015 * (len(ws) / sents) - 84.6 * (s / len(ws)), 1)


def readability_label(score):
    if score is None:
        return "No text"
    if score >= 60:
        return "Easy to read"
    if score >= 40:
        return "Fairly difficult"
    return "Hard to read"


def stuffing(text, threshold_title=False):
    """Words repeated too often: 3+ times in a title, or >4% density (and 5+ uses) in a description."""
    ws = [w.lower() for w in words(text) if w.lower() not in STOP and len(w) > 2]
    if not ws:
        return []
    c = Counter(ws)
    if threshold_title:
        return [w for w, n in c.items() if n >= 3]
    return [w for w, n in c.items() if n >= 5 and n / len(ws) > 0.04]


def analyse_title(title, policy, brand=None, type_words=(), colour=None, gender=None):
    t = (title or "").strip()
    n = len(t)
    issues, ok = [], []
    if n == 0:
        issues.append(("critical", "title_missing", "The title is empty."))
        return {"length": 0, "issues": issues, "ok": ok, "parts": {}}
    if n < policy["title_min"]:
        issues.append(("warning", "title_short", f"The title is {n} characters. Aim for {policy['title_min']}–{policy['title_max']}: "
                                                 "short titles miss search keywords."))
    elif n > policy["title_max"]:
        issues.append(("warning", "title_long", f"The title is {n} characters, over the {policy['title_max']} limit. It may be cut off or rejected."))
    else:
        ok.append(f"Title length is {n} characters (limit {policy['title_max']}).")
    low = t.lower()
    tw = {w.lower().rstrip("s") for w in words(t)}
    parts = {
        "brand": bool(brand and brand.lower() in low),
        "product_type": bool(type_words and any(k in low.replace("-", "") or k in tw for k in type_words)),
        "colour": bool(colour and all(x in low for x in colour.lower().split())),
        "gender": bool(gender and re.search(rf"\b{re.escape(gender.lower())}\b", low)) or gender in (None, "", "Unisex"),
    }
    for k, label in (("brand", "brand"), ("product_type", "product type"), ("colour", "colour"), ("gender", "gender")):
        if k == "brand" and not brand:
            continue
        if k == "colour" and not colour:
            continue
        if not parts[k]:
            issues.append(("warning", f"title_no_{k}", f"The title doesn't include the {label}. Buyers search by it."))
    caps = [w for w in words(t) if len(w) > 2 and w.isupper() and not re.search(r"\d", w)]
    if len(caps) > policy["max_caps_words"]:
        issues.append(("warning", "title_caps", f"{len(caps)} words in ALL CAPS ({', '.join(caps[:4])}). Use Title Case."))
    if not policy.get("allow_emoji") and EMOJI.search(t):
        issues.append(("warning", "title_emoji", "Emojis aren't allowed in titles."))
    bad_chars = sorted({ch for ch in t if not ch.isalnum() and not ch.isspace() and ch not in policy.get("allow_special", "")})
    if bad_chars:
        issues.append(("warning", "title_chars", f"Unusual characters in the title: {' '.join(bad_chars)}"))
    rep = stuffing(t, threshold_title=True)
    if rep:
        issues.append(("warning", "title_stuffing", f"Repeated words look like keyword stuffing: {', '.join(rep)}."))
    if t.count(",") >= 5 or t.count("|") >= 4:
        issues.append(("warning", "title_list", "The title reads like a keyword list. Write it as one product name."))
    promo = sorted({w.lower() for w in words(t)} & PROMO)
    if promo:
        issues.append(("warning", "title_promo", f"Promotional words in the title: {', '.join(promo)}."))
    return {"length": n, "issues": issues, "ok": ok, "parts": parts}


def analyse_description(desc, bullets, title, policy):
    d = (desc or "").strip()
    wc = len(words(d))
    issues, ok = [], []
    if wc == 0:
        issues.append(("critical", "desc_missing", "There's no description."))
    elif wc < policy["description_min_words"]:
        issues.append(("warning", "desc_short", f"The description has {wc} words. Aim for at least {policy['description_min_words']}: "
                                                "cover material, fit, care and use."))
    else:
        ok.append(f"Description has {wc} words.")
    fl = flesch(d) if d else None
    if fl is not None and fl < 30:
        issues.append(("warning", "desc_readability", f"The description is hard to read (score {fl}). Use shorter sentences."))
    sents = [s for s in re.split(r"[.!?]+\s", d) if s.strip()]
    long_s = [s for s in sents if len(words(s)) > 35]
    if long_s:
        issues.append(("warning", "desc_long_sentences", f"{len(long_s)} sentence(s) over 35 words."))
    nb = len([b for b in bullets or [] if b.strip()])
    if nb < 3:
        issues.append(("warning", "bullets_few", f"{nb} bullet point(s). Add 4–6 short key features buyers can scan."))
    elif nb > 8:
        issues.append(("warning", "bullets_many", f"{nb} bullet points. Keep it to the 4–6 most important."))
    else:
        ok.append(f"{nb} bullet points.")
    rep = stuffing(d)
    if rep:
        issues.append(("warning", "desc_stuffing", f"Words repeated unnaturally often: {', '.join(rep)}."))
    if d and title and d.strip().lower() == title.strip().lower():
        issues.append(("warning", "desc_copy", "The description just repeats the title."))
    if d and "\n" not in d and wc > 120 and nb == 0:
        issues.append(("warning", "desc_wall", "One long block of text. Split it into short paragraphs or bullet points."))
    return {"words": wc, "readability": fl, "readability_label": readability_label(fl), "bullets": nb,
            "issues": issues, "ok": ok}


def keyword_coverage(text, keywords):
    low = (text or "").lower().replace("-", " ")
    present, missing = [], []
    for k in dict.fromkeys(k.lower() for k in keywords if k):
        (present if k.replace("-", " ") in low else missing).append(k)
    return {"present": present, "missing": missing,
            "coverage": round(len(present) / len(present + missing), 3) if (present or missing) else None}


def slugify(text, max_len=75):
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower().replace("&", " and ")).strip("-")
    while len(s) > max_len and "-" in s:
        s = s.rsplit("-", 1)[0]
    return s


def handle_from(value):
    """Accepts a full product URL or just the handle; returns the handle (last path segment)."""
    v = (value or "").strip().split("?")[0].split("#")[0].rstrip("/")
    return v.rsplit("/", 1)[-1] if v else ""


def analyse_handle(value, type_words=()):
    h = handle_from(value)
    issues = []
    if not h:
        return {"handle": "", "issues": [("info", "handle_missing", "No URL handle given. A readable handle like "
                                                                     "‘red-tape-men-black-sandals’ helps search engines.")]}
    if h != h.lower():
        issues.append(("warning", "handle_case", "The URL handle has capital letters. Use lowercase."))
    if re.search(r"[^a-zA-Z0-9\-]", h) or "_" in h:
        issues.append(("warning", "handle_chars", "The URL handle has spaces, underscores or symbols. Use words joined by hyphens."))
    if re.search(r"\d{6,}", h) or re.fullmatch(r"[a-z]{0,3}\d+[a-z0-9]*", h.lower()):
        issues.append(("warning", "handle_id", "The URL handle looks like an ID or code. Use the product's name instead."))
    if len(h) > 75:
        issues.append(("warning", "handle_long", f"The URL handle is {len(h)} characters. Keep it under 75."))
    words = {w for w in re.split(r"[^a-z0-9]+", h.lower()) if w}
    if type_words and not any(w.rstrip("s") in {x.rstrip("s") for x in words} for w in type_words):
        issues.append(("warning", "handle_no_type", "The URL handle doesn't include the product type."))
    return {"handle": h, "issues": issues}
