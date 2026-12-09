"""Listing optimizer: turns an audit into individual, accept-or-reject suggestions, plus translation.

Every suggestion is built from facts the seller already gave (title, description, specifications), what
our model confidently sees in the photo, or (with Gemini) what's visible in the photo. It never adds
unverifiable claims; misleading claims are rewritten to match the specifications instead.

Suggestion ops (applied by apply()):
  set_field   {"field": "title"|"description", "value": str}
  set_bullets {"value": [str]}
  set_spec    {"key": str, "value": str}
  replace     {"field": "title"|"description"|"bullets", "old": str, "new": str}
"""
import copy
import re

import claims as claims_mod
import listing as listing_mod
from rules import FIELD_PATTERNS
import seo as seo_mod
from seo import PROMO, STOP
from rules import ARTICLE_TO_CATEGORY
from taxonomy import (DISPLAY, FAMILY_OF, all_type_keywords, display_name, family_keywords, keywords_for, norm_words,
                      tidy_title)

# Type names offered when the title and photo may name different kinds of the same product
TYPE_PHRASES = {"Sports Shoes": ["Running Shoes", "Sports Shoes"], "Casual Shoes": ["Casual Shoes", "Boots", "Sneakers", "Loafers"],
                "Formal Shoes": ["Formal Shoes"], "Sandals": ["Sandals"], "Sports Sandals": ["Sports Sandals"],
                "Flip Flops": ["Flip Flops", "Sliders"], "Kurtis": ["Kurti"], "Kurtas": ["Kurta"], "Tunics": ["Tunic"],
                "Deodorant": ["Deodorant"], "Perfume and Body Mist": ["Perfume"]}

GENDER_WORDS = {"men", "women", "boys", "girls", "unisex", "man", "woman", "mens", "womens", "kids", "for"}
COLOURS = {"black", "white", "blue", "navy", "red", "green", "grey", "gray", "pink", "brown", "beige", "cream", "yellow",
           "orange", "purple", "maroon", "olive", "tan", "gold", "silver", "khaki", "peach", "teal", "mustard", "charcoal",
           "lavender", "magenta", "rust", "multi", "multicolour", "off-white"}
CLAIM_REWRITE = {   # how to rewrite a misleading claim using the specification's own wording
    "waterproof": lambda spec: "water-resistant",
    "genuine_leather": lambda spec: (spec or "").split(",")[0].strip(),
    "pure_cotton": lambda spec: (spec or "").split(",")[0].strip(),
    "pure_silk": lambda spec: (spec or "").split(",")[0].strip(),
    "solid_gold": lambda spec: "gold-plated" if "plated" in (spec or "").lower() else (spec or "").split(",")[0].strip().lower(),
    "sterling_silver": lambda spec: "silver-plated" if "plated" in (spec or "").lower() else (spec or "").split(",")[0].strip().lower(),
    "stainless_steel": lambda spec: (spec or "").split(",")[0].strip(),
    "warranty": lambda spec: f"{spec} warranty" if spec and "warranty" not in spec.lower() else (spec or ""),
    "origin": lambda spec: f"Made in {spec}" if spec else "",
}


def _tc(s):
    return " ".join(w if (w.isupper() and len(w) <= 4) or any(c.isdigit() for c in w) else w[:1].upper() + w[1:] for w in s.split())


def _first(val):
    return re.split(r"[,;/]| with | and ", str(val), maxsplit=1)[0].strip()


def seller_type_words(L):
    tw = all_type_keywords(list(DISPLAY) + ["Casual Shoes", "Sports Shoes", "Formal Shoes", "Sandals", "Heels", "Flats",
                                            "Jeans", "Trousers", "Shorts", "Flip Flops"])
    tw |= {"running", "boot", "sneaker", "loafer", "formal", "casual", "sport", "chukka", "chelsea"}
    words = tidy_title(L.get("title", ""), L.get("brand")).split()
    found = [w for w in words if norm_words(w) and norm_words(w)[0] in tw]
    return " ".join(found[-2:]) if found else None


def product_type_name(L, attrs):
    t = (attrs or {}).get("articleType") or {}
    own = seller_type_words(L)
    # The seller's own type words win when they're in the same family as the photo ("Running Shoes" vs a photo the
    # model reads as casual shoes) or when the model isn't sure: the family is confirmed, the exact kind isn't.
    if own and t.get("value"):
        same_family = bool(set(norm_words(own)) & family_keywords(t["value"]))
        if same_family or not t.get("label") or t.get("confidence", 0) < 0.6:
            return own
    if t.get("label"):   # exact type when the model is sure of it, otherwise the family name ("Shoes")
        return _plural_ok(t["value"]) if t.get("confidence", 0) >= 0.6 else t["label"]
    if L.get("category"):
        last = L["category"].split(">")[-1].strip()
        if last and last.lower() not in ("footwear", "clothing", "apparel", "accessories", "men", "women"):
            return last
    return own


def _plural_ok(article_type):
    # fashion titles read naturally with these as-is ("Casual Shoes", "Jeans"); singularise the rest
    return article_type if article_type in ("Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals",
                                            "Sports Sandals", "Flip Flops", "Jeans", "Trousers", "Track Pants", "Shorts",
                                            "Capris", "Leggings", "Briefs", "Boxers", "Socks", "Sunglasses", "Earrings") \
        else display_name(article_type)


def facts(L, attrs):
    """Gender, colour and product type from the specifications, then the photo, then the seller's own title."""
    specs = L["specs"]
    brand_l = (L.get("brand") or "").lower().split()
    tw = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]*", L.get("title", "")) if w.lower() not in brand_l]
    t_gender = next((w for w in tw if w.lower() in ("men", "women", "boys", "girls", "unisex")), None)
    t_colour = " ".join(w for w in tw if w.lower() in COLOURS) or None
    g = specs.get("gender") or ((attrs or {}).get("gender") or {}).get("label") or (t_gender.capitalize() if t_gender else None)
    colour = specs.get("colour") or ((attrs or {}).get("baseColour") or {}).get("label") or t_colour
    return g, colour, product_type_name(L, attrs)


def optimize_title(L, attrs, policy):
    """Brand + Gender + Colour + key features + seller's own descriptive words + Product type."""
    L = dict(L, title=tidy_title(L.get("title", ""), L.get("brand")))
    specs = L["specs"]
    brand_l = (L.get("brand") or "").lower().split()
    g, colour, typ = facts(L, attrs)
    g = None if (g or "").lower() == "unisex" else g
    feats = []
    for key in ("material", "fit", "pattern", "sleeve", "neck", "closure"):
        v = specs.get(key)
        if v:
            v = _first(v)
            if key == "material":
                v = re.sub(r"\b(upper|sole|outsole|outer|inner|lining|body|base)\b", "", v, flags=re.I).strip()
                if not v:
                    continue
            if key == "fit" and "fit" not in v.lower():
                v += " Fit"
            if key == "sleeve" and "sleeve" not in v.lower():
                v += " Sleeve"
            if len(v) <= 22:
                feats.append(_tc(v))
    type_kw = all_type_keywords(list(ARTICLE_TO_CATEGORY))
    t = (attrs or {}).get("articleType") or {}
    if t.get("label"):
        own = keywords_for(t["value"])
    else:
        name = next((k for k in ARTICLE_TO_CATEGORY if k.lower() == (typ or "").lower()), None)
        own = keywords_for(name) if name else set(norm_words(typ or ""))
    extras = []
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", L.get("title", "")):
        n = norm_words(w)
        n = n[0] if n else w.lower()
        if n in own and n not in set(norm_words(typ or "")):
            extras.append(w.capitalize())
            continue
        if w.lower() in brand_l or n in GENDER_WORDS or w.lower() in COLOURS or n in type_kw or w.lower() in PROMO \
                or w.lower() in STOP or len(w) < 3:
            continue
        extras.append(w if w.isupper() and len(w) <= 4 else w.capitalize())
    parts = [L.get("brand") or "", g or "", _tc(colour) if colour else "", *feats, *extras, typ or ""]
    out, seen = [], set()
    for p in parts:
        for w in p.split():
            k = w.lower()
            if k not in seen:
                out.append(w); seen.add(k)
    title = " ".join(out)
    while len(title) > policy["title_max"] and feats:      # trim features first, never brand/type
        feats.pop()
        title = " ".join(dict.fromkeys(" ".join([L.get("brand") or "", g or "", colour or "", *feats, *extras, typ or ""]).split()))
    return title.strip()


def _value_from_text(field, text):
    pat = FIELD_PATTERNS.get(field)
    if not pat:
        return None
    m = re.search(pat, text or "", re.I)
    return m.group(0).strip() if m else None


def _lc_first(t):
    t = t.strip().rstrip(".")
    return t[:1].lower() + t[1:] if t[:2] != t[:2].upper() else t


def _soft_lower(t):
    """Lower-case ordinary words but keep short codes like PU, EVA, UK."""
    return " ".join(w if (w.isupper() and len(w.strip(",.")) <= 4) else w.lower() for w in str(t).split())


def template_description(L, attrs):
    """3-5 plain sentences built only from what the seller gave (specs, bullets) and what the photo confirms."""
    specs = L["specs"]
    g, colour, typ = facts(L, attrs)
    g, colour, typ = g or "", colour or "", typ or "product"
    who = {"men": "men", "women": "women", "boys": "boys", "girls": "girls", "unisex": "everyone"}.get(g.lower(), "")
    first = f"{colour.capitalize() + ' ' if colour else ''}{typ.lower()}{' for ' + who if who else ''}{' from ' + L['brand'] if L.get('brand') else ''}"
    if specs.get("material"):
        first += f", made with {_soft_lower(specs['material']).replace(', ', ' and ', 1) if specs['material'].count(',') == 1 else _soft_lower(specs['material'])}"
    sent = [first[0].upper() + first[1:] + "."]
    # the seller's own bullets, minus label-style lines already covered by the specs
    feats = []
    for b in L.get("bullets") or []:
        b = re.sub(r"^[A-Za-z ]{2,20}:\s*", "", b).strip()
        if b and len(b.split()) >= 2 and b.lower() not in " ".join(feats).lower() and not any(f["severity"] != "info" for f in claims_mod.detect({"description": b, "specs": specs})):
            feats.append(_lc_first(b))
    if feats:
        feats = feats[:3]
        sent.append("Highlights: " + (", ".join(feats[:-1]) + " and " + feats[-1] if len(feats) > 1 else feats[0]) + ".")
    build = []
    if specs.get("closure"):
        build.append(f"{_lc_first(specs['closure'])} closure")
    if specs.get("sole"):
        sv = _lc_first(specs["sole"]); build.append(sv if "sole" in sv.lower() else f"{sv} sole")
    if specs.get("fit"):
        fv = _lc_first(specs["fit"]); build.append(fv if "fit" in fv.lower() else f"{fv} fit")
    if specs.get("pattern"):
        build.append(f"{_lc_first(specs['pattern'])} design")
    if specs.get("sleeve"):
        sv = _lc_first(specs["sleeve"]); build.append(sv if "sleeve" in sv.lower() else f"{sv} sleeves")
    if build:
        sent.append("It has " + (", ".join("a " + b if not b.endswith("s") else b for b in build[:-1]) + " and " if len(build) > 1 else "")
                    + ("a " + build[-1] if not build[-1].endswith("s") else build[-1]) + ".")
    use = []
    if specs.get("occasion"):
        use.append(f"a good choice for {_lc_first(specs['occasion'])} wear")
    if specs.get("size"):
        use.append(f"available in {specs['size']}")
    if use:
        u = " and ".join(use); sent.append(u[0].upper() + u[1:] + ".")
    tail = []
    if specs.get("care"):
        tail.append(f"Care: {_lc_first(specs['care'])}.")
    if specs.get("warranty"):
        tail.append(f"Warranty: {specs['warranty']}.")
    if specs.get("country_of_origin"):
        tail.append(f"Made in {specs['country_of_origin']}.")
    return " ".join(sent + tail)


def template_bullets(L):
    specs, out = L["specs"], []
    for key, label in (("material", "Material"), ("fit", "Fit"), ("pattern", "Pattern"), ("closure", "Closure"),
                       ("sleeve", "Sleeve"), ("size", "Sizes"), ("occasion", "Occasion"), ("care", "Care"),
                       ("warranty", "Warranty"), ("country_of_origin", "Country of origin"), ("dimensions", "Dimensions"),
                       ("capacity", "Capacity"), ("water_resistance", "Water resistance")):
        if specs.get(key):
            out.append(f"{label}: {specs[key]}")
    return out[:6]


def suggestions(L, report, policy, attrs=None, use_gemini=False, image=None):
    """Build the list of suggestions from an audit report. Each has id, section, label, reason, op."""
    out = []

    def add(sid, section, label, reason, op, before=None, after=None):
        out.append({"id": sid, "section": section, "label": label, "reason": reason, "op": op,
                    "before": before, "after": after})

    # 1. misleading claims -> specification wording
    for i, c in enumerate(report.get("claims", [])):
        if c["severity"] == "info" and c["id"] not in ("handmade", "performance", "long_lasting"):
            continue
        new = CLAIM_REWRITE.get(c["id"], lambda s: "")(c.get("spec"))
        if c["severity"] == "info":
            new = ""
        field = c["where"]
        if any(x["op"]["old"].lower() == c["quote"].lower() for x in out):
            continue
        add(f"claim{i}", "compliance", f"Fix claim ‘{c['quote']}’", c["message"],
            {"op": "replace", "field": "all", "old": c["quote"], "new": new}, c["quote"], new or "(remove)")
    # 2. restricted words / prohibited claims -> remove (skip text a claim fix already rewrites)
    fixed = {s["op"]["old"].lower() for s in out}
    for i, p in enumerate(report.get("policy", [])):
        if p["quote"].lower() in fixed or any(p["quote"].lower() in f or f in p["quote"].lower() for f in fixed):
            continue
        fixed.add(p["quote"].lower())
        add(f"policy{i}", "compliance", f"Remove ‘{p['quote']}’", p["reason"],
            {"op": "replace", "field": "all", "old": p["quote"], "new": ""}, p["quote"], "(remove)")
    # everything below is built from the listing with those fixes applied, so it can't bring them back
    Lc = apply(L, out)
    # 3. title (uses the photo's product type when the model is sure, so photo mismatches get fixed too)
    gem = None
    if use_gemini and listing_mod.gemini_available():
        gem = gemini_rewrite(Lc, report, policy, attrs, image)
    t2 = (gem or {}).get("title") or optimize_title(Lc, attrs, policy)
    if t2 and t2.strip() and t2.strip().lower() != L["title"].strip().lower():
        add("title", "title", "Improve the title", "Brand, gender, colour, key features and product type, in the order buyers search, "
            "with promotional words removed.", {"op": "set_field", "field": "title", "value": t2}, L["title"], t2)
    # URL handle from the improved title
    new_handle = seo_mod.slugify(t2 or L["title"])
    if new_handle and new_handle != seo_mod.handle_from(L.get("url_handle", "")):
        add("url_handle", "seo", "Improve the URL handle", "Lowercase words joined by hyphens, built from the improved title, "
            "so the link itself describes the product.", {"op": "set_field", "field": "url_handle", "value": new_handle},
            seo_mod.handle_from(L.get("url_handle", "")) or None, new_handle)
    # 4. description + bullets
    d_issues = {i["id"] for i in report["issues"] if i["section"] == "description"}
    if gem and gem.get("description"):
        new_d = gem["description"]
    elif d_issues & {"desc_missing", "desc_short", "desc_wall", "desc_copy"}:
        base = template_description(Lc, attrs)
        have = base.lower()
        kept = []
        for s in re.split(r"(?<=[.!?])\s+", Lc["description"]):
            parts = [p.strip(" .!") for p in s.split(",") if p.strip(" .!") and p.strip(" .!").lower() not in have
                     and not claims_mod.detect({"description": p, "specs": Lc["specs"]})]   # never carry an unbacked claim over
            if sum(len(p.split()) for p in parts) > 3:
                kept.append(", ".join(parts).rstrip(".") + ".")
        new_d = base + (" " + " ".join(kept) if kept else "")
    else:
        new_d = None
    if new_d and new_d.strip() != L["description"].strip():
        new_d = new_d
        add("description", "description", "Rewrite the description",
            "Built only from your specifications and the details the photo confirms, with unsupported claims left out.",
            {"op": "set_field", "field": "description", "value": new_d}, L["description"], new_d)
    nb = gem.get("bullets") if gem else None
    if not nb and "bullets_few" in d_issues:
        nb = template_bullets(Lc)
    if nb and len(nb) >= 3 and nb != L["bullets"]:
        add("bullets", "description", "Add key-feature bullet points", "Buyers scan bullets before reading the description.",
            {"op": "set_bullets", "value": nb}, L["bullets"], nb)
    # 5. specification fields
    text = " ".join([L["title"], L["description"], *L["bullets"]])
    fillable = {"colour", "size", "material", "gender", "fit", "pattern", "closure", "sleeve", "neck",
                "warranty", "water_resistance", "dimensions", "weight", "volume", "capacity"}
    for r in report.get("completeness", []):
        if r["where"] == "text only" and r["field"] in fillable:
            v = _value_from_text(r["field"], text)
            if v and v.lower() not in (r["field"], r["label"], "fit", "size", "warranty", "weight", "dimensions", "capacity"):
                add(f"spec_{r['field']}", "specs", f"Fill the {r['label']} field", "It's in your text but not in the specification, "
                    "so buyers can't filter by it.", {"op": "set_spec", "key": r["field"], "value": v.title()}, None, v.title())
    for key, attr in (("colour", "baseColour"), ("gender", "gender")):
        a = (attrs or {}).get(attr) or {}
        if any(s["op"].get("key") == key for s in out):
            continue
        if not L["specs"].get(key) and a.get("label"):
            add(f"spec_{key}_photo", "specs", f"Set {key} to {a['label']}", f"Our model sees {a['label'].lower()} in the photo "
                f"({a['confidence']:.0%} sure). Confirm before accepting.", {"op": "set_spec", "key": key, "value": a["label"]}, None, a["label"])
    _annotate(out, L, report, attrs)
    return out, gem


def _annotate(out, L, report, attrs):
    """Extra context for the review screen: which fixes another suggestion already covers, which new words came from
    the seller's specifications (worth a check), and type choices when the title and photo may differ in kind."""
    replaced = {s["op"]["field"] for s in out if s["op"]["op"] == "set_field"} | \
               ({"bullets"} if any(s["op"]["op"] == "set_bullets" for s in out) else set())
    for s in out:
        if s["op"]["op"] == "replace":
            old = s["op"]["old"].lower()
            where = [f for f in ("title", "description") if old in (L.get(f) or "").lower()] + \
                    (["bullets"] if any(old in b.lower() for b in L.get("bullets") or []) else [])
            if where and set(where) <= replaced:
                s["covered_by"] = where
    spec_words = {}
    for k, v in (L.get("specs") or {}).items():
        for w in re.findall(r"[A-Za-z]{2,}", str(v)):
            spec_words.setdefault(w.lower(), k.replace("_", " "))
    for s in out:
        if s["op"]["op"] in ("set_field", "set_bullets") and s["op"].get("field") != "url_handle":
            after = s["op"]["value"] if isinstance(s["op"]["value"], str) else " ".join(s["op"]["value"])
            before = " ".join([L.get("title", ""), L.get("description", ""), *(L.get("bullets") or [])]).lower()
            new_words = {w for w in re.findall(r"[A-Za-z]{2,}", after) if w.lower() not in before}
            src = sorted({w for w in new_words if w.lower() in spec_words and w.lower() != (L.get("brand") or "").lower()})
            if src:
                s["from_specs"] = [{"word": w, "spec": spec_words[w.lower()]} for w in src][:8]
    sub = next((i for i in report.get("issues", []) if i["id"] == "photo_subtype"), None)
    tsug = next((s for s in out if s["id"] == "title"), None)
    t = (attrs or {}).get("articleType") or {}
    if sub and t.get("family"):
        from taxonomy import FAMILIES
        phrases = []
        for m in [t["value"]] + [m for m in FAMILIES.get(t["family"], []) if m != t["value"]]:
            phrases += [p for p in TYPE_PHRASES.get(m, []) if p not in phrases]
        base = (tsug["op"]["value"] if tsug else L.get("title", ""))
        cur = product_type_name(L, attrs) or ""
        choices = []
        for p in phrases:
            if cur and cur.lower() in base.lower():
                choices.append(re.sub(re.escape(cur), p, base, flags=re.I))
            else:
                choices.append((base + " " + p).strip())
        if tsug:
            tsug["choices"] = list(dict.fromkeys(choices))[:5]
            tsug["question"] = sub["message"]


def apply(L, sug_list):
    L = copy.deepcopy(L)
    for s in sug_list:
        op = s["op"]
        if op["op"] == "set_field":
            L[op["field"]] = op["value"]
        elif op["op"] == "set_bullets":
            L["bullets"] = list(op["value"])
        elif op["op"] == "set_spec":
            L.setdefault("specs", {})[op["key"]] = op["value"]
        elif op["op"] == "replace":
            pat = re.compile(re.escape(op["old"]), re.I)

            def fix(t):
                t2 = pat.sub(op["new"], t or "")
                t2 = re.sub(r"\s+([,.;:!])", r"\1", t2)
                t2 = re.sub(r"([.!?])(\s*[.!?,;])+", r"\1", t2)          # "India.!" -> "India."
                t2 = re.sub(r"(^|[.!?]\s+)[,;:]\s*", r"\1", t2)
                return re.sub(r"\s{2,}", " ", t2).strip(" ,;")
            targets = ["title", "description", "bullets"] if op["field"] == "all" else [op["field"]]
            for f in targets:
                if f == "bullets":
                    L["bullets"] = [fix(b) for b in L.get("bullets", []) if fix(b)]
                else:
                    L[f] = fix(L.get(f, ""))
    return L


REWRITE_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"}, "description": {"type": "string"},
    "bullets": {"type": "array", "items": {"type": "string"}}, "notes": {"type": "string"}},
    "required": ["title", "description", "bullets", "notes"]}


LAST_GEMINI_ERROR = None


def gemini_rewrite(L, report, policy, attrs, image=None):
    facts = "\n".join(f"- {k}: {v}" for k, v in L["specs"].items()) or "- (none)"
    seen = ", ".join(f"{k}: {v['label']}" for k, v in (attrs or {}).items() if v.get("label")) or "(nothing confident)"
    problems = "\n".join(f"- {i['message']}" for i in report["issues"] if i["severity"] != "info")[:2500] or "- none"
    prompt = f"""Improve this e-commerce product listing for an Indian fashion marketplace.

Current title: {L['title']}
Current description: {L['description']}
Current bullets: {L['bullets']}
Brand: {L.get('brand') or '(not given)'}   Category: {L.get('category') or '(not given)'}
Specifications (the only verified facts):
{facts}
Our image model confirms: {seen}
Problems found by the audit:
{problems}

Rules:
- Use only the specifications, the seller's own text, what our model confirms, and what is clearly visible in
  the photo (if one is attached). Never invent brand, material, sizes, warranty, certifications or performance.
- Remove promotional words and any claim stronger than the specifications (e.g. "waterproof" when the spec says
  water-resistant: use the spec's wording).
- Title: [Brand] [Gender] [Colour] [1-3 key features] [Product type], under {policy['title_max']} characters, Title Case.
- Description: 60-110 words, short plain sentences. Bullets: 4-6, each under 15 words.
- In "notes", list details the seller should add (e.g. material, care) because they can't be confirmed."""
    global LAST_GEMINI_ERROR
    LAST_GEMINI_ERROR = None
    try:
        data, model = listing_mod.gemini_json(prompt, REWRITE_SCHEMA, image, temperature=0.3, deadline_s=40, timeout_s=30)
    except listing_mod.ListingError as e:
        LAST_GEMINI_ERROR = str(e)
        return None
    data["model"] = model
    data["bullets"] = [b.strip(" •-*") for b in data.get("bullets", []) if b.strip()]
    return data


LANGUAGES = ["Hindi", "Bengali", "Marathi", "Telugu", "Tamil", "Gujarati", "Kannada", "Malayalam", "Punjabi", "Odia", "Hinglish"]
TRANSLATE_SCHEMA = {"type": "object", "properties": {"translations": {"type": "array", "items": {"type": "object", "properties": {
    "language": {"type": "string"}, "title": {"type": "string"}, "bullets": {"type": "array", "items": {"type": "string"}},
    "description": {"type": "string"}}, "required": ["language", "title", "bullets", "description"]}}}, "required": ["translations"]}


def translate(L, languages):
    langs = [x for x in languages if x in LANGUAGES] or ["Hindi"]
    prompt = f"""Translate and localise this product listing for Indian shoppers into: {', '.join(langs)}.
Write natural, everyday language a shopper would use, in the language's own script (Hinglish: Hindi in Latin script).
Keep brand names, sizes, numbers and units unchanged. Don't add, remove or strengthen any claim.

Title: {L['title']}
Bullets: {L['bullets']}
Description: {L['description']}"""
    data, model = listing_mod.gemini_json(prompt, TRANSLATE_SCHEMA, temperature=0.2, deadline_s=60, timeout_s=45)
    return {"translations": data.get("translations", []), "model": model}
