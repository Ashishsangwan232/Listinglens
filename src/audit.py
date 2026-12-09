"""Full listing audit: one score out of 100, a status, and a prioritised list of issues.

Score components (weights add to 100):
  Title 20 · Description 15 · Images 20 · SEO 15 · Specifications 20 · Compliance & claims 10
Images include our CNN+NLP check that the photo matches the text, the project's core model.

Status:
  Critical           any critical issue (prohibited claim, contradicted claim, photo contradicts the title,
                     2+ required details missing, no images) or score below 50
  Needs improvement  score 50-79, or more than 2 warnings
  Healthy            score 80+ with no critical issue: ready to publish
"""
import re

import claims as claims_mod
import gallery as gallery_mod
import image_qa
import policy as policy_mod
import seo
from rules import ARTICLE_TO_CATEGORY, CATEGORIES, category_from_text, default_policy, field_in_text
from taxonomy import all_type_keywords, keywords_for, norm_words

WEIGHTS = {"title": 20, "description": 15, "images": 20, "seo": 15, "specs": 20, "compliance": 10}
FIELD_LABEL = {"care": "care instructions", "sole": "sole details", "closure": "closure type", "dial": "dial type",
               "strap": "strap material", "lens": "lens type", "frame": "frame style", "plating": "plating / metal",
               "volume": "volume or weight", "country_of_origin": "country of origin", "water_resistance": "water resistance", "shelf_life": "expiry / shelf life",
               "skin_type": "skin type"}


def issue_key(message):
    """Groups the same kind of issue across listings: numbers and quoted words removed."""
    m = re.sub(r"‘[^’]*’|“[^”]*”|'[^']*'", "‘…’", message)
    m = re.sub(r"\d[\d×x.,%]*\s?(px|characters|words|image\(s\)|bullet point\(s\))?", "#", m)
    m = re.sub(r"^(Main|Image \d+|image \d+):\s*", "", m)
    return m if len(m) <= 90 else m[:87] + "…"


ISSUE_LABELS = {
    "img_resolution": "Image resolution too low", "img_blur": "Blurry image", "img_background": "Background not plain or white",
    "img_watermark": "Possible text, logo or watermark on an image", "img_multiple": "Several items in one image",
    "img_framing": "Product too small in the frame", "few_images": "Too few images", "no_images": "No images",
    "title_short": "Title too short", "title_long": "Title too long", "title_no_brand": "Brand missing from title",
    "title_no_product_type": "Product type missing from title", "title_no_colour": "Colour missing from title",
    "title_no_gender": "Gender missing from title", "title_caps": "ALL CAPS words in title", "title_emoji": "Emojis in title",
    "title_chars": "Unusual characters in title", "title_stuffing": "Keyword stuffing in title", "title_list": "Title reads like a keyword list",
    "title_promo": "Promotional words in title", "title_missing": "No title", "desc_missing": "No description",
    "desc_short": "Description too short", "desc_readability": "Description hard to read", "desc_long_sentences": "Very long sentences",
    "bullets_few": "Too few bullet points", "bullets_many": "Too many bullet points", "desc_stuffing": "Keyword stuffing in description",
    "desc_copy": "Description repeats the title", "desc_wall": "Description is one block of text", "keyword_coverage": "Low keyword coverage",
    "photo_mismatch": "Photo doesn't match the title", "photo_subtype": "Title and photo may be different kinds of the product",
    "photo_type_unsure": "Product type couldn't be confirmed from the photo", "category_mismatch": "Wrong category for the product",
    "colour_field_mismatch": "Colour field contradicts the title", "gender_field_mismatch": "Gender field contradicts the title",
    "specs_text_only": "Details only in text, not in specification fields", "prohibited_claim": "Prohibited claim",
    "handle_case": "URL handle has capital letters", "handle_chars": "URL handle has symbols or spaces",
    "handle_id": "URL handle looks like a code", "handle_long": "URL handle too long", "handle_no_type": "URL handle missing product type",
    "handle_missing": "No URL handle", "gallery_tip": "Gallery could be stronger",
}


def issue_label(issue):
    iid = issue.get("id", "")
    if iid in ISSUE_LABELS:
        return ISSUE_LABELS[iid]
    if iid.startswith("photo_"):
        return f"Photo contradicts the title ({iid[6:].replace('articleType', 'product type').replace('baseColour', 'colour')})"
    if iid.startswith("missing_"):
        return f"Missing {_label(iid[8:])}"
    if iid.startswith("restricted:"):
        return f"Restricted word ‘{iid.split(':', 1)[1]}’"
    if iid.startswith("claim_"):
        return f"{'Contradicted' if issue.get('severity') == 'critical' else 'Unsupported'} claim: {iid[6:].replace('_', ' ')}"
    return issue_key(issue.get("message", ""))


SPEC_ALIASES = {"color": "colour", "fabric": "material", "origin": "country_of_origin", "made_in": "country_of_origin",
                "country": "country_of_origin", "closure_type": "closure", "fastening": "closure",
                "care_instructions": "care", "wash_care": "care", "washing_instructions": "care",
                "sole_material": "sole", "outsole": "sole", "sole_details": "sole", "sizes": "size", "size_range": "size",
                "upper_material": "material", "water_resistant": "water_resistance", "sleeve_length": "sleeve",
                "neck_type": "neck", "neckline": "neck", "fit_type": "fit", "material_composition": "material",
                "material_type": "material", "outer_material": "material", "closure_type_": "closure", "sole_type": "sole",
                "country_of_origin_": "country_of_origin", "colour_name": "colour", "color_name": "colour",
                "care_instruction": "care", "warranty_summary": "warranty", "size_name": "size"}


def normalise(listing):
    L = dict(listing or {})
    b = L.get("bullets") or []
    if isinstance(b, str):
        b = [x.strip(" •-*\t") for x in re.split(r"[\n;]+", b) if x.strip(" •-*\t")]
    L["bullets"] = b
    specs = {}
    for k, v in (L.get("specs") or {}).items():
        if v not in (None, "", []):
            specs[re.sub(r"[^a-z0-9]+", "_", str(k).strip().lower()).strip("_")] = str(v).strip()
    for alias, key in SPEC_ALIASES.items():          # 'closure_type' and 'closure' are the same detail
        if alias in specs:
            v = specs.pop(alias)
            specs.setdefault(key, v)
    L["specs"] = specs
    for k in ("title", "description", "brand", "category", "marketplace", "url_handle"):
        L[k] = str(L.get(k) or "").strip()
    if not L["brand"] and specs.get("brand"):
        L["brand"] = specs["brand"]
    for k in ("price", "mrp"):
        try:
            L[k] = float(str(L.get(k)).replace(",", "").replace("₹", "").strip()) if L.get(k) not in (None, "") else None
        except ValueError:
            L[k] = None
    return L


def _label(f):
    return FIELD_LABEL.get(f, f.replace("_", " "))


def completeness(L, cat):
    text = " ".join([L["title"], L["description"], *L["bullets"]])
    rows = []
    for level in ("required", "recommended"):
        for f in CATEGORIES[cat][level]:
            if f == "brand":
                where = "brand field" if L["brand"] else None
            elif L["specs"].get(f):
                where = "specifications"
            elif field_in_text(f, text):
                where = "text only"
            else:
                where = None
            rows.append({"field": f, "label": _label(f), "level": level, "present": bool(where), "where": where})
    return rows


def audit(listing, images=(), checker=None, policy=None, competitor_keywords=(), check_images=True):
    """check_images=False: text-only audit (e.g. a spreadsheet without photos). Images are left out of
    the score, which is rescaled to 100, instead of counting as missing."""
    import time
    T, t0 = {}, time.perf_counter()
    L = normalise(listing)
    policy = policy or default_policy(L.get("marketplace") or "generic")
    issues = []

    def add(section, severity, iid, message, reason=None, **extra):
        issues.append({"section": section, "severity": severity, "id": iid, "message": message, "reason": reason, **extra})

    # ---------- images + photo/text consistency (the trained model)
    img_results, model = [], None
    t_img = time.perf_counter()
    for i, im in enumerate(images or []):
        mi = policy.get("main_image", {})
        r = image_qa.analyse(im, min_side=mi.get("min_side", 1000), want_white=(i == 0 and mi.get("white_background", True)))
        r["role"] = "main" if i == 0 else f"image {i + 1}"
        img_results.append(r)
    if images and checker is not None and L["title"]:
        T["photo_checks"] = round(time.perf_counter() - t_img, 2); t_m = time.perf_counter()
        model = checker.check(images[0], L["title"], brand=L["brand"] or None)
        T["model"] = round(time.perf_counter() - t_m, 2)
        model.pop("explanation", None)

    # ---------- category
    cat, cat_source = None, None
    if L["category"]:
        cat, cat_source = category_from_text(L["category"]), "category field"
    predicted = None
    if model:
        t = model["predicted_attributes"]["articleType"]
        if t["family_confidence"] >= 0.6:
            predicted = ARTICLE_TO_CATEGORY.get(t["value"])
    if not cat and predicted:
        cat, cat_source = predicted, "photo"
    if not cat:
        cat, cat_source = category_from_text(L["title"]), "title"
    if not cat:
        cat, cat_source = "general", "default"
    if predicted and L["category"] and cat != predicted and category_from_text(L["category"]):
        add("specs", "critical", "category_mismatch",
            f"The listing is in {CATEGORIES[cat]['label']}, but the photo shows {CATEGORIES[predicted]['label'].lower()}.",
            "Listings in the wrong category are hard to find and may be removed.")

    # ---------- attributes used by the title checks
    attrs = model["predicted_attributes"] if model else {}
    colour = L["specs"].get("colour") or (attrs.get("baseColour", {}).get("label") if attrs else None)
    gender = L["specs"].get("gender") or (attrs.get("gender", {}).get("label") if attrs else None)
    type_words = set()
    if attrs and attrs["articleType"].get("label"):
        type_words |= keywords_for(attrs["articleType"]["value"])
    type_words |= {w.split()[-1].rstrip("s") for w in CATEGORIES[cat]["keywords"]}
    type_words |= {w.lower().rstrip("s") for w in re.findall(r"[A-Za-z]+", L["category"].split(">")[-1])} if L["category"] else set()

    # ---------- title
    ta = seo.analyse_title(L["title"], policy, L["brand"], type_words, colour, gender)
    for sev, iid, msg in ta["issues"]:
        add("title", sev, iid, msg)
    title_score = 20 - sum(8 if s == "critical" else 3 for s, _, _ in ta["issues"])

    # ---------- description
    da = seo.analyse_description(L["description"], L["bullets"], L["title"], policy)
    for sev, iid, msg in da["issues"]:
        add("description", sev, iid, msg)
    desc_score = 15 - sum(10 if s == "critical" else 3 for s, _, _ in da["issues"])

    # ---------- images score
    if not images and not check_images:
        img_score = None
    elif not images:
        add("images", "critical", "no_images", "No product images. Listings without photos rarely sell and are often blocked.")
        img_score = 0
    else:
        qa = [image_qa.image_score(r) for r in img_results]
        quality = qa[0] * 0.6 + (sum(qa[1:]) / len(qa[1:]) if len(qa) > 1 else qa[0]) * 0.4
        for r in img_results:
            for c in r["checks"]:
                if c["status"] in ("bad", "warn"):
                    add("images", "warning", f"img_{c['id']}", f"{r['role'].capitalize()}: {c['detail']}")
        if len(images) < 3:
            add("images", "warning", "few_images", f"{len(images)} image(s). Add 4–7 showing the front, back, side, details and scale.")
            quality -= 10 if len(images) == 1 else 5
        consistency = 1.0
        if model:
            consistency = {"match": 1.0, "unsure": 0.5, "mismatch": 0.0}[model["status"]]
            if model["status"] == "mismatch":
                for c in model["conflicts"]:
                    add("images", "critical", f"photo_{c['field']}", c["message"],
                        "When the photo contradicts the text, buyers get the wrong product and return it.",
                        fix={"field": "title", "to": model.get("suggested_title")} if model.get("suggested_title") else None)
                if not model["conflicts"]:
                    add("images", "critical", "photo_mismatch", "The main photo and the title don't match.",
                        "When the photo contradicts the text, buyers get the wrong product and return it.")
            elif model["status"] == "unsure":
                add("images", "warning", "photo_unsure", f"Couldn't confirm the photo matches the title: {model['reason']}")
            for w in model.get("warnings", []):
                add("images", "warning", "photo_subtype", w["message"],
                    "Buyers filter by exact type, so a running shoe listed as a boot (or the other way round) gets returns.",
                    fix={"field": "title", "choices": w["choices"]})
            if model["status"] == "match" and not model.get("type_sure", True):
                add("images", "info", "photo_type_unsure", model["reason"])
        img_score = max(0.0, 20 * (0.6 * max(quality, 0) / 100 + 0.4 * consistency))

    # ---------- completeness
    comp = completeness(L, cat)
    req_missing = [r for r in comp if r["level"] == "required" and not r["present"]]
    rec_missing = [r for r in comp if r["level"] == "recommended" and not r["present"]]
    text_only = [r for r in comp if r["where"] == "text only"]
    for r in req_missing:
        add("specs", "critical" if len(req_missing) >= 2 else "warning", f"missing_{r['field']}",
            f"Missing {r['label']}: required for {CATEGORIES[cat]['label'].lower()}.",
            "Buyers filter by it, and marketplaces often require it.")
    for r in rec_missing:
        add("specs", "info", f"missing_{r['field']}", f"Add {r['label']} if you know it.")
    if text_only:
        add("specs", "info", "specs_text_only",
            f"{', '.join(r['label'] for r in text_only).capitalize()} {'only appear' if len(text_only) > 1 else 'only appears'} in the text. "
            "Also fill the specification fields so buyers can filter by them.")
    n_req = sum(1 for r in comp if r["level"] == "required") or 1
    n_rec = sum(1 for r in comp if r["level"] == "recommended") or 1
    specs_score = 14 * (n_req - len(req_missing)) / n_req + 6 * (n_rec - len(rec_missing)) / n_rec

    # attribute consistency between fields and title
    tl = L["title"].lower()
    for bw in (L["brand"] or "").lower().split():          # "Red Tape" isn't a colour
        tl = re.sub(rf"\b{re.escape(bw)}\b", " ", tl)
    if L["specs"].get("colour"):
        cols = [c for c in ("black", "white", "blue", "red", "green", "grey", "pink", "brown", "beige", "yellow", "orange",
                            "purple", "maroon", "navy", "olive", "gold", "silver", "tan", "cream", "khaki") if re.search(rf"\b{c}\b", tl)]
        if cols and not any(c in L["specs"]["colour"].lower() for c in cols):
            add("specs", "critical", "colour_field_mismatch",
                f"The title says {', '.join(cols)}, but the colour field says {L['specs']['colour']}.", "Conflicting details mislead buyers.")
    if L["specs"].get("gender"):
        g = L["specs"]["gender"].lower()
        tg = re.findall(r"\b(men|women|boys|girls|unisex)\b", tl)
        if tg and g not in tg and g.rstrip("s") + "s" not in tg and "unisex" not in (g, *tg):
            add("specs", "critical", "gender_field_mismatch",
                f"The title says {tg[0]}, but the gender field says {L['specs']['gender']}.", "Conflicting details mislead buyers.")

    # ---------- SEO
    kws = list(CATEGORIES[cat]["keywords"]) + [k for k in competitor_keywords]
    if colour:
        kws.append(colour.lower())
    if L["specs"].get("material"):
        kws.append(L["specs"]["material"].split(",")[0].split()[0].lower())
    full = " ".join([L["title"], L["description"], *L["bullets"]])
    # never suggest a different product type as a keyword ("sandals" for a shoe listing)
    every_type = all_type_keywords(list(ARTICLE_TO_CATEGORY))
    own = set(norm_words(L["title"] + " " + L["category"])) & every_type
    if attrs and attrs["articleType"].get("label"):
        own |= keywords_for(attrs["articleType"]["value"])
    if own:
        kws = [k for k in kws if not (set(norm_words(k)) & every_type) or set(norm_words(k)) & own]
    cov = seo.keyword_coverage(full, kws)
    # keywords are suggestions: only the ones that describe this product should be added
    if cov["coverage"] is not None and cov["coverage"] < 0.35:
        add("seo", "warning", "keyword_coverage", f"Low keyword coverage ({cov['coverage']:.0%}). Relevant searches this listing may miss: "
                                                  f"{', '.join(cov['missing'][:6])}. Add only the ones that describe this product.")
    seo_score = 15 * 0.5 * (cov["coverage"] if cov["coverage"] is not None else 0.6)
    stuffing_issue = any(i["id"] in ("title_stuffing", "desc_stuffing", "title_list") for i in issues)
    seo_score += 0 if stuffing_issue else 4
    seo_score += 3.5 if policy["title_min"] <= len(L["title"]) <= policy["title_max"] else 0

    # URL handle (optional field)
    ha = seo.analyse_handle(L["url_handle"], type_words)
    for sev, iid, msg in ha["issues"]:
        add("seo", sev, iid, msg)
        if sev == "warning":
            seo_score -= 1.5

    # ---------- claims + policy
    cl = claims_mod.detect(L)
    for c in cl:
        add("compliance", c["severity"], f"claim_{c['id']}", c["message"],
            "Claims stronger than the specifications are misleading and can lead to returns or delisting.",
            quote=c["quote"], where=c["where"])
    pol = policy_mod.check(L, policy)
    for p in pol:
        add("compliance", p["severity"], p["rule"], p["message"], p["reason"], quote=p["quote"], where=p["where"])
    comp_pen = sum(5 if c["severity"] == "critical" else 2 if c["severity"] == "warning" else 0.5 for c in cl + pol)
    compliance_score = max(0.0, 10 - comp_pen)

    # ---------- gallery score card (image quality / gallery count / visual mix)
    t_g = time.perf_counter()
    gal = gallery_mod.score(list(images), img_results, checker) if images else None
    T["gallery"] = round(time.perf_counter() - t_g, 2)
    T["total"] = round(time.perf_counter() - t0, 2)
    if gal:
        for t in gal["tips"]:
            add("images", "info", "gallery_tip", t)

    # ---------- total
    parts = {"title": title_score, "description": desc_score, "images": img_score, "seo": seo_score,
             "specs": specs_score, "compliance": compliance_score}
    parts = {k: (None if v is None else round(max(0.0, min(WEIGHTS[k], v)), 1)) for k, v in parts.items()}
    counted = {k: v for k, v in parts.items() if v is not None}
    score = int(round(sum(counted.values()) * 100 / sum(WEIGHTS[k] for k in counted)))
    n_crit = sum(1 for i in issues if i["severity"] == "critical")
    n_warn = sum(1 for i in issues if i["severity"] == "warning")
    if n_crit or score < 50:
        status = "critical"
    elif score < 80 or n_warn > 2:
        status = "needs_improvement"
    else:
        status = "healthy"
    order = {"critical": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: (order[i["severity"]], -WEIGHTS[i["section"]]))
    return {
        "score": score, "status": status,
        "status_label": {"critical": "Critical", "needs_improvement": "Needs improvement", "healthy": "Healthy"}[status],
        "status_hint": {"critical": "Major missing information, misleading claims or policy risks",
                        "needs_improvement": "Some issues detected", "healthy": "Ready to publish"}[status],
        "components": {k: {"score": v, "max": WEIGHTS[k]} for k, v in parts.items()},
        "images_checked": parts["images"] is not None,
        "category": {"id": cat, "label": CATEGORIES[cat]["label"], "source": cat_source},
        "issues": issues, "counts": {"critical": n_crit, "warning": n_warn, "info": sum(1 for i in issues if i["severity"] == "info")},
        "title": {"length": ta["length"], "parts": ta["parts"]}, "url_handle": ha["handle"],
        "description": {k: da[k] for k in ("words", "readability", "readability_label", "bullets")},
        "keywords": cov, "completeness": comp, "claims": cl, "policy": pol,
        "images": img_results, "model": model, "gallery": gal, "timings": T,
        "listing": L,
    }
