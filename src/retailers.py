"""Content consistency across retailers: is the same product shown the same way everywhere it's sold?

The seller's audited listing is the reference. For each retailer copy (link, pasted text, and/or the retailer's
main image) we score four fields 0-100:
  image        CNN embedding similarity between the retailer's main image and the reference image
               (>= 0.95 almost identical; 0.85-0.95 minor differences such as packaging, label or angle)
  title        how much of the reference title the retailer's title keeps (text embeddings), plus its own quality
  bullets      share of the reference bullet points the retailer copy still covers
  description  similarity to the reference description, plus its own length and readability
Overall = the average of the fields that could be checked.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import audit as audit_mod


def _image_verdict(sim):
    if sim is None:
        return None, "No image to compare"
    if sim >= 0.95:
        return 100, "Images are almost identical"
    if sim >= 0.85:
        return int(round(60 + (sim - 0.85) / 0.10 * 40)), "Minor differences: packaging, label, angle or crop"
    if sim >= 0.6:
        return int(round(20 + (sim - 0.6) / 0.25 * 40)), "Noticeably different image: check it's the same product and variant"
    return 0, "A different product or variant is shown"


def _tfidf_sim(a, b):
    if not (a or "").strip() or not (b or "").strip():
        return 0.0
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([a, b])
    m = v.transform([a, b])
    return float((m[0] @ m[1].T).toarray()[0, 0])


def _missing_words(ref_title, title):
    stop = {"for", "with", "and", "the", "of", "in"}
    rw = [w for w in re.findall(r"[A-Za-z0-9]+", ref_title) if w.lower() not in stop]
    have = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", title)}
    return [w for w in rw if w.lower() not in have]


def compare(reference, ref_image, retailers, checker, policy=None):
    """reference: listing dict; ref_image: PIL or None; retailers: [{name, listing (dict), image (PIL or None), image_count}]"""
    ref = audit_mod.normalise(reference)
    ref_rep = audit_mod.audit(ref, [ref_image] if ref_image is not None else [], checker, policy,
                              check_images=ref_image is not None)
    texts = [ref["title"]] + [audit_mod.normalise(r["listing"])["title"] for r in retailers]
    E = checker.embed_texts(texts)
    imgs = [r.get("image") for r in retailers]
    img_sims = [None] * len(retailers)
    if ref_image is not None and any(im is not None for im in imgs):
        idx = [i for i, im in enumerate(imgs) if im is not None]
        I = checker.embed_images([ref_image] + [imgs[i] for i in idx])
        for k, i in enumerate(idx):
            img_sims[i] = float(I[0] @ I[k + 1])
    ref_bullets = [b for b in ref["bullets"] if b.strip()]
    rows = []
    for i, r in enumerate(retailers):
        L = audit_mod.normalise(r["listing"])
        rep = audit_mod.audit(L, [], None, policy, check_images=False)
        comp = rep["components"]
        img_score, img_note = _image_verdict(img_sims[i])
        title_match = float(E[0] @ E[i + 1])
        title_score = int(round(100 * (0.6 * max(0.0, title_match) + 0.4 * comp["title"]["score"] / comp["title"]["max"])))
        if ref_bullets:
            if L["bullets"]:
                BE = checker.embed_texts(ref_bullets + L["bullets"])
                R, C = BE[:len(ref_bullets)], BE[len(ref_bullets):]
                covered = int(((R @ C.T).max(axis=1) >= 0.8).sum())
            else:
                covered = 0
            bullets_score = int(round(100 * covered / len(ref_bullets)))
            bullets_note = f"{covered} of {len(ref_bullets)} reference bullet points"
        else:
            bullets_score = min(100, len(L["bullets"]) * 20)
            bullets_note = f"{len(L['bullets'])} bullet points (the reference has none)"
        d_sim = _tfidf_sim(ref["description"], L["description"])
        desc_score = int(round(100 * (0.6 * d_sim + 0.4 * comp["description"]["score"] / comp["description"]["max"])))
        fields = {"image": img_score, "title": title_score, "bullets": bullets_score, "description": desc_score}
        counted = [v for v in fields.values() if v is not None]
        overall = int(round(sum(counted) / len(counted))) if counted else 0
        issues = []
        mw = _missing_words(ref["title"], L["title"])
        if mw:
            issues.append(f"Title is missing: {', '.join(mw[:6])}")
        if img_score is not None and img_score < 60:
            issues.append(img_note)
        if ref_bullets and bullets_score < 60:
            issues.append(f"Only {bullets_note} are covered")
        if L.get("price") and ref.get("price") and abs(L["price"] - ref["price"]) / ref["price"] > 0.02:
            issues.append(f"Price ₹{L['price']:,.0f} differs from your reference ₹{ref['price']:,.0f}")
        if r.get("image_count") is not None and r["image_count"] < 4:
            issues.append(f"Only {r['image_count']} image(s) on this retailer")
        rows.append({"name": r["name"], "url": L.get("url") or r.get("url"), "title": L["title"], "price": L.get("price"),
                     "overall": overall, "fields": fields,
                     "notes": {"image": img_note, "title": f"{title_match:.0%} similar to the reference title",
                               "bullets": bullets_note, "description": f"{d_sim:.0%} similar to the reference description"},
                     "image_similarity": None if img_sims[i] is None else round(img_sims[i], 3),
                     "image_count": r.get("image_count"), "issues": issues, "quality_score": rep["score"]})
    rows.sort(key=lambda x: x["overall"])
    return {"reference": {"title": ref["title"], "score": ref_rep["score"], "price": ref.get("price"),
                          "bullets": len(ref_bullets), "words": ref_rep["description"]["words"]},
            "retailers": rows,
            "average": round(sum(r["overall"] for r in rows) / len(rows), 1) if rows else None}
