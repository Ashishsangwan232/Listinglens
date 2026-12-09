"""One report for shoppers: is this listing what it claims to be, and is it worth buying?

Checks, each optional depending on what the shopper gives (a product link, pasted details, photos, reviews):
  photo      our CNN+NLP model: does the listing's photo match its title?
  received   the photo of the item the shopper received vs the listing title
  reviews    sentiment by topic, suspicious-review signals and a buy / think twice / avoid verdict
  ai_photo   is the listing photo real or AI-generated?
  reuse      has this exact photo been seen on another listing checked in this app?
  price      discount and MRP sanity
  claims     claims stronger than the listing's own details ("genuine leather" with material PU)
  media      photos and videos customers posted with their reviews: same product? damage? seller's photo reused?
             AI-made? what the customer says in the video (speech -> text -> sentiment)   (review_media.py)
Then a trust score, a final recommendation, and questions to ask the seller.
"""
import io
import re

from PIL import Image

import ai_image
import claims as claims_mod
import review_media
import reviews as reviews_mod
import store


def price_check(price, mrp, title=""):
    out = {"price": price, "mrp": mrp, "flags": [], "discount_pct": None}
    if price and mrp and mrp > price:
        d = round((mrp - price) / mrp * 100, 1)
        out["discount_pct"] = d
        if d >= 80:
            out["flags"].append({"level": "high", "text": f"{d:.0f}% off is unusually high. The MRP may be inflated to make the "
                                                         "discount look bigger, or the product may not be genuine."})
        elif d >= 65:
            out["flags"].append({"level": "medium", "text": f"{d:.0f}% off is a very large discount. Compare the price on other sites."})
    if price and mrp and price > mrp:
        out["flags"].append({"level": "high", "text": f"The price (₹{price:,.0f}) is above the MRP (₹{mrp:,.0f}). Selling above MRP isn't allowed in India."})
    brandish = re.search(r"\b(nike|adidas|puma|apple|samsung|rolex|gucci|louis vuitton|ray-?ban|levi'?s|woodland|fossil|titan)\b", title or "", re.I)
    if price and brandish and price < 300:
        out["flags"].append({"level": "high", "text": f"₹{price:,.0f} is very cheap for a {brandish.group(1).title()} product. "
                                                     "Genuine branded items rarely sell this low."})
    return out


def _photo_summary(r):
    if not r:
        return None
    return {k: r.get(k) for k in ("status", "verdict", "reason", "match_score", "conflicts", "suggested_title",
                                  "predicted_attributes", "warnings", "type_sure", "explanation", "checked_image")}


def questions(rep):
    q = []
    ph = rep.get("photo") or {}
    for c in ph.get("conflicts") or []:
        q.append(f"The photo looks like {c['photo_shows'].lower()}, but the title says “{c['title_says'] or 'something else'}”. Which is correct?")
    for w in ph.get("warnings") or []:
        q.append(f"Is this {w['title_says']} or {w['photo_shows'].lower()}? The photo and title don't quite agree.")
    rc = rep.get("received") or {}
    if rc.get("status") == "mismatch":
        q.append("The item I received doesn't look like the listing photo. Can you exchange it or explain the difference?")
    for c in rep.get("claims") or []:
        if c["severity"] in ("critical", "warning"):
            q.append(f"The listing says “{c['quote']}”. Can you confirm this? " + (f"The details say {c['spec']}." if c.get("spec") else ""))
    rv = rep.get("reviews") or {}
    for a in rv.get("aspects") or []:
        if a["verdict"] == "poor" and a["id"] == "size":
            q.append("Several reviews mention size problems. Does it run small or large, and which size should I order?")
        if a["verdict"] == "poor" and a["id"] == "quality":
            q.append("Reviews mention quality problems. What is the material, and is there a warranty or easy return?")
        if a["verdict"] == "poor" and a["id"] == "authenticity":
            q.append("Some reviews say the product isn't genuine. Can you share an invoice or proof of authenticity?")
        if a["verdict"] == "poor" and a["id"] == "colour":
            q.append("Reviews say the colour differs from the photo. Can you share a photo in natural light?")
    mc = (rep.get("media") or {}).get("counts") or {}
    if mc.get("damage"):
        q.append("Customer photos show possible damage. How do you check items before shipping, and is the return free if mine arrives damaged?")
    if mc.get("different"):
        q.append("Customer photos show a different product or colour than your listing. Which one will I actually receive?")
    if mc.get("stock"):
        q.append("Some review photos are your own catalogue photo. Can you share real photos of a delivered item?")
    if (rep.get("ai_photo") or {}).get("verdict_id") == "ai":
        q.append("The listing photo may be AI-generated. Can you share a real photo of the actual product?")
    if rep.get("reuse", {}).get("matches"):
        q.append("This photo appears on another listing too. Can you share your own photo of the item you'll ship?")
    for f in (rep.get("price") or {}).get("flags") or []:
        if f["level"] == "high":
            q.append("Why is the price/discount so unusual? Is this the genuine product with the brand's warranty?")
            break
    if not q:
        q.append("What is the exact material, and what is the return policy if it doesn't fit?")
    return list(dict.fromkeys(q))[:6]


def trust(rep):
    """0-100 trust score and a final recommendation, with the reasons that moved it."""
    score, why = 75.0, []
    ph = rep.get("photo") or {}
    if ph.get("status") == "mismatch":
        score -= 30; why.append(("bad", "The photo doesn't match the title."))
    elif ph.get("status") == "match":
        score += 5; why.append(("good", "The photo matches the title."))
    if ph.get("warnings"):
        score -= 6; why.append(("warn", ph["warnings"][0]["message"]))
    rc = rep.get("received") or {}
    if rc.get("status") == "mismatch":
        score -= 30; why.append(("bad", "The item you received doesn't match the listing."))
    crit = [c for c in rep.get("claims") or [] if c["severity"] == "critical"]
    if crit:
        score -= 18; why.append(("bad", f"A claim contradicts the listing's own details: “{crit[0]['quote']}”."))
    ai = rep.get("ai_photo") or {}
    if ai.get("verdict_id") == "ai":
        score -= 15; why.append(("warn", "The listing photo may be AI-generated."))
    elif ai.get("verdict_id") == "real":
        score += 3
    if (rep.get("reuse") or {}).get("matches"):
        score -= 8; why.append(("warn", "The same photo was seen on another listing."))
    for f in (rep.get("price") or {}).get("flags") or []:
        score -= 12 if f["level"] == "high" else 5
        why.append(("warn" if f["level"] != "high" else "bad", f["text"]))
    rv = rep.get("reviews") or {}
    if rv.get("verdict_id") == "rating_only":
        r = rv.get("avg_rating") or 0
        score += 3 if r >= 4.2 else -6 if r < 3.5 else 0
        why.append(("good" if r >= 4.2 else "warn", f"Only a star rating to go on ({r:.1f}/5), no written reviews."))
        rv = {}                                   # the recommendation below treats it as "no reviews"
    if rv.get("available"):
        score += {"buy": 10, "maybe": -5, "avoid": -22}.get(rv["verdict_id"], 0)
        why.append(({"buy": "good", "maybe": "warn", "avoid": "bad"}[rv["verdict_id"]], f"Reviews: {rv['verdict'].lower()}."))
        if rv.get("signals"):
            score -= 6
    md = rep.get("media") or {}
    if md.get("available") and md.get("counts"):
        c = md["counts"]
        if c["damage"]:
            score -= 10 if c["damage"] == 1 else 18
        if c["different"]:
            score -= 15
        if c["stock"] or c["ai"]:
            score -= 6
        if c["contradictions"]:
            score -= 4
        if c["same"] >= 2 and not (c["damage"] or c["different"]):
            score += 4
        if md.get("reasons"):
            r0 = md["reasons"][0]
            why.append((r0["kind"], "Customer photos & videos: " + r0["text"][0].lower() + r0["text"][1:]))
    score = int(max(0, min(100, round(score))))
    trust_label = "Looks trustworthy" if score >= 70 else "Be careful" if score >= 45 else "High risk"
    if rv.get("available"):
        rec = rv["verdict"] if score >= 45 else "Probably avoid"
        if rv["verdict_id"] == "buy" and score < 70:
            rec = "Think twice"
    else:
        rec = "Looks fine to buy" if score >= 70 else "Think twice" if score >= 45 else "Probably avoid"
    return {"score": score, "label": trust_label, "recommendation": rec,
            "reasons": [{"kind": k, "text": t} for k, t in why][:6]}


def analyse(checker, user_id, url=None, title=None, description=None, price=None, mrp=None, reviews_text=None,
            listing_raw=None, received_raw=None, specs=None, page_html=None, media=None):
    """media: photos/videos the shopper added from reviews: [{kind: photo|video, raw: bytes, name}]."""
    from scrape import ScrapeError, fetch_page, parse_page
    rep = {"sources": [], "notes": []}
    page, html = {}, ""
    if page_html:                       # sent by the user's own browser: nothing for the site to block
        try:
            page, html, raw = parse_page(page_html, url or "")
            rep["sources"].append("browser")
            listing_raw = listing_raw or raw
            if not raw:
                rep["notes"].append(f"The page was read, but its main photo couldn't be downloaded ({page.get('image_error') or 'unknown reason'}). "
                                    "Save the photo from the page and add it under “Or enter the details yourself”.")
        except ScrapeError as e:
            rep["notes"].append(f"Couldn't read that page: {e}.")
    elif url:
        try:
            page, html, raw = fetch_page(url)
            rep["sources"].append("link")
            listing_raw = listing_raw or raw
            if not raw:
                rep["notes"].append(f"The page was read, but its main photo couldn't be downloaded ({page.get('image_error') or 'unknown reason'}). "
                                    "Save the photo from the page and add it under “Or enter the details yourself”.")
        except ScrapeError as e:
            rep["notes"].append(f"Couldn't read the link: {e}. Paste the title, price and some reviews instead.")
    title = (title or page.get("title") or "").strip()
    description = description or page.get("description") or ""
    price = price or page.get("price")
    mrp = mrp or page.get("mrp")
    specs = {**(page.get("specs") or {}), **(specs or {})}
    rep["listing"] = {"title": title, "description": description[:1500], "price": price, "mrp": mrp, "brand": page.get("brand"),
                      "url": page.get("url") or url, "availability": page.get("availability"), "specs": specs}
    img = None
    if listing_raw:
        try:
            img = Image.open(io.BytesIO(listing_raw)).convert("RGB")
        except Exception:
            rep["notes"].append("The listing photo couldn't be opened.")
    if img is not None:
        import base64
        th = img.copy(); th.thumbnail((480, 480)); b = io.BytesIO(); th.save(b, "JPEG", quality=85)
        rep["listing"]["image_b64"] = base64.b64encode(b.getvalue()).decode()
    if img is not None and title:
        rep["photo"] = _photo_summary(checker.check(img, title, explain=True))
    elif img is not None:
        rep["notes"].append("Add the listing title to check the photo against it.")
    if received_raw and title:
        import enhance
        rimg = Image.open(io.BytesIO(received_raw)).convert("RGB")
        try:
            rimg = enhance.enhance(rimg, "white")["images"]["portrait"].resize((600, 800))
        except Exception:
            pass
        r = checker.check(rimg, title, explain=False)
        rep["received"] = _photo_summary(r)
        rep["received"]["checked_image"] = enhance.to_b64(rimg)
    if listing_raw and img is not None:
        rep["ai_photo"] = ai_image.analyse(listing_raw, Image.open(io.BytesIO(listing_raw)))
        try:
            emb = checker.embed_images([img])[0]
            matches = [m for m in store.similar_images(emb, 0.95, exclude_url=rep["listing"]["url"])
                       if (m.get("title") or "").strip().lower() != title.lower()]
            rep["reuse"] = {"matches": [{"title": m["title"] if m["user_id"] == user_id else "another listing checked in this app",
                                         "similarity": m["similarity"], "source": m["source"]} for m in matches[:3]]}
            store.index_image(user_id, "shopper", title, rep["listing"]["url"], emb)
        except Exception as e:
            rep["reuse"] = {"matches": [], "error": e.__class__.__name__}
    revs, summary = reviews_mod.from_html(html) if html else ([], {})
    revs += reviews_mod.from_text(reviews_text or "")

    # photos and videos customers posted: from the reviews on the page, plus any the shopper added
    items = []
    urls = review_media.review_image_urls(revs)
    if urls:
        got = review_media.download(urls)
        for raw_, u, i in got:
            if raw_:
                items.append({"kind": "photo", "raw": raw_, "source": "page", "name": "review photo", "review_index": i,
                              "review": {"rating": revs[i].get("rating"), "text": revs[i]["text"][:220]}})
        miss = sum(1 for g in got if not g[0])
        if miss:
            rep["notes"].append(f"{miss} review photo{'s' if miss > 1 else ''} on the page couldn't be downloaded. "
                                "Save them from the page and add them under “Review photos & videos”.")
    items += [{**m, "source": "upload"} for m in media or []]
    speech_reviews = []
    if items:
        rep["media"] = review_media.analyse(items, listing_img=img, title=title, brand=page.get("brand"), checker=checker,
                                            listing_attrs=(rep.get("photo") or {}).get("predicted_attributes"))
        for it in rep["media"].get("items", []):
            sp = it.get("speech") or {}
            if sp.get("text"):
                r = {"text": sp["text"], "rating": None, "date": None, "source": "video"}
                revs.append(r); speech_reviews.append((it, r))
    rep["reviews"] = reviews_mod.analyse(revs, summary)
    for it, r in speech_reviews:
        if "sentiment" in r:
            it["speech"].update(sentiment=r["sentiment"], label=r["label"])
    if rep.get("media"):
        rep["media"] = review_media.finish(rep["media"])
    rep["price"] = price_check(price, mrp, title)
    cl = claims_mod.detect({"title": title, "description": description, "bullets": [], "specs": specs}) if title else []
    rep["claims"] = cl
    rep["questions"] = questions(rep)
    rep["trust"] = trust(rep)
    return rep
