"""Competitor comparison and gap analysis.

Competitors come from links (fetched when the site allows it) or pasted listing text. Each competitor
is audited with the same engine as the seller's listing, so quality scores are directly comparable.
Gaps are details or keywords competitors mention that the seller's listing doesn't. They're suggested
only as "add it if it's true", never copied as facts.
"""
import re
from collections import Counter

import audit as audit_mod
from rules import CATEGORIES, field_in_text
from seo import STOP, words

PRICE = re.compile(r"(?:₹|rs\.?|inr|mrp)\s?([\d,]+(?:\.\d{1,2})?)", re.I)

# Words that come from the marketplace page itself (menus, breadcrumbs, site names), never from the product
SITE_WORDS = {"amazon", "amazon.in", "flipkart", "myntra", "ajio", "meesho", "nykaa", "tatacliq", "snapdeal", "online",
              "india", "buy", "shop", "shopping", "store", "handbags", "handbag", "clothing", "accessories", "fashion",
              "free", "delivery", "shipping", "cash", "price", "prices", "best", "offers", "offer", "deals", "lowest",
              "reviews", "ratings", "rating", "visit", "brand", "category", "home", "kitchen", "electronics", "stock",
              "available", "availability", "unavailable", "sold", "left", "only", "hurry", "limited", "seller", "sellers"}


def clean_title(t, name=None):
    """Marketplace page titles carry extra text: 'Buy Bata Boss-Grip Men's Black Formal Shoes - 7 UK (8216133)
    at Amazon.in' -> 'Bata Boss-Grip Men's Black Formal Shoes'."""
    t = re.sub(r"^\s*(buy|shop)\s+", "", t or "", flags=re.I)
    t = re.sub(r"\s*[:|\-–]\s*(amazon|flipkart|myntra|ajio|meesho|nykaa|tata ?cliq)[^|]*$", "", t, flags=re.I)
    t = re.sub(r"\s+(at|on|from)\s+(amazon|flipkart|myntra|ajio|meesho|nykaa|tata ?cliq)\S*.*$", "", t, flags=re.I)
    t = re.sub(r"\s*\((?:[A-Z0-9-]{5,}|\d{5,})\)\s*$", "", t)                                 # trailing product codes
    t = re.sub(r"\s*[-–,]\s*(?:size\s*)?(?:uk|us|eu|ind)\s*\d+(?:\.\d)?\s*(?:uk|us)?\s*$", "", t, flags=re.I)  # trailing size
    t = re.sub(r"\s*[-–,]\s*\d+(?:\.\d)?\s*(?:uk|us|eu)\s*$", "", t, flags=re.I)
    t = re.sub(r"\s*[|:]\s*$", "", t).strip(" -|,")
    return re.sub(r"\s{2,}", " ", t)


def normalise_url(u):
    u = (u or "").strip()
    if u and not re.match(r"^https?://", u, re.I):
        u = "https://" + u.lstrip("/")
    return u


def from_page_text(text):
    """A whole product page copied with Ctrl+A (Amazon, Flipkart, other shops)."""
    from scrape import parse_page_text
    d = parse_page_text(text)
    if not d.get("title"):
        return None
    low = text.lower()
    d["availability"] = ("out_of_stock" if re.search(r"currently unavailable|out of stock|sold out", low)
                         else "in_stock" if re.search(r"\bin stock\b|only \d+ left|add to cart|buy now", low) else None)
    d["title"] = clean_title(d["title"])
    d["discount_pct"] = round((d["mrp"] - d["price"]) / d["mrp"] * 100, 1) if d.get("mrp") and d.get("price") and d["mrp"] > d["price"] else None
    return d


def looks_like_page(text):
    return len(text or "") > 600 or bool(re.search(r"(?i)about this item|visit the .+ store|^highlights$|product details", text or "", re.M))


def from_text(text):
    """Turn pasted competitor text into a listing: first line = title, ₹ amounts = price/MRP, '-'/'•' lines = bullets,
    'key: value' lines = specifications, the rest = description."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if not lines:
        return None
    title, rest = lines[0], lines[1:]
    bullets, desc, specs, prices = [], [], {}, []
    for l in rest:
        prices += [float(p.replace(",", "")) for p in PRICE.findall(l)]
        if re.match(r"^[-•*·]\s*", l):
            bullets.append(re.sub(r"^[-•*·]\s*", "", l))
        elif re.match(r"^[A-Za-z][A-Za-z /&]{1,30}\s*:\s*\S", l) and len(l) < 120 and not PRICE.search(l):
            k, v = l.split(":", 1)
            specs[k.strip()] = v.strip()
        elif not PRICE.fullmatch(l.strip()) and not re.fullmatch(
                r"(?i)\s*(in stock|out of stock|sold out|currently unavailable|only \d+ left.*|available now)\s*[.!]?\s*", l):
            desc.append(l)
    prices += [float(p.replace(",", "")) for p in PRICE.findall(title)]
    blob = (text or "").lower()
    availability = ("out_of_stock" if re.search(r"out of stock|sold out|currently unavailable|not available", blob)
                    else "in_stock" if re.search(r"\bin stock\b|only \d+ left|available now", blob) else None)
    title = clean_title(re.sub(r"(?i)\bm\.?\s?r\.?\s?p\.?(?=\s|$|:)", "", PRICE.sub("", title)).strip(" -|:"))
    price = min(prices) if prices else None
    mrp = max(prices) if len(prices) > 1 else None
    return {"title": title, "description": " ".join(desc), "bullets": bullets, "specs": specs, "price": price, "mrp": mrp,
            "availability": availability}


def _keywords(L, brand_words=()):
    """Words and two-word phrases, built within each title/sentence/bullet so phrases never span two lines."""
    pieces = [L.get("title", "")] + re.split(r"(?<=[.!?])\s+|\n", L.get("description", "")) + list(L.get("bullets", []))
    uni, bi = Counter(), Counter()
    for piece in pieces:
        ws = [w.lower() for w in words(piece.lower()) if len(w) > 3 and w.lower() not in STOP and not w.isdigit()
              and w.lower() not in brand_words and w.lower() not in SITE_WORDS and w.lower().rstrip("'s") not in brand_words]
        uni.update(ws)
        bi.update(f"{a} {b}" for a, b in zip(ws, ws[1:]))
    return uni, bi


def discount(L):
    p, m = L.get("price"), L.get("mrp")
    return round((m - p) / m * 100, 1) if p and m and m > p else 0.0


def compare(mine, competitors, policy=None, checker=None, my_images=()):
    me = audit_mod.audit(mine, my_images, checker, policy, check_images=bool(my_images))
    cat = me["category"]["id"]
    fields = CATEGORIES[cat]["required"] + CATEGORIES[cat]["recommended"]
    comp_reports = []
    for i, c in enumerate(competitors):
        r = audit_mod.audit(c, (), None, policy, check_images=False)
        comp_reports.append({"name": c.get("name") or f"Competitor {i + 1}", "url": c.get("url"), "report": r,
                             "availability": c.get("availability"), "found": c.get("found"), "source": c.get("source")})

    def has(L, f, name=None):
        if f == "brand":
            if L.get("brand"):
                return True
            first = (L.get("title") or "").split()[:1]
            return bool(name and first and first[0].lower().strip("'s") == name.lower().split()[0])
        return bool(L["specs"].get(f)) or field_in_text(f, " ".join([L["title"], L["description"], *L["bullets"]]))

    my_L = me["listing"]
    matrix = []
    for f in fields:
        row = {"field": f, "label": audit_mod._label(f), "mine": has(my_L, f),
               "competitors": [has(c["report"]["listing"], f, c["name"]) for c in comp_reports]}
        row["share"] = sum(row["competitors"]) / max(1, len(comp_reports))
        matrix.append(row)

    brand_words = set((my_L.get("brand") or "").lower().split())
    for c in comp_reports:
        brand_words |= set((c["report"]["listing"].get("brand") or "").lower().split())
        brand_words |= {c["report"]["listing"]["title"].split()[0].lower()} if c["report"]["listing"]["title"] else set()
    my_uni, my_bi = _keywords(my_L, brand_words)
    kw_count = Counter()
    for c in comp_reports:
        uni, bi = _keywords(c["report"]["listing"], brand_words)
        for k in set(uni) | set(b for b, n in bi.items() if n >= 1):
            kw_count[k] += 1
    n = max(1, len(comp_reports))
    from taxonomy import COLOUR_FAMILIES, all_type_keywords, norm_words
    from rules import ARTICLE_TO_CATEGORY
    colours = {c.lower() for fam in COLOUR_FAMILIES for c in fam}
    types_kw = all_type_keywords(list(ARTICLE_TO_CATEGORY)) | {"formal", "casual", "running", "sports", "boot", "sneaker"}
    mine_words = set(norm_words(" ".join([my_L.get("title", ""), my_L.get("description", "")])))

    def contradicts(k):
        """A competitor's colour or product kind that differs from yours isn't a gap, it's a different product."""
        ws = norm_words(k)
        return any((w in colours or w in types_kw) and w not in mine_words for w in ws)
    need = 2 if n >= 2 else 99          # a keyword is only a pattern when 2+ competitors use it
    missing_kw = [(k, v) for k, v in kw_count.most_common() if k not in my_uni and k not in my_bi and v >= max(need, n // 2 + (n > 1))
                  and not contradicts(k)]

    gaps = []
    for row in matrix:
        if not row["mine"] and row["share"] > 0:
            k = sum(row["competitors"])
            gaps.append({"type": "detail", "field": row["field"], "label": row["label"], "competitors": k,
                         "message": f"{k} of {len(comp_reports)} competitor{'s' if len(comp_reports) > 1 else ''} "
                                    f"{'mentions' if k == 1 else 'mention'} {row['label']}; your listing doesn't.",
                         "suggestion": f"Add {row['label']} if you can verify it."})
    phrases = [k for k, _ in missing_kw if " " in k]
    missing_kw = [(k, v) for k, v in missing_kw if " " in k or not any(k in p.replace("-", " ").split() or k in p.split("-") or k in p.split() for p in phrases)]
    missing_kw = [(k, v) for k, v in missing_kw if not ("-" in k and any(k in p for p in phrases if p != k))]
    for k, v in missing_kw[:10]:
        gaps.append({"type": "keyword", "keyword": k, "competitors": v,
                     "message": f"“{k}” appears in {v} of {len(comp_reports)} competitor listings but not in yours.",
                     "suggestion": "Use it only if it describes your product."})
    advantages = [row["label"] for row in matrix if row["mine"] and row["share"] < 0.5]
    for c in comp_reports:
        c["like_for_like"] = like_for_like(my_L, c["report"]["listing"], c["name"])

    prices = [c["report"]["listing"].get("price") for c in comp_reports if c["report"]["listing"].get("price")]
    pricing = None
    if prices:
        avg = sum(prices) / len(prices)
        mp = my_L.get("price")
        pricing = {"mine": mp, "competitors": [c["report"]["listing"].get("price") for c in comp_reports],
                   "average": round(avg, 2), "min": min(prices), "max": max(prices)}
        if mp:
            diff = (mp - avg) / avg * 100
            pricing["vs_average_pct"] = round(diff, 1)
            pricing["position"] = ("the lowest" if mp <= min(prices) else "the highest" if mp >= max(prices)
                                   else "in the middle") + " of the compared listings"
            pricing["message"] = (f"Your price is {abs(diff):.0f}% {'above' if diff > 0 else 'below'} the competitor average "
                                  f"(₹{avg:,.0f}), {pricing['position']}.") if abs(diff) >= 1 else "Your price matches the competitor average."

    return {
        "mine": {"score": me["score"], "status": me["status"], "status_label": me["status_label"],
                 "components": me["components"], "title": my_L["title"], "price": my_L.get("price"),
                 "words": me["description"]["words"], "bullets": me["description"]["bullets"],
                 "specs_filled": sum(1 for r in me["completeness"] if r["present"]), "specs_total": len(me["completeness"])},
        "competitors": [{"name": c["name"], "url": c["url"], "title": c["report"]["listing"]["title"],
                         "price": c["report"]["listing"].get("price"), "score": c["report"]["score"],
                         "mrp": c["report"]["listing"].get("mrp"), "discount_pct": discount(c["report"]["listing"]),
                         "availability": c.get("availability"), "like_for_like": c.get("like_for_like"),
                         "found": c.get("found"), "source": c.get("source"),
                         "status_label": c["report"]["status_label"], "components": c["report"]["components"],
                         "words": c["report"]["description"]["words"], "bullets": c["report"]["description"]["bullets"],
                         "specs_filled": sum(1 for r in c["report"]["completeness"] if r["present"])} for c in comp_reports],
        "category": me["category"], "matrix": matrix, "gaps": gaps, "advantages": advantages, "pricing": pricing,
    }


def like_for_like(mine, theirs, name="This competitor"):
    """Is the competitor's product the same kind and colour as yours? If not, price and keyword comparisons
    may not be fair, so the app says so instead of pretending they are."""
    from taxonomy import COLOUR_FAMILIES, colours_compatible, norm_words
    import optimize
    def colour_of(L, who=None):
        if L.get("specs", {}).get("colour"):
            return L["specs"]["colour"].split()[0].capitalize()
        skip = set(norm_words(" ".join([L.get("brand") or "", who or ""])))     # "Red Tape" isn't red
        ws = [w for w in norm_words(L.get("title", "")) if w not in skip]
        for fam in COLOUR_FAMILIES:
            for c in fam:
                if c.lower() in ws:
                    return c
        return None
    def kind_of(L):
        return optimize.seller_type_words(L)
    mc, tc, mk, tk = colour_of(mine), colour_of(theirs, name), kind_of(mine), kind_of(theirs)
    diffs = []
    if mc and tc and not colours_compatible(mc, tc):
        diffs.append(f"{tc.lower()} vs your {mc.lower()}")
    if mk and tk:
        from taxonomy import SUBTYPE_WORDS
        def members(k):
            ws = set(norm_words(k))
            return {m for m, kws in SUBTYPE_WORDS.items() if kws & ws}
        a, b = members(mk), members(tk)
        if (a and b and not (a & b)) or (not (a and b) and not (set(norm_words(mk)) & set(norm_words(tk)))):
            diffs.append(f"{tk.lower()} vs your {mk.lower()}")
    if not diffs:
        return {"ok": True}
    return {"ok": False, "message": f"{name} isn't quite the same product ({'; '.join(diffs)}). "
                                    "Price and keyword comparisons with it may not be fair."}
