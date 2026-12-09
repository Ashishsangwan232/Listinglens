"""Review analysis for shoppers: should I buy this?

Input: reviews read from a product page (JSON-LD, Amazon-style review blocks) or pasted by the shopper.
Output: overall sentiment, aspect-by-aspect results (size, quality, colour...), suspicious-review signals,
a verdict with reasons and a few example reviews.

Sentiment engine, in order of preference:
  1. a review-sentiment model trained with notebooks/train_review_sentiment_kaggle.ipynb, if
     runs/review_sentiment/ exists (multilingual DistilBERT fine-tuned on Indian e-commerce reviews)
  2. otherwise a built-in lexicon scorer for English, Hindi (Devanagari) and Hinglish with negation handling.
The verdict is guidance from what reviewers wrote, not a guarantee.
"""
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- lexicon (English + Hinglish + Hindi)
POS = {
    # english
    "good": 1.5, "great": 2.2, "excellent": 2.8, "awesome": 2.6, "amazing": 2.6, "nice": 1.4, "love": 2.4, "loved": 2.4,
    "perfect": 2.6, "comfortable": 1.8, "comfy": 1.8, "soft": 1.0, "sturdy": 1.6, "durable": 1.8, "worth": 1.8,
    "recommend": 2.0, "recommended": 2.0, "happy": 1.8, "satisfied": 1.8, "beautiful": 2.0, "premium": 1.6,
    "value": 1.0, "best": 2.0, "superb": 2.6, "fantastic": 2.6, "fits": 1.0, "fit": 0.4, "genuine": 1.6, "original": 1.2,
    "quick": 1.0, "fast": 1.0, "elegant": 1.8, "stylish": 1.6, "light": 0.6, "lightweight": 1.2, "smooth": 1.2,
    "cute": 1.4, "pretty": 1.6, "classy": 1.8, "decent": 1.0, "fine": 0.8, "okay": 0.3, "ok": 0.3, "well": 0.6,
    "bright": 0.6, "vibrant": 1.2, "sharp": 0.6, "solid": 1.4, "impressive": 2.0, "glad": 1.6, "exactly": 0.8,
    # hinglish (romanised hindi)
    "accha": 1.6, "acha": 1.6, "achha": 1.6, "badhiya": 2.2, "badiya": 2.2, "mast": 2.0, "zabardast": 2.6,
    "sahi": 1.2, "shandar": 2.4, "shaandar": 2.4, "sundar": 2.0, "paisa": 0.0, "vasool": 2.0, "wasool": 2.0,
    "pasand": 1.8, "khush": 1.8, "behtareen": 2.6, "badhia": 2.2, "aramdayak": 1.8,
    # hindi (devanagari)
    "अच्छा": 1.6, "अच्छी": 1.6, "बढ़िया": 2.2, "बेहतरीन": 2.6, "शानदार": 2.4, "सुंदर": 2.0, "पसंद": 1.8, "मस्त": 2.0,
    "खुश": 1.8, "आरामदायक": 1.8, "सही": 1.2, "वसूल": 2.0,
}
NEG = {
    "bad": -1.8, "worst": -3.0, "poor": -2.0, "terrible": -2.8, "horrible": -2.8, "awful": -2.6, "waste": -2.6,
    "cheap": -1.2, "fake": -3.0, "duplicate": -2.8, "copy": -1.6, "broken": -2.4, "broke": -2.2, "torn": -2.2,
    "damaged": -2.4, "defective": -2.6, "faded": -1.8, "fade": -1.4, "loose": -1.0, "tight": -1.0, "small": -0.8,
    "big": -0.6, "smaller": -1.2, "bigger": -1.0, "uncomfortable": -2.0, "hurts": -1.8, "pain": -1.6, "itchy": -1.6,
    "smell": -1.4, "smells": -1.4, "stink": -2.0, "disappointed": -2.4, "disappointing": -2.4, "regret": -2.4,
    "return": -1.2, "returned": -1.6, "refund": -1.4, "late": -1.2, "delay": -1.2, "delayed": -1.4, "wrong": -1.8,
    "different": -1.0, "misleading": -2.4, "flimsy": -2.0, "thin": -0.8, "rough": -1.2, "tear": -1.8, "useless": -2.6,
    "scam": -3.0, "fraud": -3.0, "pathetic": -2.8, "mismatch": -2.0, "dull": -1.2, "shrunk": -2.0, "shrink": -1.6,
    "bleeds": -1.8, "peeling": -2.0, "peeled": -2.0, "unhappy": -2.0, "never": -0.6, "dont": 0.0, "avoid": -2.4,
    # hinglish
    "bekar": -2.4, "bekaar": -2.4, "ghatiya": -2.8, "kharab": -2.2, "bakwas": -2.6, "bakwaas": -2.6, "faltu": -2.2,
    "nakli": -2.8, "dhoka": -2.8, "chhota": -1.0, "chota": -1.0, "bada": -0.6, "tang": -1.0, "phat": -2.0,
    "toot": -2.2, "tut": -2.0, "barbad": -2.4,
    # hindi
    "बेकार": -2.4, "घटिया": -2.8, "खराब": -2.2, "बकवास": -2.6, "नकली": -2.8, "धोखा": -2.8, "छोटा": -1.0, "टूट": -2.2,
}
LEX = {**POS, **NEG}
NEGATORS = {"not", "no", "never", "nahi", "nahin", "nai", "na", "mat", "dont", "don't", "didnt", "didn't", "isnt", "isn't",
            "wasnt", "wasn't", "doesnt", "doesn't", "nor", "without", "नहीं", "ना", "न"}
POST_NEGATORS = {"nahi", "nahin", "nai", "नहीं", "nhi"}
BOOST = {"very": 1.4, "really": 1.3, "extremely": 1.6, "so": 1.2, "too": 1.3, "bahut": 1.4, "bohot": 1.4, "bahot": 1.4,
         "ekdum": 1.4, "bilkul": 1.3, "बहुत": 1.4, "super": 1.5, "highly": 1.4, "totally": 1.4, "completely": 1.5}
PHRASES = {  # multi-word expressions checked before single words
    "paisa vasool": 2.4, "paisa wasool": 2.4, "value for money": 2.2, "worth the money": 2.2, "worth it": 2.0,
    "waste of money": -3.0, "not worth": -2.4, "true to size": 1.6, "as expected": 1.0, "as shown": 1.0, "as described": 1.2,
    "same as picture": 1.4, "same as shown": 1.4, "not as shown": -2.4, "not as described": -2.4, "different from picture": -2.4,
    "colour faded": -2.2, "color faded": -2.2, "runs small": -1.6, "runs large": -1.4, "size issue": -1.8,
    "size problem": -1.8, "sole came off": -2.8, "stopped working": -2.6, "fell apart": -2.8, "do not buy": -3.0,
    "dont buy": -3.0, "don't buy": -3.0, "mat lena": -2.8, "mat kharido": -2.8, "bilkul bekar": -3.0,
    "पैसा वसूल": 2.4, "मत लेना": -2.8, "not same as picture": -2.4, "not same as shown": -2.4,
    "colour is very light": -1.4, "color is very light": -1.4, "colour very light": -1.4, "color very light": -1.4,
    "don't like": -2.0, "not worth the money": -2.6, "not worth the price": -2.6, "not worth it": -2.4,
    "not value for money": -2.4, "not paisa vasool": -2.4, "dont like": -2.0, "did not like": -2.0, "didn't like": -2.0, "not good": -2.0,
}

ASPECTS = {
    "size": ("Size & fit", {"size", "fit", "fits", "fitting", "small", "large", "big", "tight", "loose", "smaller", "bigger",
                            "length", "width", "chhota", "chota", "bada", "tang", "साइज", "छोटा", "बड़ा", "runs"}),
    "quality": ("Quality & material", {"quality", "material", "fabric", "stitching", "stitch", "leather", "sole", "build",
                                       "finish", "cheap", "premium", "flimsy", "sturdy", "thin", "thick", "torn", "quality",
                                       "kapda", "क्वालिटी", "durable", "durability", "lasted", "broke", "broken", "peeling"}),
    "colour": ("Colour & look", {"colour", "color", "shade", "faded", "fade", "look", "looks", "picture", "photo", "image",
                                 "shown", "design", "style", "stylish", "beautiful", "rang", "रंग", "bleeds"}),
    "comfort": ("Comfort", {"comfortable", "comfort", "comfy", "uncomfortable", "soft", "hurts", "pain", "itchy", "cushion",
                            "cushioned", "aramdayak", "आरामदायक"}),
    "delivery": ("Delivery & packaging", {"delivery", "delivered", "packaging", "package", "packed", "courier", "late", "delay",
                                          "delayed", "arrived", "shipping", "box", "डिलीवरी"}),
    "value": ("Value for money", {"price", "money", "value", "worth", "cost", "expensive", "cheap", "paisa", "vasool", "wasool",
                                  "पैसा", "कीमत", "rate"}),
    "authenticity": ("Genuine product", {"fake", "original", "genuine", "duplicate", "copy", "nakli", "first", "authentic",
                                         "नकली", "असली", "asli"}),
}

GENERIC = {"nice product", "good product", "good", "nice", "awesome", "very good", "superb", "excellent", "best product",
           "good quality", "nice quality", "osm", "awesome product", "great product", "value for money", "very nice", "best"}


def _tokens(text):
    return re.findall(r"[ऀ-ॿ]+|[\w']+", text.lower().replace("\u2019", "'"))


def lexicon_score(text):
    """Sentiment in -1..1 (and the raw sum) with phrases, negation (3-word window) and intensifiers."""
    t = " " + text.lower().replace("\u2019", "'").replace("\u2018", "'") + " "
    total, hits = 0.0, 0
    for p, v in sorted(PHRASES.items(), key=lambda kv: -len(kv[0])):   # longest first: "not as shown" before "as shown"
        n = t.count(" " + p + " ") + t.count(" " + p + ".") + t.count(" " + p + ",") + t.count(" " + p + "!")
        if n:
            total += v * n; hits += n
            t = t.replace(p, " ")
    toks = _tokens(t)
    for i, w in enumerate(toks):
        v = LEX.get(w)
        if v is None or v == 0:
            continue
        window = toks[max(0, i - 3):i]
        if any(x in NEGATORS for x in window):
            v = -v * 0.75
        # Hindi/Hinglish puts the negator after the word: "accha nahi", "achha nahi hai"
        if any(x in POST_NEGATORS for x in toks[i + 1:i + 3]):
            v = -v * 0.75
        for x in window[-2:]:
            if x in BOOST:
                v *= BOOST[x]
        total += v; hits += 1
    if "!" in text and total:
        total *= 1.1
    norm = total / math.sqrt(total * total + 6) if hits else 0.0     # squash to -1..1
    return norm


_model = None


def _trained_model():
    """The fine-tuned review-sentiment model, if it has been trained and copied into runs/review_sentiment/."""
    global _model
    if _model is not None:
        return _model or None
    d = Path(__file__).resolve().parent.parent / "runs" / "review_sentiment"
    try:
        if (d / "config.json").exists():
            from transformers import pipeline
            _model = pipeline("text-classification", model=str(d), tokenizer=str(d), top_k=None, truncation=True)
            return _model
    except Exception as e:                       # missing transformers or a broken folder: use the lexicon
        print(f"[reviews] trained sentiment model not used: {e.__class__.__name__}")
    _model = False
    return None


def sentiment(texts):
    """List of (score -1..1, engine)."""
    m = _trained_model()
    if m:
        out = []
        for res in m(list(texts), batch_size=16):
            p = {r["label"].lower(): r["score"] for r in res}
            pos = p.get("positive", p.get("label_2", 0)); neg = p.get("negative", p.get("label_0", 0))
            out.append((pos - neg, "trained model"))
        return out
    return [(lexicon_score(t), "lexicon") for t in texts]


# ---------------------------------------------------------------- reading reviews
STAR = re.compile(r"(?:(\d(?:\.\d)?)\s*(?:out of|/)\s*5)|(?:rated\s*(\d(?:\.\d)?))|([★⭐]{1,5})(?:[☆]*)|(?:^|\s)(\d(?:\.\d)?)\s*(?:stars?|★)", re.I)
DATE = re.compile(r"(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*,?\s+\d{4})|"
                  r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})|(\d{4}-\d{2}-\d{2})", re.I)


def _rating(text):
    m = STAR.search(text)
    if not m:
        return None
    if m.group(3):
        return float(len(m.group(3)))
    v = next(g for g in (m.group(1), m.group(2), m.group(4)) if g)
    v = float(v)
    return v if 0 < v <= 5 else None


def _date(text):
    m = DATE.search(text)
    if not m:
        return None
    s = next(g for g in m.groups() if g).replace(",", "")
    for fmt in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s.title() if fmt != "%Y-%m-%d" else s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def from_text(text):
    """Pasted reviews: one review per paragraph (blank line between), or one per line if there are no blank lines."""
    text = (text or "").strip()
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 1:
        blocks = [b.strip() for b in text.splitlines() if b.strip()]
    out = []
    for b in blocks:
        r = _rating(b)
        d = _date(b)
        body = STAR.sub(" ", b)
        body = DATE.sub(" ", body)
        body = re.sub(r"(?i)\b(verified purchase|reviewed in india on|helpful|report|certified buyer|read more)\b", " ", body)
        body = re.sub(r"\s+", " ", body).strip(" -|·•")
        if len(body) >= 2:
            out.append({"text": body[:1500], "rating": r, "date": d})
    return out


def _full_size(u):
    """Review thumbnails -> the full photo: Amazon '..._SY88.jpg' -> '....jpg', Flipkart '/image/128/128/' -> '/image/832/832/'."""
    u = re.sub(r"\._[A-Za-z0-9_,]+_(?=\.(?:jpe?g|png|webp)\b)", "", u)
    u = re.sub(r"/images/W/[^/]+/images/I/", "/images/I/", u)
    return re.sub(r"/image/\d+/\d+/", "/image/832/832/", u)


def _review_images(block, site):
    """Photos a customer attached to one review block (not avatars, icons or badges)."""
    out = []
    sel = ('img[data-hook="review-image-tile"], .review-image-tile-section img, img.review-image-tile' if site == "amazon"
           else 'img')
    for im in block.select(sel):
        u = im.get("data-src") or im.get("src") or ""
        if not u.startswith("http") or u.endswith(".svg") or "avatar" in u or "profile" in u or "sprite" in u:
            continue
        if site == "flipkart" and "rukminim" not in u:
            continue
        u = _full_size(u)
        if u not in out:
            out.append(u)
    return out[:4]


def from_html(html):
    """Reviews and the rating summary from a product page, when the page includes them."""
    reviews, summary = [], {}
    for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html or "", re.S | re.I):
        try:
            data = json.loads(block.strip())
        except Exception:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for it in items:
            if not isinstance(it, dict):
                continue
            ag = it.get("aggregateRating")
            if isinstance(ag, dict):
                try:
                    summary = {"rating": float(ag.get("ratingValue")), "count": int(float(ag.get("reviewCount") or ag.get("ratingCount") or 0))}
                except (TypeError, ValueError):
                    pass
            rv = it.get("review") or []
            for r in rv if isinstance(rv, list) else [rv]:
                if isinstance(r, dict) and (r.get("reviewBody") or r.get("description")):
                    rr = r.get("reviewRating") or {}
                    try:
                        rating = float(rr.get("ratingValue")) if isinstance(rr, dict) and rr.get("ratingValue") else None
                    except (TypeError, ValueError):
                        rating = None
                    reviews.append({"text": re.sub(r"\s+", " ", str(r.get("reviewBody") or r.get("description")))[:1500],
                                    "rating": rating, "date": (r.get("datePublished") or "")[:10] or None})
    try:                                     # Amazon and Flipkart review blocks, as seen in a normal browser
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        if not summary:                      # the product's own rating (not a sponsored product's further down)
            ap = soup.select_one("#acrPopover")
            m = re.search(r"(\d(?:\.\d)?)\s*out of 5", (ap.get("title") or ap.get_text(" ")) if ap else "")
            cnt = soup.select_one("#acrCustomerReviewText, [data-hook='total-review-count']")
            c = re.search(r"[\d,]+", cnt.get_text(" ")) if cnt else None
            if m:
                summary = {"rating": float(m.group(1)), "count": int(c.group(0).replace(",", "")) if c else None}
        for el in soup.select(".a-hidden, .aok-hidden, [aria-hidden='true'] .a-teaser-describedby-collapsed"):
            el.decompose()                   # "Brief content visible, double tap to read full content." etc.
        for rv in soup.select('[data-hook="review"]'):
            # 2024+ layout: reviewRichContentContainer / reviewText; older layout: review-body
            body = next((b for sel in ('[data-hook="reviewRichContentContainer"]', '[data-hook="review-body"]',
                                       '[data-hook="review-collapsed"]', '.review-text-content', '[data-hook="reviewText"]')
                         if (b := rv.select_one(sel))), None)    # in order of preference, not page order
            for el in (body.select('[data-hook="reviewExpandButtonContainer"], .a-see-more, .a-see-less, .a-expander-prompt')
                       if body else []):
                el.decompose()
            title = rv.select_one('[data-hook="reviewTitle"], [data-hook="review-title"]')
            star = rv.select_one('[data-hook="review-star-rating"], [data-hook="cmps-review-star-rating"]')
            date = rv.select_one('[data-hook="review-date"]')
            text = " ".join(body.get_text(" ", strip=True).split()) if body else ""
            text = unicodedata.normalize("NFKC", re.sub(r"(?i)(\s*read (more|less))+\s*$", "", text))
            t = " ".join(title.get_text(" ", strip=True).split()) if title else ""
            t = re.sub(r"^\d(\.\d)? out of 5 stars\s*", "", t).strip()
            if t and text and not text.lower().startswith(t.lower()):
                text = f"{t.rstrip('.!')}. {text}"      # the title often carries the verdict ("Fake product")
            elif t and not text:
                text = t
            if text:
                rating = _rating(star.get_text(" ", strip=True)) if star else None
                reviews.append({"text": text[:1500], "rating": rating, "date": _date(date.get_text(" ", strip=True)) if date else None,
                                "images": _review_images(rv, "amazon")})
        for rv in soup.select("div.col.EPCmJX, div._27M-vq, div.col._2wzgFH"):
            body = rv.select_one("div.ZmyHeo, div.t-ZTKy, div.qwjRop")
            star = rv.select_one("div.XQDdHH, div._3LWZlK")
            if body:
                text = re.sub(r"(?i)\s*read more\s*$", "", " ".join(body.get_text(" ", strip=True).split()))
                try:
                    rating = float(star.get_text(strip=True)[:3]) if star else None
                except ValueError:
                    rating = None
                if text:
                    reviews.append({"text": text[:1500], "rating": rating, "date": None, "images": _review_images(rv, "flipkart")})
    except Exception:
        pass
    # Amazon-style review blocks (regex fallback, only when the parser above found none: the pattern can run
    # across neighbouring reviews when a block has extra content such as photos)
    for m in [] if reviews else re.finditer(r'data-hook="review-star-rating"[^>]*>.*?(\d(?:\.\d)?) out of 5.*?data-hook="review-body"[^>]*>(.*?)</span>\s*</div>',
                         html or "", re.S):
        body = re.sub(r"<[^>]+>", " ", m.group(2))
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            reviews.append({"text": body[:1500], "rating": float(m.group(1)), "date": None})
    if not summary:
        m = re.search(r"(\d\.\d)\s*out of 5 stars", html or "")
        c = re.search(r"([\d,]+)\s*(?:global )?ratings", html or "")
        if m:
            summary = {"rating": float(m.group(1)), "count": int(c.group(1).replace(",", "")) if c else None}
    seen, uniq = set(), []
    for r in reviews:
        k = r["text"][:80].lower()
        if k not in seen:
            seen.add(k); uniq.append(r)
    return uniq, summary


# ---------------------------------------------------------------- analysis
def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\s+(?:but|lekin|par|however)\s+", text, flags=re.I) if s.strip()]


def _similarity_pairs(texts):
    """Pairs of near-identical reviews (TF-IDF cosine >= 0.85)."""
    if len(texts) < 2:
        return 0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        X = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(texts)
        S = cosine_similarity(X)
        n = 0
        dup = set()
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if S[i, j] >= 0.85 and len(texts[i].split()) >= 4:
                    dup.update((i, j)); n += 1
        return len(dup)
    except Exception:
        low = Counter(t.lower().strip(" .!") for t in texts)
        return sum(c for c in low.values() if c > 1)


def analyse(reviews, summary=None):
    """reviews: [{text, rating?, date?}]. Returns the full shopper report section."""
    reviews = [r for r in reviews if (r.get("text") or "").strip()][:300]
    summary = summary or {}
    if not reviews and not summary.get("rating"):
        return {"available": False, "message": "No reviews found. Paste some reviews from the product page to analyse them."}
    if not reviews:          # only the page's overall star rating: report it, but don't call it a review verdict
        rt, rc = summary.get("rating"), summary.get("count")
        return {"available": True, "engine": "none", "count": 0, "summary": summary, "avg_rating": rt,
                "positive": 0, "negative": 0, "mixed": 0, "score": round((rt - 3) / 2, 3), "verdict": "Only a star rating",
                "verdict_id": "rating_only", "aspects": [], "signals": [], "examples": {"positive": [], "negative": []},
                "reasons": [f"No written reviews were found, only the overall rating: {rt:.1f}/5"
                            + (f" from {rc:,} ratings." if rc else ".")], "few_reviews": True,
                "note": "A star rating alone can't tell you what people liked or disliked. Paste a few written reviews for a real verdict."}
    texts = [r["text"] for r in reviews]
    scores = sentiment(texts) if texts else []
    engine = scores[0][1] if scores else "none"
    for r, (s, _) in zip(reviews, scores):
        r["sentiment"] = round(s, 3)
        r["label"] = "positive" if s > 0.2 else "negative" if s < -0.2 else "mixed"

    # aspects: each sentence's sentiment counts towards the aspects it mentions
    asp = {k: {"label": v[0], "pos": 0, "neg": 0, "mentions": 0, "examples": []} for k, v in ASPECTS.items()}
    for r in reviews:
        for sent in _sentences(r["text"]):
            toks = set(_tokens(sent))
            hit = [k for k, (_, kws) in ASPECTS.items() if toks & kws or any(" " in kw and kw in sent.lower() for kw in kws)]
            if not hit:
                continue
            sc = lexicon_score(sent) if engine == "lexicon" else (lexicon_score(sent) * 0.5 + r["sentiment"] * 0.5)
            for k in hit:
                a = asp[k]; a["mentions"] += 1
                if sc > 0.15:
                    a["pos"] += 1
                elif sc < -0.15:
                    a["neg"] += 1
                if len(a["examples"]) < 2 and abs(sc) > 0.3 and 3 <= len(sent.split()) <= 30:
                    a["examples"].append(sent)
    aspects = []
    for k, a in asp.items():
        if a["mentions"] == 0:
            continue
        tot = a["pos"] + a["neg"]
        share = a["pos"] / tot if tot else 0.5
        a["verdict"] = "good" if share >= 0.65 else "poor" if share <= 0.35 else "mixed"
        a["id"] = k
        aspects.append(a)
    aspects.sort(key=lambda a: -a["mentions"])

    # suspicious signals
    signals = []
    n = len(reviews)
    if n >= 4:
        d = _similarity_pairs(texts)
        if d >= max(2, 0.15 * n):
            signals.append(f"{d} reviews are nearly identical to each other.")
        short = sum(1 for t in texts if t.lower().strip(" .!") in GENERIC or len(t.split()) <= 3)
        if short / n >= 0.4:
            signals.append(f"{short} of {n} reviews are very short, generic praise (like “nice product”).")
        dates = [r["date"] for r in reviews if r.get("date")]
        if len(dates) >= 5:
            top_day, cnt = Counter(dates).most_common(1)[0]
            if cnt / len(dates) >= 0.4:
                signals.append(f"{cnt} reviews were posted on the same day ({top_day}).")
        mism = sum(1 for r in reviews if r.get("rating") and ((r["rating"] >= 4.5 and r["sentiment"] < -0.35) or
                                                               (r["rating"] <= 1.5 and r["sentiment"] > 0.35)))
        if mism >= max(2, 0.1 * n):
            signals.append(f"{mism} reviews have a star rating that doesn't match what they say.")
        rated = [r["rating"] for r in reviews if r.get("rating")]
        if len(rated) >= 8 and sum(1 for x in rated if x >= 5) / len(rated) >= 0.9 and short / n >= 0.3:
            signals.append("Almost every rating is 5 stars, mostly with very short reviews.")

    # overall
    rated = [r["rating"] for r in reviews if r.get("rating")]
    avg_rating = round(sum(rated) / len(rated), 2) if rated else summary.get("rating")
    avg_sent = sum(r["sentiment"] for r in reviews) / n if n else 0.0
    pos = sum(1 for r in reviews if r["label"] == "positive"); neg = sum(1 for r in reviews if r["label"] == "negative")
    score = avg_sent
    if avg_rating:
        score = 0.6 * avg_sent + 0.4 * ((avg_rating - 3) / 2)
    bad_aspects = [a for a in aspects if a["verdict"] == "poor" and a["mentions"] >= max(2, 0.08 * n)]
    if any(a["id"] == "authenticity" for a in bad_aspects):
        score -= 0.35
    score -= 0.1 * len(bad_aspects)
    score -= 0.12 * len(signals)
    score = max(-1.0, min(1.0, score))
    few = n < 5 and not summary.get("count")
    if score >= 0.3 and len(signals) <= 1:
        verdict, vid = "Looks worth buying", "buy"
    elif score >= -0.05:
        verdict, vid = "Think twice", "maybe"
    else:
        verdict, vid = "Probably avoid", "avoid"

    reasons = []
    good = [a for a in aspects if a["verdict"] == "good" and a["mentions"] >= 2]
    if n:
        reasons.append(f"{pos} of {n} reviews are positive and {neg} negative." + (f" Average rating {avg_rating:.1f}/5." if avg_rating else ""))
    for a in bad_aspects[:2]:
        reasons.append(f"{a['label']}: mostly negative ({a['neg']} of {a['pos'] + a['neg']} mentions).")
    for a in good[:2]:
        if len(reasons) < 4:
            reasons.append(f"{a['label']}: mostly positive ({a['pos']} of {a['pos'] + a['neg']} mentions).")
    if signals:
        reasons.append("Some reviews look suspicious: " + signals[0])
    if few:
        reasons.append("Only a few reviews, so this verdict is less certain.")

    def ex(lbl):
        cands = sorted([r for r in reviews if r["label"] == lbl and 4 <= len(r["text"].split()) <= 45],
                       key=lambda r: -abs(r["sentiment"]))
        return [{"text": r["text"][:240], "rating": r.get("rating"), "source": r.get("source")} for r in cands[:2]]
    return {"available": True, "engine": engine, "count": n, "summary": summary, "avg_rating": avg_rating,
            "positive": pos, "negative": neg, "mixed": n - pos - neg, "score": round(score, 3),
            "verdict": verdict, "verdict_id": vid, "reasons": reasons[:5], "aspects": aspects, "signals": signals,
            "examples": {"positive": ex("positive"), "negative": ex("negative")}, "few_reviews": few,
            "note": "Guidance from what reviewers wrote, not a guarantee. Reviews can be incomplete or edited by the site."}
