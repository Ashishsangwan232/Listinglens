"""Fetch a product's image + title from its URL.

Reads Open Graph / Twitter meta tags and JSON-LD (most shops expose these for link previews),
with an Amazon-specific fallback. Large marketplaces may block automated requests; callers
should fall back to manual upload when this raises.
"""
import io
import json
import re

import requests
from bs4 import BeautifulSoup
from PIL import Image

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
           "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
           "Accept-Language": "en-IN,en-GB;q=0.9,en;q=0.8", "Upgrade-Insecure-Requests": "1"}

BLOCK_TITLES = {"amazon.in", "amazon.com", "amazon", "robot check", "flipkart", "myntra", "access denied",
                "sorry! something went wrong!", "page not found", "503 - service unavailable error", "just a moment..."}
BLOCK_MARKERS = ("captcha", "api-services-support@amazon.com", "to discuss automated access", "are you a robot",
                 "enter the characters you see below", "unusual traffic", "cf-browser-verification", "/errors/validatecaptcha")


def blocked(html, title):
    """True when the site sent a robot check or an empty shell instead of the product page."""
    t = (title or "").strip().lower()
    low = (html or "")[:200000].lower()
    return t in BLOCK_TITLES or any(m in low for m in BLOCK_MARKERS) and "producttitle" not in low


class ScrapeError(Exception):
    pass


def _meta(soup, *names):
    for n in names:
        tag = soup.find("meta", property=n) or soup.find("meta", attrs={"name": n})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return None


def _json_ld(soup):
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(s.string or "")
        except Exception:
            continue
        for d in data if isinstance(data, list) else [data]:
            if isinstance(d, dict) and d.get("@type") in ("Product", ["Product"]):
                img = d.get("image")
                img = img[0] if isinstance(img, list) else img.get("url") if isinstance(img, dict) else img
                return d.get("name"), img
    return None, None


def fetch_listing(url: str, timeout: int = 12):
    if not url.startswith(("http://", "https://")):
        raise ScrapeError("URL must start with http:// or https://")
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
    except requests.RequestException as e:
        raise ScrapeError(f"could not reach the page ({e.__class__.__name__})")
    if r.status_code != 200:
        raise ScrapeError(f"page returned HTTP {r.status_code} (the site may block automated access)")
    # many shops don't declare a charset, and requests then assumes ISO-8859-1, which garbles ₹ — é etc.
    if not r.encoding or r.encoding.lower() in ("iso-8859-1", "latin-1", "ascii"):
        r.encoding = r.apparent_encoding or "utf-8"
    soup = BeautifulSoup(r.text, "html.parser")
    ld_title, ld_img = _json_ld(soup)
    title = ld_title or _meta(soup, "og:title", "twitter:title") or (soup.title.string.strip() if soup.title and soup.title.string else None)
    img_url = ld_img or _meta(soup, "og:image", "twitter:image")
    if not img_url:
        tag = soup.find("img", id="landingImage")          # Amazon
        img_url = tag and (tag.get("data-old-hires") or tag.get("src"))
    if not (title and img_url):
        raise ScrapeError("couldn't find the product image/title on this page")
    title = " ".join(title.split())
    if img_url.startswith("//"):
        img_url = "https:" + img_url
    try:
        ir = requests.get(img_url, headers=HEADERS, timeout=timeout)
        img = Image.open(io.BytesIO(ir.content)).convert("RGB")
    except Exception:
        raise ScrapeError("found the image link but couldn't download/open it")
    return img, title, img_url


IMAGE_HEADERS = {**HEADERS, "Accept": "image/jpeg,image/png,image/*;q=0.8,*/*;q=0.5"}   # no AVIF/WebP: Pillow may not read them


def clean_image_url(u):
    """Amazon serves AVIF to anything that says it accepts it, from '/images/W/<experiment>/images/I/...' paths:
    use the plain '/images/I/...' path instead, which serves JPEG."""
    u = "https:" + u if u.startswith("//") else u
    return re.sub(r"/images/W/[^/]+/images/I/", "/images/I/", u)


def download_image(urls, timeout=15):
    """(JPEG bytes, None) for the first URL that gives a readable image, else (None, reason)."""
    reason = "no image on the page"
    for u in list(dict.fromkeys(clean_image_url(x) for x in urls if x and not x.startswith("data:")))[:5]:
        try:
            r = requests.get(u, headers=IMAGE_HEADERS, timeout=timeout)
            if r.status_code != 200:
                reason = f"the image server answered HTTP {r.status_code}"
                continue
            im = Image.open(io.BytesIO(r.content))
            im.load()
            if im.format in ("JPEG", "PNG"):
                return r.content, None
            b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=92)   # WebP/AVIF/GIF -> JPEG
            return b.getvalue(), None
        except requests.RequestException as e:
            reason = f"couldn't download it ({e.__class__.__name__})"
        except Exception as e:
            reason = f"the image format couldn't be read ({e.__class__.__name__})"
    return None, reason


def fetch_details(url: str, timeout: int = 15):
    """Title, description, price, MRP, brand, bullets, details, stock and image of a product page.
    Uses the same reader as fetch_page (JSON-LD, meta tags, and Amazon / Flipkart page layouts) and raises
    ScrapeError for robot checks and blocked pages instead of returning the site's placeholder title."""
    page, html, raw = fetch_page(url, timeout)
    if not page.get("title"):
        raise ScrapeError("the page didn't include the product details (the site probably blocked the request)")
    page["image_bytes"] = raw
    return page


def fetch_page(url: str, timeout: int = 15):
    """Everything a shopper check needs from one request: details, raw HTML (for reviews) and the main image bytes."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url.lstrip("/")
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
    except requests.RequestException as e:
        raise ScrapeError(f"could not reach the page ({e.__class__.__name__})")
    if r.status_code != 200:
        raise ScrapeError(f"the page returned HTTP {r.status_code}; the site may block automated access")
    if not r.encoding or r.encoding.lower() in ("iso-8859-1", "latin-1", "ascii"):
        r.encoding = r.apparent_encoding or "utf-8"
    return parse_page(r.text, url, timeout)


def parse_page(html: str, url: str, timeout: int = 15):
    """Read a product page's HTML, whether the app downloaded it or the user's own browser sent it
    (the 'Check with ListingLens' bookmark). Returns (details, html, main image bytes)."""
    soup = BeautifulSoup(html, "html.parser")
    out = {"url": url, "title": None, "description": "", "price": None, "mrp": None, "brand": "", "image_url": None,
           "specs": {}, "availability": None, "bullets": [], "site": None}
    _site_specific(soup, out, url)
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(s.string or "")
        except Exception:
            continue
        for d in data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []:
            if not isinstance(d, dict) or d.get("@type") not in ("Product", ["Product"]):
                continue
            out["title"] = out["title"] or d.get("name")
            out["description"] = out["description"] or (d.get("description") or "")
            b = d.get("brand")
            out["brand"] = out["brand"] or (b.get("name") if isinstance(b, dict) else b or "")
            img = d.get("image")
            out["image_url"] = out["image_url"] or (img[0] if isinstance(img, list) else img.get("url") if isinstance(img, dict) else img)
            for k in ("material", "color", "colour", "size", "pattern"):
                if d.get(k):
                    out["specs"][k if k != "color" else "colour"] = str(d[k])
            for prop in d.get("additionalProperty") or []:
                if isinstance(prop, dict) and prop.get("name") and prop.get("value"):
                    out["specs"][str(prop["name"]).lower()] = str(prop["value"])
            offers = d.get("offers")
            offers = offers[0] if isinstance(offers, list) and offers else offers
            if isinstance(offers, dict):
                for k, dest in (("price", "price"), ("lowPrice", "price"), ("highPrice", "mrp")):
                    if offers.get(k) not in (None, "") and out[dest] is None:
                        try:
                            out[dest] = float(str(offers[k]).replace(",", ""))
                        except ValueError:
                            pass
                if offers.get("availability"):
                    av = str(offers["availability"]).rsplit("/", 1)[-1].lower()
                    out["availability"] = "in_stock" if "instock" in av else "out_of_stock" if "outofstock" in av or "soldout" in av else None
    out["title"] = out["title"] or _meta(soup, "og:title", "twitter:title") or (soup.title.string.strip() if soup.title and soup.title.string else None)
    out["description"] = out["description"] or _meta(soup, "og:description", "description") or ""
    out["image_url"] = out["image_url"] or _meta(soup, "og:image", "twitter:image")
    if not out["image_url"]:
        tag = soup.find("img", id="landingImage")
        out["image_url"] = tag and (tag.get("data-old-hires") or tag.get("src"))
    if out["price"] is None:
        p = _meta(soup, "product:price:amount", "og:price:amount")
        try:
            out["price"] = float(p.replace(",", "")) if p else None
        except ValueError:
            pass
    if out["mrp"] is None:                                   # Amazon-style "M.R.P.: ₹2,999"
        import re
        m = re.search(r"M\.?R\.?P\.?[^₹\d]{0,40}₹\s?([\d,]+(?:\.\d+)?)", soup.get_text(" ", strip=True))
        if m:
            try:
                out["mrp"] = float(m.group(1).replace(",", ""))
            except ValueError:
                pass
    cands = [out["image_url"]] + out.pop("_image_candidates", []) + [_meta(soup, "og:image", "twitter:image")]
    raw, out["image_error"] = download_image([c for c in cands if c], timeout)
    if out["title"]:
        out["title"] = " ".join(out["title"].split())
    if blocked(html, out["title"]):
        site = re.sub(r"^www\.", "", re.sub(r"^https?://", "", url).split("/")[0])
        raise ScrapeError(f"{site} showed a robot check instead of the product page")
    return out, html, raw


def _num(t):
    m = re.search(r"[\d,]+(?:\.\d+)?", t or "")
    try:
        return float(m.group(0).replace(",", "")) if m else None
    except ValueError:
        return None


def _site_specific(soup, out, url):
    """Amazon and Flipkart don't put product data in JSON-LD; read it from their page layout."""
    host = url.lower()
    import unicodedata
    # NFKC turns styled letters sellers use ("𝐒𝐚𝐫𝐞𝐞 𝐅𝐚𝐛𝐫𝐢𝐜") back into plain text ("Saree Fabric")
    txt = lambda el: unicodedata.normalize("NFKC", " ".join(el.get_text(" ", strip=True).split())) if el else ""
    clean = lambda s: re.sub(r"[\u200e\u200f\u202a-\u202e]", "", s).strip(" :\n\t")
    if "amazon." in host:
        out["site"] = "amazon"
        out["title"] = txt(soup.select_one("#productTitle")) or None
        b = txt(soup.select_one("#bylineInfo"))
        b = re.sub(r"(?i)^(visit the|brand:)\s*|\s*store$", "", b).strip()
        out["brand"] = b
        out["bullets"] = [t for t in (txt(li) for li in soup.select(
            "#feature-bullets li span.a-list-item, #feature-bullets li, "
            "#productFactsDesktopExpander ul.a-unordered-list li span.a-list-item, #productFactsDesktopExpander ul li"))
            if len(t) > 3][:8]                                   # productFacts: the 2024+ "About this item" box
        out["bullets"] = list(dict.fromkeys(out["bullets"]))
        out["description"] = txt(soup.select_one("#productDescription")) or ""
        p = soup.select_one("#corePriceDisplay_desktop_feature_div .a-price .a-offscreen, #corePrice_feature_div .a-offscreen, .a-price .a-offscreen")
        out["price"] = _num(txt(p)) if p else None
        m = soup.select_one(".basisPrice .a-offscreen, span[data-a-strike=true] .a-offscreen, .a-text-price .a-offscreen")
        out["mrp"] = _num(txt(m)) if m else None
        img = soup.select_one("#landingImage, #imgTagWrapperId img, #main-image")
        if img:
            dyn = img.get("data-a-dynamic-image")
            if dyn:
                try:
                    urls = json.loads(dyn)
                    out["image_url"] = max(urls, key=lambda u: urls[u][0] * urls[u][1])
                except Exception:
                    pass
            out["image_url"] = out["image_url"] or img.get("data-old-hires") or img.get("src")
            out["_image_candidates"] = [x for x in (img.get("data-old-hires"), img.get("src")) if x]
        for row in soup.select("#productDetails_techSpec_section_1 tr, #productDetails_detailBullets_sections1 tr, "
                               "#productOverview_feature_div tr, .prodDetTable tr"):
            k, v = row.find(["th", "td"]), row.find_all("td")
            if k and v:
                key, val = clean(txt(k)), clean(txt(v[-1]))
                if key and val and key != val and len(key) < 40:
                    out["specs"][key.lower()] = val[:120]
        for li in soup.select("#detailBullets_feature_div li"):
            t = clean(txt(li))
            if ":" in t:
                key, val = [clean(x) for x in t.split(":", 1)]
                if key and val and len(key) < 40:
                    out["specs"][key.lower()] = val[:120]
        av = txt(soup.select_one("#availability")).lower()
        if av:
            out["availability"] = "out_of_stock" if "unavailable" in av or "out of stock" in av else "in_stock"
    elif "flipkart." in host:
        out["site"] = "flipkart"
        out["title"] = txt(soup.select_one("span.VU-ZEz, span.B_NuCI, h1 span")) or None
        p = soup.select_one("div.Nx9bqj, div._30jeq3")
        out["price"] = _num(txt(p)) if p else None
        m = soup.select_one("div.yRaY8j, div._3I9_wc")
        out["mrp"] = _num(txt(m)) if m else None
        out["bullets"] = [txt(li) for li in soup.select("li._7eSDEz, li._21Ahn-")][:8]
        for row in soup.select("tr.WJdYP6, tr._1s_Smc"):
            cells = row.find_all("td")
            if len(cells) >= 2:
                out["specs"][clean(txt(cells[0])).lower()] = clean(txt(cells[1]))[:120]
        img = soup.select_one("img.DByuf4, img._396cs4")
        if img:
            out["image_url"] = img.get("src")


# ------------------------------------------------------------------ text copied from a product page (Ctrl+A, Ctrl+C)
_STOP_HEADERS = re.compile(r"(?i)^(report an issue|additional information|product details|see more product details|product information|"
                           r"technical details|customer reviews|product description|important information|frequently bought|"
                           r"products related to|from the manufacturer|looking for specific info|compare with similar|"
                           r"customers say|top reviews|videos|product safety|what is in the box|specifications|ratings & reviews|"
                           r"questions and answers|similar products|seller|services)\b")
_KNOWN_KEYS = ["brand", "colour", "color", "material", "material composition", "material type", "sole material", "outer material",
               "closure type", "closure", "heel type", "water resistance level", "style", "style name", "country of origin",
               "item weight", "size", "pattern", "fit type", "sleeve type", "collar style", "generic name", "department",
               "model name", "occasion", "toe style", "care instructions", "fabric", "type", "ideal for", "net quantity",
               "warranty", "warranty summary", "length", "neck", "sleeve", "fit", "sales package", "model number"]


def parse_page_text(text):
    """Pull a listing out of everything copied from an Amazon / Flipkart / shop product page."""
    lines = [re.sub(r"[\u200e\u200f\u202a-\u202e]", "", l).strip() for l in (text or "").splitlines()]
    lines = [l for l in lines if l]
    out = {"title": "", "brand": "", "price": None, "mrp": None, "bullets": [], "specs": {}, "description": ""}
    if not lines:
        return out
    ti = None
    for i, l in enumerate(lines):
        m = re.match(r"(?i)^visit the (.+?) store$", l) or re.match(r"(?i)^brand:\s*(.+)$", l)
        if m and i > 0:
            out["brand"] = m.group(1).strip()
            ti = i - 1
            break
    if ti is None:      # no brand line: the first long, product-like line near the top
        for i, l in enumerate(lines[:120]):
            if len(l.split()) >= 5 and len(l) < 250 and not re.search(r"(?i)deliver|sign in|account|cart|returns|orders|search|₹|%", l):
                ti = i; break
    if ti is not None:
        out["title"] = lines[ti]
    after = lines[(ti or 0):]
    for l in after[:80]:
        if out["price"] is None and re.search(r"₹\s?[\d,]+", l) and not re.search(r"(?i)m\.?r\.?p", l):
            out["price"] = _num(l.split("₹", 1)[1])
        m = re.search(r"(?i)m\.?r\.?p\.?\s*:?\s*₹\s?([\d,]+(?:\.\d+)?)", l)
        if m and out["mrp"] is None:
            out["mrp"] = _num(m.group(1))
    if out["mrp"] is None:       # Flipkart: "₹1,299 ₹2,999 56% off" on one or consecutive lines
        prices = [_num(x) for l in after[:40] for x in re.findall(r"₹\s?([\d,]+)", l)]
        prices = [p for p in prices if p]
        if len(prices) >= 2 and prices[1] > prices[0]:
            out["mrp"] = prices[1]
    def section(start_re):
        for i, l in enumerate(lines):
            if re.match(start_re, l):
                body = []
                for x in lines[i + 1:]:
                    if _STOP_HEADERS.match(x) or len(body) > 60:
                        break
                    body.append(x)
                return body
        return []
    bul = section(r"(?i)^(about this item|highlights|key features)$")
    out["bullets"] = [re.sub(r"^[•·\-*]\s*", "", b) for b in bul if len(b) > 12][:8]
    desc = section(r"(?i)^(product description|description)$")
    out["description"] = " ".join(d for d in desc if len(d) > 20)[:2000]
    keys = sorted(_KNOWN_KEYS, key=len, reverse=True)
    for i, l in enumerate(lines):
        low = l.lower()
        m = re.match(r"^([A-Za-z][A-Za-z /&()-]{1,38}?)\s*(?:\t|\s:\s|:\s*)(.{1,120})$", l)
        if m and m.group(1).strip().lower() in keys:
            out["specs"].setdefault(m.group(1).strip().lower(), m.group(2).strip(" :"))
        elif low in keys and i + 1 < len(lines) and len(lines[i + 1]) < 80 and lines[i + 1].lower() not in keys:
            out["specs"].setdefault(low, lines[i + 1].strip(" :"))
    if not out["brand"] and out["specs"].get("brand"):
        out["brand"] = out["specs"]["brand"]
    return out
