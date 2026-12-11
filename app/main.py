"""ListingLens web app: shopper portal, seller dashboard, login, and the JSON API behind them.

    MODEL_PATH=runs/fusion_effb0_distilbert/best.pt uvicorn app.main:app --port 8000
    optional: GEMINI_API_KEY=...   (AI-written listings, rewrites and translations)
"""
import io
import re
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import ai_image  # noqa: E402
import assistant  # noqa: E402
import audit as audit_mod  # noqa: E402
import reviews as reviews_mod  # noqa: E402
import review_media  # noqa: E402
import shopper  # noqa: E402
import bulk  # noqa: E402
import competitor  # noqa: E402
import duplicates  # noqa: E402
import enhance as enh  # noqa: E402
import gallery  # noqa: E402
import studio  # noqa: E402
import image_qa  # noqa: E402
import listing  # noqa: E402
import optimize  # noqa: E402
import policy as policy_mod  # noqa: E402
import retailers as retailers_mod  # noqa: E402
import store  # noqa: E402
import tracking  # noqa: E402
from predict import Checker  # noqa: E402
from rules import CATEGORIES, CATEGORY_WORDS, POLICIES, default_policy  # noqa: E402
from scrape import ScrapeError, fetch_details, fetch_listing  # noqa: E402

MODEL_PATH = os.getenv("MODEL_PATH", str(ROOT / "runs/fusion_effb0_distilbert/best.pt"))
MAX_BYTES = 12 * 1024 * 1024
COOKIE = "lc_session"
SECURE_COOKIE = os.getenv("SECURE_COOKIES", "0") == "1"     # set to 1 when served over https

app = FastAPI(title="ListingLens", version="4.0")
app.mount("/static", StaticFiles(directory=str(Path(__file__).resolve().parent / "static")), name="static")
checker = None


class _LazyChecker:
    """Loads the model on first use instead of at start-up (LAZY_MODEL=1), for small hosts such as Render's free plan."""
    def __init__(self):
        import threading
        self._c, self._lock = None, threading.Lock()

    def loaded(self):
        return self._c

    def __getattr__(self, name):
        if self._c is None:
            with self._lock:
                if self._c is None:
                    self._c = Checker(MODEL_PATH)
        return getattr(self._c, name)


@app.on_event("startup")
def _load():
    global checker
    checker = _LazyChecker() if os.getenv("LAZY_MODEL", "0") == "1" else Checker(MODEL_PATH)
    store.db()
    import threading
    if os.getenv("CLEANUP_WARMUP", "1") != "0":                      # background-removal models load in the background
        threading.Thread(target=enh.warm_up, daemon=True).start()
    threading.Thread(target=listing.check_status, daemon=True).start()
    if os.getenv("REVIEW_MEDIA_WARMUP", "1") != "0":                 # CLIP for review photos (downloads once)
        threading.Thread(target=review_media.warm_up, daemon=True).start()


# ------------------------------------------------------------------ auth helpers
def current_user(request: Request):
    return store.user_for(request.cookies.get(COOKIE))


def need_user(request: Request):
    u = current_user(request)
    if not u:
        raise HTTPException(401, "Please log in.")
    return u


def need_seller(request: Request):
    u = need_user(request)
    if u["role"] != "seller":
        raise HTTPException(403, "This needs a seller account.")
    return u


def _page(name):
    return HTMLResponse((ROOT / "app" / name).read_text(encoding="utf-8"), media_type="text/html; charset=utf-8")


def _read_image(upload: UploadFile) -> Image.Image:
    data = upload.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{upload.filename or 'Image'} is larger than 12 MB.")
    try:
        img = Image.open(io.BytesIO(data)); img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, f"{upload.filename or 'That file'} isn't an image we can read (use JPG, PNG or WEBP).")
    return ImageOps.exif_transpose(img).convert("RGB")


def _policy_for(user, marketplace):
    m = marketplace if marketplace in POLICIES else "generic"
    return store.get_policy(user["id"], m) or default_policy(m)


def _timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    r["latency_ms"] = round((time.perf_counter() - t) * 1000, 1)
    return r


# ------------------------------------------------------------------ pages
@app.get("/", response_class=HTMLResponse)
def home():
    return _page("index.html")


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return _page("login.html")


@app.get("/shop", response_class=HTMLResponse)
def shop_page(request: Request):
    if not current_user(request):
        return RedirectResponse("/login?next=/shop&role=shopper", 303)
    return _page("shop.html")


@app.get("/sell", response_class=HTMLResponse)
def sell_page(request: Request):
    u = current_user(request)
    if not u:
        return RedirectResponse("/login?next=/sell&role=seller", 303)
    if u["role"] != "seller":
        return RedirectResponse("/login?next=/sell&role=seller&switch=1", 303)
    return _page("seller.html")


# ------------------------------------------------------------------ accounts
class SignupIn(BaseModel):
    email: str
    password: str
    name: str = ""
    role: str = "shopper"


class LoginIn(BaseModel):
    email: str
    password: str


def _session_response(user):
    token = store.new_session(user["id"])
    r = Response(json.dumps({"user": {k: user[k] for k in ("id", "email", "name", "role")}}), media_type="application/json")
    r.set_cookie(COOKIE, token, max_age=store.SESSION_DAYS * 86400, httponly=True, samesite="lax", secure=SECURE_COOKIE)
    return r


@app.post("/api/signup")
def signup(body: SignupIn):
    try:
        uid = store.create_user(body.email, body.name, body.password, body.role)
    except store.AuthError as e:
        raise HTTPException(422, str(e))
    return _session_response({"id": uid, "email": body.email.strip().lower(), "name": body.name or body.email.split("@")[0], "role": body.role})


@app.post("/api/login")
def login(body: LoginIn):
    try:
        u = store.verify(body.email, body.password)
    except store.AuthError as e:
        raise HTTPException(401, str(e))
    return _session_response(u)


@app.post("/api/logout")
def logout(request: Request):
    store.end_session(request.cookies.get(COOKIE))
    r = Response('{"ok": true}', media_type="application/json")
    r.delete_cookie(COOKIE)
    return r


@app.get("/api/me")
def me(request: Request):
    return {"user": current_user(request)}


@app.get("/health")
def health():
    c = checker.loaded() if isinstance(checker, _LazyChecker) else checker    # never loads the model just for a health check
    return {"status": "ok", "model": Path(MODEL_PATH).parent.name, "threshold": c.threshold if c else None,
            "calibrated": c.calibrated if c else None,
            "listing_engine": "gemini" if listing.gemini_available() else "template"}


@app.get("/config")
def config():
    return {"listing_engine": "gemini" if listing.gemini_available() else "template",
            "formats": {k: v["label"] for k, v in enh.FORMATS.items()},
            "marketplaces": {k: v["label"] for k, v in POLICIES.items()},
            "categories": {k: {"label": v["label"], "required": v["required"], "recommended": v["recommended"]}
                           for k, v in CATEGORIES.items()},
            "category_words": CATEGORY_WORDS, "languages": optimize.LANGUAGES,
            "gemini": listing.gemini_available()}


# ------------------------------------------------------------------ photo vs title (shoppers and sellers)
class UrlIn(BaseModel):
    url: str
    explain: bool = True


@app.post("/check")
def check(image: UploadFile = File(...), title: str = Form(...), explain: bool = Form(True),
          clean_photo: bool = Form(False), user=Depends(need_user)):
    """clean_photo: isolate the product before checking (shoppers' real-world photos)."""
    if not title.strip():
        raise HTTPException(422, "Please enter the product title.")
    img, cleaned = _read_image(image), None
    if clean_photo:
        try:
            cleaned = enh.enhance(img, "white")["images"]["portrait"].resize((600, 800), Image.LANCZOS)
        except enh.EnhanceError:
            cleaned = None
    r = _timed(checker.check, cleaned or img, title.strip(), explain)
    if cleaned is not None:
        r["checked_image"] = enh.to_b64(cleaned)
    name = store.save_image(user["id"], cleaned or img)
    store.save_audit(user["id"], "check", title.strip(), round(r["match_score"] * 100), r["status"],
                     {k: r[k] for k in ("status", "match_score", "conflicts", "suggested_title", "predicted_attributes")}, [name])
    return r


@app.post("/check-url")
def check_url(body: UrlIn, user=Depends(need_user)):
    try:
        img, title, img_url = fetch_listing(body.url)
    except ScrapeError as e:
        raise HTTPException(422, f"{e}. Try uploading the image and title instead.")
    r = {"title": title, "image_url": img_url, **_timed(checker.check, img, title, body.explain)}
    store.save_audit(user["id"], "check", title, round(r["match_score"] * 100), r["status"],
                     {k: r[k] for k in ("status", "match_score", "conflicts", "suggested_title", "predicted_attributes")} | {"url": body.url})
    return r


# ------------------------------------------------------------------ create listing (sellers)
def _enhance(img, style):
    try:
        return enh.enhance(img, style)
    except enh.EnhanceError as e:
        raise HTTPException(422, str(e))


@app.post("/enhance")
def enhance_photo(image: UploadFile = File(...), style: str = Form("white"), user=Depends(need_seller)):
    t = time.perf_counter()
    r = _enhance(_read_image(image), style)
    return {"images": {k: enh.to_b64(v) for k, v in r["images"].items()},
            "labels": {k: f["label"] for k, f in enh.FORMATS.items()},
            "stats": r["stats"], "changes": r["changes"], "warnings": r["warnings"], "verdict": r["verdict"],
            "improved": r["improved"], "latency_ms": round((time.perf_counter() - t) * 1000, 1)}


@app.post("/generate")
def generate(image: UploadFile = File(...), style: str = Form("white"), hints: str = Form(""),
             engine: str = Form("auto"), enhance_photo: bool = Form(True), user=Depends(need_seller)):
    t = time.perf_counter()
    original = _read_image(image)
    out = {}
    if enhance_photo:
        r = _enhance(original, style)
        photo = r["images"]["portrait"]
        out.update(images={k: enh.to_b64(v) for k, v in r["images"].items()},
                   labels={k: f["label"] for k, f in enh.FORMATS.items()}, stats=r["stats"])
    else:
        photo = original
    attrs = checker.attributes(photo)
    try:
        lst = listing.generate(photo, attrs, hints, engine)
    except listing.ListingError as e:
        raise HTTPException(502, str(e))
    verdict = checker.check(photo, lst["title"], explain=True, brand=lst.get("attributes", {}).get("brand") or None) if lst["title"] else None
    if verdict and verdict.get("explanation"):
        out["heatmap"] = verdict["explanation"].get("heatmap_png_base64")
        out["photo_used"] = enh.to_b64(photo)
    out.update(listing=lst, listing_text=listing.listing_text(lst), predicted_attributes=attrs,
               validation=None if verdict is None else {k: verdict[k] for k in ("status", "verdict", "reason", "match_score", "conflicts")},
               latency_ms=round((time.perf_counter() - t) * 1000, 1))
    names = [store.save_image(user["id"], r["images"]["square"] if enhance_photo else original)]
    store.save_audit(user["id"], "create", lst["title"], round(verdict["match_score"] * 100) if verdict else None,
                     verdict["status"] if verdict else None, {"listing": lst}, names)
    return out


# ------------------------------------------------------------------ import a listing to audit
class ImportIn(BaseModel):
    url: str = ""
    text: str = ""
    html: str = ""


@app.post("/api/import-listing")
def api_import_listing(body: ImportIn, user=Depends(need_seller)):
    """Fill the audit form from a product page link, or from text copied off the page when the site blocks links."""
    import base64
    from scrape import ScrapeError, fetch_page
    if body.html.strip() or body.url.strip():
        from scrape import parse_page
        try:
            page, html, raw = (parse_page(body.html, body.url) if body.html.strip() else fetch_page(competitor.normalise_url(body.url)))
        except ScrapeError as e:
            raise HTTPException(422, f"Couldn't read that link: {e}. Amazon and Flipkart usually block apps from reading "
                                     "their pages. Open the product page in your browser, press Ctrl+A then Ctrl+C, and paste it "
                                     "into the box below. Then drag the product photo into Images.")
        out = {"title": competitor.clean_title(page.get("title") or ""), "brand": page.get("brand") or "",
               "description": (page.get("description") or "")[:3000], "price": page.get("price"), "mrp": page.get("mrp"),
               "bullets": page.get("bullets") or [], "specs": page.get("specs") or {}, "url_handle": page.get("url") or body.url}
        if raw:
            out["image_b64"] = base64.b64encode(raw).decode()
        else:
            out["image_error"] = page.get("image_error") or "no image on the page"
        if not out["title"]:
            raise HTTPException(422, "The page didn't include the product details (the site probably blocked the request). "
                                     "Copy the page text (Ctrl+A, Ctrl+C) and paste it into the box below instead.")
        out["found"] = [k for k in ("title", "brand", "price", "bullets", "specs", "description", "image_b64") if out.get(k)]
        return out
    if body.text.strip():
        from scrape import parse_page_text
        t = body.text
        if len(t) > 600 or re.search(r"(?i)about this item|visit the .+ store|highlights|product details|specifications", t):
            d = parse_page_text(t)
            d["title"] = competitor.clean_title(d["title"])
        else:
            d = competitor.from_text(t) or {}
        if not d.get("title"):
            raise HTTPException(422, "Couldn't find a product title in that text. Make sure the product name is in it.")
        return {"title": d["title"], "brand": d.get("brand") or "", "description": d.get("description") or "",
                "price": d.get("price"), "mrp": d.get("mrp"), "bullets": d.get("bullets") or [], "specs": d.get("specs") or {},
                "url_handle": "", "found": [k for k in ("title", "brand", "price", "bullets", "specs", "description") if d.get(k)],
                "needs_photo": True}
    raise HTTPException(422, "Paste a product link or the product page text.")


# ------------------------------------------------------------------ listing audit (sellers)
def _audit_payload(rep, audit_id, images):
    rep = dict(rep)
    rep["audit_id"], rep["image_names"] = audit_id, images
    return rep


def _load_images(user, names):
    out = []
    for n in names:
        p = store.image_path(user["id"], n)
        if p:
            out.append(Image.open(p).convert("RGB"))
    return out


def _summary(rep):
    comp = rep["completeness"]
    return {"score": rep["score"], "status": rep["status"], "status_label": rep["status_label"],
            "components": rep["components"], "counts": rep["counts"],
            "keyword_coverage": rep["keywords"]["coverage"],
            "completeness": round(sum(1 for r in comp if r["present"]) / max(1, len(comp)), 3),
            "readability": rep["description"]["readability"], "readability_label": rep["description"]["readability_label"],
            "compliance_issues": sum(1 for i in rep["issues"] if i["section"] == "compliance" and i["severity"] != "info"),
            "issues": rep["issues"]}


@app.post("/api/audit")
def api_audit(listing_json: str = Form(..., alias="listing"), marketplace: str = Form("generic"),
              images: list[UploadFile] = File(default=[]), user=Depends(need_seller)):
    try:
        L = json.loads(listing_json)
    except json.JSONDecodeError:
        raise HTTPException(422, "The listing data couldn't be read.")
    if not (L.get("title") or "").strip():
        raise HTTPException(422, "Enter at least the product title.")
    L["marketplace"] = marketplace
    imgs = [_read_image(f) for f in images[:8] if f.filename]
    pol = _policy_for(user, marketplace)
    rep = audit_mod.audit(L, imgs, checker, pol)
    names = [store.save_image(user["id"], im) for im in imgs]
    aid = store.save_audit(user["id"], "audit", rep["listing"]["title"], rep["score"], rep["status"], rep, names)
    if imgs:
        try:
            store.index_image(user["id"], "seller", rep["listing"]["title"], rep["listing"].get("url_handle") or f"audit:{aid}",
                              checker.embed_images([imgs[0]])[0])
        except Exception:
            pass
    return _audit_payload(rep, aid, names)


class OptimizeIn(BaseModel):
    audit_id: int
    use_gemini: bool = True


@app.post("/api/optimize")
def api_optimize(body: OptimizeIn, user=Depends(need_seller)):
    a = store.get_audit(user["id"], body.audit_id)
    if not a or a["kind"] != "audit":
        raise HTTPException(404, "Audit not found.")
    rep, imgs = a["data"], _load_images(user, a["images"])
    pol = _policy_for(user, rep["listing"].get("marketplace") or "generic")
    attrs = rep["model"]["predicted_attributes"] if rep.get("model") else None
    sugs, gem = optimize.suggestions(rep["listing"], rep, pol, attrs, use_gemini=body.use_gemini, image=imgs[0] if imgs else None)
    improved = optimize.apply(rep["listing"], sugs)
    rep2 = audit_mod.audit(improved, imgs, checker, pol)
    return {"original": _summary(rep), "suggestions": sugs, "improved_listing": improved, "improved": _summary(rep2),
            "listing": rep["listing"], "engine": "gemini" if gem else "rules", "gemini_notes": (gem or {}).get("notes"),
            "gemini_error": optimize.LAST_GEMINI_ERROR if body.use_gemini and not gem else None}


class SimulateIn(BaseModel):
    audit_id: int
    listing: dict
    save: bool = False


@app.post("/api/simulate")
def api_simulate(body: SimulateIn, user=Depends(need_seller)):
    a = store.get_audit(user["id"], body.audit_id)
    if not a or a["kind"] != "audit":
        raise HTTPException(404, "Audit not found.")
    imgs = _load_images(user, a["images"])
    pol = _policy_for(user, body.listing.get("marketplace") or a["data"]["listing"].get("marketplace") or "generic")
    rep = audit_mod.audit(body.listing, imgs, checker, pol)
    if body.save:
        rep["previous_score"] = a["score"]
        store.update_audit(user["id"], body.audit_id, title=rep["listing"]["title"], score=rep["score"], status=rep["status"], data=rep)
    return _summary(rep) | {"listing": rep["listing"]}


class TranslateIn(BaseModel):
    listing: dict
    languages: list[str]


@app.post("/api/translate")
def api_translate(body: TranslateIn, user=Depends(need_seller)):
    L = audit_mod.normalise(body.listing)
    try:
        return optimize.translate(L, body.languages)
    except listing.ListingError as e:
        raise HTTPException(502, str(e))


def _default_name(d, i):
    """A readable name for an unnamed competitor: its brand, or the first word of its title."""
    return (d.get("brand") or (d.get("title") or "").split(" ")[0] or f"Competitor {i + 1}").strip()[:30]


class CompetitorIn(BaseModel):
    audit_id: int | None = None
    listing: dict | None = None
    competitors: list[dict]


@app.post("/api/competitors")
def api_competitors(body: CompetitorIn, user=Depends(need_seller)):
    if body.audit_id:
        a = store.get_audit(user["id"], body.audit_id)
        if not a:
            raise HTTPException(404, "Audit not found.")
        mine, imgs = a["data"]["listing"], _load_images(user, a["images"])
    elif body.listing:
        mine, imgs = body.listing, []
    else:
        raise HTTPException(422, "Choose one of your audited listings or enter your listing.")
    comps, problems = [], []
    for i, c in enumerate(body.competitors[:8]):
        name = (c.get("name") or "").strip() or None
        d = None
        if (c.get("html") or "").strip():             # sent by the seller's own browser (⭐ bookmark): never blocked
            from scrape import parse_page
            try:
                d, _, _ = parse_page(c["html"][:6_000_000], c.get("url") or "")
                d["title"] = competitor.clean_title(d.get("title") or "", name)
                d["source"] = "browser"
                if not d["title"]:
                    raise ScrapeError("that page doesn't look like a product page")
            except ScrapeError as e:
                d = None
                problems.append({"index": i, "name": name or "page", "message": f"{e}.", "text": f"{name or 'page'}: {e}"})
        elif (c.get("url") or "").strip():
            url = competitor.normalise_url(c["url"])
            try:
                d = fetch_details(url)
                d.pop("image_bytes", None)
                d["title"] = competitor.clean_title(d.get("title", ""), name)
                d["source"] = "link"
            except ScrapeError as e:
                big = re.search(r"amazon\.|flipkart\.|myntra\.|ajio\.|meesho\.", url.lower())
                tip = (" Big marketplaces block apps from reading links. Keep Competitor Analysis open, open this page in "
                       "your browser and click the ⭐ Send to ListingLens bookmark, or paste the listing text."
                       if big else " Paste the listing text instead.")
                problems.append({"index": i, "name": name or url, "message": f"Couldn't read the link: {e}.{tip}",
                                 "text": f"{name or url}: {e}"})
        elif (c.get("text") or "").strip():
            d = competitor.from_page_text(c["text"]) if competitor.looks_like_page(c["text"]) else competitor.from_text(c["text"])
            if d:
                d["source"] = "text"
        if not d:
            continue
        for k in ("price", "mrp"):                         # values typed in by the seller win
            try:
                if c.get(k) not in (None, ""):
                    d[k] = float(str(c[k]).replace(",", "").replace("₹", ""))
            except ValueError:
                pass
        if c.get("availability") in ("in_stock", "out_of_stock"):
            d["availability"] = c["availability"]
        d["found"] = {"title": bool(d.get("title")), "price": bool(d.get("price")),
                      "stock": bool(d.get("availability")), "details": bool(d.get("specs") or d.get("bullets") or d.get("description"))}
        d["name"] = name or _default_name(d, i)
        d["input_index"] = i
        comps.append(d)
    if not comps:
        raise HTTPException(422, " ".join(f"Competitor {p['index'] + 1}: {p['message']}" for p in problems)
                            or "Add at least one competitor link or pasted listing.")
    pol = _policy_for(user, mine.get("marketplace") or "generic")
    r = competitor.compare(mine, comps, pol, checker, imgs)
    for rc, d in zip(r["competitors"], comps):
        rc["input_index"] = d["input_index"]
    r["problems"] = problems
    product_key = f"audit:{body.audit_id}" if body.audit_id else "t:" + (mine.get("title") or "").lower()
    r["alerts"] = tracking.track_competitors(user["id"], product_key, r["mine"]["title"], r["mine"]["price"], r)
    store.save_audit(user["id"], "competitor", mine.get("title"), r["mine"]["score"], r["mine"]["status"], r)
    return r


@app.get("/api/competitors/dashboard")
def api_competitor_dashboard(user=Depends(need_seller)):
    return tracking.dashboard(user["id"])


@app.post("/api/retailers")
def api_retailers(audit_id: int = Form(...), retailers: str = Form(...), images: list[UploadFile] = File(default=[]),
                  user=Depends(need_seller)):
    """retailers: JSON list of {name, url?, text?, image_count?, image_index?}; images: uploaded retailer main images."""
    a = store.get_audit(user["id"], audit_id)
    if not a or a["kind"] != "audit":
        raise HTTPException(404, "Audit not found.")
    try:
        rows = json.loads(retailers)
    except json.JSONDecodeError:
        raise HTTPException(422, "Retailer details couldn't be read.")
    up = [_read_image(f) for f in images if f.filename]
    ref_imgs = _load_images(user, a["images"][:1])
    entries, problems = [], []
    for i, r in enumerate(rows[:8]):
        name = (r.get("name") or f"Retailer {i + 1}").strip()
        L, img = None, None
        if r.get("url"):
            try:
                d = fetch_details(r["url"])
                L = {k: d.get(k) for k in ("title", "description", "bullets", "price", "url")}
                if d.get("image_bytes"):
                    try:
                        img = Image.open(io.BytesIO(d["image_bytes"])).convert("RGB")
                    except Exception:
                        img = None
            except ScrapeError as e:
                problems.append(f"{name}: {e}. Paste the listing text instead.")
        if L is None and (r.get("text") or "").strip():
            L = competitor.from_text(r["text"])
        if L is None:
            continue
        idx = r.get("image_index")
        if isinstance(idx, int) and 0 <= idx < len(up):
            img = up[idx]
        entries.append({"name": name, "listing": L, "image": img, "image_count": r.get("image_count"), "url": r.get("url")})
    if not entries:
        raise HTTPException(422, " ".join(problems) or "Add at least one retailer link or pasted listing.")
    pol = _policy_for(user, a["data"]["listing"].get("marketplace") or "generic")
    out = retailers_mod.compare(a["data"]["listing"], ref_imgs[0] if ref_imgs else None, entries, checker, pol)
    for row in out["retailers"]:
        prev = store.snapshot(user["id"], "retailer", f"audit:{audit_id}", f"{audit_id}:{row['name'].lower()}", row["name"],
                              {"overall": row["overall"], "fields": row["fields"]})
        row["delta"] = None if prev is None else round(row["overall"] - prev["overall"], 1)
        row["field_delta"] = None if prev is None else {k: (None if v is None or prev["fields"].get(k) is None else v - prev["fields"][k])
                                                        for k, v in row["fields"].items()}
    out["problems"] = problems
    store.save_audit(user["id"], "retailer", out["reference"]["title"], round(out["average"] or 0), None, out)
    return out


@app.post("/api/duplicates")
def api_duplicates(user=Depends(need_seller)):
    rows = store.list_audits(user["id"], kind="audit", limit=500)
    items = []
    for r in rows:
        a = store.get_audit(user["id"], r["id"])
        L = a["data"]["listing"]
        imgs = _load_images(user, a["images"][:1])
        items.append({"id": r["id"], "title": L["title"], "brand": L.get("brand"), "specs": L.get("specs"),
                      "image": imgs[0] if imgs else None})
    pairs = duplicates.find(items, checker) if len(items) > 1 else []
    return {"listings": len(items), "pairs": pairs}


@app.post("/api/image-intel")
def api_image_intel(images: list[UploadFile] = File(...), title: str = Form(""), marketplace: str = Form("generic"),
                    user=Depends(need_seller)):
    pol = _policy_for(user, marketplace)
    mi = pol.get("main_image", {})
    out, imgs_seen = [], []
    for i, f in enumerate(images[:8]):
        if not f.filename:
            continue
        im = _read_image(f)
        imgs_seen.append(im)
        qa = image_qa.analyse(im, min_side=mi.get("min_side", 1000), want_white=(i == 0 and mi.get("white_background", True)))
        entry = {"name": f.filename, "role": "main" if i == 0 else f"image {i + 1}", "qa": qa, "score": image_qa.image_score(qa),
                 "attributes": checker.attributes(im)}
        if title.strip():
            r = checker.check(im, title.strip(), explain=True)
            entry["match"] = {k: r.get(k) for k in ("status", "verdict", "match_score", "conflicts", "suggested_title", "reason",
                                                    "warnings", "type_sure")}
            entry["heatmap"] = r["explanation"]["heatmap_png_base64"]
        out.append(entry)
    if not out:
        raise HTTPException(422, "Add at least one image.")
    gal = gallery.score(imgs_seen, [e["qa"] for e in out], checker)
    for e, t in zip(out, gal["types"]):
        e["shot_type"] = t
    store.save_audit(user["id"], "image", title or out[0]["name"], gal["score"], None,
                     {"images": [{k: v for k, v in e.items() if k != "heatmap"} for e in out], "gallery": gal})
    return {"images": out, "gallery": gal}


class RescoreIn(BaseModel):
    quality: float
    kinds: list[str]
    near_duplicates: list = []


@app.post("/api/gallery/rescore")
def api_gallery_rescore(body: RescoreIn, user=Depends(need_seller)):
    bad = [k for k in body.kinds if k not in gallery.TYPE_LABEL]
    if bad:
        raise HTTPException(422, f"Unknown shot type: {bad[0]}")
    return gallery.rescore(body.quality, body.kinds, body.near_duplicates, len(body.kinds))


# ------------------------------------------------------------------ image studio (picture generation)
def _product_from(image: UploadFile, with_notes=False):
    try:
        prod, info = enh.cut_out_ex(_read_image(image))
        prod = enh.touch_up(prod)
        return (prod, info["notes"]) if with_notes else prod
    except enh.EnhanceError as e:
        raise HTTPException(422, str(e))


def _studio_result(user, img, kind, label, extra=None):
    name = store.save_image(user["id"], img)
    store.save_audit(user["id"], "studio", label, None, None, {"kind": kind, **(extra or {})}, [name])
    return {"image": enh.to_b64(img), "name": name, "kind": kind, **(extra or {})}


@app.post("/api/studio/styled")
def api_studio_styled(image: UploadFile = File(...), style: str = Form("gradient"), colour: str = Form("sky"),
                      user=Depends(need_seller)):
    try:
        out = studio.styled(_product_from(image), style, colour)
    except studio.StudioError as e:
        raise HTTPException(422, str(e))
    return _studio_result(user, out, "styled", f"Styled photo ({style}, {colour})", {"ai_generated": False})


@app.post("/api/studio/infographic")
def api_studio_infographic(image: UploadFile = File(...), title: str = Form(""), features: str = Form("[]"),
                           user=Depends(need_seller)):
    try:
        feats = json.loads(features)
        out = studio.infographic(_product_from(image), title, feats if isinstance(feats, list) else [])
    except json.JSONDecodeError:
        raise HTTPException(422, "Features couldn't be read.")
    except studio.StudioError as e:
        raise HTTPException(422, str(e))
    return _studio_result(user, out, "infographic", f"Infographic: {title[:60]}", {"ai_generated": False})


STYLE_LABEL = {"gradient": "Gradient", "podium": "Podium", "reflection": "Reflection", "colour": "Solid colour"}


@app.post("/api/studio/styled-all")
def api_studio_styled_all(image: UploadFile = File(...), colour: str = Form("sky"), user=Depends(need_seller)):
    """All four backdrops from one cut-out (the slow part runs once)."""
    prod, notes = _product_from(image, with_notes=True)
    out = []
    for st in ("gradient", "podium", "reflection", "colour"):
        lab = f"{STYLE_LABEL[st]} · {colour.capitalize()}"
        out.append(_studio_result(user, studio.styled(prod, st, colour), "styled", lab, {"ai_generated": False, "label": lab}))
    return {"images": out, "notes": notes}


@app.post("/api/studio/scene")
def api_studio_scene(image: UploadFile = File(...), scene: str = Form("wood"), user=Depends(need_seller)):
    """Free scene backgrounds: the real product on a wooden table, marble, linen, concrete, sunlit wall or festive lights."""
    prod, notes = _product_from(image, with_notes=True)
    scenes = list(studio.SCENE_BACKGROUNDS) if scene == "all" else [scene]
    out = []
    for sc in scenes:
        try:
            img = studio.scene(prod, sc)
        except studio.StudioError as e:
            raise HTTPException(422, str(e))
        lab = f"Scene · {studio.SCENE_BACKGROUNDS[sc]}"
        out.append(_studio_result(user, img, "scene", lab, {"ai_generated": False, "label": lab}))
    return {"images": out, "notes": notes}


@app.get("/api/studio/zip")
def api_studio_zip(names: str, user=Depends(need_seller)):
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, n in enumerate([x for x in names.split(",") if x][:40]):
            p = store.image_path(user["id"], n)
            if p:
                z.write(p, f"listing-image-{i + 1}{Path(p).suffix}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="listing-images.zip"'})


@app.post("/api/studio/ai-scene")
def api_studio_ai_scene(image: UploadFile = File(...), scene: str = Form("table"), custom: str = Form(""),
                        user=Depends(need_seller)):
    photo = _read_image(image)
    try:
        out, model, check = studio.ai_scene(photo, scene, custom, checker)
    except studio.StudioError as e:
        raise HTTPException(502, str(e))
    return _studio_result(user, out, "ai_scene", f"AI scene ({scene})", {"ai_generated": True, "model": model, "verification": check})


@app.get("/api/ai-status")
def api_ai_status(refresh: bool = False, user=Depends(need_user)):
    st = listing.STATUS
    if refresh or st.get("checked") is None or time.time() - (st.get("checked") or 0) > 600:
        st = listing.check_status()
    label = {"connected": "Gemini connected", "busy": "Gemini busy right now", "no_key": "No Gemini key (offline mode)",
             "bad_key": "Gemini key rejected", "offline": "Gemini unreachable"}.get(st.get("text"), "Checking Gemini…")
    img = {"available": "AI scenes available", "needs_billing": "AI scenes need billing on the key",
           "no_key": "AI scenes need a Gemini key", "unknown": "AI scenes: not tried yet",
           "unavailable": "AI scenes not available for this key"}.get(st.get("image"), "")
    return {"text": st.get("text"), "image": st.get("image"), "label": label, "image_label": img}


class AskIn(BaseModel):
    question: str = ""
    page: str = "audit"
    context: dict = {}
    lang: str = "auto"
    history: list = []


@app.post("/api/assistant")
def api_assistant(body: AskIn, user=Depends(need_user)):
    return assistant.answer(body.question, body.page, body.context, body.lang, body.history)


@app.get("/api/assistant/quick")
def api_assistant_quick(page: str = "audit"):
    return {"questions": assistant.QUICK.get(page, assistant.QUICK["audit"])}


def _num(v):
    try:
        return float(str(v).replace(",", "").replace("₹", "").strip()) if str(v or "").strip() else None
    except ValueError:
        return None


def _media_uploads(files):
    """Review photos/videos the shopper added: [{kind, raw, name}], with size and count limits."""
    out = []
    for f in [f for f in files or [] if f and f.filename][:review_media.MAX_PHOTOS + review_media.MAX_VIDEOS]:
        raw = f.file.read()
        video = review_media.is_video(f.filename, f.content_type)
        if len(raw) > (review_media.MAX_VIDEO_BYTES if video else MAX_BYTES):
            raise HTTPException(413, f"“{f.filename}” is too big. Photos must be under 12 MB and videos under 150 MB.")
        out.append({"kind": "video" if video else "photo", "raw": raw, "name": f.filename})
    return out


def _shop_summary(rep):
    summary = {k: rep[k] for k in ("listing", "trust", "price", "questions")}
    summary["reviews"] = {k: rep["reviews"].get(k) for k in ("verdict", "verdict_id", "avg_rating", "count", "positive", "negative")}
    summary["photo"] = {k: (rep.get("photo") or {}).get(k) for k in ("status", "verdict", "match_score")}
    summary["ai_photo"] = {k: (rep.get("ai_photo") or {}).get(k) for k in ("verdict", "verdict_id")}
    summary["media"] = {k: (rep.get("media") or {}).get(k) for k in ("verdict", "verdict_id", "counts", "photos", "videos")}
    return summary


@app.post("/api/shop/analyse")
def api_shop_analyse(url: str = Form(""), title: str = Form(""), description: str = Form(""), price: str = Form(""),
                     mrp: str = Form(""), reviews: str = Form(""), listing_image: UploadFile = File(None),
                     received_image: UploadFile = File(None), review_media_files: list[UploadFile] = File(None),
                     page_file: UploadFile = File(None), user=Depends(need_user)):
    """page_file: the product page the ⭐ bookmark sent earlier, re-sent when the shopper adds review photos/videos."""
    media = _media_uploads(review_media_files)
    page_html = page_file.file.read(6_000_000).decode("utf-8", "ignore") if page_file and page_file.filename else None
    if not (url.strip() or title.strip() or reviews.strip() or media or page_html or (listing_image and listing_image.filename)):
        raise HTTPException(422, "Paste a product link, or enter the title and add the listing photo or some reviews.")
    raw_l = listing_image.file.read() if listing_image and listing_image.filename else None
    raw_r = received_image.file.read() if received_image and received_image.filename else None
    for raw in (raw_l, raw_r):
        if raw and len(raw) > MAX_BYTES:
            raise HTTPException(413, "Images must be under 12 MB.")
    t = time.perf_counter()
    rep = shopper.analyse(checker, user["id"], url=url.strip() or None, title=title.strip() or None,
                          description=description.strip() or None, price=_num(price), mrp=_num(mrp),
                          reviews_text=reviews, listing_raw=raw_l, received_raw=raw_r, page_html=page_html, media=media)
    rep["latency_ms"] = round((time.perf_counter() - t) * 1000)
    if not rep["listing"]["title"] and not rep["reviews"].get("available") and not (rep.get("media") or {}).get("available"):
        raise HTTPException(422, " ".join(rep["notes"]) or "Nothing to check yet: add the product title, a photo or reviews.")
    rep["id"] = store.save_audit(user["id"], "shop", rep["listing"]["title"] or "Reviews check", rep["trust"]["score"],
                                 rep["trust"]["label"], _shop_summary(rep))
    return rep


class PageIn(BaseModel):
    url: str = ""
    html: str = ""
    reviews: str = ""


@app.post("/api/shop/analyse-page")
def api_shop_analyse_page(body: PageIn, user=Depends(need_user)):
    """The 'Check with ListingLens' bookmark: the shopper's own browser sends the product page it's showing."""
    if len(body.html) < 500:
        raise HTTPException(422, "The page didn't come through. Open the product page, wait for it to load, and click the bookmark again.")
    t = time.perf_counter()
    rep = shopper.analyse(checker, user["id"], url=body.url or None, reviews_text=body.reviews, page_html=body.html[:6_000_000])
    rep["latency_ms"] = round((time.perf_counter() - t) * 1000)
    if not rep["listing"]["title"]:
        raise HTTPException(422, " ".join(rep["notes"]) or "That page doesn't look like a product page.")
    rep["id"] = store.save_audit(user["id"], "shop", rep["listing"]["title"], rep["trust"]["score"], rep["trust"]["label"],
                                 _shop_summary(rep))
    return rep


@app.get("/api/shop/saved")
def api_shop_saved(user=Depends(need_user)):
    return [{"id": a["id"], "title": a["title"], "score": a["score"], "status": a["status"], "created": a["created"]}
            for a in store.list_audits(user["id"], "shop", 50)]


@app.get("/api/shop/compare")
def api_shop_compare(ids: str, user=Depends(need_user)):
    out = []
    for i in [x for x in ids.split(",") if x.strip().isdigit()][:3]:
        a = store.get_audit(user["id"], int(i))
        if a and a["kind"] == "shop":
            out.append({"id": a["id"], "created": a["created"], **a["data"]})
    if len(out) < 2:
        raise HTTPException(422, "Choose two or three saved checks to compare.")
    best = max(out, key=lambda x: x["trust"]["score"])
    return {"items": out, "best_id": best["id"],
            "summary": f"“{(best['listing']['title'] or 'Listing')[:60]}” looks the most trustworthy (trust {best['trust']['score']}/100)."}


class AddImagesIn(BaseModel):
    names: list[str]


@app.post("/api/audit/{audit_id}/add-images")
def api_audit_add_images(audit_id: int, body: AddImagesIn, user=Depends(need_seller)):
    """Add studio images to an audited listing's gallery and re-audit it."""
    a = store.get_audit(user["id"], audit_id)
    if not a or a["kind"] != "audit":
        raise HTTPException(404, "Audit not found.")
    names = a["images"] + [n for n in body.names if store.image_path(user["id"], n) and n not in a["images"]]
    imgs = _load_images(user, names[:8])
    rep = audit_mod.audit(a["data"]["listing"], imgs, checker, _policy_for(user, a["data"]["listing"].get("marketplace") or "generic"))
    rep["previous_score"] = a["score"]
    store.update_audit(user["id"], audit_id, score=rep["score"], status=rep["status"], data=rep)
    with store._lock:
        store.db().execute("UPDATE audits SET images=? WHERE id=? AND user_id=?", (json.dumps(names[:8]), audit_id, user["id"]))
        store.db().commit()
    return _audit_payload(rep, audit_id, names[:8])


@app.post("/api/bulk")
def api_bulk(file: UploadFile = File(...), check_images: bool = Form(False), marketplace: str = Form("generic"),
             user=Depends(need_seller)):
    data = file.file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "The file is larger than 20 MB.")
    try:
        rows, mapping, spec_cols = bulk.read_table(data, file.filename or "upload.csv")
    except bulk.BulkError as e:
        raise HTTPException(422, str(e))
    jid = bulk.start(rows, checker, _policy_for(user, marketplace), check_images, user["id"])
    return {"job": jid, "rows": len(rows), "columns": mapping, "spec_columns": spec_cols}


@app.get("/api/bulk/{job_id}")
def api_bulk_status(job_id: str, user=Depends(need_seller)):
    j = bulk.get(job_id, user["id"])
    if not j:
        raise HTTPException(404, "Job not found.")
    if j["state"] == "done" and not j.get("saved"):
        j["saved"] = True
        res = j["results"]
        store.save_audit(user["id"], "bulk", f"Bulk audit of {res['count']} listings", round(res["average_score"]), None,
                         {"summary": {k: res[k] for k in ("count", "average_score", "by_status", "common_issues")},
                          "job": job_id})
    return {k: j[k] for k in ("id", "state", "done", "total", "stage", "error", "results")}


@app.get("/api/bulk/{job_id}/report.xlsx")
def api_bulk_report(job_id: str, user=Depends(need_seller)):
    j = bulk.get(job_id, user["id"])
    if not j or j["state"] != "done":
        raise HTTPException(404, "Report not ready.")
    return Response(bulk.report_xlsx(j["results"]),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": 'attachment; filename="listing-audit-report.xlsx"'})


@app.get("/api/bulk-template.csv")
def bulk_template():
    rows = ("sku,title,description,bullets,brand,category,price,mrp,colour,size,material,gender,image_url\n"
            "SKU-1,Puma Men Black Running Shoes,\"Lightweight running shoes with a breathable mesh upper.\","
            "\"Mesh upper; Lace-up closure; Cushioned sole\",Puma,Sports Shoes,2499,4999,Black,UK 6-11,Mesh,Men,\n")
    return Response(rows, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="bulk-template.csv"'})


# ------------------------------------------------------------------ dashboard data
@app.get("/api/overview")
def api_overview(user=Depends(need_seller)):
    return store.overview(user["id"])


@app.get("/api/history")
def api_history(kind: str | None = None, user=Depends(need_user)):
    return {"items": store.list_audits(user["id"], kind)}


@app.get("/api/history/{audit_id}")
def api_history_item(audit_id: int, user=Depends(need_user)):
    a = store.get_audit(user["id"], audit_id)
    if not a:
        raise HTTPException(404, "Not found.")
    if a["kind"] == "audit":
        a["data"] = _audit_payload(a["data"], a["id"], a["images"])
    return a


@app.delete("/api/history/{audit_id}")
def api_history_delete(audit_id: int, user=Depends(need_user)):
    if not store.delete_audit(user["id"], audit_id):
        raise HTTPException(404, "Not found.")
    return {"ok": True}


@app.get("/api/image/{name}")
def api_image(name: str, user=Depends(need_user)):
    p = store.image_path(user["id"], name)
    if not p:
        raise HTTPException(404, "Not found.")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/policy/{marketplace}")
def api_policy_get(marketplace: str, user=Depends(need_seller)):
    if marketplace not in POLICIES:
        raise HTTPException(404, "Unknown marketplace.")
    custom = store.get_policy(user["id"], marketplace)
    return {"marketplace": marketplace, "custom": bool(custom), "policy": custom or default_policy(marketplace)}


@app.put("/api/policy/{marketplace}")
def api_policy_put(marketplace: str, body: dict, user=Depends(need_seller)):
    if marketplace not in POLICIES:
        raise HTTPException(404, "Unknown marketplace.")
    errs = policy_mod.validate_policy(body)
    if errs:
        raise HTTPException(422, " ".join(errs))
    store.set_policy(user["id"], marketplace, body)
    return {"ok": True}


@app.delete("/api/policy/{marketplace}")
def api_policy_reset(marketplace: str, user=Depends(need_seller)):
    store.reset_policy(user["id"], marketplace)
    return {"ok": True, "policy": default_policy(marketplace)}
