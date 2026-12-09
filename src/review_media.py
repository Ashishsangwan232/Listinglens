"""Review photos and videos: what customers show, not only what they write.

For every photo a customer posted (picked up from the product page, or added by the shopper) we ask:
  shows      what is in it: the product, the delivery box, a receipt/label, or a screenshot   (CLIP zero-shot)
  match      is it the same product as the listing?
               * CLIP image similarity with the listing photo
               * our CNN+NLP model's type / colour reading of the customer's photo vs the title
               * an exact copy of the listing photo means the "customer photo" is the seller's own catalogue image
  damage     torn, broken, stained, peeling, worn out, bad stitching, crushed box             (CLIP zero-shot)
  ai         is the photo AI-generated?                                                       (ai_image.analyse)
  heatmaps   where the damage / the likeness to the listing is: occlusion sensitivity (hide each part, see the score drop)
  stars      a 4-5 star review whose own photo shows damage or a different product is a contradiction

Videos are a series of photos plus sound:
  frames     up to 8 frames spread over the video, each checked like a photo, then combined
  speech     Whisper (faster-whisper) turns the first minute of speech into English text, in any language
             (Hindi, Hinglish, English ...). The text joins the written reviews and goes through the sentiment model.

Models download once on first use: CLIP ViT-B/32 (~600 MB), Whisper "small" (~480 MB). If either can't load,
the rest still runs and the report says which check was skipped.
"""
import base64
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

CLIP_NAME = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
WHISPER_NAME = os.getenv("WHISPER_MODEL", "small")
MAX_PHOTOS, MAX_VIDEOS, FRAMES_PER_VIDEO, MAX_SPEECH_S = 8, 3, 8, 60
MAX_PHOTO_BYTES, MAX_VIDEO_BYTES = 12 * 1024 * 1024, 150 * 1024 * 1024
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp")

DAMAGE_LIKELY, DAMAGE_MAYBE = 0.65, 0.45      # CLIP zero-shot probability of the "damaged" prompts
SAME_SIM, DIFFERENT_SIM = 0.80, 0.60           # CLIP image-image cosine with the listing photo
CONFLICT_CONF = 0.75                           # our model must be this sure before a customer photo "disagrees"

# ---------------------------------------------------------------- models (lazy, shared)
_lock = threading.Lock()
_clip, _clip_fail = None, 0.0
_whisper, _whisper_fail, _whisper_err = None, 0.0, None


def clip_model():
    """(model, processor) or None. A failed load is retried after 10 minutes (e.g. the first run was offline)."""
    global _clip, _clip_fail
    with _lock:
        if _clip is None and time.time() - _clip_fail > 600:
            try:
                from transformers import CLIPModel, CLIPProcessor
                m = CLIPModel.from_pretrained(CLIP_NAME).eval()
                _clip = (m, CLIPProcessor.from_pretrained(CLIP_NAME))
            except Exception as e:
                _clip_fail = time.time()
                print(f"[review-media] CLIP not available: {e.__class__.__name__}: {str(e)[:120]}")
    return _clip


def whisper_model():
    global _whisper, _whisper_fail, _whisper_err
    with _lock:
        if _whisper is None and time.time() - _whisper_fail > 600:
            try:
                from faster_whisper import WhisperModel
                _whisper = WhisperModel(WHISPER_NAME, device="cpu", compute_type="int8")
                _whisper_err = None
            except ImportError:
                _whisper_fail, _whisper_err = time.time(), "isn't installed (pip install faster-whisper)"
            except Exception as e:
                _whisper_fail, _whisper_err = time.time(), (f"couldn't be loaded ({e.__class__.__name__}). It downloads once "
                                                             "(about 480 MB) and needs internet the first time")
                print(f"[review-media] Whisper not available: {e.__class__.__name__}: {str(e)[:120]}")
    return _whisper


def warm_up():
    """Load CLIP in the background at startup so the first review-photo check isn't slow."""
    t = time.perf_counter()
    if clip_model():
        print(f"[warm-up] CLIP ready in {time.perf_counter() - t:.1f} s")


_txt_cache = {}


def _clip_images(images):
    import torch
    m, p = _clip
    with torch.no_grad():
        px = p.image_processor(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"]
        e = m.visual_projection(m.vision_model(pixel_values=px).pooler_output)
        return torch.nn.functional.normalize(e.float(), dim=-1)


def _clip_texts(texts):
    import torch
    key = tuple(texts)
    if key not in _txt_cache:     # prompts are fixed per product type, so each set is encoded once
        m, p = _clip
        with torch.no_grad():
            enc = p.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
            e = m.text_projection(m.text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).pooler_output)
            _txt_cache[key] = torch.nn.functional.normalize(e.float(), dim=-1)
    return _txt_cache[key]


def _zero_shot(img_emb, prompts):
    """Softmax over prompts for each image, CLIP style (cosine x learned temperature)."""
    import torch
    scale = _clip[0].logit_scale.exp().item()
    return torch.softmax(scale * img_emb @ _clip_texts(prompts).T, dim=-1).numpy()


def _classes(img_emb, classes):
    """Prompt ensembling (as in the CLIP paper): each class is the average of its prompts' embeddings, so a class
    with more prompts doesn't win just by having more of them. Returns n_images x n_classes probabilities."""
    import torch
    scale = _clip[0].logit_scale.exp().item()
    cls = torch.nn.functional.normalize(torch.stack([_clip_texts(tuple(ps)).mean(0) for ps in classes]), dim=-1)
    return torch.softmax(scale * img_emb @ cls.T, dim=-1).numpy()


# ---------------------------------------------------------------- prompts
FOOTWEAR = ("shoe", "sandal", "slipper", "boot", "heel", "flip flop", "sneaker", "loafer", "floater", "chappal")


def product_noun(listing_attrs=None, title=""):
    lab = ((listing_attrs or {}).get("articleType") or {}).get("label")
    if lab:
        return lab.lower()
    t = (title or "").lower()
    for w in ("sandals", "slippers", "flip flops", "boots", "heels", "sneakers", "shoes", "kurta", "kurti", "saree", "shirt",
              "t-shirt", "jeans", "trousers", "dress", "top", "watch", "bag", "handbag", "wallet", "belt", "sunglasses", "cap"):
        if w in t:
            return w
    return "the product"


def prompts_for(noun):
    shows = {"product": f"a photo of {noun}",
             "box": "a photo of a cardboard delivery box or parcel",
             "paper": "a photo of a receipt, invoice, bill or printed label",
             "screen": "a screenshot of a phone or computer screen"}
    good = [f"a photo of {noun} in perfect, brand new condition", f"a photo of clean, undamaged {noun}"]
    bad = [("torn", f"a photo of torn or ripped {noun}"),
           ("broken", f"a photo of broken {noun} with a part coming off"),
           ("stained", f"a photo of {noun} with stains or dirt marks"),
           ("peeling", f"a photo of {noun} with peeling, cracked or flaking material"),
           ("worn out", f"a photo of worn out, old, used {noun}"),
           ("bad stitching", f"a photo of {noun} with loose threads or bad stitching")]
    if any(f in noun for f in FOOTWEAR):
        bad.append(("sole coming off", f"a photo of {noun} with the sole coming off"))
    box_good = ["a photo of an intact, sealed delivery box"]
    box_bad = [("crushed box", "a photo of a crushed or torn delivery box"), ("wet parcel", "a photo of a wet, damaged parcel"),
               ("opened before", "a photo of a parcel that was already opened and taped again")]
    return shows, (good, bad), (box_good, box_bad)


DAMAGE_WORDS = {"torn": "looks torn", "broken": "looks broken", "stained": "has stains or dirt", "peeling": "material looks peeled or cracked",
                "worn out": "looks worn out or used", "bad stitching": "stitching looks loose", "sole coming off": "the sole looks like it's coming off",
                "crushed box": "the box looks crushed", "wet parcel": "the parcel looks wet or damaged", "opened before": "the parcel may have been opened before"}


# ---------------------------------------------------------------- helpers
def _thumb(img, side=320):
    t = ImageOps.exif_transpose(img).convert("RGB"); t.thumbnail((side, side))
    b = io.BytesIO(); t.save(b, "JPEG", quality=82)
    return base64.b64encode(b.getvalue()).decode()


def dhash(img, size=8):
    g = ImageOps.exif_transpose(img).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def _product_only(img):
    """The product on white, without the customer's room around it, so our model reads type and colour fairly."""
    try:
        import enhance
        from rembg import remove
        im = ImageOps.exif_transpose(img).convert("RGB"); im.thumbnail((640, 640))
        rgba = remove(im, session=enhance._get_session(enhance.FAST_MODEL))
        a = np.asarray(rgba.split()[-1]) > 40
        if a.mean() < 0.02:
            return im
        ys, xs = np.where(a)
        crop = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        side = int(max(crop.size) * 1.15)
        bg = Image.new("RGB", (side, side), "white"); bg.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2), crop)
        return bg
    except Exception:
        return img.convert("RGB")


def is_video(name="", content_type=""):
    return (content_type or "").startswith("video/") or (name or "").lower().endswith(VIDEO_EXT)


def review_image_urls(reviews, limit=MAX_PHOTOS):
    out = []
    for i, r in enumerate(reviews):
        for u in r.get("images") or []:
            if len(out) < limit and u not in [x[0] for x in out]:
                out.append((u, i))
    return out


def download(urls, timeout=8):
    """[(url, review_index)] -> [(bytes or None, url, review_index)], in parallel."""
    from scrape import download_image

    def get(item):
        u, i = item
        raw, _ = download_image([u], timeout)
        return (raw if raw and len(raw) < MAX_PHOTO_BYTES else None), u, i
    with ThreadPoolExecutor(max_workers=6) as ex:
        return list(ex.map(get, urls))


# ---------------------------------------------------------------- heatmaps
def occlusion_heatmap(img, score_fn, grid=6, win=2, side=320):
    """Where in the photo the score comes from: hide one part at a time (25 overlapping windows, each 1/3 of the
    photo) and measure how much the score drops. Red = hiding this part lowered the score most, i.e. the evidence
    is there. Works for any score, so the same method explains "damage" and "looks like the listing".
    Returns a JPEG (base64) of the photo with the heatmap on top, the same size as the tile's thumbnail."""
    im = ImageOps.exif_transpose(img).convert("RGB"); im.thumbnail((side, side))
    W, H = im.size
    fill = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
    boxes, shots = [], []
    for gy in range(grid - win + 1):
        for gx in range(grid - win + 1):
            b = (gx * W // grid, gy * H // grid, (gx + win) * W // grid, (gy + win) * H // grid)
            o = im.copy(); o.paste(fill, b)
            boxes.append((gx, gy)); shots.append(o)
    base = float(score_fn([im])[0])
    drops = base - np.asarray(score_fn(shots), dtype=float)
    heat, cnt = np.zeros((grid, grid)), np.zeros((grid, grid))
    for (gx, gy), d in zip(boxes, drops):
        heat[gy:gy + win, gx:gx + win] += d; cnt[gy:gy + win, gx:gx + win] += 1
    heat = np.clip(heat / np.maximum(cnt, 1), 0, None)
    if heat.max() <= 1e-6:
        return None
    heat = heat / heat.max()
    cam = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize((W, H), Image.BICUBIC), dtype=float) / 255.0
    from predict import _overlay
    out = _overlay(im, np.clip(cam, 0, 1), alpha=0.45)
    b = io.BytesIO(); out.save(b, "JPEG", quality=82)
    return base64.b64encode(b.getvalue()).decode()


def _damage_score_fn(ctx, shows):
    _, (good, bad), (box_good, box_bad) = ctx["prompts"]
    g, d = (box_good, [x[1] for x in box_bad]) if shows == "box" else (good, [x[1] for x in bad])
    return lambda ims: _classes(_clip_images(ims), [g, d])[:, 1]


def _match_score_fn(ctx):
    return lambda ims: (_clip_images(ims) @ ctx["listing_emb"].T).squeeze(1).numpy()


def _heatmaps(img, r, ctx, stock=False):
    """Damage heatmap when damage is likely or possible; "what matches the listing" heatmap for product photos."""
    out = {}
    if not _clip or stock or r.get("shows") not in ("product", "box"):
        return out
    try:
        if (r.get("damage_p") or 0) >= DAMAGE_MAYBE:
            out["damage"] = occlusion_heatmap(img, _damage_score_fn(ctx, r["shows"]))
        if r.get("shows") == "product" and ctx.get("listing_emb") is not None:
            out["match"] = occlusion_heatmap(img, _match_score_fn(ctx))
    except Exception as e:
        print(f"[review-media] heatmap skipped: {e.__class__.__name__}")
    return {k: v for k, v in out.items() if v}


# ---------------------------------------------------------------- one picture
def _judge(imgs, ctx):
    """Core checks for a batch of PIL images (photos or video frames). Returns one dict per image."""
    shows_p, (good, bad), (box_good, box_bad) = ctx["prompts"]
    res = [{} for _ in imgs]
    if _clip:
        emb = _clip_images(imgs)
        keys = list(shows_p)
        P = _zero_shot(emb, [shows_p[k] for k in keys])
        cond = _classes(emb, [good, [b[1] for b in bad]])[:, 1]                  # P(damaged) for the product
        boxc = _classes(emb, [box_good, [b[1] for b in box_bad]])[:, 1]          # P(damaged) for a parcel
        kind = _zero_shot(emb, [b[1] for b in bad])                              # which kind of damage, if any
        kind_box = _zero_shot(emb, [b[1] for b in box_bad])
        sims = (emb @ ctx["listing_emb"].T).squeeze(1).numpy() if ctx.get("listing_emb") is not None else [None] * len(imgs)
        for j, r in enumerate(res):
            shows = keys[int(P[j].argmax())]
            r["shows"], r["shows_p"] = shows, round(float(P[j].max()), 3)
            r["product_p"] = round(float(P[j][keys.index("product")]), 3)
            if shows == "box":
                dp, top = float(boxc[j]), box_bad[int(kind_box[j].argmax())][0]
            elif shows == "product":
                dp, top = float(cond[j]), bad[int(kind[j].argmax())][0]
            else:
                dp, top = None, None
            r["damage_p"] = None if dp is None else round(dp, 3)
            r["damage_kind"] = DAMAGE_WORDS.get(top) if dp is not None and dp >= DAMAGE_MAYBE else None
            r["similarity"] = None if sims[j] is None else round(float(sims[j]), 3)
    else:
        for r in res:
            r.update(shows="product", shows_p=None, product_p=None, damage_p=None, damage_kind=None, similarity=None)
    return res


def _attr_conflicts(img, ctx):
    ck, title = ctx.get("checker"), ctx.get("title")
    if not ck or not title:
        return [], None
    try:
        attrs = ck.attributes(_product_only(img))
        cf = [c for c in ck.conflicts(title, attrs, ctx.get("brand")) if c["field"] in ("articleType", "baseColour")
              and c["confidence"] >= CONFLICT_CONF]
        return cf, attrs
    except Exception:
        return [], None


def _match_verdict(r, conflicts, stock):
    sim = r.get("similarity")
    if stock:
        return "stock", "Same as the seller's photo", ("This “customer photo” is the listing's own catalogue photo, "
                                                      "not a photo of a delivered item. Reviews with seller photos are a warning sign.")
    if r.get("shows") != "product":
        return "na", {"box": "Shows the parcel", "paper": "Shows a receipt or label", "screen": "A screenshot"}.get(r.get("shows"), "—"), None
    t = [c for c in conflicts if c["field"] == "articleType"]
    c = [c for c in conflicts if c["field"] == "baseColour"]
    if t and (sim is None or sim < 0.85):
        return "different", "Different product", f"Looks like {t[0]['photo_shows'].lower()}, not what the listing sells ({t[0]['confidence']:.0%} sure)."
    if c and (sim is None or sim < 0.9):
        return "colour", "Different colour", f"Looks {c[0]['photo_shows'].lower()}, the listing says {c[0]['title_says']} ({c[0]['confidence']:.0%} sure). Indoor light can change colours."
    if sim is not None and sim >= SAME_SIM:
        return "same", "Same product", f"Looks like the listing photo ({sim:.0%} similar)."
    if sim is not None and sim < DIFFERENT_SIM:
        return "unlike", "Doesn't look like the listing", f"Only {sim:.0%} similar to the listing photo. It may be a different item or an unusual angle."
    return "unsure", "Can't tell", (f"{sim:.0%} similar to the listing photo: not enough to say." if sim is not None else
                                   "No listing photo to compare with.")


def _damage_verdict(dp):
    if dp is None:
        return "na"
    return "likely" if dp >= DAMAGE_LIKELY else "maybe" if dp >= DAMAGE_MAYBE else "none"


def check_photo(raw, ctx, source="upload", review=None, name=""):
    import ai_image
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    r = _judge([img], ctx)[0]
    stock = bool(ctx.get("listing_hash") is not None and int((dhash(img) != ctx["listing_hash"]).sum()) <= 6)
    conflicts, attrs = _attr_conflicts(img, ctx) if r.get("shows") == "product" and not stock else ([], None)
    mid, mlabel, mdetail = _match_verdict(r, conflicts, stock)
    try:
        ai = ai_image.analyse(raw, img)
        ai = {"verdict": ai["verdict"], "verdict_id": ai["verdict_id"], "probability_ai": ai["probability_ai"]}
    except Exception:
        ai = None
    dmg = {"verdict_id": _damage_verdict(r.get("damage_p")), "probability": r.get("damage_p"), "kind": r.get("damage_kind")}
    if stock:                       # the seller's catalogue photo says nothing about the delivered item's condition
        dmg = {"verdict_id": "na", "probability": None, "kind": None}
    return {"kind": "photo", "name": name, "source": source, "review": review, "thumb": _thumb(img),
            "shows": r.get("shows"), "similarity": r.get("similarity"),
            "match": {"verdict_id": mid, "label": mlabel, "detail": mdetail},
            "damage": dmg, "ai": ai, "conflicts": conflicts, "heat": _heatmaps(img, r, ctx, stock),
            "model_sees": " · ".join((attrs[k].get("label") or attrs[k]["value"]) for k in ("articleType", "baseColour")) if attrs else None}


# ---------------------------------------------------------------- one video
def video_frames(raw, n=FRAMES_PER_VIDEO):
    """(frames as PIL images with their times, duration in s). Spread over the video, skipping the first/last 5%."""
    import av
    with av.open(io.BytesIO(raw)) as c:
        vs = next((s for s in c.streams if s.type == "video"), None)
        if vs is None:
            return [], 0.0
        dur = float(vs.duration * vs.time_base) if vs.duration else (c.duration / 1e6 if c.duration else 0.0)
        frames = []
        if dur > 0:
            for t in np.linspace(dur * 0.05, dur * 0.95, n):
                try:
                    c.seek(int(t / vs.time_base), stream=vs, any_frame=False, backward=True)
                    for f in c.decode(vs):
                        ft = float(f.pts * vs.time_base) if f.pts is not None else t
                        if ft >= t - 0.25:
                            frames.append((f.to_image(), round(ft, 1)))
                            break
                except Exception:
                    break
        if len(frames) < max(2, n // 2):          # seeking unsupported: decode in order and pick evenly
            c.seek(0)
            allf = [(f.to_image(), round(float(f.pts * vs.time_base), 1) if f.pts is not None else 0.0)
                    for i, f in zip(range(3000), c.decode(vs))]
            idx = np.linspace(0, len(allf) - 1, min(n, len(allf))).astype(int) if allf else []
            frames = [allf[i] for i in idx]
            dur = dur or (frames[-1][1] if frames else 0.0)
    for k, (im, t) in enumerate(frames):
        im.thumbnail((720, 720))
    return frames, round(dur, 1)


LANGS = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati",
         "kn": "Kannada", "ml": "Malayalam", "pa": "Punjabi", "ur": "Urdu"}


def decode_audio(raw, rate=16000, max_s=MAX_SPEECH_S):
    """First max_s seconds of the sound track as 16 kHz mono float32 (what Whisper expects).
    Our own decoder: faster-whisper's helper breaks on newer PyAV versions."""
    import av
    chunks, n = [], 0
    with av.open(io.BytesIO(raw)) as c:
        st = next((s for s in c.streams if s.type == "audio"), None)
        if st is None:
            raise ValueError("no audio")
        rs = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in c.decode(st):
            for f in rs.resample(frame) or []:
                a = f.to_ndarray().reshape(-1)
                chunks.append(a); n += len(a)
            if n >= rate * max_s:
                break
    if not chunks:
        raise ValueError("empty audio")
    return (np.concatenate(chunks)[: rate * max_s].astype(np.float32) / 32768.0)


def transcribe(raw):
    """What the customer says, translated to English text. {text, language, seconds} or {error}."""
    m = whisper_model()
    if m is None:
        return {"error": "Speech wasn't read: the speech model " + (_whisper_err or "isn't available") + "."}
    try:
        audio = decode_audio(raw)
    except Exception:
        return {"error": "This video has no sound track we could read."}
    if len(audio) < 16000 * 0.5:
        return {"error": "This video has no sound."}
    segs, info = m.transcribe(audio, task="translate", beam_size=1, vad_filter=True, condition_on_previous_text=False)
    text = " ".join(s.text.strip() for s in segs).strip()
    lang = LANGS.get(info.language, info.language)
    if not text:
        return {"error": "No speech found in the first minute.", "language": lang}
    return {"text": text[:1500], "language": lang, "translated": info.language != "en",
            "seconds": round(min(len(audio) / 16000, MAX_SPEECH_S), 1)}


def check_video(raw, ctx, name="", source="upload"):
    out = {"kind": "video", "name": name, "source": source, "review": None}
    try:
        frames, dur = video_frames(raw)
    except Exception as e:
        frames, dur = [], 0.0
        out["error"] = f"Couldn't read this video ({e.__class__.__name__}). MP4 from a phone works best."
    out["duration_s"] = dur
    res = _judge([f for f, _ in frames], ctx) if frames else []
    prod = [k for k, r in enumerate(res) if r.get("shows") == "product"]
    # damage: one frame can be a blur or a shadow, so it needs two frames (or a quarter of the product frames)
    dmg = [k for k, r in enumerate(res) if (r.get("damage_p") or 0) >= DAMAGE_LIKELY]
    maybe = [k for k, r in enumerate(res) if DAMAGE_MAYBE <= (r.get("damage_p") or 0) < DAMAGE_LIKELY]
    if len(dmg) >= 2 or (dmg and len(dmg) >= 0.25 * max(1, len(prod))):
        did = "likely"
    elif dmg or len(maybe) >= 2:
        did = "maybe"
    elif any(r.get("damage_p") is not None for r in res):
        did = "none"
    else:
        did = "na"
    worst = max(range(len(res)), key=lambda k: res[k].get("damage_p") or 0) if res else None
    kind = res[worst].get("damage_kind") if worst is not None and did in ("likely", "maybe") else None
    # match: the best views of the product (unboxing videos show the product only part of the time)
    best = sorted(prod, key=lambda k: -(res[k].get("product_p") or 0))[:3]
    conflicts, votes = [], {}
    for k in best:
        cf, _ = _attr_conflicts(frames[k][0], ctx)
        for c in cf:
            votes.setdefault(c["field"], []).append(c)
    for fld, cs in votes.items():
        if len(cs) >= max(2, (len(best) + 1) // 2):
            conflicts.append(max(cs, key=lambda c: c["confidence"]))
    sims = [res[k]["similarity"] for k in prod if res[k].get("similarity") is not None]
    top = {"shows": "product" if prod else (res[0]["shows"] if res else None),
           "similarity": round(float(np.mean(sorted(sims)[-3:])), 3) if sims else None}
    stock = False
    mid, mlabel, mdetail = _match_verdict(top, conflicts, stock) if res else ("na", "—", None)
    keep = sorted(set([k for k in (best[:2] + ([worst] if worst is not None else []))]))[:4] or list(range(min(3, len(frames))))
    out.update(frames=[{"t": frames[k][1], "thumb": _thumb(frames[k][0], 220),
                        "damage": (res[k].get("damage_p") or 0) >= DAMAGE_MAYBE} for k in keep],
               frames_checked=len(frames), product_frames=len(prod), similarity=top["similarity"], shows=top["shows"],
               match={"verdict_id": mid, "label": mlabel, "detail": mdetail},
               damage={"verdict_id": did, "probability": res[worst].get("damage_p") if worst is not None else None, "kind": kind,
                       "frames": len(dmg)},
               conflicts=conflicts)
    out["thumb"] = out["frames"][0]["thumb"] if out["frames"] else None
    if did in ("likely", "maybe") and worst is not None:     # show the frame with the clearest damage, and where
        out["thumb"] = _thumb(frames[worst][0])
        out["heat"] = {k: v for k, v in _heatmaps(frames[worst][0], {**res[worst], "similarity": None}, {**ctx, "listing_emb": None}).items()}
        out["heat_frame_t"] = frames[worst][1]
    out["speech"] = transcribe(raw)
    return out


# ---------------------------------------------------------------- everything together
def analyse(items, listing_img=None, title="", brand=None, checker=None, listing_attrs=None):
    """items: [{kind: photo|video, raw: bytes, name, source: page|upload, review: {rating, text} | None}]"""
    t0 = time.perf_counter()
    items = [it for it in items if it.get("raw")]
    photos = [it for it in items if it["kind"] == "photo"][:MAX_PHOTOS]
    videos = [it for it in items if it["kind"] == "video"][:MAX_VIDEOS]
    if not photos and not videos:
        return {"available": False}
    clip_model()
    noun = product_noun(listing_attrs, title)
    ctx = {"checker": checker, "title": title, "brand": brand, "prompts": prompts_for(noun), "noun": noun,
           "listing_hash": dhash(listing_img) if listing_img is not None else None,
           "listing_emb": _clip_images([listing_img]) if (_clip and listing_img is not None) else None}
    out, notes = [], []
    for it in photos:
        try:
            r = check_photo(it["raw"], ctx, it.get("source", "upload"), it.get("review"), it.get("name", ""))
            r["review_index"] = it.get("review_index")
            out.append(r)
        except Exception as e:
            notes.append(f"A photo couldn't be opened ({it.get('name') or 'review photo'}).")
    for it in videos:
        r = check_video(it["raw"], ctx, it.get("name", ""), it.get("source", "upload"))
        out.append(r)
    if not _clip:
        notes.append("The CLIP model isn't available yet (it downloads once, about 600 MB, on first use), so damage "
                      "and photo-content checks were skipped. Only the type/colour and AI-photo checks ran.")
    if listing_img is None:
        notes.append("There's no listing photo to compare with, so “same product” is judged from the title only.")
    return {"available": True, "items": out, "photos": len([o for o in out if o["kind"] == "photo"]), "videos": len(videos),
            "noun": noun, "notes": notes, "clip": bool(_clip), "seconds": round(time.perf_counter() - t0, 1)}


def finish(media, reviews_by_index=None):
    """After the text reviews are analysed: star/photo contradictions, counts, a verdict and its reasons."""
    if not media or not media.get("available"):
        return media
    items = media["items"]
    for it in items:
        rv = it.get("review") or {}
        it["contradiction"] = None
        bad = it["damage"]["verdict_id"] == "likely" or it["match"]["verdict_id"] in ("different", "colour")
        if rv.get("rating") and rv["rating"] >= 4 and bad:
            it["contradiction"] = (f"A {rv['rating']:.0f}★ review, but its own photo "
                                   + ("shows possible damage." if it["damage"]["verdict_id"] == "likely" else "shows a different product or colour."))
        elif rv.get("rating") and rv["rating"] <= 2 and bad:
            it["backs_up"] = "The photo backs up this complaint."
        sp = it.get("speech") or {}
        if sp.get("sentiment") is not None and sp["sentiment"] > 0.35 and it["damage"]["verdict_id"] == "likely":
            it["contradiction"] = "The customer sounds happy, but the video shows possible damage."
    n = len(items)
    cnt = {"damage": sum(1 for i in items if i["damage"]["verdict_id"] == "likely"),
           "maybe_damage": sum(1 for i in items if i["damage"]["verdict_id"] == "maybe"),
           "different": sum(1 for i in items if i["match"]["verdict_id"] in ("different", "colour")),
           "unlike": sum(1 for i in items if i["match"]["verdict_id"] == "unlike"),
           "same": sum(1 for i in items if i["match"]["verdict_id"] == "same"),
           "stock": sum(1 for i in items if i["match"]["verdict_id"] == "stock"),
           "ai": sum(1 for i in items if (i.get("ai") or {}).get("verdict_id") == "ai"),
           "contradictions": sum(1 for i in items if i.get("contradiction")),
           "speech": sum(1 for i in items if (i.get("speech") or {}).get("text"))}
    reasons = []
    if cnt["damage"]:
        kinds = sorted({i["damage"]["kind"] for i in items if i["damage"]["verdict_id"] == "likely" and i["damage"]["kind"]})
        reasons.append(("bad", f"{cnt['damage']} of {n} customer photos/videos {'shows' if cnt['damage'] == 1 else 'show'} possible damage" + (f" ({', '.join(kinds[:3])})." if kinds else ".")))
    if cnt["different"]:
        reasons.append(("bad", f"{cnt['different']} of {n} {'shows' if cnt['different'] == 1 else 'show'} a different product or colour than the listing."))
    if cnt["stock"]:
        reasons.append(("warn", f"{cnt['stock']} “customer photo{'s' if cnt['stock'] > 1 else ''}” {'are' if cnt['stock'] > 1 else 'is'} the seller's own catalogue image."))
    if cnt["ai"]:
        reasons.append(("warn", f"{cnt['ai']} customer photo{'s' if cnt['ai'] > 1 else ''} may be AI-generated."))
    if cnt["contradictions"]:
        reasons.append(("warn", f"{cnt['contradictions']} review{'s' if cnt['contradictions'] > 1 else ''} with high stars "
                                f"{'show' if cnt['contradictions'] > 1 else 'shows'} problems in {'their' if cnt['contradictions'] > 1 else 'its'} own photo or video."))
    if cnt["same"] and not (cnt["damage"] or cnt["different"]):
        reasons.append(("good", f"{cnt['same']} of {n} customer photos/videos look like the listing"
                                + (", with no damage seen." if not cnt["maybe_damage"] else ".")))
    if cnt["maybe_damage"] and not cnt["damage"]:
        reasons.append(("warn", f"{cnt['maybe_damage']} may show damage, but it isn't clear. Have a look yourself."))
    if cnt["damage"] or cnt["different"]:
        vid, verdict = "bad", "Customer photos show problems"
    elif cnt["stock"] or cnt["ai"] or cnt["contradictions"] or cnt["maybe_damage"] or cnt["unlike"]:
        vid, verdict = "mixed", "Look closely at these"
    else:
        vid, verdict = "good", "Customer photos back up the listing" if cnt["same"] else "Nothing wrong seen"
    media.update(counts=cnt, verdict=verdict, verdict_id=vid, reasons=[{"kind": k, "text": t} for k, t in reasons],
                 method=("Damage and content: CLIP zero-shot (not trained on damage photos, so it catches clear damage, "
                         "not small defects). Same product: CLIP similarity with the listing photo plus our CNN+NLP model's "
                         "type and colour reading. Heatmaps: each part of the photo is hidden in turn, and red marks the parts whose "
                         "hiding lowered the score most. Speech: Whisper, translated to English, then the review sentiment model."))
    return media
