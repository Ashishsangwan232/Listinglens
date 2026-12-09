"""Image Studio: listing images generated from the seller's real product photo.

Offline (always available, the product's pixels are never redrawn):
  styled       the cut-out product on a colour, gradient, podium or reflection backdrop
  infographic  product + up to 4 feature callouts taken from the listing's own bullets/specifications
Gemini (needs GEMINI_API_KEY; image models may need billing enabled on the key):
  ai_scene     the product placed in a lifestyle scene by a Gemini image model

Every AI scene is checked by our own model before it's shown:
  * the product is cut out of the generated image and compared with the original cut-out (CNN embedding similarity)
  * product type and colour predicted from the scene must agree with the original photo
Scenes that fail are flagged "the product may have changed". AI scenes are always labelled as AI-generated and
are never offered as the main image (marketplaces expect a real photo on white for that).
"""
import io
import os
import re
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

import enhance

SIZE = (2000, 2000)
PALETTE = {"blush": (246, 226, 222), "sky": (222, 234, 246), "sage": (226, 238, 228), "sand": (241, 232, 216),
           "lilac": (234, 228, 245), "charcoal": (52, 56, 66)}
SCENES = {
    "table": "on a light wooden table in a bright, airy room with soft daylight from a window",
    "outdoor": "outdoors on a sunlit city pavement with a softly blurred street in the background",
    "flatlay": "in a neat top-down flat lay on a clean linen surface with a few subtle, unbranded props",
    "festive": "in a warm Indian festive setting with soft marigold and diya lights, blurred in the background",
    "studio": "in a minimal photo studio on a pastel backdrop with soft, diffused shadows",
}


class StudioError(Exception):
    pass


# ---------------------------------------------------------------- fonts (Windows, Linux, macOS, then Pillow's own)
def font(size, bold=False):
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if bold else
             ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Arial.ttf"])
    for n in names:
        for d in ("", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/", "/Library/Fonts/", "/System/Library/Fonts/Supplemental/"):
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _fit(product, box):
    w, h = box
    s = min(w / product.width, h / product.height)
    return product.resize((max(1, round(product.width * s)), max(1, round(product.height * s))), Image.LANCZOS)


def _shadow(canvas, x, y, p, strength=70):
    """A soft ambient shadow plus a tighter, darker contact shadow, so the product sits on the surface."""
    lum = float(np.asarray(canvas.convert("L").resize((32, 32))).mean())
    strength = int(strength * (1.0 if lum > 120 else 1.8))              # dark backdrops need a stronger shadow to show
    sh = Image.new("L", canvas.size, 0)
    cw, ch = int(p.width * 0.55), max(4, int(p.height * 0.018))
    cx0 = x + p.width // 2
    ImageDraw.Draw(sh).ellipse((cx0 - cw // 2, y + p.height - ch, cx0 + cw // 2, y + p.height + ch), fill=min(255, strength * 2))
    sh = sh.filter(ImageFilter.GaussianBlur(max(3, ch)))
    canvas = Image.composite(Image.new("RGBA", canvas.size, (0, 0, 0, 255)), canvas, sh)
    sh = Image.new("L", canvas.size, 0)
    sw, shh = int(p.width * 0.8), max(8, int(p.height * 0.05))
    cx = x + p.width // 2
    ImageDraw.Draw(sh).ellipse((cx - sw // 2, y + p.height - shh // 2, cx + sw // 2, y + p.height + shh // 2), fill=strength)
    sh = sh.filter(ImageFilter.GaussianBlur(max(6, shh)))
    return Image.composite(Image.new("RGBA", canvas.size, (0, 0, 0, 255)), canvas, sh)


# ---------------------------------------------------------------- free scene backgrounds (procedural, offline)
SCENE_BACKGROUNDS = {
    "wood": "Wooden table", "marble": "Marble counter", "linen": "Linen cloth", "concrete": "Concrete studio",
    "sunlit": "Sunlit wall", "festive": "Festive lights",
}


def _noise(h, w, rng, octaves=5, base=4):
    """Fractal value noise in 0..1, made by adding up smoothly enlarged random grids."""
    out = np.zeros((h, w), dtype=np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, n + 1)).astype(np.float32)
        layer = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255
        out += amp * layer; tot += amp; amp *= 0.5
    return out / tot


def _surface(kind, h, w, rng):
    """Flat texture (h x w x 3) for the floor/table surface."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = _noise(h, w, rng, 5, 3)
    if kind == "wood":
        grain = np.sin((yy / h * 38 + n * 9 + np.sin(xx / w * 3) * 0.8) * np.pi)
        v = 0.5 + 0.5 * grain
        planks = ((xx // (w / 5)) % 2) * 0.05
        c0, c1 = np.array([170, 120, 78]), np.array([200, 152, 104])
        t = (v * 0.55 + n * 0.45 + planks)[..., None]
        return c0 * (1 - t) + c1 * t
    if kind == "marble":
        veins = np.abs(np.sin((xx / w * 4 + yy / h * 2.5 + n * 6) * np.pi)) ** 0.18
        t = (0.82 + 0.18 * veins - (1 - veins) * 0.25)[..., None]
        return np.clip(np.array([236, 234, 230]) * t, 0, 255)
    if kind == "linen":
        weave = (np.sin(xx * 1.9) * np.sin(yy * 1.9)) * 0.03
        t = (0.93 + weave + (n - 0.5) * 0.08)[..., None]
        return np.clip(np.array([232, 222, 204]) * t, 0, 255)
    if kind == "concrete":
        t = (0.86 + (n - 0.5) * 0.18 + (rng.random((h, w)) - 0.5) * 0.04)[..., None]
        return np.clip(np.array([186, 186, 182]) * t, 0, 255)
    if kind == "festive":
        t = (0.8 + (n - 0.5) * 0.2)[..., None]
        return np.clip(np.array([120, 58, 40]) * t, 0, 255)
    t = (0.9 + (n - 0.5) * 0.12)[..., None]      # sunlit: light wood
    return np.clip(np.array([214, 184, 146]) * t, 0, 255)


def _wall(kind, h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (yy / h)[..., None]
    if kind == "festive":
        base = np.array([62, 30, 34]) * (1 - g) + np.array([96, 46, 36]) * g
        img = Image.fromarray(base.astype(np.uint8))
        glow = Image.new("RGB", (w, h), (0, 0, 0)); d = ImageDraw.Draw(glow)
        for _ in range(70):                                         # bokeh lights
            r = int(rng.uniform(0.015, 0.05) * w); cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0, h * 0.95))
            col = [(255, 196, 92), (255, 160, 64), (255, 226, 150), (255, 120, 80)][int(rng.integers(0, 4))]
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
        glow = glow.filter(ImageFilter.GaussianBlur(w * 0.012))
        return np.clip(np.asarray(img, dtype=np.float32) + np.asarray(glow, dtype=np.float32) * 0.55, 0, 255)
    cols = {"wood": ([246, 243, 237], [232, 226, 216]), "marble": ([244, 244, 242], [226, 228, 230]),
            "linen": ([247, 242, 234], [236, 228, 214]), "concrete": ([214, 214, 210], [196, 196, 192]),
            "sunlit": ([250, 236, 214], [238, 218, 190])}[kind]
    base = np.array(cols[0]) * (1 - g) + np.array(cols[1]) * g
    if kind == "sunlit":                                            # soft window light falling across the wall
        stripes = (np.sin((xx + yy * 0.6) / w * 9 * np.pi) > 0.35).astype(np.float32)
        stripes = np.asarray(Image.fromarray((stripes * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(w * 0.02)), dtype=np.float32) / 255
        base = base * (0.9 + 0.12 * stripes[..., None])
    n = _noise(h, w, rng, 4, 2)
    return np.clip(base * (0.97 + 0.06 * n[..., None]), 0, 255)


def scene_background(kind, size=SIZE, horizon=0.6, seed=7):
    """A wall + floor/table scene with simple perspective on the floor texture."""
    if kind not in SCENE_BACKGROUNDS:
        raise StudioError("Unknown scene.")
    rng = np.random.default_rng(seed)
    W, H = size
    hz = int(H * horizon)
    wall = _wall(kind, hz, W, rng)
    tex = _surface(kind, 1400, 1400, rng)
    fy = np.arange(H - hz, dtype=np.float32)
    z = 1.0 / ((fy + 1) / (H - hz) + 0.12)                         # depth: far rows near the horizon
    rows = ((z.max() - z) / (z.max() - z.min()) * 1399).astype(int)
    xs = np.arange(W, dtype=np.float32) - W / 2
    cols = ((xs[None, :] * (0.35 + 0.65 * (1 - rows[:, None] / 1399)) / W * 1400 + 700) % 1400).astype(int)
    floor = tex[rows[:, None], cols]
    floor *= (0.88 + 0.12 * (fy / (H - hz)))[:, None, None]          # a little darker towards the back
    img = np.concatenate([wall, floor], axis=0).astype(np.uint8)
    out = Image.fromarray(img)
    edge = Image.new("L", (W, H), 0)                                 # soft shadow where the wall meets the floor
    ImageDraw.Draw(edge).rectangle((0, hz - 3, W, hz + int(H * 0.012)), fill=70)
    edge = edge.filter(ImageFilter.GaussianBlur(H * 0.01))
    out = Image.composite(Image.new("RGB", (W, H), (0, 0, 0)), out, edge)
    # depth of field: the wall is softly out of focus like a real product photo
    blurred = out.filter(ImageFilter.GaussianBlur(W * 0.004))
    mask = Image.fromarray((np.clip((np.arange(H) - hz * 0.9) / (H * 0.08), 0, 1)[:, None] * 255 *
                            np.ones((1, W))).astype(np.uint8))
    return Image.composite(out, blurred, mask)


def scene(product, kind="wood"):
    """The real product, unchanged, standing on a scene background with matching shadows."""
    W, H = SIZE
    canvas = scene_background(kind).convert("RGBA")
    p = _fit(product, (int(W * 0.62), int(H * 0.6)))
    x = (W - p.width) // 2
    base_y = int(H * 0.86)
    y = base_y - p.height
    # long soft shadow cast away from the light (light from the upper left)
    sh = Image.new("L", canvas.size, 0)
    sil = p.split()[-1].resize((p.width, max(1, int(p.height * 0.28))))
    sh.paste(sil.point(lambda v: int(v * 0.35)), (x + int(p.width * 0.12), base_y - int(p.height * 0.28) + int(p.height * 0.02)))
    sh = sh.filter(ImageFilter.GaussianBlur(W * 0.012))
    canvas = Image.composite(Image.new("RGBA", canvas.size, (20, 14, 10, 255)), canvas, sh)
    canvas = _shadow(canvas, x, y, p, 60)
    canvas.alpha_composite(p, (x, y))
    return canvas.convert("RGB")


# ---------------------------------------------------------------- offline styles
def styled(product, style="gradient", colour="sky"):
    W, H = SIZE
    base = PALETTE.get(colour, PALETTE["sky"])
    if style == "colour":
        canvas = Image.new("RGBA", SIZE, (*base, 255))
    elif style in ("gradient", "podium", "reflection"):
        top = tuple(min(255, int(c + (255 - c) * 0.55)) for c in base)
        g = np.linspace(0, 1, H)[:, None, None]
        arr = (np.array(top) * (1 - g) + np.array(base) * g).astype(np.uint8)
        canvas = Image.fromarray(np.broadcast_to(arr, (H, W, 3)).copy()).convert("RGBA")
    else:
        raise StudioError("Unknown style.")
    p = _fit(product, (int(W * 0.7), int(H * (0.62 if style == "podium" else 0.72))))
    x = (W - p.width) // 2
    if style == "podium":
        pod_h, pod_w = int(H * 0.09), int(max(p.width * 1.25, W * 0.42))
        py = int(H * 0.78)
        d = ImageDraw.Draw(canvas)
        darker = tuple(max(0, int(c * 0.86)) for c in base)
        d.rectangle((W // 2 - pod_w // 2, py, W // 2 + pod_w // 2, py + pod_h), fill=(*darker, 255))
        d.ellipse((W // 2 - pod_w // 2, py - pod_h // 2, W // 2 + pod_w // 2, py + pod_h // 2), fill=(*tuple(min(255, c + 12) for c in base), 255))
        y = py - p.height + pod_h // 6
    else:
        y = (H - p.height) // 2 - (int(H * 0.05) if style == "reflection" else 0)
    canvas = _shadow(canvas, x, y, p, 55 if style != "reflection" else 30)
    if style == "reflection":
        ref = ImageOps.flip(p)
        alpha = np.asarray(ref.split()[-1], dtype=np.float32)
        fade = (np.linspace(1, 0, ref.height)[:, None] ** 1.3) * 0.6       # strongest at the product's base
        ref.putalpha(Image.fromarray((alpha * fade).astype(np.uint8)))
        floor_y = y + p.height
        sheen = np.zeros((H - floor_y, W), dtype=np.float32) if floor_y < H else None
        if sheen is not None:                                              # a glossy floor: lighter band at the horizon
            sheen[:] = np.linspace(0.22, 0.0, H - floor_y)[:, None]
            glow = Image.new("RGBA", (W, H - floor_y), (255, 255, 255, 0))
            glow.putalpha(Image.fromarray((sheen * 255).astype(np.uint8)))
            canvas.alpha_composite(glow, (0, floor_y))
        canvas.alpha_composite(ref, (x, floor_y + 2))
    canvas.alpha_composite(p, (x, y))
    return canvas.convert("RGB")


def _wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def infographic(product, title, features, accent=(29, 43, 79)):
    """Product on the left, title and up to 4 features (from the seller's own listing) on the right."""
    feats = [re.sub(r"\s+", " ", f).strip(" .•-") for f in features if f and f.strip()][:4]
    if not feats:
        raise StudioError("Add at least one feature (bullet point or specification) to put on the infographic.")
    W, H = SIZE
    canvas = Image.new("RGBA", SIZE, (255, 255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, int(W * 0.5), H), fill=(244, 246, 250, 255))
    p = _fit(product, (int(W * 0.42), int(H * 0.7)))
    x, y = int(W * 0.25) - p.width // 2, (H - p.height) // 2
    canvas = _shadow(canvas, x, y, p, 50)
    canvas.alpha_composite(p, (x, y))
    d = ImageDraw.Draw(canvas)
    left, right = int(W * 0.56), int(W * 0.94)
    tf = font(84, bold=True)
    t_lines = _wrap(d, title.strip() or "Key features", tf, right - left)[:3]
    ty = int(H * 0.16)
    for ln in t_lines:
        d.text((left, ty), ln, font=tf, fill=accent)
        ty += 104
    d.rectangle((left, ty + 18, left + 140, ty + 30), fill=(214, 36, 110))
    ff, nf = font(60), font(54, bold=True)
    fy = ty + 110
    gap = max(60, int((H * 0.86 - fy) / max(1, len(feats))) - 160)
    for i, f in enumerate(feats):
        d.ellipse((left, fy, left + 84, fy + 84), fill=accent)
        num = str(i + 1)
        d.text((left + 42 - d.textlength(num, font=nf) / 2, fy + 10), num, font=nf, fill=(255, 255, 255))
        lines = _wrap(d, f[:1].upper() + f[1:], ff, right - left - 120)[:3]
        ly = fy + 6
        for ln in lines:
            d.text((left + 120, ly), ln, font=ff, fill=(22, 32, 58))
            ly += 74
        fy = max(fy + 84, ly) + gap
    return canvas.convert("RGB")


# ---------------------------------------------------------------- Gemini image scenes
_img_model, _lock = None, threading.Lock()


def pick_image_model(client):
    """GEMINI_IMAGE_MODEL if set; otherwise the newest 'flash ... image' model the key can use."""
    global _img_model
    if os.getenv("GEMINI_IMAGE_MODEL"):
        return os.getenv("GEMINI_IMAGE_MODEL")
    with _lock:
        if _img_model:
            return _img_model
        found = []
        try:
            for m in client.models.list():
                n = (m.name or "").split("/")[-1]
                if "image" not in n or "generateContent" not in (m.supported_actions or []) or "imagen" in n:
                    continue
                v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
                found.append(("flash" in n, "preview" not in n, float(v.group(1)) if v else 0.0, n))
        except Exception:
            pass
        _img_model = max(found)[3] if found else "gemini-2.5-flash-image"
        return _img_model


def _gemini_image(photo, prompt):
    import listing
    if not listing.gemini_available():
        raise StudioError("AI scenes need a Gemini API key. Set GEMINI_API_KEY and restart the app.")
    from google.genai import types
    client = listing._get_client()
    model = pick_image_model(client)
    buf = io.BytesIO(); photo.convert("RGB").save(buf, "JPEG", quality=92)
    import time
    resp = None
    for wait in (0, 3):
        if wait:
            time.sleep(wait)
        try:
            resp = client.models.generate_content(
                model=model, contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]))
            listing.STATUS["image"] = "available"
            break
        except Exception as e:
            kind = listing._classify(str(e))
            if kind == "busy" and not wait:
                continue
            if kind == "not_in_free_tier" or (kind == "rate_limited" and "free_tier" in str(e)):
                listing.STATUS["image"] = "needs_billing"
                raise StudioError("AI scenes use Gemini's image model, which isn't in Google's free tier: it needs billing "
                                  "turned on for your key (about ₹3–4 per image). Scene backgrounds make similar photos for free.")
            if kind == "no_model":
                raise StudioError(f"The image model '{model}' isn't available to this key. Set GEMINI_IMAGE_MODEL to one that is.")
            if kind == "bad_key":
                raise StudioError("Gemini rejected the API key or this key can't use image models.")
            if kind == "rate_limited":
                raise StudioError("Gemini's image limit was reached for now. Wait a minute and try again, or use Scene backgrounds.")
            raise StudioError(listing.FRIENDLY.get(kind, listing.FRIENDLY["other"]))
    for cand in resp.candidates or []:
        for part in (cand.content.parts if cand.content else []) or []:
            data = getattr(getattr(part, "inline_data", None), "data", None)
            if data:
                return Image.open(io.BytesIO(data)).convert("RGB"), model
    raise StudioError("The image model didn't return an image (it may have declined this photo). Try another scene.")


SCENE_PROMPT = """Place this exact product {scene}.
Keep the product EXACTLY as it is in the photo: same shape, proportions, colours, materials, logos, labels,
stitching and any printed text. Do not add, remove or redesign any part of the product. Change only the
surroundings, lighting and camera framing. Photorealistic e-commerce lifestyle photograph, square image,
product clearly in focus and the main subject. No added text, watermarks, logos or people's faces.{extra}"""


def ai_scene(photo, scene="table", custom="", checker=None):
    if scene not in SCENES and not custom.strip():
        raise StudioError("Choose a scene or describe one.")
    where = custom.strip() if scene == "custom" else SCENES.get(scene, SCENES["table"])
    prompt = SCENE_PROMPT.format(scene=where, extra=f" Extra direction: {custom.strip()}" if custom.strip() and scene != "custom" else "")
    out, model = _gemini_image(photo, prompt)
    check = verify(photo, out, checker) if checker is not None else None
    return out, model, check


def verify(original, generated, checker):
    """Did the product survive? Compare cut-outs (CNN embeddings) and predicted type/colour."""
    try:
        a = enhance.compose(enhance.cut_out(original), (600, 800))
        b = enhance.compose(enhance.cut_out(generated), (600, 800))
    except enhance.EnhanceError:
        return {"passed": False, "similarity": None, "reasons": ["Couldn't find the product in the generated image."]}
    E = checker.embed_images([a, b])
    sim = float(E[0] @ E[1])
    pa, pb = checker.attributes(a), checker.attributes(b)
    reasons = []
    from taxonomy import FAMILY_OF, colours_compatible
    ta, tb = pa["articleType"], pb["articleType"]
    same_type = ta["value"] == tb["value"] or (FAMILY_OF.get(ta["value"]) and FAMILY_OF.get(ta["value"]) == FAMILY_OF.get(tb["value"]))
    if ta["family_confidence"] >= 0.6 and tb["family_confidence"] >= 0.6 and not same_type:
        reasons.append(f"Product type changed: {ta['value']} → {tb['value']}.")
    ca, cb = pa["baseColour"], pb["baseColour"]
    if ca["confidence"] >= 0.6 and cb["confidence"] >= 0.6 and not colours_compatible(ca["value"], cb["value"]):
        reasons.append(f"Colour changed: {ca['value']} → {cb['value']}.")
    if sim < 0.75:
        reasons.append(f"The product looks different from the original (similarity {sim:.0%}).")
    return {"passed": not reasons, "similarity": round(sim, 3), "reasons": reasons,
            "original": {"type": ta["value"], "colour": ca["value"]}, "generated": {"type": tb["value"], "colour": cb["value"]}}
