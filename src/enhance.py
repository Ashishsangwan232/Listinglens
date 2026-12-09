"""Turn an ordinary product photo into a clean, listing-ready image, without changing the product itself.

Steps: fix phone rotation -> remove background -> crop to the product -> hue-preserving brightness lift
(only if under-exposed) and mild sharpening -> centre on a white or soft studio backdrop at ~85% fill -> export common sizes.

Deliberately NOT done: no AI redrawing, no colour/saturation boosts. A listing photo has to show the real
product; an "improved" product is exactly the kind of mismatch this project exists to catch.

The background-removal model (IS-Net, ~180 MB) downloads automatically on first use.
"""
import base64
import io
import os
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

MODEL = os.getenv("REMBG_MODEL", "isnet-general-use")   # "u2netp" is ~4 MB and faster, but rougher edges
MAX_SIDE = 1600
FORMATS = {   # common marketplace formats; check each marketplace's current rules before publishing
    "square": {"size": (2000, 2000), "label": "Square 2000×2000 — white background (Amazon/Flipkart main image style)"},
    "portrait": {"size": (1080, 1440), "label": "Portrait 1080×1440 (3:4, fashion marketplace style)"},
}
FILL = 0.85

_sessions, _lock = {}, threading.Lock()
FAST_MODEL = os.getenv("REMBG_FAST_MODEL", "u2netp")      # ~5 MB: enough for "is this a close-up or a scene?"


class EnhanceError(Exception):
    pass


def _get_session(model=None):
    model = model or MODEL
    with _lock:
        if model not in _sessions:
            from rembg import new_session
            _sessions[model] = new_session(model)
    return _sessions[model]


def warm_up():
    """Load (and on first run download) the background-removal models, so the first audit isn't slow."""
    import time
    t = time.perf_counter()
    for m in (FAST_MODEL, MODEL):
        try:
            from rembg import remove
            remove(Image.new("RGB", (64, 64), "white"), session=_get_session(m))
        except Exception as e:                       # offline or not installed: clean-up will explain when used
            print(f"[warm-up] background-removal model {m} not ready: {e.__class__.__name__}")
            return False
    print(f"[warm-up] background-removal models ready in {time.perf_counter() - t:.1f} s")
    return True


def _clean_mask(alpha):
    """Keep the product, drop the rest: stray specks, bits of the table, small islands of background.
    Small holes inside the product are filled (large ones, like a bag handle, are kept)."""
    from scipy import ndimage
    a = np.asarray(alpha, dtype=np.float32)
    solid = a > 64
    lab, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.12 * sizes.max()))
        near = ndimage.binary_dilation(keep, iterations=3)        # soft edge pixels next to kept parts survive
        a = np.where(near, a, 0)
        solid = keep
    filled = ndimage.binary_fill_holes(solid)
    holes = filled & ~solid
    hl, hn = ndimage.label(holes)
    if hn:
        hs = ndimage.sum(holes, hl, range(1, hn + 1))
        small = np.isin(hl, 1 + np.flatnonzero(hs < 0.004 * solid.size))
        a = np.where(small, 255, a)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _plain_background_cutout(img):
    """Photo already on a plain light background: separate by difference from that colour. No AI model, so soft
    or blurred edges aren't eaten away (which made products look thinner) and it's instant. Returns (alpha, bg)."""
    from scipy import ndimage
    a = np.asarray(img, dtype=np.float32)
    k = max(4, int(min(img.size) * 0.03))
    border = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    d = np.abs(a - ref).max(axis=2)
    soft = np.clip((d - 12) / 28, 0, 1)
    solid = ndimage.binary_closing(d > 18, iterations=2)
    filled = ndimage.binary_fill_holes(solid)
    holes = filled & ~solid
    hl, hn = ndimage.label(holes)
    core = solid.copy()
    if hn:                                                  # fill holes that are part of the product (slightly shaded),
        idx = range(1, hn + 1)                              # keep real gaps such as a bag handle (pure background)
        size = ndimage.sum(holes, hl, idx); mean_d = ndimage.mean(d, hl, idx)
        fill = 1 + np.flatnonzero((size < 0.03 * holes.size) & (np.asarray(mean_d) > 9))
        core |= np.isin(hl, fill)
    alpha = np.where(core, 1.0, soft) * 255
    return Image.fromarray(alpha.astype(np.uint8)), ref


def _decontaminate(rgba, bg):
    """Remove the old background colour mixed into soft edge pixels, so no white halo shows on a dark backdrop."""
    a = np.asarray(rgba, dtype=np.float32)
    al = a[..., 3:4] / 255
    edge = (al > 0.04) & (al < 0.98)
    fixed = np.clip((a[..., :3] - (1 - al) * np.asarray(bg, dtype=np.float32)) / np.maximum(al, 0.04), 0, 255)
    a[..., :3] = np.where(edge, fixed, a[..., :3])
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def background_info(img):
    a = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.int16)
    k = 12
    border = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    plain = float((np.abs(border - ref).max(axis=1) <= 26).mean())
    return plain, ref


def cut_out_ex(image: Image.Image):
    """(RGBA product cropped to itself, notes). Notes explain anything that may limit the result."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    notes = []
    plain, ref = background_info(img)
    if plain >= 0.85 and ref.min() >= 200:
        alpha, bg = _plain_background_cutout(img)
        method = "plain-background"
    else:
        from rembg import remove
        alpha = remove(img, session=_get_session(), post_process_mask=False).split()[-1]
        method = "background-removal model"
        bg = None
        if plain < 0.5:
            notes.append("Busy background: results are best with the product on a plain surface, away from other objects.")
    alpha = _clean_mask(alpha)
    solid = np.asarray(alpha) > 32
    cover = solid.mean()
    if cover < 0.01:
        raise EnhanceError("Couldn't find a product in this photo. Try a closer shot with the product in the middle.")
    if cover > 0.97:
        raise EnhanceError("Couldn't separate the product from the background. Try a photo with more contrast "
                           "between the product and what's behind it.")
    rgba = img.convert("RGBA"); rgba.putalpha(alpha)
    if bg is not None:
        rgba = _decontaminate(rgba, bg)
    ys, xs = np.where(solid)
    pad = 2
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, rgba.width), min(ys.max() + pad, rgba.height))
    if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= rgba.width - 2 or ys.max() >= rgba.height - 2:
        notes.append("The product touches the edge of the photo, so part of it may be cut off.")
    return rgba.crop(box), {"method": method, "notes": notes}


def cut_out(image: Image.Image) -> Image.Image:
    """RGBA image of just the product, cropped to it."""
    return cut_out_ex(image)[0]


def touch_up(product: Image.Image) -> Image.Image:
    """Brighten under-exposed products and sharpen slightly, measured on the product's own pixels only.
    Brightening multiplies R, G and B by the same factor, so the product's hue and colour balance are
    unchanged; no contrast stretch or saturation change, which could make the product look different."""
    rgb, alpha = product.convert("RGB"), product.split()[-1]
    arr = np.asarray(rgb, dtype=np.float32)
    m = np.asarray(alpha) > 128
    if m.any():
        lum = (arr[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[m]
        mean, p99 = float(lum.mean()), float(np.percentile(lum, 99))
        gain = 1.0
        if mean < 90:                                    # clearly under-exposed
            gain = min(1.4, 110 / max(mean, 1), 250 / max(p99, 1))
        elif p99 < 215:                                  # dim light: the brightest parts are greyish, lift them
            gain = min(1.3, 240 / max(p99, 1))
        if gain > 1.01:
            arr = np.clip(arr * gain, 0, 255)
    fixed = Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.UnsharpMask(radius=1.6, percent=50, threshold=3))
    out = fixed.convert("RGBA"); out.putalpha(alpha)
    return out


def _backdrop(size, style):
    w, h = size
    if style == "white":
        return Image.new("RGB", size, (255, 255, 255))
    yy, xx = np.mgrid[0:h, 0:w]                          # soft radial studio gradient
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h * 0.45) / (h / 2)) ** 2)
    v = np.clip(250 - 26 * d ** 1.6, 205, 250).astype(np.uint8)
    return Image.fromarray(np.dstack([v, v, np.clip(v.astype(int) + 2, 0, 255).astype(np.uint8)]))


MAX_UPSCALE = 2.0     # enlarging more than this only makes softness more visible


def compose(product: Image.Image, size, style="white", shadow=True, max_up=None) -> Image.Image:
    w, h = size
    scale = min(w * FILL / product.width, h * FILL / product.height)
    if max_up:
        scale = min(scale, max_up)
    p = product.resize((max(1, round(product.width * scale)), max(1, round(product.height * scale))), Image.LANCZOS)
    canvas = _backdrop(size, style).convert("RGBA")
    x, y = (w - p.width) // 2, (h - p.height) // 2
    if shadow:                                           # soft contact shadow under the product
        sh = Image.new("L", size, 0)
        sw, shh = int(p.width * 0.8), max(6, int(p.height * 0.05))
        ImageDraw.Draw(sh).ellipse((w // 2 - sw // 2, y + p.height - shh // 2, w // 2 + sw // 2, y + p.height + shh // 2),
                                   fill=60 if style == "white" else 90)
        sh = sh.filter(ImageFilter.GaussianBlur(max(4, shh)))
        canvas = Image.composite(Image.new("RGBA", size, (0, 0, 0, 255)), canvas, sh)
    canvas.alpha_composite(p, (x, y))
    return canvas.convert("RGB")


def to_b64(img: Image.Image, fmt="JPEG", quality=92):
    buf = io.BytesIO()
    img.save(buf, format=fmt, **({"quality": quality, "optimize": True} if fmt == "JPEG" else {}))
    return base64.b64encode(buf.getvalue()).decode()


def _mean_chroma(rgba):
    a = np.asarray(rgba.convert("RGBA"), dtype=np.float32)
    m = a[..., 3] > 128
    c = a[..., :3][m].mean(0) if m.any() else np.array([1.0, 1.0, 1.0])
    return c / max(c.sum(), 1e-6)


def enhance(image: Image.Image, style: str = "white"):
    """Returns the enhanced images for every format, the cut-out product, a colour-fidelity check (how much the
    product's colour balance changed: should stay near 0), what was changed, and honest warnings."""
    import image_qa
    if style not in ("white", "studio"):
        raise EnhanceError("style must be 'white' or 'studio'")
    raw, info = cut_out_ex(image)
    product = touch_up(raw)
    shift = float(np.abs(_mean_chroma(raw) - _mean_chroma(product)).sum())
    blur = image_qa.blur_width(image)
    blurry = blur > image_qa.BLUR_SOFT_PX
    max_up = 1.25 if blurry else MAX_UPSCALE
    outputs = {k: compose(product, f["size"], style, max_up=max_up) for k, f in FORMATS.items()}
    need = min(FORMATS["square"]["size"][0] * FILL / raw.width, FORMATS["square"]["size"][1] * FILL / raw.height)
    warnings = list(info["notes"])
    if blurry:
        warnings.insert(0, "The original photo is blurry. Clean-up can't add detail that isn't there, so the product was "
                           "kept smaller rather than enlarged. Retake the photo for the best result.")
    elif need > max_up:
        warnings.append(f"The product is small in the original ({raw.width}×{raw.height} px), so it was enlarged only "
                        f"{max_up:g}× to keep it crisp. A closer or higher-resolution photo will fill the frame.")
    plain, ref = background_info(ImageOps.exif_transpose(image).convert("RGB"))
    changes = []
    if not (plain >= 0.85 and ref.min() >= 235) or style == "studio":
        changes.append("Background replaced" + (" with pure white" if style == "white" else " with a soft studio backdrop"))
    lift = float(np.asarray(product.convert("L"))[np.asarray(raw.split()[-1]) > 128].mean() /
                 max(np.asarray(raw.convert("L"))[np.asarray(raw.split()[-1]) > 128].mean(), 1))
    if lift > 1.03:
        changes.append(f"Brightened by {round((lift - 1) * 100)}% without changing the colours")
    changes.append("Centred and framed for marketplace sizes")
    improved = len(changes) > 1 and not blurry
    verdict = ("Better" if improved else "Small change: your original was already close" if not blurry
               else "Not improved much: the photo itself is blurry")
    return {"product": product, "images": outputs,
            "stats": {"colour_shift": round(shift, 4), "colour_preserved": shift < 0.03,
                      "product_size": list(raw.size), "blur_px": round(blur, 2), "cutout_method": info["method"]},
            "changes": changes, "warnings": warnings, "verdict": verdict, "improved": improved}
