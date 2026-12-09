"""Product image quality checks (computer vision, no training needed).

blur              how much fine detail a further 1 px blur removes, measured over the product only.
                  Sharp photos lose a lot (ratio ~4.5-20); blurry or upscaled ones barely change (~1.4-3).
                  A ratio, so it doesn't depend on how much contrast or texture the product has.
resolution        shortest side against the marketplace minimum (zoom usually needs ~1000 px)
background        how plain the border is and whether it's white (main images are usually required on white)
text / watermark  "ink" in the corners of an otherwise plain background, where products rarely reach:
                  a heuristic for logos, watermarks, stickers and promo text. Reported as "possible".
multiple items    separate objects on the background (connected components of the foreground mask)
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

BLUR_BAD_PX, BLUR_SOFT_PX = 3.4, 2.6     # edge width in px; tuned on sharp photos and the same photos blurred


def _gray(img, side=512):
    g = ImageOps.exif_transpose(img).convert("L")
    g.thumbnail((side, side))
    return np.asarray(g, dtype=np.float32)


def blur_width(img, cap=1600):
    """Estimated blur in pixels (roughly the Gaussian sigma) measured on the product's strongest edges.

    A sharp edge rises over ~1 px; a blurred one spreads out. For each strong edge we compare the steepest
    gradient with the contrast across the edge, which gives the edge width directly. Unlike a Laplacian-variance
    ratio this isn't fooled by sensor noise or JPEG grain (a median filter removes those first), works on plain
    low-texture products, and uses the photo at full size (up to 1600 px), because shrinking hides blur."""
    g = ImageOps.exif_transpose(img).convert("L")
    if max(g.size) > cap:
        g.thumbnail((cap, cap))
    a = ndimage.median_filter(np.asarray(g, dtype=np.float32), 5)
    gm = np.hypot(ndimage.sobel(a, 1) / 8, ndimage.sobel(a, 0) / 8)
    rng = ndimage.maximum_filter(a, 15) - ndimage.minimum_filter(a, 15)
    m = rng > 30
    if m.sum() < 50:            # almost no edges at all: a blank or extremely blurred photo
        return 9.9
    sel = m & (gm >= np.percentile(gm[m], 90))
    return float(0.4 / max(np.median(gm[sel] / rng[sel]), 1e-6))


def blur_score(img):
    """Kept for older callers: higher = sharper (inverse of the blur width)."""
    return round(10 / max(blur_width(img), 0.1), 2)


def _background(img):
    a = np.asarray(ImageOps.exif_transpose(img).convert("RGB").resize((256, 256)), dtype=np.int16)
    k = 12
    border = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    plain = float((np.abs(border - ref).max(axis=1) <= 26).mean())
    return a, ref, plain


def analyse(img: Image.Image, min_side=1000, want_white=True, deep_cutout=None):
    """Returns {"checks": [...], "metrics": {...}}. Each check: id, label, status ok|warn|bad, detail."""
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    checks, metrics = [], {"width": w, "height": h}

    # resolution
    short = min(w, h)
    if short < 500:
        checks.append(dict(id="resolution", label="Resolution", status="bad",
                           detail=f"{w}×{h} px is too small for zoom; use at least {min_side} px on the shortest side."))
    elif short < min_side:
        checks.append(dict(id="resolution", label="Resolution", status="warn",
                           detail=f"{w}×{h} px. Marketplaces usually need {min_side} px or more on the shortest side for zoom."))
    else:
        checks.append(dict(id="resolution", label="Resolution", status="ok", detail=f"{w}×{h} px"))

    # sharpness
    bw = blur_width(img)
    metrics["blur_px"] = round(bw, 2)
    metrics["sharpness"] = round(10 / max(bw, 0.1), 2)
    if bw > BLUR_BAD_PX:
        checks.append(dict(id="blur", label="Sharpness", status="bad", detail="The photo is blurry. Retake it in good light and hold the camera steady."))
    elif bw > BLUR_SOFT_PX:
        checks.append(dict(id="blur", label="Sharpness", status="warn", detail="The photo is slightly soft. Fine detail may not show when zoomed."))
    else:
        checks.append(dict(id="blur", label="Sharpness", status="ok", detail="Sharp"))

    # background
    a, ref, plain = _background(img)
    white = bool(plain >= 0.8 and ref.min() >= 235)
    metrics.update(plain_background=round(plain, 3), background_rgb=[int(x) for x in ref], white_background=white)
    if plain < 0.55:
        checks.append(dict(id="background", label="Background", status="bad",
                           detail="Busy background. Use a plain backdrop, or use Create listing to remove it."))
    elif want_white and not white:
        checks.append(dict(id="background", label="Background", status="warn",
                           detail="Plain, but not white. Main images are usually required on a pure white background."))
    else:
        checks.append(dict(id="background", label="Background", status="ok", detail="White" if white else "Plain"))

    # foreground mask (cheap: difference from the background colour; only meaningful on plain backgrounds)
    fg = None
    if plain >= 0.7:
        diff = np.abs(a - ref).max(axis=2) > 30
        fg = ndimage.binary_opening(diff, iterations=1)
    elif deep_cutout is not None:      # optional: background-removal mask for busy backgrounds
        m = np.asarray(deep_cutout.split()[-1].resize((256, 256))) > 128
        fg = m

    # text / watermark / logo in the corners
    if fg is not None and plain >= 0.7:
        c = 38   # ~15% corner boxes
        corners = {"top-left": fg[:c, :c], "top-right": fg[:c, -c:], "bottom-left": fg[-c:, :c], "bottom-right": fg[-c:, -c:]}
        lab_all, _ = ndimage.label(fg)
        centre_labels = set(np.unique(lab_all[96:160, 96:160])) - {0}
        flagged = []
        for name, box in corners.items():
            frac = box.mean()
            if 0.004 < frac < 0.35:
                sl = {"top-left": (slice(0, c), slice(0, c)), "top-right": (slice(0, c), slice(-c, None)),
                      "bottom-left": (slice(-c, None), slice(0, c)), "bottom-right": (slice(-c, None), slice(-c, None))}[name]
                labs = set(np.unique(lab_all[sl])) - {0}
                if labs and not (labs & centre_labels):      # ink in the corner that isn't part of the product
                    flagged.append(name)
        metrics["corner_marks"] = flagged
        if flagged:
            checks.append(dict(id="watermark", label="Text, logo or watermark", status="warn",
                               detail=f"Possible text, logo or watermark in the {', '.join(flagged)} corner. "
                                      "Main images usually can't contain extra text or graphics."))
        else:
            checks.append(dict(id="watermark", label="Text, logo or watermark", status="ok", detail="None found in the corners"))
    else:
        checks.append(dict(id="watermark", label="Text, logo or watermark", status="skip",
                           detail="Can't check reliably on a busy background."))

    # multiple products
    if fg is not None:
        closed = ndimage.binary_closing(fg, iterations=3)
        lab, n = ndimage.label(closed)
        sizes = ndimage.sum(closed, lab, range(1, n + 1)) if n else []
        big = [s for s in sizes if s >= max(0.012 * closed.size, 0.2 * (max(sizes) if len(sizes) else 0))]
        metrics["objects"] = len(big)
        metrics["fill"] = round(float(closed.mean()), 3)
        if len(big) >= 2:
            checks.append(dict(id="multiple", label="Single product", status="warn",
                               detail=f"{len(big)} separate items found. If only one product is sold, show just that product "
                                      "(pairs like shoes and earrings are fine)."))
        else:
            checks.append(dict(id="multiple", label="Single product", status="ok", detail="One product"))
        if closed.mean() < 0.15 and big:
            checks.append(dict(id="framing", label="Framing", status="warn",
                               detail="The product fills only a small part of the photo. It should fill about 85% of the frame."))
    else:
        checks.append(dict(id="multiple", label="Single product", status="skip", detail="Can't check reliably on a busy background."))
    return {"checks": checks, "metrics": metrics}


def image_score(result):
    """0-100 from the checks: bad = -30, warn = -12 (floor 0)."""
    pen = sum(30 if c["status"] == "bad" else 12 if c["status"] == "warn" else 0 for c in result["checks"])
    return max(0, 100 - pen)
