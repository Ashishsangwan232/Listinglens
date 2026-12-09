"""Gallery score: image quality (40) + gallery count (30) + visual mix (30) = 100.

Each photo is classified into a shot type from simple, explainable measurements (a heuristic: the dashboard
lets the seller correct any type, and the score is recomputed):
  main         plain white background, product filling a normal share of the frame
  studio       plain but coloured or grey background
  close-up     plain background with the product filling almost the whole frame (detail shot)
  lifestyle    busy background: the product in use or in a scene
  infographic  many small separate marks on a plain background, i.e. text and callouts
Near-identical photos (CNN embedding similarity >= 0.95) count once for variety.
"""
import numpy as np
from PIL import ImageOps
from scipy import ndimage

import image_qa

TYPE_LABEL = {"main": "Main (white background)", "studio": "Studio", "close-up": "Close-up / detail",
              "lifestyle": "Lifestyle / in use", "infographic": "Infographic"}
WANTED = ["main", "close-up", "lifestyle", "infographic"]
COUNT_POINTS = {0: 0, 1: 6, 2: 12, 3: 18, 4: 22, 5: 25, 6: 28}


def shot_type(img, deep=True):
    """Fast checks on plain backgrounds; for busy or unclear photos, the background-removal model decides
    between a close-up (product fills the frame) and a lifestyle shot (product within a scene)."""
    img = ImageOps.exif_transpose(img)
    a, ref, plain = image_qa._background(img)
    if plain >= 0.85:
        diff = np.abs(a - ref).max(axis=2) > 30
        fg = ndimage.binary_opening(diff, iterations=1)
        lab, n = ndimage.label(fg)
        sizes = ndimage.sum(fg, lab, range(1, n + 1)) if n else np.array([])
        small = int(((sizes > 3) & (sizes < 0.002 * fg.size)).sum()) if n else 0
        fill = float(ndimage.binary_closing(fg, iterations=3).mean())
        info = {"plain": round(plain, 3), "fill": round(fill, 3), "small_marks": small}
        if small >= 25:
            return "infographic", info
        if fill > 0.7:
            return "close-up", info
        return ("main" if ref.min() >= 235 else "studio"), info
    info = {"plain": round(plain, 3)}
    if deep:
        try:
            import enhance
            from rembg import remove
            small_img = img.convert("RGB"); small_img.thumbnail((320, 320))
            m = np.asarray(remove(small_img, session=enhance._get_session(enhance.FAST_MODEL)).split()[-1]) > 128
            cover = float(m.mean())
            edges = sum([m[0].mean() > 0.5, m[-1].mean() > 0.5, m[:, 0].mean() > 0.5, m[:, -1].mean() > 0.5])
            info.update(product_cover=round(cover, 3), edges_touched=int(edges))
            # nothing separable (<3%): the whole frame is product or texture -> close-up;
            # a large object (>=40%) or one touching 3+ edges -> close-up; otherwise a product within a scene
            if cover < 0.03 or cover >= 0.4 or edges >= 3:
                return "close-up", info
            return "lifestyle", info
        except Exception:
            pass
    return ("lifestyle" if plain < 0.55 else "studio"), info


def score(images, qa_results, checker=None, deep=True):
    """images: PIL list (first = main). qa_results: image_qa.analyse() results in the same order."""
    n = len(images)
    if not n:
        return {"score": 0, "parts": {"quality": 0, "count": 0, "mix": 0}, "types": [], "missing": WANTED,
                "near_duplicates": [], "tips": ["Add a main photo on a white background."]}
    quality = sum(image_qa.image_score(r) for r in qa_results) / n * 0.40
    count = COUNT_POINTS.get(n, 30)
    types = [shot_type(im, deep=deep) for im in images]
    kinds = [t for t, _ in types]
    dups = []
    if checker is not None and n > 1:
        E = checker.embed_images(images)
        S = E @ E.T
        for i in range(n):
            for j in range(i + 1, n):
                if S[i, j] >= 0.95:
                    dups.append([i, j, round(float(S[i, j]), 3)])
    distinct = set(kinds)
    mix = (10 if kinds[0] == "main" else 4 if "main" in distinct else 0)
    mix += min(3, len(distinct - {"main"})) * 5
    mix += 5 if not dups else max(0, 5 - 2 * len(dups))
    missing = [k for k in WANTED if k not in distinct]
    tips = []
    if kinds[0] != "main":
        tips.append("Make the first photo the product alone on a white background: it's the image shown in search results.")
    for k in missing:
        if k == "main" and kinds[0] != "main":
            continue
        tips.append({"main": "Add a photo of the product on a plain white background.",
                     "close-up": "Add a close-up that shows texture, stitching or other details.",
                     "lifestyle": "Add a photo of the product in use or in a real setting.",
                     "infographic": "Add an infographic with the key features and size or dimensions."}[k])
    if n < 5:
        tips.append(f"{n} photo{'s' if n != 1 else ''}. Listings usually show 5–7: front, back, side, detail, in use and size.")
    if dups:
        tips.append(f"{len(dups)} pair(s) of near-identical photos. Swap one of each for a different angle.")
    total = int(round(quality + count + mix))
    return {"score": min(100, total), "parts": {"quality": round(quality), "count": count, "mix": mix},
            "max": {"quality": 40, "count": 30, "mix": 30},
            "types": [{"type": t, "label": TYPE_LABEL[t], **info} for t, info in types],
            "missing": missing, "near_duplicates": dups, "tips": tips}


def rescore(parts_quality, kinds, near_duplicates, n):
    """Recompute the score after the seller corrects shot types."""
    distinct = set(kinds)
    mix = (10 if kinds and kinds[0] == "main" else 4 if "main" in distinct else 0)
    mix += min(3, len(distinct - {"main"})) * 5
    mix += 5 if not near_duplicates else max(0, 5 - 2 * len(near_duplicates))
    count = COUNT_POINTS.get(n, 30)
    return {"score": min(100, int(round(parts_quality + count + mix))), "parts": {"quality": parts_quality, "count": count, "mix": mix},
            "missing": [k for k in WANTED if k not in distinct]}
