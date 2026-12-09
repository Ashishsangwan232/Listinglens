"""Duplicate listing detector: text embeddings from the fine-tuned text encoder + image embeddings from the CNN.

Measured on real catalogue titles and photos:
  reworded duplicate titles       text similarity 0.92-0.93 ("Puma Running Shoes for Men in Black")
  same product, different colour  0.42  ·  different gender 0.76  ·  different product 0.10-0.30
  same photo flipped/cropped/brightened  image similarity 0.95-0.97  ·  different products < 0.15
Brand barely moves text similarity (Puma vs Nike: 0.90), so brands are compared separately.

Kinds:
  duplicate      same product listed twice (similar text and the same photo, or near-identical text)
  reused_photo   the same photo on listings whose text differs: a duplicate or a wrong photo
  variant        same product line in another colour or gender: fine, but check they're linked as variants
"""
import re

import numpy as np

TEXT_DUP, TEXT_SIMILAR, IMG_DUP = 0.90, 0.80, 0.93
COLOURS = {"black", "white", "blue", "navy", "red", "green", "grey", "gray", "pink", "brown", "beige", "cream", "yellow",
           "orange", "purple", "maroon", "olive", "tan", "gold", "silver", "khaki", "peach", "teal", "mustard"}
GENDERS = {"men": "men", "man": "men", "mens": "men", "women": "women", "woman": "women", "womens": "women",
           "boys": "boys", "boy": "boys", "girls": "girls", "girl": "girls", "unisex": "unisex"}


def _attrs(item):
    t = " ".join([item.get("title", ""), (item.get("specs") or {}).get("colour", "")]).lower()
    toks = re.findall(r"[a-z]+", t)
    brand = (item.get("brand") or (item.get("title", "").split() or [""])[0]).lower()
    return {"colour": {w for w in toks if w in COLOURS}, "gender": {GENDERS[w] for w in toks if w in GENDERS} - {"unisex"},
            "brand": brand}


def find(items, checker, max_pairs=200):
    """items: [{id, title, description?, brand?, specs?, image? (PIL)}]. Returns pairs sorted by similarity."""
    n = len(items)
    if n < 2:
        return []
    texts = [f"{it.get('title', '')}" for it in items]
    E = checker.embed_texts(texts)
    ST = E @ E.T
    has_img = [it.get("image") is not None for it in items]
    SI = None
    if any(has_img):
        idx = [i for i in range(n) if has_img[i]]
        I = checker.embed_images([items[i]["image"] for i in idx])
        SI = np.full((n, n), np.nan)
        SI[np.ix_(idx, idx)] = I @ I.T
    A = [_attrs(it) for it in items]
    pairs = []
    cand = np.argwhere(np.triu(ST >= 0.35, 1) | (np.triu(np.nan_to_num(SI, nan=0) >= IMG_DUP, 1) if SI is not None else False))
    for i, j in cand:
        t = float(ST[i, j])
        im = float(SI[i, j]) if SI is not None and not np.isnan(SI[i, j]) else None
        a, b = A[i], A[j]
        brand_diff = bool(a["brand"] and b["brand"] and a["brand"] != b["brand"])
        colour_diff = bool(a["colour"] and b["colour"] and not (a["colour"] & b["colour"]))
        gender_diff = bool(a["gender"] and b["gender"] and not (a["gender"] & b["gender"]))
        reasons = [f"Text similarity {t:.0%}"] + ([f"Image similarity {im:.0%}"] if im is not None else [])
        kind = None
        if im is not None and im >= IMG_DUP:
            if not (colour_diff or gender_diff) and (t >= TEXT_SIMILAR or (t >= 0.6 and not brand_diff)):
                kind = "duplicate"
            else:
                kind = "reused_photo"
                reasons.append("The same photo is used for listings with different text.")
        elif t >= TEXT_DUP and not (brand_diff or colour_diff or gender_diff) and (im is None or im >= 0.6):
            kind = "duplicate"
        elif not brand_diff and (colour_diff or gender_diff) and t >= 0.35:
            sim_rest = _overlap_without_attrs(items[i]["title"], items[j]["title"])
            if sim_rest >= 0.6:
                kind = "variant"
                reasons.append(("Different colour" if colour_diff else "Different gender") + ", otherwise the same product.")
        if kind:
            pairs.append({"a": items[i].get("id", i), "b": items[j].get("id", j), "a_title": items[i]["title"],
                          "b_title": items[j]["title"], "kind": kind, "text_similarity": round(t, 3),
                          "image_similarity": None if im is None else round(im, 3), "reasons": reasons})
    order = {"duplicate": 0, "reused_photo": 1, "variant": 2}
    pairs.sort(key=lambda p: (order[p["kind"]], -(p["image_similarity"] or 0), -p["text_similarity"]))
    return pairs[:max_pairs]


def _overlap_without_attrs(a, b):
    def toks(s):
        return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in COLOURS and w not in GENDERS and len(w) > 2}
    x, y = toks(a), toks(b)
    return len(x & y) / max(1, len(x | y))
