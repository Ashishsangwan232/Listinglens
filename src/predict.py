"""Inference, auto-fix and explanations for one listing.

    python src/predict.py runs/fusion_effb0_distilbert/best.pt shoe.jpg "Nike Men Black Running Shoes"
"""
import base64
import io
import json
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from config import Config
from data import build_transforms, tokens
from models import ListingChecker

from taxonomy import (SUBTYPE_DISPLAY, SUBTYPE_WORDS, tidy_title, FAMILIES, FAMILY_DISPLAY, FAMILY_OF, GENDER_WORDS, all_type_keywords, colours_compatible,
                      display_name, family_keywords, norm_words)

FIX_CONF = 0.60        # an attribute is only used in a verdict or a fix when the model is at least this sure
MIN_TYPE_CONF = 0.45   # below this the photo probably isn't a catalogue-style fashion product
UNSURE_MARGIN = 0.10   # match scores this close to the threshold are reported as "not sure"
MIN_PLAIN_BORDER = 0.55  # share of the photo's border that must be plain background (catalogue style)


def to_training_aspect(image: Image.Image, ratio=0.75):
    """Pad (never stretch) a photo to the 3:4 portrait shape of every training image, using its own
    border colour. The model resizes inputs to a square, so it learned products as they look when a 3:4
    photo is squeezed; a square photo would make products look narrower than anything it saw in training
    (e.g. a T-shirt on a model starts to look like a kurta)."""
    img = image.convert("RGB")
    w, h = img.size
    if abs(w / h - ratio) < 0.02:
        return img
    a = np.asarray(img.resize((64, 64)))
    fill = tuple(int(v) for v in np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), axis=0))
    if w / h > ratio:
        nw, nh = w, round(w / ratio)
    else:
        nw, nh = round(h * ratio), h
    canvas = Image.new("RGB", (nw, nh), fill)
    canvas.paste(img, ((nw - w) // 2, (nh - h) // 2))
    return canvas


def plain_border_ratio(image: Image.Image, band=0.06, tol=28):
    """Share of pixels along the photo's edges that match the dominant edge colour.
    Catalogue shots (one product on a plain backdrop) score ~0.8-1.0; busy scenes, screenshots and
    noise score low. Softmax confidence can't detect these: networks are often 100% "sure" on junk."""
    a = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.int16)
    k = max(2, int(128 * band))
    border = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3),
                             a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    return float((np.abs(border - ref).max(axis=1) <= tol).mean())


class Checker:
    def __init__(self, ckpt_path, device=None, unsure_margin=None, min_plain_border=None):
        from pathlib import Path
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt_path, map_location=self.dev, weights_only=False)
        self.cfg = Config.from_dict(ck["config"])
        self.cfg.pretrained = False                    # all weights come from the checkpoint
        local = Path(ckpt_path).parent / "text_encoder"
        if local.exists():                             # no internet needed at serving time
            self.cfg.text_backbone, self.cfg.text_from_config = str(local), True
        self.vocab, self.threshold = ck["vocab"], ck["threshold"]
        # safety settings: measured on the test set by calibrate.py when available, defaults otherwise
        cal_path = Path(ckpt_path).parent / "calibration.json"
        cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
        self.calibrated = bool(cal)
        self.unsure_margin = unsure_margin if unsure_margin is not None else cal.get("unsure_margin", UNSURE_MARGIN)
        self.min_plain_border = (min_plain_border if min_plain_border is not None else
                                 cal.get("photo_check", {}).get("min_plain_border", MIN_PLAIN_BORDER))
        self.model = ListingChecker(self.cfg, self.vocab).to(self.dev).eval()
        self.model.load_state_dict(ck["state"])
        self.tok = AutoTokenizer.from_pretrained(self.cfg.text_backbone)
        _, self.tf = build_transforms(self.cfg.img_size)
        self.colour_words = {w for v in self.vocab["baseColour"] for w in norm_words(v)}
        self.type_words = all_type_keywords(self.vocab["articleType"])

    def _inputs(self, image, title):
        x = self.tf(to_training_aspect(image)).unsqueeze(0).to(self.dev)
        enc = self.tok(title, padding="max_length", truncation=True, max_length=self.cfg.max_len, return_tensors="pt")
        return x, enc["input_ids"].to(self.dev), enc["attention_mask"].to(self.dev)

    # ------------------------------------------------------------------ main entry point
    @torch.no_grad()
    def check(self, image: Image.Image, title: str, explain: bool = False, brand: str = None):
        """brand: words of the brand name are never read as colour/gender/type ("Red Tape" isn't red)."""
        title = tidy_title(title, brand)          # 'PInk TankTop' -> 'Pink Tank Top' before anything reads it
        x, ids, mask = self._inputs(image, title)
        out = self.model(x, ids, mask)
        score = torch.sigmoid(out["match"]).item()
        attrs = self._attributes(out)
        conflicts = self.conflicts(title, attrs, brand)

        t = attrs["articleType"]
        plain = plain_border_ratio(image)
        if plain < self.min_plain_border:
            status, reason = "unsure", ("This doesn't look like a catalogue product photo (one product on a plain "
                                        "background), which is what the model was trained on, so the result isn't "
                                        "reliable. Try a photo with a plain backdrop.")
        elif t["family_confidence"] < MIN_TYPE_CONF:
            status, reason = "unsure", ("The photo doesn't look like the catalogue-style fashion photos the model "
                                        "was trained on (one product on a plain background), so the result isn't reliable.")
        elif abs(score - self.threshold) < self.unsure_margin:
            status, reason = "unsure", "The match score is too close to the decision threshold to call either way."
        else:
            status = "match" if score >= self.threshold else "mismatch"
            reason = None

        verdict = {"match": "Looks consistent", "mismatch": "Image and title disagree", "unsure": "Not sure"}[status]
        if status == "match" and not t["label"]:
            verdict = "Probably consistent"
            reason = ("The photo and title fit together, but we're not sure exactly what kind of product this is "
                      f"(closest match: {display_name(t['value'])}, {t['confidence']:.0%}). Check the product type yourself.")
        warnings = self.subtype_warnings(title, attrs, brand) if status != "mismatch" else []
        res = {"status": status, "verdict": verdict, "type_sure": bool(t["label"]), "warnings": warnings,
               "reason": reason,
               "is_match": {"match": True, "mismatch": False, "unsure": None}[status],
               "match_score": round(score, 4), "threshold": round(self.threshold, 4),
               "photo_check": {"plain_background": round(plain, 3), "passed": plain >= self.min_plain_border},
               "predicted_attributes": attrs, "conflicts": conflicts,
               "suggested_title": None, "edits": []}
        if status == "mismatch":
            res["suggested_title"], res["edits"] = self.autofix(title, attrs, conflicts, brand)
            if res["suggested_title"] is None:
                res["reason"] = ("The image and title disagree overall, but no single detail is clear enough "
                                 "to rewrite the title safely.")
            else:   # re-check the fix with the same model, so the UI can show the score moving old -> new
                res["fixed_score"] = round(self.score(image, res["suggested_title"]), 4)
        if explain:
            with torch.enable_grad():
                res["explanation"] = self.explain(image, title, score >= self.threshold)
        return res

    @torch.no_grad()
    def score(self, image, title):
        x, ids, mask = self._inputs(image, title)
        return torch.sigmoid(self.model(x, ids, mask)["match"]).item()

    @torch.no_grad()
    def attributes(self, image):
        """Image-only predictions (no title needed): used when generating a listing from a photo."""
        x, ids, mask = self._inputs(image, "")
        return self._attributes(self.model(x, ids, mask))

    @torch.no_grad()
    def embed_texts(self, texts, batch=64):
        """Sentence embeddings from the fine-tuned text encoder (mean-pooled), L2-normalised."""
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(list(texts[i:i + batch]), padding=True, truncation=True, max_length=64, return_tensors="pt")
            e = self.model.encode_text(enc["input_ids"].to(self.dev), enc["attention_mask"].to(self.dev))
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 1))

    @torch.no_grad()
    def embed_images(self, images, batch=32):
        """Image embeddings from the CNN (pooled features), L2-normalised."""
        out = []
        for i in range(0, len(images), batch):
            x = torch.stack([self.tf(to_training_aspect(im)) for im in images[i:i + batch]]).to(self.dev)
            out.append(torch.nn.functional.normalize(self.model.encode_image(x).float(), dim=-1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 1))

    def _attributes(self, out):
        attrs = {}
        for a in self.cfg.attrs:
            p = out[a].softmax(1)[0].cpu()
            top = p.topk(min(3, len(p)))
            v, c = self.vocab[a][top.indices[0].item()], top.values[0].item()
            info = {"value": v, "confidence": round(c, 3),
                    "alternatives": [(self.vocab[a][i.item()], round(x.item(), 3))
                                     for x, i in zip(top.values[1:], top.indices[1:])]}
            if a == "articleType":
                fam = FAMILY_OF.get(v)
                members = FAMILIES.get(fam, [v])
                fc = sum(p[self.vocab[a].index(m)].item() for m in members if m in self.vocab[a])
                info.update(family=fam, family_confidence=round(fc, 3),
                            label=display_name(v) if c >= FIX_CONF else
                            (FAMILY_DISPLAY[fam] if fam and fc >= FIX_CONF else None))
            else:
                info["label"] = v if c >= FIX_CONF else None
            attrs[a] = info
        return attrs

    # ------------------------------------------------------------------ what disagrees
    def _word_fields(self, words, brand=None):
        """Which attribute each title word expresses (None = brand / other descriptive word)."""
        fields = []
        bw = [b.lower() for b in (brand or "").split()]
        # mark the brand's words wherever the full brand name appears in sequence
        skip = set()
        if bw:
            low = [w.lower().strip(",.") for w in words]
            for i in range(len(low) - len(bw) + 1):
                if low[i:i + len(bw)] == bw:
                    skip.update(range(i, i + len(bw)))
        for j, w in enumerate(words):
            if j in skip:
                fields.append(None)
                continue
            n = norm_words(w)
            n = n[0] if n else ""
            fields.append("gender" if n in GENDER_WORDS else "baseColour" if n in self.colour_words
                          else "articleType" if n in self.type_words else None)
        return fields

    def conflicts(self, title, attrs, brand=None):
        """Only confident predictions can create a conflict. Each one says what the title claims vs the photo."""
        words = title.split()
        fields = self._word_fields(words, brand)
        said = {f: " ".join(w for w, g in zip(words, fields) if g == f) for f in ("gender", "baseColour", "articleType")}
        W = set(norm_words(" ".join(w for w, f in zip(words, fields) if f is not None or not brand
                                    or w.lower() not in (brand or "").lower().split())))
        found = []

        t = attrs["articleType"]
        if t["label"]:
            agrees = bool(family_keywords(t["value"]) & W)
            if not agrees:
                found.append(self._conflict("articleType", said["articleType"], t["label"],
                                            t["family_confidence"], "product type"))

        c = attrs["baseColour"]
        if c["label"] and said["baseColour"]:
            title_colours = [v for v in self.vocab["baseColour"] if set(norm_words(v)) <= W]
            compatible = any(colours_compatible(c["value"], tc) for tc in title_colours) or \
                any(colours_compatible(alt, tc) for alt, p in c["alternatives"] if p >= 0.2 for tc in title_colours)
            if title_colours and not compatible:
                found.append(self._conflict("baseColour", said["baseColour"], c["value"], c["confidence"], "colour"))

        g = attrs["gender"]
        if g["label"] and g["value"] != "Unisex" and said["gender"]:
            title_g = {norm_words(w)[0] for w in said["gender"].split()}
            want = {"Men": {"men", "man", "men"}, "Women": {"women", "woman", "women"},
                    "Boys": {"boy", "kid"}, "Girls": {"girl", "kid"}}.get(g["value"], set())
            if not (title_g & (want | {"unisex"})):
                found.append(self._conflict("gender", said["gender"], g["value"], g["confidence"], "gender"))
        return found

    def subtype_warnings(self, title, attrs, brand=None):
        """Same family, different kind: 'Running Shoes' for a photo the model reads as casual shoes or boots.
        Not a contradiction (the model often mixes these up), so it's a warning with choices, never an auto-edit."""
        t = attrs["articleType"]
        if t["value"] not in SUBTYPE_WORDS or not t.get("family"):
            return []
        bl = (brand or "").lower().split()
        W = set(norm_words(" ".join(w for w in title.split() if w.lower() not in bl)))
        members = [m for m in FAMILIES.get(t["family"], []) if m in SUBTYPE_WORDS]
        said = [m for m in members if SUBTYPE_WORDS[m] & W]
        if not said or t["value"] in said or t["confidence"] < 0.5:
            return []
        words = sorted({w for m in said for w in SUBTYPE_WORDS[m]} & W)
        return [{"field": "subtype", "title_says": " ".join(words), "photo_shows": SUBTYPE_DISPLAY.get(t["value"], t["value"]),
                 "confidence": t["confidence"],
                 "choices": [SUBTYPE_DISPLAY.get(m, m) for m in [t["value"], *said] + [m for m in members if m not in said and m != t["value"]]],
                 "message": (f"The title says '{' '.join(words)}', but the photo looks more like "
                             f"{SUBTYPE_DISPLAY.get(t['value'], t['value']).lower()} ({t['confidence']:.0%} sure). "
                             "Check which one it is.")}]

    @staticmethod
    def _conflict(field, title_says, photo_shows, conf, label):
        msg = (f"Title says '{title_says}' but the photo looks like {photo_shows} ({conf:.0%} sure)" if title_says
               else f"Title doesn't mention the {label}; the photo looks like {photo_shows} ({conf:.0%} sure)")
        return {"field": field, "title_says": title_says or None, "photo_shows": photo_shows,
                "confidence": round(conf, 3), "message": msg}

    # ------------------------------------------------------------------ auto-fix
    def autofix(self, title, attrs, conflicts, brand=None):
        """Edit only the parts of the title that confidently contradict the photo; keep the seller's other
        words (brand, 'Slim Fit', 'Running'...) where they were. Returns (title or None, list of edits)."""
        words = title.split()
        fields = self._word_fields(words, brand)
        edits = []
        insert_at = {"gender": 1 if words and fields[0] is None else 0, "baseColour": None, "articleType": None}
        for c in sorted(conflicts, key=lambda c: ["gender", "baseColour", "articleType"].index(c["field"])):
            f, new = c["field"], c["photo_shows"]
            idx = [i for i, g in enumerate(fields) if g == f]
            if idx:
                old = " ".join(words[i] for i in idx)
                pos = idx[0]
                for i in reversed(idx):
                    del words[i]; del fields[i]
            else:
                old = None
                pos = len(words) if f == "articleType" else (insert_at[f] if f == "gender" else
                      next((i + 1 for i, g in enumerate(fields) if g == "gender"), insert_at["gender"]))
            new_words = new.split()
            words[pos:pos] = new_words
            fields[pos:pos] = [f] * len(new_words)
            edits.append({"field": f, "from": old, "to": new, "reason": c["message"]})
        if not edits:
            return None, []
        return " ".join(words), edits

    # ------------------------------------------------------------------ explainability
    def explain(self, image, title, is_match):
        """Grad-CAM on the CNN's last conv block + gradient×input saliency on title tokens."""
        m = self.model
        x, ids, mask = self._inputs(image, title)
        acts, grads = {}, {}
        h1 = m.cam_layer.register_forward_hook(lambda _, __, o: acts.__setitem__("a", o))
        h2 = m.cam_layer.register_full_backward_hook(lambda _, __, go: grads.__setitem__("g", go[0]))
        emb = m.txt_enc.get_input_embeddings()(ids).detach().requires_grad_(True)
        try:
            logit = m(x, attention_mask=mask, inputs_embeds=emb)["match"][0]
            target = logit if is_match else -logit        # explain the decision that was made
            m.zero_grad(); target.backward()
        finally:
            h1.remove(); h2.remove()
        a, g = acts["a"][0], grads["g"][0]
        cam = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0)).detach().cpu().numpy()
        cam = cam / (cam.max() + 1e-8)
        heat = Image.fromarray(np.uint8(cam * 255)).resize(image.size, Image.BILINEAR)
        overlay = _overlay(image.convert("RGB"), np.asarray(heat) / 255.0)

        sal = (emb.grad[0] * emb[0]).sum(-1).abs().detach().cpu().numpy()
        toks = self.tok.convert_ids_to_tokens(ids[0].tolist())
        words = _merge_wordpieces([(t, s) for t, s, k in zip(toks, sal, mask[0].tolist())
                                   if k and t not in ("[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>")])
        mx = max((s for _, s in words), default=1) or 1
        buf = io.BytesIO(); overlay.save(buf, format="PNG")
        return {"heatmap_png_base64": base64.b64encode(buf.getvalue()).decode(),
                "token_importance": [(w, round(float(s / mx), 3)) for w, s in words]}


def _overlay(img, cam, alpha=0.45):
    import matplotlib.cm as cm
    col = cm.jet(cam)[..., :3]
    out = (1 - alpha) * np.asarray(img) / 255.0 + alpha * col
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def _merge_wordpieces(pairs):
    words = []
    for t, s in pairs:
        if t.startswith("##") and words:
            words[-1] = (words[-1][0] + t[2:], words[-1][1] + s)
        else:
            words.append((t.lstrip("Ġ▁"), s))
    return words


if __name__ == "__main__":
    import json
    ckpt, img, title = sys.argv[1:4]
    r = Checker(ckpt).check(Image.open(img), title)
    print(json.dumps(r, indent=2, ensure_ascii=False))
