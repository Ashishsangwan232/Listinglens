"""Is this product photo a real photograph, or AI-generated?

No single test is reliable, so several independent signals are combined and the answer is always one of
"Likely real", "Possibly AI-generated" or "Can't tell", with the reasons shown:

  1. Metadata the file carries: Content Credentials (C2PA) / IPTC "trained algorithmic media" tags, generator
     names written by AI tools (Stable Diffusion parameters, Midjourney, DALL-E, Firefly...), or camera
     EXIF data (make, model, exposure), which AI images almost never have. Marketplaces often strip metadata,
     so missing EXIF on its own proves nothing.
  2. Pixel statistics: real camera photos carry sensor noise that is fairly even across flat areas, while
     many generated images are unnaturally clean, and upsampling layers in image generators can leave a faint
     periodic grid in the high-frequency spectrum.
  3. Optional trained detectors, used when present:
       - our own CNN (EfficientNet-B0 fine-tuned on real vs AI-generated images with
         notebooks/train_ai_detector_kaggle.ipynb), loaded from runs/ai_detector/best.pt
       - a Hugging Face image classifier named in AI_DETECTOR_MODEL (downloaded on first use)
A detector is never used to accuse a seller: the result is a probability with an explicit "can't tell" band.
"""
import io
import os
import re
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

GENERATOR_MARKERS = [
    ("stable diffusion", "Stable Diffusion"), ("sd-metadata", "Stable Diffusion"), ("comfyui", "ComfyUI"),
    ("automatic1111", "Stable Diffusion (AUTOMATIC1111)"), ("midjourney", "Midjourney"), ("dall-e", "DALL·E"),
    ("dall·e", "DALL·E"), ("openai", "OpenAI"), ("firefly", "Adobe Firefly"), ("novelai", "NovelAI"),
    ("leonardo.ai", "Leonardo"), ("ideogram", "Ideogram"), ("imagen", "Google Imagen"), ("gemini", "Google Gemini"),
    ("trainedalgorithmicmedia", "IPTC 'AI-generated' tag"), ("compositewithtrainedalgorithmicmedia", "IPTC 'AI-edited' tag"),
    ("flux", "FLUX"), ("dreamstudio", "DreamStudio"), ("bing image creator", "Bing Image Creator"),
]


def metadata_signals(raw: bytes, img: Image.Image):
    """(points towards AI: -1..1, list of findings)."""
    found, score = [], 0.0
    low = raw[:2_000_000].lower()
    text_chunks = " ".join(f"{k}={v}" for k, v in (img.info or {}).items() if isinstance(v, (str, bytes)))[:20000].lower()
    blob = low.decode("latin-1", "ignore") + " " + text_chunks
    for marker, name in GENERATOR_MARKERS:
        if marker in blob:
            found.append({"signal": "metadata", "weight": "strong", "towards": "ai",
                          "text": f"The file says it was made with {name}."})
            score += 0.9
            break
    if b"c2pa" in low or b"jumb" in low:
        found.append({"signal": "metadata", "weight": "info", "towards": "neutral",
                      "text": "The file has Content Credentials (C2PA). They record how the image was made; "
                              "check them at contentcredentials.org/verify."})
    if "parameters" in (img.info or {}) and ("steps:" in str(img.info.get("parameters")).lower()):
        found.append({"signal": "metadata", "weight": "strong", "towards": "ai",
                      "text": "The file contains image-generator settings (prompt, steps, sampler)."})
        score += 0.6
    try:
        exif = img.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        tags.update({ExifTags.TAGS.get(k, k): v for k, v in ifd.items()})
    except Exception:
        tags = {}
    cam = " ".join(str(tags[k]) for k in ("Make", "Model") if tags.get(k)).strip()
    if cam and any(tags.get(k) for k in ("ExposureTime", "FNumber", "ISOSpeedRatings", "PhotographicSensitivity", "FocalLength")):
        found.append({"signal": "metadata", "weight": "medium", "towards": "real",
                      "text": f"Camera details are present ({cam}, with exposure settings)."})
        score -= 0.45
    sw = str(tags.get("Software", "")).lower()
    if sw and any(m in sw for m, _ in GENERATOR_MARKERS):
        found.append({"signal": "metadata", "weight": "strong", "towards": "ai", "text": f"Editing software: {tags.get('Software')}."})
        score += 0.6
    if not cam and not found:
        found.append({"signal": "metadata", "weight": "info", "towards": "neutral",
                      "text": "No camera or generator details in the file. Marketplaces usually remove them, so this proves nothing."})
    return max(-1.0, min(1.0, score)), found


def pixel_signals(img: Image.Image):
    """(points towards AI: -1..1, findings, raw stats). Weak on their own; they only nudge the result."""
    from scipy import ndimage
    g = ImageOps.exif_transpose(img).convert("L")
    g.thumbnail((1024, 1024))
    a = np.asarray(g, dtype=np.float32)
    found, score = [], 0.0
    if min(a.shape) < 128:
        return 0.0, [{"signal": "pixels", "weight": "info", "towards": "neutral",
                      "text": "The image is too small to analyse its pixels."}], {}
    resid = a - ndimage.median_filter(a, 3)                      # high-frequency residual (noise + fine detail)
    local_var = ndimage.uniform_filter(a, 7)
    local_var = ndimage.uniform_filter(a * a, 7) - local_var ** 2
    flat = local_var < np.percentile(local_var, 30)               # smooth areas: there should still be sensor noise
    noise = float(resid[flat].std()) if flat.sum() > 500 else float(resid.std())
    # periodic grid in the spectrum of the residual (up-sampling artefacts): energy at N/8, N/4 frequencies
    F = np.abs(np.fft.fftshift(np.fft.fft2(resid[:512, :512] if min(resid.shape) >= 512 else resid)))
    h, w = F.shape
    cy, cx = h // 2, w // 2
    F[cy - 2:cy + 3, cx - 2:cx + 3] = 0
    base = np.median(F) + 1e-6
    peaks = []
    for k in (4, 8):
        for (dy, dx) in ((0, w // k), (h // k, 0), (h // k, w // k)):
            y, x = cy + dy, cx + dx
            if 1 <= y < h - 1 and 1 <= x < w - 1:
                peaks.append(F[y - 1:y + 2, x - 1:x + 2].max() / base)
    grid = float(max(peaks)) if peaks else 0.0
    stats = {"noise_level": round(noise, 2), "grid_peak": round(grid, 1)}
    if noise < 0.35:
        found.append({"signal": "pixels", "weight": "weak", "towards": "ai",
                      "text": "Very little sensor noise in smooth areas. Generated images are often this clean, but so are "
                              "heavily edited or compressed photos."})
        score += 0.25
    elif noise > 1.2:
        found.append({"signal": "pixels", "weight": "weak", "towards": "real",
                      "text": "Natural-looking sensor noise in smooth areas, typical of a camera photo."})
        score -= 0.2
    if grid > 40:
        found.append({"signal": "pixels", "weight": "weak", "towards": "ai",
                      "text": "A faint regular grid pattern in the fine detail, which some image generators leave behind."})
        score += 0.25
    return max(-1.0, min(1.0, score)), found, stats


_own, _hf = None, None


def _own_detector():
    """Our fine-tuned CNN, if trained (runs/ai_detector/best.pt)."""
    global _own
    if _own is not None:
        return _own or None
    p = Path(os.getenv("AI_DETECTOR_PATH", Path(__file__).resolve().parent.parent / "runs" / "ai_detector" / "best.pt"))
    if not p.exists():
        _own = False; return None
    try:
        import torch
        from torchvision import models, transforms
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 1)
        m.load_state_dict(ck["model"]); m.eval()
        tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        _own = (m, tf, ck.get("metrics", {}))
    except Exception as e:
        print(f"[ai_image] own detector not loaded: {e.__class__.__name__}: {e}")
        _own = False
    return _own or None


def _hf_detector():
    global _hf
    if _hf is not None:
        return _hf or None
    name = os.getenv("AI_DETECTOR_MODEL")
    if not name:
        _hf = False; return None
    try:
        from transformers import pipeline
        _hf = pipeline("image-classification", model=name)
    except Exception as e:
        print(f"[ai_image] {name} not loaded: {e.__class__.__name__}")
        _hf = False
    return _hf or None


def detector_signals(img):
    """(probability AI 0..1 or None, findings)."""
    probs, found = [], []
    own = _own_detector()
    if own:
        import torch
        m, tf, met = own
        with torch.no_grad():
            p = torch.sigmoid(m(tf(img.convert("RGB")).unsqueeze(0))).item()
        probs.append(p)
        acc = f" (test accuracy {met['accuracy']:.0%})" if met.get("accuracy") else ""
        found.append({"signal": "model", "weight": "medium", "towards": "ai" if p >= 0.5 else "real",
                      "text": f"Our AI-image detector{acc} gives {p:.0%} for AI-generated."})
    hf = _hf_detector()
    if hf:
        res = hf(img.convert("RGB"))
        ai = next((r["score"] for r in res if re.search(r"ai|fake|artificial|generated|synthetic", r["label"], re.I)), None)
        if ai is None:
            real = next((r["score"] for r in res if re.search(r"real|human|natural", r["label"], re.I)), None)
            ai = 1 - real if real is not None else None
        if ai is not None:
            probs.append(ai)
            found.append({"signal": "model", "weight": "medium", "towards": "ai" if ai >= 0.5 else "real",
                          "text": f"Pretrained detector ({os.getenv('AI_DETECTOR_MODEL')}) gives {ai:.0%} for AI-generated."})
    return (sum(probs) / len(probs) if probs else None), found


def analyse(raw: bytes, img: Image.Image = None):
    img = img or Image.open(io.BytesIO(raw))
    m_score, m_found = metadata_signals(raw, img)
    p_score, p_found, stats = pixel_signals(img)
    d_prob, d_found = detector_signals(img)
    # combine: detector probability (if any) + metadata (strongest evidence) + pixel nudges
    logit = 2.4 * m_score + 1.2 * p_score
    if d_prob is not None:
        d_prob = min(max(d_prob, 1e-3), 1 - 1e-3)
        logit += 1.6 * np.log(d_prob / (1 - d_prob))
    prob = float(1 / (1 + np.exp(-logit)))
    strong_ai = any(f["weight"] == "strong" and f["towards"] == "ai" for f in m_found)
    has_model = d_prob is not None
    if strong_ai or prob >= 0.8:
        verdict, vid = "Possibly AI-generated", "ai"
    elif prob <= 0.3 and (has_model or m_score < 0):
        verdict, vid = "Likely real", "real"
    else:
        verdict, vid = "Can't tell", "unsure"
    note = ("Evidence in the file itself." if strong_ai else
            "Based on several weak signals; AI-image detectors make mistakes, especially on compressed marketplace photos."
            if vid != "unsure" else
            "Not enough evidence either way. Compressed marketplace photos often hide the clues.")
    if not has_model:
        note += " A trained detector isn't installed, so this relies on file data and pixel statistics only."
    return {"verdict": verdict, "verdict_id": vid, "probability_ai": round(prob, 3), "signals": m_found + d_found + p_found,
            "stats": stats, "detector_used": has_model, "note": note}
