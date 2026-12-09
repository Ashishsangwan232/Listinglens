"""End-to-end smoke test on a tiny synthetic dataset — runs offline on CPU in about a minute.
Checks that EDA, training, evaluation, baselines (rule), comparison, prediction, auto-fix,
explanations and the API all work together.

    pytest -q tests/        (or: python tests/test_pipeline.py)
"""
import io
import os
import json
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TYPES = {"Tshirts": ("Apparel", "rect"), "Casual Shoes": ("Footwear", "ellipse"), "Watches": ("Accessories", "circle")}
COLOURS = {"Black": (20, 20, 20), "Red": (200, 30, 30), "Navy Blue": (20, 30, 110)}
GENDERS = ["Men", "Women"]
BRANDS = ["Puma", "Nike", "Fossil", "Roadster"]


def make_dataset(root: Path, n=180):
    (root / "images").mkdir(parents=True, exist_ok=True)
    rng, rows = random.Random(0), []
    for i in range(n):
        t, c, g, b = rng.choice(list(TYPES)), rng.choice(list(COLOURS)), rng.choice(GENDERS), rng.choice(BRANDS)
        im = Image.new("RGB", (60, 80), "white"); d = ImageDraw.Draw(im)
        box = (10 + rng.randint(0, 5), 15, 50, 65)
        {"rect": d.rectangle, "ellipse": d.ellipse, "circle": d.ellipse}[TYPES[t][1]](
            box if TYPES[t][1] != "circle" else (15, 25, 45, 55), fill=COLOURS[c])
        if g == "Women":
            d.polygon([(30, 5), (25, 14), (35, 14)], fill=(240, 120, 180))
        im.save(root / "images" / f"{i}.jpg")
        rows.append({"id": i, "gender": g, "masterCategory": TYPES[t][0], "subCategory": "x", "articleType": t,
                     "baseColour": c, "season": "Summer", "year": 2020, "usage": "Casual",
                     "productDisplayName": f"{b} {g} {c} {t}"})
    pd.DataFrame(rows).to_csv(root / "styles.csv", index=False)


def make_tiny_text_model(path: Path):
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertModel
    words = sorted({w.lower() for t in list(TYPES) + list(COLOURS) + GENDERS + BRANDS for w in t.split()})
    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words))
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    DistilBertModel(DistilBertConfig(vocab_size=5 + len(words), dim=32, hidden_dim=64, n_layers=1, n_heads=2)
                    ).save_pretrained(path)


def _tiny_video(seconds=3):
    """A 3-second MP4 with a moving dark shape and a tone, made with PyAV."""
    import av
    import numpy as np
    buf = io.BytesIO()
    out = av.open(buf, "w", format="mp4")
    vs = out.add_stream("libx264", rate=10); vs.width, vs.height, vs.pix_fmt = 160, 120, "yuv420p"
    au = out.add_stream("aac", rate=16000)
    for i in range(seconds * 10):
        a = np.full((120, 160, 3), 235, np.uint8); a[40:90, 30 + i:90 + i] = 25
        for pk in vs.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
            out.mux(pk)
    for pk in vs.encode():
        out.mux(pk)
    tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(16000 * seconds) / 16000)).astype(np.float32)
    for k in range(0, len(tone), 1024):
        fr = av.AudioFrame.from_ndarray(tone[k:k + 1024].reshape(1, -1), format="flt", layout="mono"); fr.sample_rate = 16000
        for pk in au.encode(fr):
            out.mux(pk)
    for pk in au.encode():
        out.mux(pk)
    out.close()
    return buf.getvalue()


def test_end_to_end(tmp_path=None):
    import os
    tmp = Path(tmp_path or "/tmp/lc_test")
    data, txt, runs = tmp / "data", tmp / "tiny_bert", tmp / "runs"
    make_dataset(data); make_tiny_text_model(txt)
    os.chdir(tmp)
    common = ["--data_dir", str(data), "--text_backbone", str(txt), "--out_dir", str(runs),
              "--image_backbone", "mobilenet_v3_small", "--pretrained", "false", "--img_size", "64",
              "--min_class_count", "5", "--batch_size", "16", "--num_workers", "0", "--epochs", "2"]

    import reviews as reviews_mod          # Amazon's 2024+ review layout (no review-body; text in reviewRichContentContainer)
    amz = ('<span id="acrPopover" title="3.8 out of 5 stars"></span><span id="acrCustomerReviewText">(164)</span>'
           '<div data-hook="review"><i data-hook="review-star-rating"><span>2 out of 5 stars</span></i>'
           '<h5 data-hook="reviewTitle">Color don\u2019t like</h5><span data-hook="review-date">Reviewed in India on 22 October 2026</span>'
           '<div data-hook="reviewText"><div class="a-hidden">Brief content visible, double tap to read full content.</div>'
           '<div data-hook="reviewRichContentContainer"><p><span>Not as shown in the picture.</span></p></div>'
           '<div data-hook="reviewExpandButtonContainer"><span class="a-see-more">Read more</span></div></div>'
           '<img data-hook="review-image-tile" src="https://m.media-amazon.com/images/W/X-T4/images/I/51abc._SY500_.jpg"></div>')
    rv, summ = reviews_mod.from_html(amz)
    assert summ == {"rating": 3.8, "count": 164} and len(rv) == 1, (summ, rv)
    assert rv[0]["text"] == "Color don\u2019t like. Not as shown in the picture." and rv[0]["rating"] == 2.0, rv
    assert rv[0]["images"] == ["https://m.media-amazon.com/images/I/51abc.jpg"], rv[0]["images"]
    assert reviews_mod.lexicon_score(rv[0]["text"]) < 0
    assert reviews_mod.analyse([], {"rating": 3.8, "count": 164})["verdict_id"] == "rating_only"

    import eda
    eda.main(common)
    assert (tmp / "reports/eda/summary.json").exists()

    import train
    m = train.main(common + ["--run_name", "main"])
    for k in ("mismatch_f1", "pr_auc_mismatch", "recall_category", "articleType_acc", "latency_ms"):
        assert k in m, k
    for f in ("best.pt", "metrics.json", "report.txt", "confusion_matrix.png", "roc_pr_curves.png",
              "curves.png", "history.csv", "splits.json", "text_encoder/config.json"):
        assert (runs / "main" / f).exists(), f
    train.main(common + ["--run_name", "concat_frozen", "--fusion", "concat", "--freeze_backbones", "true", "--epochs", "1"])

    import baselines
    baselines.main(["--run_name", "main", "--out_dir", str(runs), "--which", "rule"])
    assert (runs / "baseline_rule/metrics.json").exists()

    import compare
    compare.main(str(runs))
    assert (runs / "results.csv").exists() and len(pd.read_csv(runs / "results.csv")) == 3

    from predict import Checker
    ck = Checker(runs / "main" / "best.pt", device="cpu")
    img = Image.open(data / "images" / "0.jpg")
    r = ck.check(img, "Puma Women Red Watches", explain=True)
    assert 0 <= r["match_score"] <= 1 and "predicted_attributes" in r
    assert r["explanation"]["heatmap_png_base64"] and r["explanation"]["token_importance"]
    assert r["status"] in ("match", "mismatch", "unsure") and "photo_check" in r
    attrs = {"articleType": {"value": "Tshirts", "confidence": 0.9, "alternatives": [], "family": "Tops",
                             "family_confidence": 0.95, "label": "T-shirt"},
             "baseColour": {"value": "Black", "confidence": 0.9, "alternatives": [], "label": "Black"},
             "gender": {"value": "Men", "confidence": 0.9, "alternatives": [], "label": "Men"}}
    title = "Puma Women Red Watches"
    fix, edits = ck.autofix(title, attrs, ck.conflicts(title, attrs))
    assert fix == "Puma Men Black T-shirt" and len(edits) == 3, (fix, edits)
    ok_title = "Puma Men Black Polo Tshirt"
    assert ck.conflicts(ok_title, attrs) == [] and ck.autofix(ok_title, attrs, [])[0] is None
    import calibrate
    calibrate.main(["--run_name", "main", "--out_dir", str(runs)])
    assert Checker(runs / "main" / "best.pt", device="cpu").calibrated

    os.environ["MODEL_PATH"] = str(runs / "main" / "best.pt")
    import shutil
    shutil.rmtree(tmp / "appdata", ignore_errors=True)      # start from an empty accounts database
    os.environ["DATA_DIR"] = str(tmp / "appdata")           # throwaway accounts database
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient
    import app.main as api
    api.MODEL_PATH = os.environ["MODEL_PATH"]
    import store
    store.DATA, store.DB, store.UPLOADS, store._db = tmp / "appdata", tmp / "appdata" / "app.db", tmp / "appdata" / "uploads", None
    with TestClient(api.app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.post("/check", files={"image": ("a.jpg", b"x", "image/jpeg")}, data={"title": "x"}).status_code == 401
        assert c.post("/api/signup", json={"email": "t@example.com", "password": "password123", "role": "seller"}).status_code == 200
        L = {"title": "Puma Men Black Running Shoes", "brand": "Puma", "description": "100% waterproof shoes.",
             "category": "Sports Shoes", "specs": {"water_resistance": "Water-resistant"}}
        b0 = io.BytesIO(); img.save(b0, "JPEG")
        au = c.post("/api/audit", data={"listing": json.dumps(L)}, files=[("images", ("a.jpg", b0.getvalue(), "image/jpeg"))]).json()
        assert 0 <= au["score"] <= 100 and au["status"] in ("healthy", "needs_improvement", "critical")
        assert any(x["id"] == "claim_waterproof" for x in au["issues"])
        op = c.post("/api/optimize", json={"audit_id": au["audit_id"], "use_gemini": False}).json()
        assert op["suggestions"] and "score" in op["improved"]
        assert c.post("/api/simulate", json={"audit_id": au["audit_id"], "listing": op["improved_listing"]}).status_code == 200
        cp = c.post("/api/competitors", json={"audit_id": au["audit_id"], "competitors": [{"text": "Nike Men Black Running Shoes ₹2,999\n- Mesh upper\nMaterial: Mesh"}]})
        assert cp.status_code == 200 and cp.json()["pricing"] is not None
        assert c.post("/api/duplicates").status_code == 200 and c.get("/api/overview").json()["listings"] == 1
        c.post("/api/competitors", json={"audit_id": au["audit_id"], "competitors": [{"name": "Nike", "text": "Nike Men Black Running Shoes ₹2,499 50% off\nOut of stock"}]})
        dash = c.get("/api/competitors/dashboard").json()
        assert dash["kpis"]["competitors"] >= 1 and dash["items"]
        rt = c.post("/api/retailers", data={"audit_id": str(au["audit_id"]), "retailers": json.dumps(
            [{"name": "Shop A", "text": "Nike Men Black Running Shoes\n- Mesh upper", "image_count": 3}])})
        assert rt.status_code == 200, rt.text
        assert 0 <= rt.json()["retailers"][0]["overall"] <= 100
        rs = c.post("/api/gallery/rescore", json={"quality": 30, "kinds": ["main", "close-up", "lifestyle"]})
        assert rs.status_code == 200 and 0 <= rs.json()["score"] <= 100
        assert c.post("/api/gallery/rescore", json={"quality": 30, "kinds": ["nonsense"]}).status_code == 422
        st = c.get("/api/ai-status").json()
        assert st["text"] in ("no_key", "connected", "busy", "bad_key", "offline")
        ans = c.post("/api/assistant", json={"question": "What should I fix first?", "page": "audit", "context": {"score": 50}}).json()
        assert ans["answer"] and ans["engine"] in ("offline", "gemini")
        sh = c.post("/api/shop/analyse", data={"title": "Nike Men Black Running Shoes", "price": "199", "mrp": "4999",
                                                 "reviews": "Fake product, not original. 1 star\n\nSize runs small, sole came off. 2 out of 5\n\nGood quality, comfortable. 5 out of 5"})
        assert sh.status_code == 200, sh.text
        shj = sh.json()
        assert 0 <= shj["trust"]["score"] <= 100 and shj["reviews"]["available"] and shj["price"]["flags"] and shj["questions"]
        # review photos and videos: one "customer photo" is the listing photo itself (seller's photo reused)
        rp = io.BytesIO(); Image.new("RGB", (300, 240), (150, 120, 90)).save(rp, "JPEG")
        mfiles = [("listing_image", ("l.jpg", b0.getvalue(), "image/jpeg")),
                  ("review_media_files", ("same.jpg", b0.getvalue(), "image/jpeg")),
                  ("review_media_files", ("mine.jpg", rp.getvalue(), "image/jpeg"))]
        try:
            import av  # noqa: F401  (comes with faster-whisper)
            mfiles.append(("review_media_files", ("clip.mp4", _tiny_video(), "video/mp4")))
        except ImportError:
            print("PyAV not installed: skipped review-video test")
        md = c.post("/api/shop/analyse", data={"title": "Puma Men Black Running Shoes", "reviews": "Good shoes. 5 out of 5"}, files=mfiles)
        assert md.status_code == 200, md.text
        mj = md.json()["media"]
        assert mj["available"] and mj["photos"] == 2 and mj["counts"]["stock"] == 1 and mj["verdict"], mj.get("counts")
        assert all(it["thumb"] for it in mj["items"])
        if len(mfiles) == 4:
            v = [it for it in mj["items"] if it["kind"] == "video"][0]
            assert v["frames_checked"] >= 2 and v["frames"] and "speech" in v, v
        bj = c.post("/api/bulk", files={"file": ("l.csv", b"title,brand\nPuma Men Black Shoes,Puma\nBest Shoes SALE,\n", "text/csv")}).json()
        import time as _t
        while (st := c.get(f"/api/bulk/{bj['job']}").json())["state"] == "running":
            _t.sleep(0.2)
        assert st["state"] == "done" and st["results"]["count"] == 2
        assert c.get(f"/api/bulk/{bj['job']}/report.xlsx").status_code == 200
        buf = io.BytesIO(); img.save(buf, "JPEG")
        res = c.post("/check", files={"image": ("a.jpg", buf.getvalue(), "image/jpeg")},
                     data={"title": "Nike Men Black Tshirts", "explain": "true"})
        assert res.status_code == 200, res.text
        assert c.post("/check", files={"image": ("a.txt", b"nope", "text/plain")},
                      data={"title": "x"}).status_code == 422
        gen = c.post("/generate", files={"image": ("a.jpg", buf.getvalue(), "image/jpeg")},
                     data={"hints": "brand: Puma", "enhance_photo": "false", "engine": "template"})
        assert gen.status_code == 200, gen.text
        g = gen.json()
        assert g["listing"]["engine"] == "template" and g["listing"]["title"].startswith("Puma") and g["validation"]
        assert c.get("/config").json()["listing_engine"] in ("gemini", "template")
        try:
            import rembg  # noqa: F401  (optional: photo clean-up needs it and downloads its model once)
            big = Image.new("RGB", (400, 400), (150, 110, 70)); ImageDraw.Draw(big).ellipse((120, 140, 280, 300), fill=(20, 20, 160))
            b2 = io.BytesIO(); big.save(b2, "JPEG")
            en = c.post("/enhance", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")}, data={"style": "studio"})
            assert en.status_code == 200 and set(en.json()["images"]) == {"square", "portrait"}, en.text
            assert en.json()["stats"]["colour_preserved"]
            sh = c.post("/check", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")},
                        data={"title": "Nike Men Blue Watches", "clean_photo": "true", "explain": "false"})
            assert sh.status_code == 200 and "checked_image" in sh.json(), sh.text
            sty = c.post("/api/studio/styled", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")}, data={"style": "podium", "colour": "sky"})
            assert sty.status_code == 200 and sty.json()["image"], sty.text
            inf = c.post("/api/studio/infographic", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")},
                         data={"title": "Blue Watch", "features": json.dumps(["Steel case", "50 m water resistant"])})
            assert inf.status_code == 200, inf.text
            ad = c.post(f"/api/audit/{au['audit_id']}/add-images", json={"names": [sty.json()["name"], inf.json()["name"]]})
            assert ad.status_code == 200 and "gallery" in ad.json(), ad.text
            if not os.getenv("GEMINI_API_KEY"):
                assert c.post("/api/studio/ai-scene", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")}).status_code == 502
            sc = c.post("/api/studio/scene", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")}, data={"scene": "wood"})
            assert sc.status_code == 200 and sc.json()["images"][0]["label"].startswith("Scene"), sc.text
            en = c.post("/enhance", files={"image": ("b.jpg", b2.getvalue(), "image/jpeg")}, data={"style": "white"})
            assert en.status_code == 200 and en.json()["verdict"], en.text
        except ImportError:
            print("rembg not installed: skipped photo clean-up test")
        for path in ("/shop", "/sell"):
            assert c.get(path).status_code == 200
        page = c.get("/")
        assert "ListingLens" in page.text and "…" in page.text and "5–20" in page.text and "charset=utf-8" in page.headers["content-type"]
    print("\nALL CHECKS PASSED\n", json.dumps({k: m[k] for k in ("mismatch_f1", "pr_auc_mismatch")}, indent=1))


if __name__ == "__main__":
    test_end_to_end()
