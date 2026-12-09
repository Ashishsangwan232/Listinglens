# ListingLens — multimodal image–title mismatch detection for e-commerce

Marketplaces lose sales and trust when a product's photo and its title disagree (a sandal listed as
"sports shoes", a black shirt listed as "navy blue"). This project detects such listings automatically,
explains why, and suggests a corrected title. You can check a listing by uploading it or by pasting a product link.

**CNN** (EfficientNet-B0) reads the photo · **NLP** (DistilBERT) reads the title · a **fusion network** decides whether they agree.

```
 photo ─► EfficientNet-B0 ─► proj ─┐
                │                  ├─► [i, t, i·t, |i−t|] ─► MLP ─► P(match)
 title ─► DistilBERT (mean-pool) ─► proj ─┘
                └─► attribute heads: product type · colour · gender ─► conflicts + suggested title
```

## Results (test set, threshold chosen on validation)

Test set: 6,217 unseen products, giving 12,434 image–title pairs (half correct, half mismatched). The decision threshold was chosen on validation. Latency was measured at batch size 1 on a T4 GPU.

| Model | Mismatch F1 | PR-AUC | ROC-AUC | Catches category / colour / gender errors | Params | Latency |
|---|---|---|---|---|---|---|
| **EfficientNet-B0 + DistilBERT, full fusion (ours)** | **0.943** | **0.987** | **0.986** | 96.3% / 86.5% / 94.7% | 71M | 12.9 ms |
| ResNet-50 + BERT-base | 0.940 | 0.984 | 0.983 | 96.5% / 88.8% / 96.5% | 134M | 15.8 ms |
| Ablation: concat fusion | 0.929 | 0.981 | 0.979 | 94.6% / 88.3% / 95.4% | 71M | 12.3 ms |
| Ablation: frozen backbones | 0.810 | 0.916 | 0.898 | 90.1% / 60.1% / 84.1% | 71M | 13.1 ms |
| Baseline: CLIP zero-shot | 0.847 | 0.929 | 0.926 | 97.3% / 73.6% / 80.3% | – | – |
| Baseline: rule-based | 0.825 | 0.807 | 0.864 | 94.0% / 76.8% / 95.5% | – | – |

**Key findings**
* The trained fusion model beats both baselines by a wide margin: mismatch F1 0.943 vs 0.847 (CLIP) and 0.825 (rules).
* The agreement-aware fusion ([i, t, i·t, |i−t|]) beats plain concatenation (F1 0.943 vs 0.929), so the design choice is justified.
* Fine-tuning is essential: frozen pretrained features drop F1 to 0.810, and colour-error recall falls from 86% to 60%.
* ResNet-50 + BERT is no better overall, despite being nearly twice the size (537 MB vs 286 MB) and 22% slower. That's why the smaller model was chosen.
* Colour is the weak spot. Colour-error recall is the lowest of the three error types, and colour attribute accuracy is 70%, because visually close or rare shades (beige/cream, tan/bronze/copper) are hard to tell apart and colours are heavily imbalanced (156:1).

## Data & methodology

* **Dataset:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), about 44k products with photo, title and attributes.
* **Cleaning:** drops rows with missing fields and products without images; removes classes with fewer than 50 products (rare-class filter repeated until stable).
* **Leakage-safe split (72/14/14):** stratified by product type and **grouped by title**, so identical titles never sit on both sides of a split. Negatives are only drawn from within the same split.
* **Realistic negatives:** no dataset labels "bad listings", so mismatches are generated in three kinds:
  * *category* — title of a different product type (70% from the same master category, which makes them hard negatives)
  * *colour* — same type, different colour, used only when the wrong title explicitly states its colour
  * *gender* — same type, different gender, used only when the wrong title explicitly states it

  New training negatives are sampled every epoch. Validation and test pairs are fixed with seeds.
* **Training:** AdamW with separate learning rates for the CNN, the transformer and the heads; cosine schedule with warm-up; mixed precision; gradient clipping; label smoothing on attributes; early stopping on validation PR-AUC.
* **Evaluation:** "mismatch" is treated as the positive class (it's what we want to catch). Reports precision, recall, F1, PR-AUC, ROC-AUC, recall broken down by error type, attribute accuracy and macro-F1, confusion matrix, curves, model size, and latency at batch size 1. The decision threshold is tuned on validation and only then applied to test.
* **Explainability:** Grad-CAM on the CNN's last conv block, plus gradient×input saliency on title words.

## What the app does

**Accounts.** Shoppers and sellers sign up and log in. Passwords are stored as salted PBKDF2-SHA256 hashes, sessions use HttpOnly cookies, and each account's history and photos are private to it. Shoppers can't open seller tools.

**Shopper portal (`/shop`): "Is this listing what it claims to be, and is it worth buying?"** Paste a product link (or type the details), optionally paste some reviews, and get one report:
* **Photo vs title**: our trained CNN+NLP model, with a Grad-CAM heatmap.
* **What reviews say**: sentiment by topic (size & fit, quality, colour, comfort, delivery, value, genuine product) for English, Hindi and Hinglish; **suspicious-review signals** (near-identical reviews, bursts on one day, generic one-liners, star ratings that contradict the text); a *Looks worth buying / Think twice / Probably avoid* verdict with reasons and example reviews.
* **Is the photo real or AI-generated?**: file metadata (generator tags, Content Credentials, camera EXIF), pixel statistics (sensor noise, upsampling grid) and, when installed, a trained detector. Always *Likely real / Possibly AI-generated / Can't tell*, never an accusation.
* **Photo reuse**: the same photo seen on another listing checked in the app (CNN embedding match).
* **Price sanity** (discounts of 65–80%+, price above MRP, implausibly cheap branded goods) and **claim checks** ("genuine leather" with PU in the details).
* A **trust score out of 100**, a recommendation, and **questions to ask the seller**. Saved checks can be compared side by side.
* **Customer photos & videos**: photos attached to reviews on the page (picked up automatically with the ⭐ bookmark) and any review photos or videos the shopper adds. Each one is checked for: what it shows (the product, the parcel, a receipt, a screenshot); whether it's the same product as the listing (CLIP image similarity plus our model's type and colour reading); visible damage (torn, broken, stained, peeling, sole coming off, crushed box: CLIP zero-shot); the seller's own catalogue photo passed off as a customer photo; AI-made photos; and 4–5★ reviews whose own photo shows a problem. Each photo gets heatmaps (occlusion sensitivity: hide each part, measure the score drop) for *where it sees damage* and *what matches the listing*. Videos are checked frame by frame (8 frames), and what the customer says is turned into English text with Whisper and read by the review sentiment model.
* **After it arrived**: photograph the item you received and compare it with the listing.
It checks consistency and signals, **not** whether a branded product is original.

**Seller dashboard (`/sell`)**

| Section | What it does |
|---|---|
| Help assistant | A chat button on every page explains what's on screen in simple words, using the page's own numbers, in English, Hindi, Hinglish and 9 more Indian languages (Gemini), with built-in English/Hindi answers when there's no key or Gemini is busy |
| Overview | Listings analysed, average quality score, Healthy / Needs improvement / Critical counts, score trend, average by area, most common issues |
| Listing Audit | **Quality score out of 100** (title 20, description 15, images 20, SEO 15, specifications 20, compliance 10) and a status. Covers category-specific **missing information**, **SEO and keyword analysis**, **claim detection**, **policy compliance**, image checks and the trained photo–title model |
| AI Recommendations | Three steps: **Review title → Adjust content → Apply updates**. Each suggestion (title first, then URL handle, description, bullets, claim fixes, specifications) can be **accepted, edited or skipped**. The **before/after simulator** re-scores live (quality score, keyword coverage, completeness, readability, policy issues), and *Apply suggestions* saves the new version. **Multilingual** listings in 11 Indian languages (Gemini) |
| Competitor Analysis | A **tracking dashboard**: competitors tracked, products monitored, your price vs competitors, promo participation, out-of-stock count, a price chart, price history and highlights. Every comparison is saved, so the next one raises **alerts** for price cuts or rises (±3%), new discounts, stock changes and content changes. Plus price position, content scores, a details matrix and a **gap analyzer** ("2 of 3 competitors mention warranty; you don't. Add it if you can verify it") |
| Retailer Consistency | Is the product shown the same way on every marketplace? Each retailer gets a score per field: **image** (CNN embedding similarity to your reference photo), **title**, **bullet points** (how many of yours are covered) and **description**, plus issues such as missing title words, a different price or too few images. Scores are saved, so the next check shows the change |
| Image Intelligence | A **gallery score out of 100**: image quality (40), number of photos (30) and visual mix (30). Each photo is sorted into main (white background), studio, close-up, lifestyle / in use or infographic; you can correct any of these and the score updates. Near-duplicate photos are flagged. Per photo: blur (relative sharpness), resolution, background, possible watermark or text, multiple products, what the model sees, a Grad-CAM heatmap and one-click clean-up |
| Image Studio | **Picture generation from your real product photo.** *Scene backgrounds* (wooden table, marble, linen, concrete, sunlit wall, festive lights: free, offline, the product is never redrawn), *styled photos* (colour backdrop, gradient, podium, reflection; one click makes all four) and *infographics* (2000×2000, title plus up to 4 features) are made offline. *AI scenes* (on a table, outdoors, flat lay, festive, studio, or your own prompt) use Gemini's image model. Each AI image is **checked by our CNN** against the original: if the product's shape or colour changed, it's marked as failed. Created images can be added to a listing's gallery, which re-audits it |
| Bulk Analysis | CSV or Excel with up to 1,000 rows, columns matched by name, a background job with progress, worst listings first, common issues, duplicates, and an **Excel report** |
| Create Listing | Photo clean-up plus a written listing, checked by the model, then sent to Listing Audit in one click |
| Policy Rules | **Configurable marketplace rules** per seller: restricted words, prohibited-claim patterns, title and description limits, main-image rules |
| Audit History | Everything saved, filterable, with a **duplicate scan** across your catalogue |

**URL handle:** the audit checks the product link or handle (upper case, odd characters, ID-only handles like `WL_88213344`, no product type), and the optimizer suggests one built from the improved title.

**AI-generated images are labelled.** They're meant for lifestyle and secondary gallery slots. Use a real photo as the main image: marketplaces require it, and a generated product is exactly the kind of mismatch this project exists to catch.

**Statuses:** *Healthy* means ready to publish (score 80+ with no critical issue). *Needs improvement* means some issues were found. *Critical* means major missing information, a contradicted or prohibited claim, a photo that contradicts the title, or a score below 50.

**Claim detector examples:** "100% waterproof" with a water-resistant spec gets a *warning* (stronger than the spec). "Genuine leather" with material = PU, or "Made in Italy" with origin = India, is *critical* (contradicted). "Handcrafted" with no supporting spec is a *tip* (verify it). Fixes rewrite the claim using the specification's own wording.

**Duplicate detector:** uses the fine-tuned text encoder plus CNN image embeddings. Reworded duplicates score about 0.93 text similarity, while the same shoe in another colour scores 0.42, so colour and gender variants are reported as variants, not duplicates. A flipped, cropped or brightened copy of the same photo scores 0.95–0.97; different products score below 0.15.

## Reliability and speed

* **Gemini is optional and never a single point of failure.** Busy (503) and rate-limit (429) answers are retried twice, then a lighter model is tried, then the offline writer takes over (Create Listing has an *Auto / Gemini / Offline* choice). A status light in the sidebar shows whether Gemini is connected, busy, missing or rejected.
* **Background-removal models load at start-up** in the background (a small 5 MB model sorts shot types; the 180 MB one does clean-ups), so the first audit isn't slow. Every audit reports how long each step took.
* **Clean-up never makes a photo worse silently.** Photos already on a plain light background are cut out without the AI model (no thinning of soft edges); stray specks are removed; the product is never enlarged more than 2× (1.25× if blurry); the result says *Better* or *Not improved* and why.

## Interface

One design and motion system for every page (`app/static/ui.css`, `ui.js`): staggered scroll reveals, count-up numbers, score rings and charts that animate in, a sliding navigation highlight, smooth page transitions (View Transitions API), skeleton loaders and step-by-step progress for slow tasks, toasts with undo, a Ctrl+K command menu, magnetic primary buttons, subtle 3D tilt on showcase cards, a before/after slider, and word-level change highlighting with an animated apply in AI Recommendations. Everything respects *reduced motion*, switches off hover effects on touch screens, and works from phone to desktop.

## Trust safeguards in the app

* **"Not sure" instead of a wrong answer.** A listing gets "Not sure" when the match score sits within a calibrated band around the threshold, when the model can't tell what product it is, or when the photo fails the catalogue-photo check. That check exists because networks are often 100% "confident" on images unlike their training data: in testing, the model called random noise a T-shirt with 100% confidence.
* **Catalogue-photo check:** measures how much of the photo's border is plain background. `calibrate.py` sets the cut-off so that 99% of real test photos pass.
* **Near-synonym product families** (deodorant / perfume, kurta / kurti / tunic, casual / sports / formal shoes, ...) never count as contradictions, and their combined probability decides confidence.
* **Close shades** (beige/cream, navy/blue, tan/brown...) never count as colour conflicts.
* **Same framing as training.** Every training photo was a 3:4 portrait that the model squeezes into a square, so its sense of shape is tuned to that geometry. Inputs are padded (never stretched) to 3:4, and cleaned-up photos are framed as 3:4 portraits with the product filling the frame. Without this, a T-shirt worn by a model on a square canvas was read as a kurta; with it, it's read as a T-shirt (84%).
* **Minimal, confident edits only.** The suggested title changes only the words that confidently contradict the photo (≥ 60%) and keeps the seller's other words in place. The API returns each edit (`from → to`, with the reason).

## Project layout

```
src/config.py     every setting, overridable from the CLI
src/data.py       cleaning, grouped split, mismatch generation, dataset
src/models.py     backbones (efficientnet_b0 / resnet50 / mobilenet_v3_small, any HF text encoder), fusion
src/train.py      training + validation + test -> runs/<name>/
src/evaluate.py   metrics, threshold tuning, plots, latency
src/baselines.py  rule-based and CLIP zero-shot baselines
src/eda.py        exploratory analysis -> reports/eda/
src/compare.py    collects all runs into runs/results.md + comparison.png
src/predict.py    inference, confidence gating, conflict detection, minimal-edit auto-fix, Grad-CAM
src/taxonomy.py   product families, title keywords, display names, colour families
src/review_media.py  customer review photos and videos: CLIP zero-shot content/damage, same-product check, video frames, Whisper speech
src/enhance.py    photo clean-up: background removal, framing, hue-preserving light fix, export sizes
src/listing.py    grounded listing generation (Gemini or offline template)
src/audit.py      quality score, status and issues (orchestrates the checks below)
src/rules.py      category requirements, field detection, default marketplace policies
src/seo.py        title/description/keyword/readability analysis
src/claims.py     claims vs specifications
src/policy.py     restricted words, prohibited claims, policy validation
src/image_qa.py   blur, resolution, background, watermark, multiple-item checks
src/optimize.py   suggestions, apply/simulate, Gemini rewrite, translation
src/competitor.py competitor comparison and gap analysis
src/duplicates.py text + image embedding duplicate detection
src/bulk.py       CSV/Excel bulk audits and the Excel report
src/gallery.py    shot-type detection and the gallery score
src/studio.py     styled photos, infographics, Gemini AI scenes + CNN verification
src/retailers.py  cross-retailer content consistency scores
src/tracking.py   competitor snapshots, alerts and the dashboard
src/reviews.py    review reading (pasted / JSON-LD / Amazon blocks), sentiment by topic, suspicious-review signals
src/ai_image.py   real vs AI-generated photo signals (metadata, pixels, optional trained detector)
src/shopper.py    the combined shopper report, trust score and questions for the seller
src/assistant.py  the page help assistant (Gemini, with built-in English/Hindi answers)
src/train_ai_detector.py       optional: our own real-vs-AI CNN (notebooks/train_ai_detector_kaggle.ipynb)
src/train_review_sentiment.py  optional: multilingual review-sentiment model (notebooks/train_review_sentiment_kaggle.ipynb)
app/static/       shared design + motion layer (ui.css, ui.js) and sample photos
src/store.py      accounts, sessions, history, per-seller policies (SQLite in data/)
src/calibrate.py  measures the "not sure" band and photo-check cut-off on the test set
src/scrape.py     product page -> image + title (JSON-LD / Open Graph / Amazon fallback)
app/              FastAPI service + demo page
tests/            offline end-to-end test on synthetic data
```

Download the trained models from the v1.0 Release and extract them into runs/

## Run it

```bash
pip install -r requirements.txt
python src/eda.py
python src/train.py                                           # main model
python src/train.py --run_name ablation_concat --fusion concat
python src/train.py --run_name ablation_frozen --freeze_backbones true --epochs 4
python src/train.py --run_name resnet50_bert --image_backbone resnet50 --text_backbone bert-base-uncased --batch_size 48
python src/baselines.py --run_name fusion_effb0_distilbert
python src/compare.py
python src/calibrate.py --run_name fusion_effb0_distilbert   # sets the app's "not sure" band + photo check
MODEL_PATH=runs/fusion_effb0_distilbert/best.pt uvicorn app.main:app --port 8000
# optional: GEMINI_API_KEY=<key from aistudio.google.com> for AI-written listings and AI scenes
#           (GEMINI_MODEL / GEMINI_IMAGE_MODEL to pin models; image models may need billing on the key)
pytest -q tests/                                              # about 1 minute, no GPU or internet
```

Docker (after training): `docker build -t listing-checker . && docker run -p 8000:8000 listing-checker`

## API

* `POST /check` — form fields `image` (file), `title`, `explain`, `clean_photo` (remove the background first; used by the shopper portal)
* `POST /check-url` — JSON `{"url": "...", "explain": true}`
* `POST /enhance` — form fields `image`, `style` (`white` / `studio`). Returns base64 JPEGs per format and colour-fidelity stats.
* `POST /generate` — form fields `image`, `hints`, `style`, `engine` (`auto` / `gemini` / `template`), `enhance_photo`. Returns the cleaned-up photos, the listing, a plain-text version, and our model's validation of the generated title.
* `GET /health`
* Accounts: `POST /api/signup`, `/api/login`, `/api/logout`, `GET /api/me`
* Seller API (login required): `POST /api/audit`, `/api/optimize`, `/api/simulate`, `/api/translate`, `/api/competitors`, `/api/duplicates`,
  `/api/image-intel`, `/api/bulk` (+ `GET /api/bulk/{id}`, `/api/bulk/{id}/report.xlsx`), `GET /api/overview`, `/api/history`,
  `GET/PUT/DELETE /api/policy/{marketplace}`, `GET /api/competitors/dashboard`, `POST /api/retailers`, `POST /api/gallery/rescore`,
  `POST /api/studio/styled`, `/api/studio/styled-all`, `/api/studio/scene`, `/api/studio/infographic`, `/api/studio/ai-scene`, `GET /api/studio/zip`, `POST /api/audit/{id}/add-images`,
  `GET /api/ai-status`, `POST /api/assistant`
* Shopper API (login required): `POST /api/shop/analyse` (form: `url`, `title`, `description`, `price`, `mrp`, `reviews`, files `listing_image`, `received_image`), `GET /api/shop/saved`, `GET /api/shop/compare?ids=1,2`

The response contains: `status` (`match` / `mismatch` / `unsure`), `reason`, `match_score`, `is_match`, `photo_check`, the predicted attributes with confidences, `conflicts`, `suggested_title` and `edits` (only when there's a mismatch), an `explanation` (heatmap as PNG base64 plus word importances), and `latency_ms`.

## Limitations

* Trained on fashion only (apparel, footwear, accessories) from one Indian retailer's catalogue. Other categories need more data.
* Generated mismatches cover type, colour and gender errors. Subtler errors (material, pattern, fit) aren't modelled.
* Many marketplaces block automated page fetching. The app falls back to manual upload in that case.
* Photo clean-up can't add detail that isn't in the photo. Low-resolution photos stay soft when enlarged to 2000 px.
* The catalogue-photo check is a heuristic (plain borders). It catches noise, screenshots and busy scenes, but not every unusual photo.
* Watermark detection is a heuristic (marks in the corners of a plain background). It's reported as "possible", and it can't see watermarks spread across the product itself.
* Competitor data comes from links the site allows to be read, or from pasted text. There's no marketplace API.
* Default policy rules are a starting point, not any marketplace's official rulebook.
* Shot-type detection (main / close-up / lifestyle / infographic) is a heuristic built on background removal. It can mislabel unusual photos, so every label can be corrected.
* AI scenes depend on Gemini's image model and its availability on your key. The CNN check catches changed shape or colour, not small details like a logo or stitching, so look at each image before using it.
* Competitor tracking only sees the checks you run. There's no background crawler.
* Review sentiment uses a built-in English/Hindi/Hinglish lexicon unless you train the optional model (notebook included). Sarcasm and mixed reviews can be misread; the verdict is guidance.
* AI-photo detection is hard: marketplaces strip metadata and compress photos, which hides most clues. Without the optional trained detector the answer is often "Can't tell", by design.
* Photo-reuse detection only knows photos checked in this app, not the whole web.
* Review photo and video checks use pretrained models without fine-tuning (there's no public dataset of labelled review photos). CLIP zero-shot catches clear damage, not small defects, and its thresholds were set by hand; to report accuracy, hand-label a few hundred real review photos. Review videos can't be read from marketplace pages, so the shopper adds them. Speech is read from the first minute only, and takes roughly 10–30 s per video on a laptop CPU.
* Blur is measured as edge width on the product (tuned on sharp photos and the same photos blurred); very soft-edged products can read slightly blurry.
* Accounts are meant for running locally or for a demo deployment. For a public deployment, serve over HTTPS and set `SECURE_COOKIES=1`.
