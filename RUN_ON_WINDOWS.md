# Running the app on Windows

Do this once, in Command Prompt, inside the project folder.

1. Make sure your trained model is in place:
   ```
   runs\fusion_effb0_distilbert\best.pt
   runs\fusion_effb0_distilbert\text_encoder\
   runs\fusion_effb0_distilbert\calibration.json   (optional, from calibrate_kaggle.ipynb)
   ```
2. Install:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
3. Optional, for AI-written listings and AI scenes in Image Studio: get a key at https://aistudio.google.com (Get API key), then:
   ```
   set GEMINI_API_KEY=paste-your-key-here
   ```
   Without a key, "Create a listing" still works with a simpler offline template, and Image Studio still makes
   styled photos and infographics. AI scenes use Gemini's image model, which may need billing turned on for the key.
4. Start:
   ```
   uvicorn app.main:app --port 8000
   ```
   Open http://localhost:8000 and choose **I'm shopping** or **I'm selling**. You'll be asked to create an account the first time.
   Accounts, history and uploaded photos are stored in the `data` folder inside the project.
   To try the seller dashboard quickly, open **Bulk Analysis** and download the template CSV.

The first photo clean-up (Create Listing, Image Studio or the shopper photo check) downloads the background-removal model (~180 MB, once).
The first time the app starts it also downloads CLIP (~600 MB, once) in the background, for customer review photos. The first review **video** downloads the Whisper speech model (~480 MB, once). Both need `pip install -r requirements.txt` (it includes `faster-whisper`). For a smaller, faster but less accurate speech model: `set WHISPER_MODEL=base`.

Next time you only need: `venv\Scripts\activate`, then `set GEMINI_API_KEY=...` (if you use it), then the `uvicorn` command.

Optional extra models (each is a Kaggle notebook in the `notebooks` folder; the app works without them):
* `train_review_sentiment_kaggle.ipynb` → put the downloaded folder at `runs\review_sentiment\` for model-based review sentiment.
* `train_ai_detector_kaggle.ipynb` → put `best.pt` at `runs\ai_detector\best.pt` for the trained AI-photo detector.

Try it quickly: in **Listing Audit** press **Try a sample listing**, then **Run audit**. Press **Ctrl + K** anywhere to jump between pages, and the round chat button (bottom right) to ask about any page, in English or Hindi.

Check everything works (about 2 minutes, no GPU or internet needed apart from the one-time model download):
```
python tests\test_pipeline.py
```
