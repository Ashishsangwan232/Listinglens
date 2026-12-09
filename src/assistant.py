"""Help assistant: explains whatever is on the current page in simple words, in the user's language.

With a Gemini key it answers free-form questions using the page's own numbers (sent by the browser as a small
summary). Without a key, or when Gemini is busy, it answers from built-in explanations of every section, in
English or Hindi, so it never fails.
"""
import json
import re

import listing as listing_mod

LANGS = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish (Hindi in Roman letters)", "bn": "Bengali",
         "mr": "Marathi", "te": "Telugu", "ta": "Tamil", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam",
         "pa": "Punjabi", "or": "Odia"}

# ------------------------------------------------------------------ built-in explanations (offline)
TOPICS = {
    "score": (["score", "100", "quality score", "points", "स्कोर", "number"],
              "The quality score (out of 100) adds up six parts: title 20, description 15, images 20, SEO 15, "
              "specifications 20 and compliance 10. Fixing the biggest red bars in the score breakdown raises it fastest.",
              "क्वालिटी स्कोर (100 में से) छह हिस्सों को जोड़कर बनता है: टाइटल 20, विवरण 15, फोटो 20, SEO 15, "
              "स्पेसिफिकेशन 20 और नियम-पालन 10। सबसे कम वाले हिस्से ठीक करने से स्कोर सबसे जल्दी बढ़ता है।"),
    "status": (["critical", "healthy", "needs improvement", "status", "क्रिटिकल"],
               "Healthy means ready to publish (80+ and no critical issue). Needs improvement means some issues were "
               "found. Critical means something serious: a contradicted or prohibited claim, a photo that contradicts "
               "the title, missing key details, or a score under 50.",
               "Healthy का मतलब लिस्टिंग तैयार है (80+ और कोई गंभीर समस्या नहीं)। Needs improvement का मतलब कुछ कमियाँ हैं। "
               "Critical का मतलब कोई गंभीर समस्या है, जैसे गलत दावा, फोटो और टाइटल में अंतर, या स्कोर 50 से कम।"),
    "compliance": (["compliance", "policy", "claim", "prohibited", "restricted", "नियम"],
                   "Compliance checks marketplace rules: banned words (like 'best' or 'sale' in titles), and claims "
                   "your specifications don't support, such as 'genuine leather' when the material is PU. Remove or "
                   "reword those and the compliance score goes up.",
                   "Compliance मार्केटप्लेस के नियम जाँचता है: टाइटल में मना शब्द (जैसे 'best', 'sale') और ऐसे दावे जो "
                   "आपकी स्पेसिफिकेशन से मेल नहीं खाते, जैसे मटीरियल PU होने पर 'genuine leather'। इन्हें हटाने से स्कोर बढ़ता है।"),
    "handle": (["url handle", "handle", "slug", "link", "url"],
               "The URL handle is the last part of your product link, like yourstore.com/products/woodland-men-brown-shoes. "
               "Lowercase words joined by hyphens help search engines and buyers understand the page. ID-only handles "
               "like WL_88213344 say nothing about the product.",
               "URL handle आपके प्रोडक्ट लिंक का आखिरी हिस्सा है, जैसे woodland-men-brown-shoes। छोटे अक्षरों में, "
               "हाइफ़न से जुड़े शब्द सर्च में मदद करते हैं। WL_88213344 जैसे कोड से कुछ पता नहीं चलता।"),
    "mismatch": (["mismatch", "match", "photo and title", "model", "not sure", "मेल"],
                 "Our trained CNN+NLP model looks at the main photo and the title together. 'Match' means they agree; "
                 "'Mismatch' means the photo shows something different (type, colour or gender); 'Not sure' means the "
                 "model can't decide, often because the photo isn't a plain catalogue-style shot.",
                 "हमारा ट्रेन किया हुआ CNN+NLP मॉडल फोटो और टाइटल को साथ में देखता है। Match = दोनों एक जैसे; Mismatch = "
                 "फोटो में कुछ और दिख रहा है (टाइप, रंग या जेंडर); Not sure = मॉडल तय नहीं कर पाया।"),
    "gallery": (["gallery", "photos", "images", "shot", "infographic", "lifestyle", "close-up", "फोटो"],
                "The gallery score (out of 100) has three parts: photo quality (40), number of photos (30) and variety (30). "
                "Marketplaces do best with 5-7 photos: a main photo on white, close-ups, the product in use, and an infographic.",
                "गैलरी स्कोर (100 में से) तीन हिस्सों से बनता है: फोटो क्वालिटी (40), फोटो की संख्या (30) और विविधता (30)। "
                "5-7 फोटो सबसे अच्छे रहते हैं: सफ़ेद बैकग्राउंड वाली मुख्य फोटो, क्लोज़-अप, इस्तेमाल करते हुए, और इन्फोग्राफिक।"),
    "blur": (["blur", "blurry", "sharp", "sharpness", "resolution", "धुंधली"],
             "Sharpness is measured on the product's edges. A blurry photo can't be fixed by clean-up, because the detail "
             "isn't there. Retake it in good light with the camera steady, at least 1000 px on the shortest side.",
             "शार्पनेस प्रोडक्ट के किनारों पर मापी जाती है। धुंधली फोटो क्लीन-अप से ठीक नहीं होती। अच्छी रोशनी में, "
             "कैमरा स्थिर रखकर दोबारा फोटो लें, कम से कम 1000 px।"),
    "competitor": (["competitor", "price", "promo", "discount", "stock", "alert", "प्रतियोगी", "कीमत"],
                   "Competitor Analysis compares your listing with others: price position (green = you're cheaper), "
                   "content quality, and details they mention that you don't. Every comparison is saved, so comparing "
                   "again later shows alerts for price cuts, new discounts and stock changes.",
                   "Competitor Analysis आपकी लिस्टिंग की दूसरों से तुलना करता है: कीमत, कंटेंट क्वालिटी, और वो जानकारी जो वो "
                   "देते हैं पर आप नहीं। दोबारा तुलना करने पर कीमत घटने, डिस्काउंट और स्टॉक बदलने के अलर्ट दिखते हैं।"),
    "promo": (["promo participation", "promo", "participation"],
              "Promo participation is the share of competitors running a discount of 5% or more off their MRP right now.",
              "Promo participation बताता है कि कितने प्रतियोगी अभी MRP पर 5% या ज़्यादा डिस्काउंट दे रहे हैं।"),
    "retailer": (["retailer", "consistency", "marketplace"],
                 "Retailer Consistency checks that your product looks the same on every marketplace: the same photo, "
                 "title words, bullet points and description. Each field gets a score out of 100.",
                 "Retailer Consistency देखता है कि आपका प्रोडक्ट हर मार्केटप्लेस पर एक जैसा दिखे: वही फोटो, टाइटल, "
                 "बुलेट पॉइंट और विवरण। हर हिस्से को 100 में से स्कोर मिलता है।"),
    "studio": (["studio", "styled", "scene", "background", "ai scene", "billing"],
               "Image Studio makes extra listing images from your real photo. Styled photos, scene backgrounds and "
               "infographics are free and work offline. AI scenes use Gemini's image model, which needs billing on the key.",
               "Image Studio आपकी असली फोटो से नई इमेज बनाता है। Styled, Scene backgrounds और इन्फोग्राफिक मुफ़्त हैं। "
               "AI scenes के लिए Gemini key पर बिलिंग चाहिए।"),
    "reviews": (["review", "sentiment", "buy", "worth", "रिव्यू"],
                "The review check reads what buyers wrote and sorts it by topic (size, quality, colour, delivery...). "
                "It also flags suspicious patterns like many identical reviews. The verdict is guidance, not a guarantee.",
                "रिव्यू जाँच पढ़ती है कि खरीदारों ने क्या लिखा, और उसे साइज़, क्वालिटी, रंग, डिलीवरी जैसे हिस्सों में बाँटती है। "
                "एक जैसे कई रिव्यू जैसे संदिग्ध पैटर्न भी बताती है। यह सलाह है, गारंटी नहीं।"),
    "ai_image": (["ai generated", "ai-generated", "fake photo", "real photo", "ai image"],
                 "The AI-photo check combines clues: details stored in the file, pixel patterns, and a trained detector "
                 "if installed. It says 'Likely real', 'Possibly AI-generated' or 'Can't tell', never a hard accusation.",
                 "AI-फोटो जाँच कई सुराग जोड़ती है: फ़ाइल की जानकारी, पिक्सेल पैटर्न, और ट्रेन किया डिटेक्टर। नतीजा 'Likely real', "
                 "'Possibly AI-generated' या 'Can't tell' होता है।"),
    "first": (["first", "start", "what should i do", "fix first", "next", "पहले", "क्या करूँ"],
              "Start with the Critical tab: fix those issues first, then open AI Recommendations, accept the title and "
              "description suggestions, and click Apply suggestions. Then add photos until the gallery score is above 70.",
              "पहले Critical टैब की समस्याएँ ठीक करें, फिर AI Recommendations खोलें, टाइटल और विवरण के सुझाव स्वीकार करें और "
              "Apply suggestions दबाएँ। फिर गैलरी स्कोर 70 से ऊपर होने तक फोटो जोड़ें।"),
}

PAGE_INTRO = {
    "overview": ("Overview shows all your listings at a glance: average score, how many are Healthy, Need improvement or "
                 "are Critical, the score trend and the most common issues.",
                 "Overview में आपकी सभी लिस्टिंग एक नज़र में: औसत स्कोर, कितनी Healthy/Needs improvement/Critical हैं, और आम समस्याएँ।"),
    "audit": ("Listing Audit scores one listing out of 100 and lists exactly what to fix, most serious first.",
              "Listing Audit एक लिस्टिंग को 100 में से स्कोर देता है और बताता है क्या ठीक करना है, सबसे ज़रूरी पहले।"),
    "recs": ("AI Recommendations suggests a better title, description, URL handle and fixes. Accept, edit or skip each one, "
             "then click Apply suggestions. The before/after table shows the score change.",
             "AI Recommendations बेहतर टाइटल, विवरण और सुधार सुझाता है। हर सुझाव को Accept, Edit या Skip करें, फिर Apply suggestions दबाएँ।"),
    "competitors": (TOPICS["competitor"][1], TOPICS["competitor"][2]),
    "retailers": (TOPICS["retailer"][1], TOPICS["retailer"][2]),
    "images": ("Image Intelligence checks each photo (sharpness, size, background, watermark) and scores the whole gallery.",
               "Image Intelligence हर फोटो जाँचता है (शार्पनेस, साइज़, बैकग्राउंड, वॉटरमार्क) और पूरी गैलरी को स्कोर देता है।"),
    "studio": (TOPICS["studio"][1], TOPICS["studio"][2]),
    "bulk": ("Bulk Analysis audits up to 1,000 listings from a CSV or Excel file and gives you an Excel report, worst first.",
             "Bulk Analysis CSV या Excel फ़ाइल से 1,000 तक लिस्टिंग जाँचता है और Excel रिपोर्ट देता है।"),
    "create": ("Create Listing cleans up your product photo and writes a listing from it, then sends it to the audit.",
               "Create Listing आपकी फोटो साफ़ करता है और उससे लिस्टिंग लिखता है।"),
    "policy": ("Policy Rules lets you set your marketplace's rules: banned words, title length and main-image rules.",
               "Policy Rules में आप मार्केटप्लेस के नियम सेट करते हैं: मना शब्द, टाइटल की लंबाई, मुख्य फोटो के नियम।"),
    "history": ("Audit History keeps everything you've checked, created and compared.",
                "Audit History में आपकी हर जाँच, बनाई गई लिस्टिंग और तुलना सेव रहती है।"),
    "shop": ("This checks whether a listing is what it claims to be: does the photo match the description, what do reviews "
             "say, is the photo real, and is the price sensible. You get one verdict with reasons.",
             "यह जाँचता है कि लिस्टिंग सही है या नहीं: फोटो और विवरण मेल खाते हैं या नहीं, रिव्यू क्या कहते हैं, फोटो असली है या नहीं, "
             "और कीमत ठीक है या नहीं।"),
}

QUICK = {
    "audit": ["Explain this page", "What should I fix first?", "What does my score mean?", "What is a URL handle?"],
    "recs": ["Explain this page", "Which suggestions should I accept?", "Why did my score change?"],
    "competitors": ["Explain this page", "What is promo participation?", "Am I priced well?"],
    "retailers": ["Explain this page", "Why is my image score low?"],
    "images": ["Explain this page", "Why is my photo blurry?", "How do I get a better gallery score?"],
    "studio": ["Explain this page", "Are AI scenes free?", "Which image should be my main photo?"],
    "overview": ["Explain this page", "What should I work on first?"],
    "shop": ["Explain this page", "Should I buy this?", "Is the photo real?", "What should I ask the seller?"],
}


def _is_hindi(text):
    return bool(re.search(r"[ऀ-ॿ]", text or ""))


def offline_answer(question, page, context, lang):
    hi = lang == "hi" or _is_hindi(question)
    q = (question or "").lower()
    if not q.strip() or "explain this page" in q or "यह पेज" in q or "page" in q:
        intro = PAGE_INTRO.get(page, PAGE_INTRO["audit"])
        text = intro[1 if hi else 0]
        extra = _context_line(context, hi)
        return text + (" " + extra if extra else "")
    best, best_hits = None, 0
    for key, (kws, en, hin) in TOPICS.items():
        hits = sum(1 for k in kws if k in q)
        if hits > best_hits:
            best, best_hits = key, hits
    if best:
        _, en, hin = TOPICS[best]
        extra = _context_line(context, hi) if best in ("score", "status", "first") else ""
        return (hin if hi else en) + (" " + extra if extra else "")
    intro = PAGE_INTRO.get(page, PAGE_INTRO["audit"])
    return (("मैं इस पेज के बारे में समझा सकता हूँ: " + intro[1]) if hi else
            ("I can explain what's on this page: " + intro[0] + " Try one of the suggested questions."))


def _context_line(ctx, hi):
    if not isinstance(ctx, dict):
        return ""
    if ctx.get("score") is not None:
        s, st = ctx.get("score"), ctx.get("status") or ""
        top = (ctx.get("top_issues") or [])[:2]
        if hi:
            return f"आपका स्कोर {s}/100 है ({st})." + (" सबसे पहले: " + "; ".join(top) if top else "")
        return f"Your listing scores {s}/100 ({st})." + (" Fix these first: " + "; ".join(top) + "." if top else "")
    if ctx.get("verdict"):
        return (f"नतीजा: {ctx['verdict']}." if hi else f"Current verdict: {ctx['verdict']}.")
    return ""


SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"},
                                            "follow_ups": {"type": "array", "items": {"type": "string"}}},
          "required": ["answer", "follow_ups"]}


def answer(question, page="audit", context=None, lang="auto", history=None):
    question = (question or "").strip()[:800]
    if lang == "auto":
        lang = "hi" if _is_hindi(question) else "auto"
    page = page if page in PAGE_INTRO else "audit"
    if listing_mod.gemini_available():
        ctx = json.dumps(context or {}, ensure_ascii=False)[:3500]
        hist = "\n".join(f"{h.get('role')}: {h.get('text')}" for h in (history or [])[-6:])[:2000]
        lang_rule = (f"Reply in {LANGS.get(lang, 'English')}." if lang not in ("auto", None) else
                     "Reply in the same language and script the user wrote in (English, Hindi, Hinglish or another Indian language).")
        prompt = f"""You are the help assistant inside "ListingLens", an e-commerce listing quality tool for Indian sellers
and shoppers. Explain things simply, like to a small shop owner who is new to e-commerce. No jargon; if you must use a
term, explain it in a few words. Keep answers under 110 words. Use the user's real numbers from the page data when
relevant. Never invent numbers that aren't in the page data. If asked what to do, give at most 3 short steps.
{lang_rule}

How the app works:
{chr(10).join('- ' + v[1] for v in TOPICS.values())}

Current page: {page}. {PAGE_INTRO[page][0]}
Page data (JSON): {ctx}
Conversation so far:
{hist}
User: {question or 'Explain this page.'}

Return JSON: "answer" (the reply) and "follow_ups" (2-3 short follow-up questions in the same language)."""
        try:
            data, model = listing_mod.gemini_json(prompt, SCHEMA, temperature=0.3, fast=True, deadline_s=18, timeout_s=12, max_tokens=500)
            return {"answer": data.get("answer", "").strip(), "follow_ups": data.get("follow_ups", [])[:3],
                    "engine": "gemini", "model": model}
        except listing_mod.ListingError as e:
            off = offline_answer(question, page, context, lang)
            return {"answer": off, "follow_ups": QUICK.get(page, [])[1:3], "engine": "offline",
                    "note": f"Built-in answer because Gemini couldn't reply: {e}"}
    return {"answer": offline_answer(question, page, context, lang), "follow_ups": QUICK.get(page, [])[1:3],
            "engine": "offline", "note": None if lang in ("auto", "en", "hi") else
            "Without a Gemini key, built-in answers are in English and Hindi only."}
