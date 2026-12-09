"""Category knowledge and default marketplace policy rules used by the listing audit.

CATEGORIES   which details a listing in each category must / should have, and how to recognise each
             detail in free text when the seller didn't fill a separate field.
POLICIES     default, editable rule sets per marketplace (restricted words, prohibited claims,
             title limits, image rules). Sellers can override them from the dashboard; overrides are
             stored per seller. These defaults are a reasonable starting point, not any marketplace's
             official rulebook: check the marketplace's current seller policies before relying on them.
"""
import copy
import re

# ---------------------------------------------------------------- how to spot each detail in text
FIELD_PATTERNS = {
    "brand": None,  # brand is matched against the brand field / first title word, see completeness.py
    "colour": r"\b(black|white|blue|navy|red|green|grey|gray|pink|brown|beige|cream|yellow|orange|purple|maroon|olive|"
              r"tan|gold|silver|multi[- ]?colou?r|khaki|peach|teal|mustard|charcoal|off[- ]white|lavender|magenta|rust)\b",
    "size": r"\b(size|uk\s?\d{1,2}|us\s?\d{1,2}|eu\s?\d{2}|\b(xxs|xs|s|m|l|xl|xxl|3xl|4xl)\b|free size|\d{2}\s?(cm|in(ch)?)\b|one size)",
    "material": r"\b(cotton|polyester|linen|silk|wool|denim|leather|pu|synthetic|rayon|viscose|nylon|spandex|lycra|"
                r"canvas|mesh|rubber|eva|suede|fabric|stainless steel|alloy|brass|sterling|plastic|acrylic|chiffon|"
                r"georgette|crepe|modal|fleece|jute|velvet|satin)\b",
    "gender": r"\b(men|women|man|woman|boys|girls|unisex|kids|male|female)\b",
    "fit": r"\b(slim|regular|relaxed|skinny|straight|loose|oversized|tapered|bootcut|comfort)\s?fit\b|\bfit\b",
    "sleeve": r"\b(half|full|short|long|three[- ]quarter|3/4|sleeveless|cap)\s?sleeves?\b|\bsleeveless\b",
    "neck": r"\b(round|v|crew|polo|collar|mandarin|boat|high|henley|hooded)\s?(neck|collar)\b",
    "pattern": r"\b(solid|printed|striped|checked|checks|floral|embroidered|self[- ]design|colou?rblock|graphic|plain|textured)\b",
    "care": r"\b(machine wash|hand wash|dry clean|wash care|care instructions?)\b",
    "closure": r"\b(lace[- ]?up|laces|velcro|slip[- ]?on|buckle|zip(per)?|button|hook)\b",
    "sole": r"\b(sole|outsole|midsole|insole)\b",
    "occasion": r"\b(casual|formal|party|sports?|ethnic|festive|wedding|office|daily|outdoor|running|training|travel)\b",
    "dimensions": r"\b\d+(\.\d+)?\s?(x|×)\s?\d+(\.\d+)?(\s?(x|×)\s?\d+(\.\d+)?)?\s?(cm|mm|in(ch(es)?)?)\b|\b(dimensions?|length|width|height)\b",
    "weight": r"\b\d+(\.\d+)?\s?(g|gm|grams?|kg)\b|\bweight\b",
    "capacity": r"\b\d+(\.\d+)?\s?(l|litres?|liters?|ml)\b|\bcapacity\b|\bcompartments?\b",
    "warranty": r"\b(\d+\s?(month|year|yr)s?\s?warranty|warranty|guarantee)\b",
    "water_resistance": r"\b(water[- ]?(resistant|resistance|proof)|\d+\s?(m|atm|bar)\b)",
    "dial": r"\b(dial|display|analog(ue)?|digital|chronograph)\b",
    "strap": r"\b(strap|band|bracelet)\b",
    "volume": r"\b\d+(\.\d+)?\s?(ml|l|g|gm|oz)\b",
    "skin_type": r"\b(all skin types?|oily|dry|sensitive|combination|normal) skin\b",
    "shelf_life": r"\b(expiry|shelf life|best before|use by|mfg|manufactur)",
    "plating": r"\b(gold[- ]plated|silver[- ]plated|rhodium|plated|925|hallmark)\b",
    "lens": r"\b(polari[sz]ed|uv\s?(400|protection)|lens|mirrored|gradient)\b",
    "frame": r"\b(frame|aviator|wayfarer|round|cat[- ]eye|rectangular|square)\b",
    "country_of_origin": r"\b(made in|country of origin|origin)\b",
}

# ---------------------------------------------------------------- category groups
CATEGORIES = {
    "footwear": {
        "label": "Footwear",
        "required": ["brand", "colour", "size", "material", "gender"],
        "recommended": ["closure", "sole", "occasion", "care", "warranty", "country_of_origin"],
        "keywords": ["shoes", "sneakers", "sandals", "running", "casual", "comfortable", "lightweight", "cushioned"],
    },
    "topwear": {
        "label": "Topwear",
        "required": ["brand", "colour", "size", "material", "gender"],
        "recommended": ["fit", "sleeve", "neck", "pattern", "care", "occasion", "country_of_origin"],
        "keywords": ["t-shirt", "shirt", "top", "cotton", "slim fit", "regular fit", "casual", "round neck"],
    },
    "bottomwear": {
        "label": "Bottomwear",
        "required": ["brand", "colour", "size", "material", "gender"],
        "recommended": ["fit", "pattern", "closure", "care", "occasion"],
        "keywords": ["jeans", "trousers", "track pants", "shorts", "stretchable", "mid-rise", "slim fit"],
    },
    "ethnic": {
        "label": "Ethnic wear",
        "required": ["brand", "colour", "size", "material", "gender"],
        "recommended": ["pattern", "sleeve", "neck", "care", "occasion", "fit"],
        "keywords": ["kurta", "kurti", "saree", "ethnic", "festive", "printed", "embroidered", "straight"],
    },
    "innerwear": {
        "label": "Innerwear & sleepwear",
        "required": ["brand", "colour", "size", "material", "gender"],
        "recommended": ["fit", "pattern", "care"],
        "keywords": ["briefs", "trunks", "boxers", "bra", "night suit", "cotton", "comfortable", "breathable"],
    },
    "bags": {
        "label": "Bags & wallets",
        "required": ["brand", "colour", "material", "dimensions"],
        "recommended": ["capacity", "closure", "warranty", "gender", "occasion"],
        "keywords": ["bag", "handbag", "backpack", "wallet", "spacious", "compartments", "travel", "laptop"],
    },
    "watches": {
        "label": "Watches",
        "required": ["brand", "colour", "gender", "dial", "strap", "warranty"],
        "recommended": ["water_resistance", "material", "dimensions", "occasion"],
        "keywords": ["watch", "analog", "digital", "chronograph", "strap", "dial", "water resistant"],
    },
    "eyewear": {
        "label": "Eyewear",
        "required": ["brand", "colour", "lens", "frame", "gender"],
        "recommended": ["material", "warranty", "dimensions"],
        "keywords": ["sunglasses", "uv protection", "polarized", "aviator", "wayfarer"],
    },
    "jewellery": {
        "label": "Jewellery",
        "required": ["brand", "colour", "material", "plating"],
        "recommended": ["weight", "dimensions", "occasion", "care"],
        "keywords": ["earrings", "necklace", "bracelet", "ring", "gold-plated", "festive", "jewellery set"],
    },
    "beauty": {
        "label": "Beauty & personal care",
        "required": ["brand", "volume", "shelf_life"],
        "recommended": ["skin_type", "country_of_origin", "colour"],
        "keywords": ["lipstick", "moisturiser", "kajal", "long lasting", "matte", "skin"],
    },
    "fragrance": {
        "label": "Fragrance",
        "required": ["brand", "volume", "gender", "shelf_life"],
        "recommended": ["occasion", "country_of_origin"],
        "keywords": ["perfume", "deodorant", "eau de parfum", "long lasting", "fragrance"],
    },
    "accessories": {
        "label": "Accessories",
        "required": ["brand", "colour", "material"],
        "recommended": ["dimensions", "gender", "care", "occasion"],
        "keywords": ["belt", "cap", "scarf", "stole", "socks", "tie"],
    },
    "general": {
        "label": "General",
        "required": ["brand", "colour", "material"],
        "recommended": ["dimensions", "weight", "warranty", "country_of_origin"],
        "keywords": [],
    },
}

ARTICLE_TO_CATEGORY = {
    **dict.fromkeys(["Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals", "Sports Sandals",
                     "Flip Flops", "Socks"], "footwear"),
    **dict.fromkeys(["Tshirts", "Shirts", "Tops", "Sweatshirts", "Sweaters", "Jackets", "Dresses", "Tunics"], "topwear"),
    **dict.fromkeys(["Jeans", "Trousers", "Track Pants", "Shorts", "Capris", "Leggings", "Skirts"], "bottomwear"),
    **dict.fromkeys(["Kurtas", "Kurtis", "Kurta Sets", "Sarees", "Dupatta"], "ethnic"),
    **dict.fromkeys(["Briefs", "Boxers", "Trunk", "Bra", "Innerwear Vests", "Night suits", "Nightdress", "Lounge Pants"], "innerwear"),
    **dict.fromkeys(["Handbags", "Backpacks", "Clutches", "Duffel Bag", "Laptop Bag", "Wallets"], "bags"),
    "Watches": "watches", "Sunglasses": "eyewear",
    **dict.fromkeys(["Earrings", "Necklace and Chains", "Pendant", "Ring", "Bangle", "Bracelet", "Jewellery Set"], "jewellery"),
    **dict.fromkeys(["Lipstick", "Lip Gloss", "Nail Polish", "Kajal and Eyeliner", "Foundation and Primer",
                     "Face Moisturisers"], "beauty"),
    **dict.fromkeys(["Deodorant", "Perfume and Body Mist", "Fragrance Gift Set"], "fragrance"),
    **dict.fromkeys(["Belts", "Caps", "Scarves", "Stoles", "Ties", "Cufflinks", "Accessory Gift Set", "Free Gifts"], "accessories"),
}

CATEGORY_WORDS = {   # for a seller-typed category like "Women > Footwear > Heels"
    "footwear": ["shoe", "footwear", "sandal", "heel", "flat", "sneaker", "slipper", "flip flop", "boot", "loafer"],
    "topwear": ["t-shirt", "tshirt", "shirt", "top", "sweatshirt", "sweater", "jacket", "dress", "hoodie", "tunic"],
    "bottomwear": ["jean", "trouser", "pant", "short", "capri", "legging", "skirt", "jogger"],
    "ethnic": ["kurta", "kurti", "saree", "sari", "dupatta", "lehenga", "ethnic"],
    "innerwear": ["brief", "boxer", "trunk", "bra", "innerwear", "vest", "nightsuit", "night suit", "nightdress", "lingerie"],
    "bags": ["bag", "backpack", "wallet", "clutch", "handbag", "duffel", "luggage"],
    "watches": ["watch"], "eyewear": ["sunglass", "eyewear", "spectacle"],
    "jewellery": ["jewel", "earring", "necklace", "ring", "bangle", "bracelet", "pendant"],
    "beauty": ["lipstick", "makeup", "kajal", "foundation", "moisturi", "cream", "nail", "beauty", "skin"],
    "fragrance": ["perfume", "deo", "fragrance", "body mist", "cologne"],
    "accessories": ["belt", "cap", "hat", "scarf", "stole", "tie", "sock", "cufflink"],
}


def category_from_text(text):
    t = (text or "").lower()
    best = None
    for cat, words in CATEGORY_WORDS.items():
        hits = sum(1 for w in words if w in t)
        if hits and (best is None or hits > best[1]):
            best = (cat, hits)
    return best[0] if best else None


# ---------------------------------------------------------------- marketplace policies (editable)
_COMMON_RESTRICTED = [
    {"term": "best", "reason": "Superlative claims can't be verified and are commonly disallowed in titles."},
    {"term": "cheapest", "reason": "Price claims belong in the price field, not the listing text."},
    {"term": "free", "reason": "Offers and freebies belong in the offer system, not the title."},
    {"term": "sale", "reason": "Promotional words belong in offers, not the listing text."},
    {"term": "offer", "reason": "Promotional words belong in offers, not the listing text."},
    {"term": "discount", "reason": "Promotional words belong in offers, not the listing text."},
    {"term": "hot deal", "reason": "Promotional language isn't allowed in product content."},
    {"term": "limited stock", "reason": "Urgency claims can mislead buyers."},
    {"term": "#1", "reason": "Ranking claims need verifiable proof."},
    {"term": "top rated", "reason": "Rating claims can mislead buyers; ratings come from reviews."},
    {"term": "bestseller", "reason": "Ranking claims are assigned by the marketplace, not the seller."},
    {"term": "original", "reason": "Authenticity claims in text don't prove anything; marketplaces verify brand authorisation separately."},
    {"term": "replica", "reason": "Replica or copy products infringe brand rights and are prohibited."},
    {"term": "first copy", "reason": "Copy products infringe brand rights and are prohibited."},
    {"term": "inspired by", "reason": "Referencing another brand can be treated as brand misuse."},
]
_COMMON_PROHIBITED_CLAIMS = [
    {"pattern": r"\b(cures?|treats?|heals?|prevents?)\b.{0,30}\b(disease|infection|acne|pain|diabetes|cancer|covid|hair ?fall)\b",
     "reason": "Medical or therapeutic claims need regulatory approval."},
    {"pattern": r"\bclinically (proven|tested)\b", "reason": "Clinical claims need published evidence the buyer can see."},
    {"pattern": r"\b100\s?% (safe|guaranteed|effective)\b", "reason": "Absolute guarantees can't be verified."},
    {"pattern": r"\blife ?time (guarantee|warranty)\b", "reason": "Lifetime warranty claims must match the actual warranty terms."},
    {"pattern": r"\b(anti[- ]?bacterial|anti[- ]?viral|kills? (germs|bacteria|virus))\b",
     "reason": "Antimicrobial claims need test certification."},
    {"pattern": r"\b(never|won'?t) (fade|tear|break|shrink)\b", "reason": "Absolute durability claims can't be guaranteed."},
]

POLICIES = {
    "generic": {
        "label": "Generic marketplace",
        "title_max": 150, "title_min": 30, "description_min_words": 50,
        "max_caps_words": 2, "allow_emoji": False, "allow_special": "-&,()/|.'%+",
        "main_image": {"min_side": 1000, "white_background": True},
        "restricted_terms": _COMMON_RESTRICTED,
        "prohibited_claims": _COMMON_PROHIBITED_CLAIMS,
    },
    "amazon": {
        "label": "Amazon-style",
        "title_max": 200, "title_min": 40, "description_min_words": 80,
        "max_caps_words": 1, "allow_emoji": False, "allow_special": "-&,()/|.'%+",
        "main_image": {"min_side": 1000, "white_background": True},
        "restricted_terms": _COMMON_RESTRICTED,
        "prohibited_claims": _COMMON_PROHIBITED_CLAIMS,
    },
    "flipkart": {
        "label": "Flipkart-style",
        "title_max": 150, "title_min": 30, "description_min_words": 60,
        "max_caps_words": 2, "allow_emoji": False, "allow_special": "-&,()/|.'%+",
        "main_image": {"min_side": 1000, "white_background": True},
        "restricted_terms": _COMMON_RESTRICTED,
        "prohibited_claims": _COMMON_PROHIBITED_CLAIMS,
    },
    "myntra": {
        "label": "Myntra-style (fashion)",
        "title_max": 100, "title_min": 20, "description_min_words": 40,
        "max_caps_words": 1, "allow_emoji": False, "allow_special": "-&,()/|.'%+",
        "main_image": {"min_side": 1080, "white_background": False},
        "restricted_terms": _COMMON_RESTRICTED,
        "prohibited_claims": _COMMON_PROHIBITED_CLAIMS,
    },
}


def default_policy(marketplace="generic"):
    return copy.deepcopy(POLICIES.get(marketplace, POLICIES["generic"]))


def field_in_text(field, text):
    pat = FIELD_PATTERNS.get(field)
    return bool(pat and re.search(pat, text or "", re.I))
