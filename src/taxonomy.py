"""Product-type knowledge used at inference time.

FAMILIES   groups near-synonym classes the model often confuses (deodorant vs perfume, kurti vs tunic).
           A title naming any member of the family counts as agreeing with the photo, and the family's
           confidence (the sum of its members' probabilities) decides whether we trust the prediction.
KEYWORDS   words a seller might use in a title for each class ("tee" for T-shirts, "edt" for perfume).
DISPLAY    the singular name used when we write a suggested title.
"""
import re

FAMILIES = {
    "Shoes": ["Casual Shoes", "Sports Shoes", "Formal Shoes"],
    "Sandals & flip flops": ["Sandals", "Sports Sandals", "Flip Flops"],
    "Fragrance": ["Deodorant", "Perfume and Body Mist", "Fragrance Gift Set"],
    "Kurtas & tunics": ["Kurtas", "Kurtis", "Tunics", "Kurta Sets"],
    "Nightwear": ["Night suits", "Nightdress", "Lounge Pants"],
    "Lip makeup": ["Lipstick", "Lip Gloss"],
    "Necklaces": ["Necklace and Chains", "Pendant", "Jewellery Set"],
    "Bangles & bracelets": ["Bangle", "Bracelet"],
    "Men's innerwear": ["Boxers", "Briefs", "Trunk"],
    "Scarves & stoles": ["Scarves", "Stoles", "Dupatta"],
    "Gift sets": ["Free Gifts", "Accessory Gift Set"],
    "Handbags & clutches": ["Handbags", "Clutches"],
    "Tops": ["Tops", "Tshirts"],
}
FAMILY_OF = {c: f for f, members in FAMILIES.items() for c in members}

KEYWORDS = {
    "Tshirts": ["tshirt", "tee", "polo"], "Shirts": ["shirt"], "Tops": ["top", "tee", "tank", "cami", "crop", "blouse", "tunic"],
    "Casual Shoes": ["shoe", "sneaker", "loafer", "moccasin", "boot", "chukka", "chelsea"], "Sports Shoes": ["shoe", "sneaker", "running", "trainer", "sports"],
    "Formal Shoes": ["shoe", "oxford", "derby", "brogue", "formal"], "Heels": ["heel", "pump", "stiletto", "wedge"],
    "Flats": ["flat", "ballerina", "belly", "bellies", "mojari", "jutti"], "Sandals": ["sandal", "floater"],
    "Sports Sandals": ["sandal", "floater"], "Flip Flops": ["flip", "flop", "slipper", "chappal", "slider"],
    "Deodorant": ["deo", "deodorant", "spray"], "Perfume and Body Mist": ["perfume", "mist", "edt", "edp", "eau", "cologne", "fragrance", "parfum"],
    "Fragrance Gift Set": ["fragrance", "perfume", "gift", "set"], "Watches": ["watch", "chronograph", "smartwatch"],
    "Sunglasses": ["sunglass", "sunglasses", "shades", "aviator", "wayfarer"], "Handbags": ["handbag", "bag", "tote", "sling", "satchel"],
    "Clutches": ["clutch"], "Backpacks": ["backpack", "rucksack"], "Laptop Bag": ["laptop"], "Duffel Bag": ["duffel", "duffle", "gym"],
    "Wallets": ["wallet", "purse"], "Belts": ["belt"], "Kurtas": ["kurta"], "Kurtis": ["kurti"], "Tunics": ["tunic"],
    "Kurta Sets": ["kurta"], "Sarees": ["saree", "sari"], "Jeans": ["jean", "denim"], "Trousers": ["trouser", "chino", "pant"],
    "Track Pants": ["track", "jogger"], "Lounge Pants": ["lounge", "pyjama", "pajama"], "Night suits": ["night", "pyjama", "pajama"],
    "Nightdress": ["nightdress", "nighty", "night"], "Shorts": ["short"], "Capris": ["capri"], "Leggings": ["legging", "jegging"],
    "Skirts": ["skirt"], "Dresses": ["dress", "gown", "maxi"], "Jackets": ["jacket", "blazer", "coat"],
    "Sweaters": ["sweater", "cardigan", "pullover"], "Sweatshirts": ["sweatshirt", "hoodie", "hoody"], "Caps": ["cap", "hat"],
    "Socks": ["sock"], "Ties": ["tie"], "Cufflinks": ["cufflink"], "Scarves": ["scarf", "scarves"], "Stoles": ["stole"],
    "Dupatta": ["dupatta"], "Innerwear Vests": ["vest", "camisole"], "Boxers": ["boxer"], "Briefs": ["brief"],
    "Trunk": ["trunk"], "Bra": ["bra"], "Earrings": ["earring", "stud", "jhumka"], "Ring": ["ring"], "Pendant": ["pendant"],
    "Necklace and Chains": ["necklace", "chain"], "Jewellery Set": ["jewellery", "jewelry", "set"], "Bangle": ["bangle", "kada"],
    "Bracelet": ["bracelet"], "Lipstick": ["lipstick", "lip"], "Lip Gloss": ["gloss", "lip"], "Nail Polish": ["nail"],
    "Kajal and Eyeliner": ["kajal", "eyeliner", "liner"], "Foundation and Primer": ["foundation", "primer"],
    "Face Moisturisers": ["moisturiser", "moisturizer", "cream", "lotion"], "Accessory Gift Set": ["gift", "set", "combo"],
    "Free Gifts": ["gift"],
}

DISPLAY = {
    "Tshirts": "T-shirt", "Shirts": "Shirt", "Tops": "Top", "Kurtas": "Kurta", "Watches": "Watch", "Handbags": "Handbag",
    "Dresses": "Dress", "Belts": "Belt", "Wallets": "Wallet", "Sweatshirts": "Sweatshirt", "Jackets": "Jacket", "Caps": "Cap",
    "Sweaters": "Sweater", "Backpacks": "Backpack", "Clutches": "Clutch", "Kurtis": "Kurti", "Sarees": "Saree",
    "Tunics": "Tunic", "Skirts": "Skirt", "Scarves": "Scarf", "Stoles": "Stole", "Ties": "Tie", "Night suits": "Night Suit",
    "Perfume and Body Mist": "Perfume", "Necklace and Chains": "Necklace", "Kajal and Eyeliner": "Kajal",
    "Foundation and Primer": "Foundation", "Face Moisturisers": "Face Moisturiser", "Innerwear Vests": "Vest",
    "Fragrance Gift Set": "Fragrance Gift Set", "Free Gifts": "Gift", "Earrings": "Earrings",
}
FAMILY_DISPLAY = {"Shoes": "Shoes", "Sandals & flip flops": "Sandals", "Fragrance": "Fragrance",
                  "Kurtas & tunics": "Kurta", "Nightwear": "Nightwear", "Lip makeup": "Lip Colour",
                  "Necklaces": "Necklace", "Bangles & bracelets": "Bracelet", "Men's innerwear": "Innerwear",
                  "Scarves & stoles": "Scarf", "Gift sets": "Gift Set", "Handbags & clutches": "Handbag", "Tops": "Top"}

GENDER_WORDS = {"men", "mens", "man", "women", "womens", "woman", "boys", "boy", "girls", "girl", "unisex", "kids"}


# Words sellers often run together. Each is split before matching ("TankTop" -> "tank top").
COMPOUNDS = {"tanktop": "tank top", "croptop": "crop top", "flipflop": "flip flop", "flipflops": "flip flops",
             "nightsuit": "night suit", "trackpant": "track pant", "trackpants": "track pants",
             "kurtaset": "kurta set", "kurtiset": "kurti set", "sportsshoe": "sports shoe", "sportsshoes": "sports shoes",
             "runningshoe": "running shoe", "runningshoes": "running shoes", "casualshoe": "casual shoe",
             "casualshoes": "casual shoes", "camisole": "cami"}

# Words that name one exact kind inside a family. A title saying "running shoes" for a photo the model is sure
# shows boots or casual shoes isn't a hard contradiction (same family), but it's worth a warning.
SUBTYPE_WORDS = {
    "Sports Shoes": {"running", "trainer", "sport", "training", "jogging", "gym", "walking"},
    "Formal Shoes": {"formal", "oxford", "derby", "brogue", "monk"},
    "Casual Shoes": {"boot", "loafer", "sneaker", "moccasin", "chukka", "chelsea", "casual"},
    "Flip Flops": {"flip", "flop", "slipper", "slider", "chappal"},
    "Sandals": {"sandal", "floater"},
    "Deodorant": {"deo", "deodorant"}, "Perfume and Body Mist": {"perfume", "edt", "edp", "cologne", "mist"},
    "Kurtis": {"kurti"}, "Kurtas": {"kurta"}, "Tunics": {"tunic"},
}
SUBTYPE_DISPLAY = {"Sports Shoes": "Running / Sports Shoes", "Formal Shoes": "Formal Shoes", "Casual Shoes": "Casual Shoes / Boots",
                   "Flip Flops": "Flip Flops", "Sandals": "Sandals", "Deodorant": "Deodorant",
                   "Perfume and Body Mist": "Perfume", "Kurtis": "Kurti", "Kurtas": "Kurta", "Tunics": "Tunic"}
_KNOWN_PARTS = None


def _split_word(w):
    """'TankTop' -> 'Tank Top' only when a part is a product or colour word, so brand names like 'OnePlus' stay."""
    global _KNOWN_PARTS
    if _KNOWN_PARTS is None:
        _KNOWN_PARTS = {k for v in KEYWORDS.values() for k in v} | {c.lower() for fam in COLOUR_FAMILIES for c in fam}
    low = w.lower()
    if low in COMPOUNDS:
        out = COMPOUNDS[low].split()
        return " ".join(o.capitalize() if w[:1].isupper() else o for o in out)
    parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", w).split()
    if len(parts) > 1 and any(p.lower().rstrip("s") in _KNOWN_PARTS or p.lower() in _KNOWN_PARTS for p in parts):
        return " ".join(parts)
    return w


def tidy_title(text, brand=None):
    """Split run-together product words and fix odd capitals ('PInk TankTop' -> 'Pink Tank Top').
    Brand words and short all-caps words (USB, PU) are left as they are."""
    bw = {b.lower() for b in (brand or "").split()}
    out = []
    for w in str(text or "").split():
        if w.lower() in bw:
            out.append(w); continue
        core = w.strip(",.;:!()")
        if core.isalpha() and len(core) > 3 and not core.isupper() and not core.islower() \
                and any(c.isupper() for c in core[1:]):
            split = _split_word(core)
            if split == core and core[:2].isupper():      # 'PInk' -> 'Pink'
                split = core.capitalize()
            w = w.replace(core, split)
        elif core.isalpha() and core.lower() in COMPOUNDS:
            w = w.replace(core, _split_word(core))
        out.append(w)
    return " ".join(out)


def norm_words(text):
    """Lower-case words with hyphens removed and a simple plural strip: 'T-Shirts' -> 'tshirt'.
    Run-together words are split first ('TankTop' -> 'tank', 'top')."""
    out = []
    text = " ".join(_split_word(w) if w.isalpha() else w for w in str(text).split())
    for w in re.findall(r"[a-z\-]+", str(text).lower()):
        if w in COMPOUNDS:
            out += norm_words(COMPOUNDS[w]); continue
        w = w.replace("-", "")
        if len(w) > 3 and w.endswith("es") and w[:-2].endswith(("ch", "sh", "ss", "x")):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w:
            out.append(w)
    return out


def keywords_for(article_type):
    base = KEYWORDS.get(article_type) or [norm_words(article_type)[-1]]
    return {norm_words(k)[0] for k in base if norm_words(k)}


def family_keywords(article_type):
    members = FAMILIES.get(FAMILY_OF.get(article_type), [article_type])
    return set().union(*(keywords_for(m) for m in members))


def all_type_keywords(vocab_types):
    return set().union(*(keywords_for(t) for t in vocab_types))


def display_name(article_type):
    return DISPLAY.get(article_type, article_type)


# Shades that sellers (and the catalogue's own labels) use loosely. A title saying "cream" for a photo the
# model reads as "beige" is not a real contradiction, so colours in the same group never count as a conflict.
COLOUR_FAMILIES = [
    {"Beige", "Cream", "Off White", "Skin", "White", "Peach"},
    {"Brown", "Tan", "Bronze", "Copper", "Rust", "Khaki", "Mustard"},
    {"Grey", "Grey Melange", "Charcoal", "Steel", "Silver"},
    {"Blue", "Navy Blue", "Turquoise Blue", "Teal"},
    {"Pink", "Peach", "Magenta", "Lavender"},
    {"Red", "Maroon", "Rust", "Magenta"},
    {"Purple", "Lavender", "Magenta"},
    {"Yellow", "Mustard", "Gold"},
    {"Green", "Olive", "Teal"},
    {"Black", "Charcoal"},
]


def colours_compatible(a, b):
    return a == b or any(a in fam and b in fam for fam in COLOUR_FAMILIES)
