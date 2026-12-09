"""Claim detector: finds claims in the listing text that the product's own specifications don't support.

For each claim type we know (a) how sellers phrase the strong claim and (b) which specification can
support or contradict it. Three outcomes:
  critical  the specification contradicts the claim     ("genuine leather" but material = PU)
  warning   the claim is stronger than the specification ("100% waterproof" but spec = water-resistant)
  info      nothing in the specification backs the claim ("handmade" with no supporting detail): verify it
Rule-based on purpose: every warning can point to the exact words and the exact spec behind it.
"""
import re

CLAIMS = [
    {"id": "waterproof", "label": "Waterproof",
     "claim": r"\b(100\s?%\s?)?water[- ]?proof\b",
     "spec_fields": ["water_resistance", "material", "features"],
     "supports": r"\bwater[- ]?proof\b|\b(ipx?[78]|\d{2,3}\s?m|[5-9]\d?\s?atm|[1-9]\d\s?atm)\b",
     "weaker": r"\bwater[- ]?(resistant|resistance|repellent)\b|\bsplash\b|\bipx?[1-6]\b|\b(3|30)\s?m\b|\b[1-3]\s?atm\b",
     "msg_weaker": "The listing says waterproof, but the specification only supports water-resistant. Waterproof claims "
                   "imply submersion; use the specification's wording."},
    {"id": "genuine_leather", "label": "Genuine leather",
     "claim": r"\b(genuine|real|pure|100\s?%|full[- ]grain|top[- ]grain)\s+leather\b",
     "spec_fields": ["material", "upper_material"],
     "supports": r"\b(genuine|real|full[- ]grain|top[- ]grain|cow|buffalo|goat|sheep)?\s?(hide|leather)\b",
     "contradicts": r"\b(pu|p\.u\.|polyurethane|synthetic|faux|vegan|artificial|leatherette|rexine|pvc|polyester)\b",
     "msg_contradicts": "The listing claims genuine leather, but the material specification says {spec}."},
    {"id": "pure_cotton", "label": "Pure cotton",
     "claim": r"\b(100\s?%|pure)\s+cotton\b",
     "spec_fields": ["material", "fabric"],
     "supports": r"\b(100\s?%\s?cotton|pure cotton|cotton)\b",
     "contradicts": r"\b(poly(ester)?|spandex|elastane|lycra|viscose|rayon|nylon|blend|modal)\b",
     "msg_contradicts": "The listing claims 100% cotton, but the fabric specification includes {spec}."},
    {"id": "pure_silk", "label": "Pure silk",
     "claim": r"\b(100\s?%|pure|real)\s+silk\b",
     "spec_fields": ["material", "fabric"],
     "supports": r"\bsilk\b",
     "contradicts": r"\b(art silk|art-silk|poly(ester)? silk|faux silk|satin|polyester|georgette|chiffon|crepe)\b",
     "msg_contradicts": "The listing claims pure silk, but the fabric specification says {spec}."},
    {"id": "solid_gold", "label": "Gold",
     "claim": r"\b(pure|solid|real)\s+gold\b|\b(14|18|22|24)\s?(k|kt|carat)\s?gold\b",
     "spec_fields": ["material", "plating", "metal"],
     "supports": r"\b(14|18|22|24)\s?(k|kt|carat)\b|\bhallmark",
     "contradicts": r"\b(gold[- ]plated|plated|alloy|brass|copper|artificial|imitation|gold[- ]tone)\b",
     "msg_contradicts": "The listing suggests real gold, but the specification says {spec}."},
    {"id": "sterling_silver", "label": "Sterling silver",
     "claim": r"\b(sterling|pure|925)\s+silver\b|\bsilver\s?925\b",
     "spec_fields": ["material", "plating", "metal"],
     "supports": r"\b(925|sterling)\b",
     "contradicts": r"\b(silver[- ]plated|plated|alloy|brass|oxidi[sz]ed|german silver|white metal)\b",
     "msg_contradicts": "The listing claims sterling silver, but the specification says {spec}."},
    {"id": "stainless_steel", "label": "Stainless steel",
     "claim": r"\bstainless\s+steel\b",
     "spec_fields": ["material", "strap", "case"],
     "supports": r"\bstainless\b",
     "contradicts": r"\b(alloy|zinc|plastic|resin|aluminium|aluminum)\b",
     "msg_contradicts": "The listing says stainless steel, but the specification says {spec}."},
    {"id": "polarized", "label": "Polarised lenses",
     "claim": r"\bpolari[sz]ed\b",
     "spec_fields": ["lens", "features"],
     "supports": r"\bpolari[sz]ed\b",
     "contradicts": r"\b(non[- ]?polari[sz]ed|uv\s?400 only)\b",
     "msg_contradicts": "The listing says polarised, but the lens specification says {spec}."},
    {"id": "warranty", "label": "Warranty",
     "claim": r"\b(\d+)\s?(year|yr|month)s?\s+warranty\b|\blife ?time warranty\b",
     "spec_fields": ["warranty"],
     "compare_numbers": True},
    {"id": "origin", "label": "Country of origin",
     "claim": r"\bmade in ([a-z]+)\b",
     "spec_fields": ["country_of_origin", "origin"],
     "compare_country": True},
    {"id": "handmade", "label": "Handmade",
     "claim": r"\b(hand[- ]?made|hand[- ]?crafted|hand[- ]?woven|hand[- ]?embroidered)\b",
     "spec_fields": ["features", "craft", "work_type"],
     "supports": r"\bhand",
     "unsupported_msg": "‘{quote}’ isn't backed by any specification. Add it to the specifications if it's true, or remove it."},
    {"id": "performance", "label": "Performance claim",
     "claim": r"\b(anti[- ]?slip|shock[- ]?proof|scratch[- ]?proof|stain[- ]?proof|wrinkle[- ]?free|odou?r[- ]?free|"
              r"fade[- ]?proof|tear[- ]?proof|unbreakable|crush[- ]?proof)\b",
     "spec_fields": ["features", "material"],
     "supports": r"\b(anti[- ]?slip|shock|scratch|stain|wrinkle|odou?r|fade|tear|unbreakable|crush)",
     "unsupported_msg": "‘{quote}’ is a performance claim with no supporting specification or test. Verify it before publishing."},
    {"id": "long_lasting", "label": "Duration claim",
     "claim": r"\b(\d{1,2})\s?(\+\s?)?(hours?|hrs?)\b.{0,20}\b(lasting|stay|wear|fragrance|battery)|\b(long[- ]lasting|all[- ]day)\b",
     "spec_fields": ["features", "duration"],
     "supports": r"\b\d{1,2}\s?(hours?|hrs?)\b",
     "unsupported_msg": "‘{quote}’ needs a specification or test result behind it."},
]

_WORD_NUM = {"lifetime": 999}


def _spec_text(specs, fields):
    vals = []
    for f in fields:
        v = specs.get(f)
        if v:
            vals.append(str(v))
    return " ".join(vals)


def _months(text):
    m = re.search(r"(\d+)\s?(year|yr|month)", text or "", re.I)
    if m:
        n = int(m.group(1))
        return n * 12 if m.group(2).lower().startswith(("year", "yr")) else n
    if re.search(r"life ?time", text or "", re.I):
        return 999
    return None


def detect(listing):
    """listing: dict with title, description, bullets (list), specs (dict). Returns a list of findings."""
    specs = {k.lower(): v for k, v in (listing.get("specs") or {}).items() if v}
    parts = [("title", listing.get("title", "")), ("description", listing.get("description", ""))]
    parts += [("bullets", b) for b in listing.get("bullets") or []]
    findings, seen = [], set()
    for rule in CLAIMS:
        for where, text in parts:
            for m in re.finditer(rule["claim"], text or "", re.I):
                quote = m.group(0).strip()
                key = (rule["id"], quote.lower())
                if key in seen:                       # same claim elsewhere: note the extra place only
                    for f0 in findings:
                        if (f0["id"], f0["quote"].lower()) == key and where not in f0["places"]:
                            f0["places"].append(where)
                    continue
                seen.add(key)
                spec = _spec_text(specs, rule["spec_fields"])
                f = {"claim": rule["label"], "id": rule["id"], "where": where, "places": [where], "quote": quote, "spec": spec or None}
                if rule.get("compare_numbers"):
                    claimed, actual = _months(quote), _months(spec)
                    if not spec:
                        f.update(severity="info", message=f"‘{quote}’ is claimed but the warranty field is empty. Add the actual warranty terms.")
                    elif claimed and actual is not None and claimed > actual:
                        f.update(severity="critical", message=f"The text promises ‘{quote}’, but the warranty specification says ‘{spec}’.")
                    else:
                        continue
                elif rule.get("compare_country"):
                    country = m.group(1).lower()
                    if not spec:
                        f.update(severity="info", message=f"‘{quote}’ is claimed but the country of origin field is empty.")
                    elif country not in spec.lower():
                        f.update(severity="critical", message=f"The text says ‘{quote}’, but the country of origin is ‘{spec}’.")
                    else:
                        continue
                elif spec and rule.get("contradicts") and re.search(rule["contradicts"], spec, re.I):
                    culprit = next((str(specs[k]) for k in rule["spec_fields"]
                                    if specs.get(k) and re.search(rule["contradicts"], str(specs[k]), re.I)), spec)
                    f.update(severity="critical", spec=culprit, message=rule["msg_contradicts"].format(spec=culprit))
                elif spec and rule.get("weaker") and re.search(rule["weaker"], spec, re.I) and not re.search(rule["supports"], spec, re.I):
                    f.update(severity="warning", message=rule["msg_weaker"])
                elif spec and rule.get("supports") and re.search(rule["supports"], spec, re.I):
                    continue                                    # supported by the specification
                else:
                    msg = rule.get("unsupported_msg", "‘{quote}’ isn't backed by the specifications. Add the supporting "
                                                      "specification if it's true, or soften the wording.")
                    f.update(severity="info", message=msg.format(quote=quote))
                findings.append(f)
    order = {"critical": 0, "warning": 1, "info": 2}
    return sorted(findings, key=lambda x: order[x["severity"]])
