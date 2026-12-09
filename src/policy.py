"""Marketplace policy compliance: restricted words, prohibited claims, formatting rules.
Rules come from rules.POLICIES (defaults) or a seller's own edited copy, so they're configurable."""
import re


def _find_term(term, text):
    pat = re.escape(term) if not term[0].isalnum() else rf"\b{re.escape(term)}\b"
    return [m for m in re.finditer(pat, text or "", re.I)]


def check(listing, policy):
    issues = []
    fields = [("title", listing.get("title", "")), ("description", listing.get("description", ""))]
    fields += [("bullets", b) for b in listing.get("bullets") or []]
    for rule in policy.get("restricted_terms", []):
        term = rule["term"]
        for where, text in fields:
            hits = _find_term(term, text)
            if hits:
                sev = "critical" if term.lower() in ("replica", "first copy") else "warning"
                issues.append({"rule": f"restricted:{term}", "severity": sev, "where": where, "quote": hits[0].group(0),
                               "message": f"‘{hits[0].group(0)}’ in the {where}.", "reason": rule["reason"]})
                break
    for rule in policy.get("prohibited_claims", []):
        for where, text in fields:
            m = re.search(rule["pattern"], text or "", re.I)
            if m:
                issues.append({"rule": "prohibited_claim", "severity": "critical", "where": where, "quote": m.group(0),
                               "message": f"Prohibited claim ‘{m.group(0)}’ in the {where}.", "reason": rule["reason"]})
                break
    return issues


def validate_policy(p):
    """Light validation for policies edited in the dashboard. Returns a list of problems (empty = valid)."""
    errs = []
    for k in ("title_max", "title_min", "description_min_words", "max_caps_words"):
        if not isinstance(p.get(k), int) or p[k] < 0:
            errs.append(f"{k} must be a whole number of 0 or more.")
    if isinstance(p.get("title_min"), int) and isinstance(p.get("title_max"), int) and p["title_min"] > p["title_max"]:
        errs.append("title_min can't be larger than title_max.")
    for r in p.get("restricted_terms", []):
        if not isinstance(r, dict) or not r.get("term") or not r.get("reason"):
            errs.append("Each restricted term needs a 'term' and a 'reason'.")
            break
    for r in p.get("prohibited_claims", []):
        try:
            re.compile(r.get("pattern", ""))
        except re.error as e:
            errs.append(f"Invalid pattern {r.get('pattern')!r}: {e}")
        if not r.get("reason"):
            errs.append("Each prohibited claim needs a 'reason'.")
            break
    mi = p.get("main_image", {})
    if not isinstance(mi.get("min_side", 0), int):
        errs.append("main_image.min_side must be a whole number.")
    return errs
