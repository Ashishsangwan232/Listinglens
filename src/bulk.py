"""Bulk listing auditor: CSV/Excel in, a ranked report out (on screen and as an Excel file).

Columns are matched by common names (case-insensitive): title, description, bullets, brand, category, price, mrp,
sku and image_url. Every other column is treated as a specification (colour, size, material, ...).
Without image URLs (or with image checks off) the audit is text-only and the score is rescaled to 100.
Runs as a background job so the browser can show progress.
"""
import io
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image

import audit as audit_mod
import duplicates

MAX_ROWS = 1000
ALIASES = {
    "title": ["title", "product title", "product name", "name", "item name", "listing title"],
    "description": ["description", "product description", "desc", "long description", "details"],
    "bullets": ["bullets", "bullet points", "key features", "features", "highlights", "about this item"],
    "brand": ["brand", "brand name", "manufacturer"],
    "category": ["category", "product category", "item type", "product type", "category path"],
    "price": ["price", "selling price", "sp", "sale price", "your price"],
    "mrp": ["mrp", "list price", "max retail price"],
    "sku": ["sku", "seller sku", "id", "product id", "item id", "style id", "asin", "fsn"],
    "image_url": ["image", "image url", "image_url", "main image", "main image url", "image link", "image_link", "img"],
}
JOBS = {}
_lock = threading.Lock()


class BulkError(Exception):
    pass


def read_table(data: bytes, filename: str):
    name = filename.lower()
    try:
        if name.endswith((".xlsx", ".xlsm", ".xls")):
            df = pd.read_excel(io.BytesIO(data), dtype=str)
        else:
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(data), dtype=str, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
    except Exception as e:
        raise BulkError(f"Couldn't read the file: {e}")
    df = df.dropna(how="all").fillna("")
    if df.empty:
        raise BulkError("The file has no rows.")
    cols = {c: str(c).strip().lower().replace("_", " ") for c in df.columns}
    mapping = {}
    for key, names in ALIASES.items():
        for c, low in cols.items():
            if low in names or low.replace(" ", "_") in names:
                mapping.setdefault(key, c)
    if "title" not in mapping:
        raise BulkError("No title column found. Name one of the columns 'title' or 'product name'.")
    if len(df) > MAX_ROWS:
        raise BulkError(f"The file has {len(df)} rows; the limit is {MAX_ROWS}. Split it into smaller files.")
    used = set(mapping.values())
    spec_cols = [c for c in df.columns if c not in used]
    rows = []
    for i, r in df.iterrows():
        L = {k: str(r[c]).strip() for k, c in mapping.items()}
        L["specs"] = {str(c): str(r[c]).strip() for c in spec_cols if str(r[c]).strip()}
        L["row"] = int(i) + 2          # spreadsheet row number (header is row 1)
        rows.append(L)
    return rows, mapping, spec_cols


def _fetch_image(url, timeout=8):
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 ListingChecker"})
        if r.status_code == 200:
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None
    return None


def start(rows, checker, policy, check_images, owner):
    job = {"id": uuid.uuid4().hex[:12], "owner": owner, "total": len(rows), "done": 0, "state": "running",
           "started": time.time(), "results": None, "error": None, "stage": "Auditing listings"}
    with _lock:
        JOBS[job["id"]] = job
    threading.Thread(target=_run, args=(job, rows, checker, policy, check_images), daemon=True).start()
    return job["id"]


def _run(job, rows, checker, policy, check_images):
    try:
        images = [None] * len(rows)
        if check_images and any(r.get("image_url") for r in rows):
            job["stage"] = "Downloading images"
            with ThreadPoolExecutor(8) as ex:
                images = list(ex.map(lambda r: _fetch_image(r["image_url"]) if r.get("image_url") else None, rows))
        job["stage"] = "Auditing listings"
        results = []
        for i, (L, im) in enumerate(zip(rows, images)):
            rep = audit_mod.audit(L, [im] if im is not None else [], checker if im is not None else None, policy,
                                  check_images=im is not None)
            results.append({"row": L["row"], "sku": L.get("sku", ""), "title": rep["listing"]["title"], "score": rep["score"],
                            "status": rep["status"], "status_label": rep["status_label"], "category": rep["category"]["label"],
                            "images_checked": rep["images_checked"], "image_failed": bool(L.get("image_url")) and check_images and im is None,
                            "components": {k: v["score"] for k, v in rep["components"].items()},
                            "counts": rep["counts"],
                            "issues": [{"severity": x["severity"], "section": x["section"], "message": x["message"],
                                        "label": audit_mod.issue_label(x)}
                                       for x in rep["issues"] if x["severity"] != "info"],
                            "photo_status": rep["model"]["status"] if rep["model"] else None})
            job["done"] = i + 1
        job["stage"] = "Looking for duplicates"
        items = [{"id": r["row"], "title": r["title"], "brand": L.get("brand"), "specs": L.get("specs"), "image": im}
                 for r, L, im in zip(results, rows, images)]
        dups = duplicates.find(items, checker, max_pairs=500) if len(items) > 1 else []
        job["results"] = summarise(results, dups)
        job["state"] = "done"
    except Exception as e:      # surfaced to the user as the job's error
        job["state"], job["error"] = "error", f"The audit stopped: {e}"


def summarise(results, dups):
    n = len(results)
    by_status = {s: sum(1 for r in results if r["status"] == s) for s in ("healthy", "needs_improvement", "critical")}
    from collections import Counter
    common = Counter()
    for r in results:
        for x in r["issues"]:
            common[(x["section"], x["label"])] += 1
    worst = sorted(results, key=lambda r: (r["score"], -r["counts"]["critical"]))
    return {"count": n, "average_score": round(sum(r["score"] for r in results) / n, 1) if n else 0,
            "by_status": by_status, "listings": worst,
            "attention": [r for r in worst if r["status"] == "critical"][:20],
            "common_issues": [{"section": s, "issue": k, "listings": c} for (s, k), c in common.most_common(12)],
            "duplicates": dups, "images_checked": sum(1 for r in results if r["images_checked"]),
            "image_failures": sum(1 for r in results if r["image_failed"])}


def get(job_id, owner):
    j = JOBS.get(job_id)
    return j if j and j["owner"] == owner else None


def report_xlsx(res):
    """Excel report: Summary, Listings (worst first), Issues, Duplicates."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summ = pd.DataFrame([
            ["Listings audited", res["count"]], ["Average quality score", res["average_score"]],
            ["Healthy (ready to publish)", res["by_status"]["healthy"]],
            ["Needs improvement", res["by_status"]["needs_improvement"]],
            ["Critical (fix first)", res["by_status"]["critical"]],
            ["Listings with images checked", res["images_checked"]], ["Possible duplicate pairs", len(res["duplicates"])]],
            columns=["Metric", "Value"])
        summ.to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame(res["common_issues"]).rename(columns={"section": "Section", "issue": "Issue", "listings": "Listings affected"}) \
            .to_excel(xw, sheet_name="Summary", index=False, startrow=len(summ) + 2)
        pd.DataFrame([{"Row": r["row"], "SKU": r["sku"], "Title": r["title"], "Score": r["score"], "Status": r["status_label"],
                       "Category": r["category"], "Critical": r["counts"]["critical"], "Warnings": r["counts"]["warning"],
                       "Top issue": r["issues"][0]["message"] if r["issues"] else "",
                       "Images checked": "Yes" if r["images_checked"] else "No"} for r in res["listings"]]) \
            .to_excel(xw, sheet_name="Listings", index=False)
        pd.DataFrame([{"Row": r["row"], "SKU": r["sku"], "Severity": x["severity"].capitalize(), "Section": x["section"],
                       "Issue": x["message"]} for r in res["listings"] for x in r["issues"]]) \
            .to_excel(xw, sheet_name="Issues", index=False)
        pd.DataFrame([{"Row A": d["a"], "Row B": d["b"], "Kind": d["kind"].replace("_", " "), "Title A": d["a_title"],
                       "Title B": d["b_title"], "Text similarity": d["text_similarity"],
                       "Image similarity": d["image_similarity"]} for d in res["duplicates"]]) \
            .to_excel(xw, sheet_name="Duplicates", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(70, max(10, width + 2))
            ws.freeze_panes = "A2"
    return buf.getvalue()
