"""Competitor and retailer tracking: snapshots over time, change alerts and dashboard numbers."""
import re
import time

import store


def item_key(c):
    return (c.get("url") or "").split("?")[0].lower() or "t:" + re.sub(r"[^a-z0-9]+", " ", (c.get("title") or "").lower()).strip()


def _when(t):
    return time.strftime("%d %b", time.localtime(t))


def track_competitors(user_id, product_key, product_title, my_price, result):
    """Save one snapshot per competitor; return alerts comparing with each one's previous snapshot."""
    alerts = []
    for c in result["competitors"]:
        key = item_key(c)
        data = {k: c.get(k) for k in ("name", "title", "price", "mrp", "discount_pct", "availability", "score", "url")}
        data.update(product=product_title, my_price=my_price)
        prev = store.snapshot(user_id, "competitor", product_key, key, c["name"], data)
        if prev is None:
            alerts.append({"type": "new", "text": f"{c['name']} added. Next time you compare, price, discount and stock "
                                                  f"changes for “{product_title}” will show up here."})
            continue
        since = _when(prev["_created"])
        if prev.get("price") and c.get("price") and abs(c["price"] - prev["price"]) / prev["price"] >= 0.03:
            d = (c["price"] - prev["price"]) / prev["price"] * 100
            alerts.append({"type": "price", "text": f"{c['name']} {'cut' if d < 0 else 'raised'} its price {abs(d):.0f}% "
                                                    f"(₹{prev['price']:,.0f} → ₹{c['price']:,.0f}) since {since}."})
        if (c.get("discount_pct") or 0) - (prev.get("discount_pct") or 0) >= 5:
            alerts.append({"type": "promo", "text": f"{c['name']} started a deeper discount: {c['discount_pct']:.0f}% off."})
        if prev.get("availability") != c.get("availability") and c.get("availability"):
            alerts.append({"type": "stock", "text": f"{c['name']} is now {'out of stock' if c['availability'] == 'out_of_stock' else 'back in stock'}."})
        if prev.get("score") is not None and c.get("score") is not None and c["score"] - prev["score"] >= 8:
            alerts.append({"type": "content", "text": f"{c['name']} improved its listing (score {prev['score']} → {c['score']})."})
    return alerts


def dashboard(user_id):
    rows = store.latest_tracked(user_id, "competitor")
    hist = store.tracked_history(user_id, "competitor", 60)
    items = []
    for r in rows:
        d = r["data"]
        diff = None
        if d.get("price") and d.get("my_price"):
            diff = round((d["my_price"] - d["price"]) / d["price"] * 100, 1)   # + = you're more expensive
        items.append({**d, "key": r["item_key"], "group": r["group_key"], "checked": r["created"], "your_price_diff_pct": diff})
    diffs = [i["your_price_diff_pct"] for i in items if i["your_price_diff_pct"] is not None]
    promo = [i for i in items if (i.get("discount_pct") or 0) >= 5]
    oos = [i for i in items if i.get("availability") == "out_of_stock"]
    products = {}
    for i in items:
        products.setdefault(i["product"] or i["group"], {"product": i["product"], "my_price": i.get("my_price"), "competitors": []})
        products[i["product"] or i["group"]]["competitors"].append({"name": i["name"], "price": i.get("price")})
    highlights = []
    priced = [i for i in items if i["your_price_diff_pct"] is not None]
    if priced:
        g = max(priced, key=lambda i: abs(i["your_price_diff_pct"]))
        highlights.append(f"Largest price gap: {g['name']} on “{g['product']}”, you're {abs(g['your_price_diff_pct']):.0f}% "
                          f"{'more expensive' if g['your_price_diff_pct'] > 0 else 'cheaper'}.")
    if promo:
        p = max(promo, key=lambda i: i["discount_pct"])
        highlights.append(f"Most aggressive discount: {p['name']}, {p['discount_pct']:.0f}% off on “{p['product']}”.")
    scored = [i for i in items if i.get("score") is not None]
    if scored:
        b = max(scored, key=lambda i: i["score"])
        highlights.append(f"Strongest competitor listing: {b['name']} (content score {b['score']}).")
    # price history per competitor, for alerts on the dashboard and a trend chart
    series = {}
    for h in hist:
        if h["data"].get("price"):
            series.setdefault(h["item_key"], {"name": h["name"], "points": []})["points"].append(
                {"t": h["created"], "price": h["data"]["price"]})
    return {"kpis": {"competitors": len(items), "products": len(products),
                     "avg_price_diff_pct": round(sum(diffs) / len(diffs), 1) if diffs else None,
                     "promo_rate": round(len(promo) / len(items) * 100) if items else None,
                     "out_of_stock": len(oos)},
            "products": list(products.values()), "items": items, "highlights": highlights,
            "series": [v for v in series.values() if len(v["points"]) > 1]}
