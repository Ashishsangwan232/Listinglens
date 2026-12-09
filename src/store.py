"""Accounts, sessions, audit history and per-seller policy rules, in one SQLite file (data/app.db).

Passwords: salted PBKDF2-SHA256 (200,000 iterations), compared in constant time. Sessions: random 32-byte
tokens in an HttpOnly cookie, expiring after 14 days. Uploaded photos are stored on disk next to the database.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from audit import issue_label

DATA = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
DB = DATA / "app.db"
UPLOADS = DATA / "uploads"
SESSION_DAYS = 14
_lock = threading.RLock()   # re-entrant: helpers that hold it call db(), which takes it too

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('seller','shopper')), salt BLOB NOT NULL, pw BLOB NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS audits (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, created REAL NOT NULL,
  kind TEXT NOT NULL, title TEXT, score INTEGER, status TEXT, data TEXT NOT NULL, images TEXT NOT NULL DEFAULT '[]');
CREATE INDEX IF NOT EXISTS audits_user ON audits(user_id, created DESC);
CREATE TABLE IF NOT EXISTS tracked (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL,
  group_key TEXT NOT NULL, item_key TEXT NOT NULL, name TEXT, data TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS tracked_key ON tracked(user_id, kind, item_key, created DESC);
CREATE TABLE IF NOT EXISTS policies (user_id INTEGER NOT NULL, marketplace TEXT NOT NULL, data TEXT NOT NULL,
  PRIMARY KEY(user_id, marketplace));
CREATE TABLE IF NOT EXISTS image_index (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, source TEXT NOT NULL,
  title TEXT, url TEXT, emb BLOB NOT NULL, created REAL NOT NULL);
"""


def _conn():
    DATA.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


_db = None


def db():
    global _db
    with _lock:
        if _db is None:
            _db = _conn()
            _db.executescript(SCHEMA)
            _db.commit()
    return _db


class AuthError(Exception):
    pass


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)


def create_user(email, name, password, role):
    email = (email or "").strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise AuthError("Enter a valid email address.")
    if len(password or "") < 8:
        raise AuthError("Use a password of at least 8 characters.")
    if role not in ("seller", "shopper"):
        raise AuthError("Choose shopper or seller.")
    name = (name or "").strip() or email.split("@")[0]
    salt = secrets.token_bytes(16)
    with _lock:
        try:
            cur = db().execute("INSERT INTO users(email,name,role,salt,pw,created) VALUES(?,?,?,?,?,?)",
                               (email, name[:60], role, salt, _hash(password, salt), time.time()))
            db().commit()
        except sqlite3.IntegrityError:
            raise AuthError("An account with this email already exists. Log in instead.")
    return cur.lastrowid


def verify(email, password):
    row = db().execute("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
    if not row or not hmac.compare_digest(_hash(password or "", row["salt"]), row["pw"]):
        raise AuthError("Email or password is incorrect.")
    return dict(row)


def new_session(user_id):
    token = secrets.token_urlsafe(32)
    with _lock:
        db().execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        db().execute("INSERT INTO sessions VALUES(?,?,?)", (token, user_id, time.time() + SESSION_DAYS * 86400))
        db().commit()
    return token


def user_for(token):
    if not token:
        return None
    row = db().execute("SELECT u.id, u.email, u.name, u.role FROM sessions s JOIN users u ON u.id = s.user_id "
                       "WHERE s.token=? AND s.expires > ?", (token, time.time())).fetchone()
    return dict(row) if row else None


def end_session(token):
    with _lock:
        db().execute("DELETE FROM sessions WHERE token=?", (token,))
        db().commit()


# ---------------------------------------------------------------- history
def save_image(user_id, img):
    name = f"{user_id}_{secrets.token_hex(8)}.jpg"
    im = img.convert("RGB")
    im.thumbnail((2000, 2000))
    im.save(UPLOADS / name, quality=92)
    return name


def image_path(user_id, name):
    if not re.fullmatch(r"\d+_[0-9a-f]{16}\.jpg", name or "") or not name.startswith(f"{user_id}_"):
        return None
    p = UPLOADS / name
    return p if p.exists() else None


def save_audit(user_id, kind, title, score, status, data, images=()):
    with _lock:
        cur = db().execute("INSERT INTO audits(user_id,created,kind,title,score,status,data,images) VALUES(?,?,?,?,?,?,?,?)",
                           (user_id, time.time(), kind, (title or "")[:300], score, status,
                            json.dumps(data, default=str), json.dumps(list(images))))
        db().commit()
    return cur.lastrowid


def update_audit(user_id, audit_id, **fields):
    sets, vals = [], []
    for k in ("title", "score", "status"):
        if k in fields:
            sets.append(f"{k}=?"); vals.append(fields[k])
    if "data" in fields:
        sets.append("data=?"); vals.append(json.dumps(fields["data"], default=str))
    if not sets:
        return
    with _lock:
        db().execute(f"UPDATE audits SET {', '.join(sets)} WHERE id=? AND user_id=?", (*vals, audit_id, user_id))
        db().commit()


def get_audit(user_id, audit_id):
    row = db().execute("SELECT * FROM audits WHERE id=? AND user_id=?", (audit_id, user_id)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["data"], d["images"] = json.loads(d["data"]), json.loads(d["images"])
    return d


def list_audits(user_id, kind=None, limit=200):
    q = "SELECT id, created, kind, title, score, status, images FROM audits WHERE user_id=?"
    args = [user_id]
    if kind:
        q += " AND kind=?"; args.append(kind)
    rows = db().execute(q + " ORDER BY created DESC LIMIT ?", (*args, limit)).fetchall()
    return [{**dict(r), "images": json.loads(r["images"])} for r in rows]


def delete_audit(user_id, audit_id):
    a = get_audit(user_id, audit_id)
    if not a:
        return False
    with _lock:
        db().execute("DELETE FROM audits WHERE id=? AND user_id=?", (audit_id, user_id))
        db().commit()
    for name in a["images"]:
        p = image_path(user_id, name)
        if p and not db().execute("SELECT 1 FROM audits WHERE images LIKE ?", (f'%{name}%',)).fetchone():
            p.unlink(missing_ok=True)
    return True


def overview(user_id):
    rows = db().execute("SELECT created, kind, score, status, data FROM audits WHERE user_id=? AND kind='audit' "
                        "ORDER BY created", (user_id,)).fetchall()
    from collections import Counter
    issues, by_status, by_day, comps = Counter(), Counter(), {}, {}
    for r in rows:
        by_status[r["status"]] += 1
        day = time.strftime("%Y-%m-%d", time.localtime(r["created"]))
        by_day.setdefault(day, []).append(r["score"])
        d = json.loads(r["data"])
        for i in d.get("issues", []):
            if i["severity"] != "info":
                issues[(i["section"], issue_label(i))] += 1
        for k, v in (d.get("components") or {}).items():
            if v.get("score") is not None:
                comps.setdefault(k, []).append(v["score"] / v["max"])
    counts = dict(Counter(r["kind"] for r in db().execute("SELECT kind FROM audits WHERE user_id=?", (user_id,)).fetchall()))
    n = len(rows)
    return {"listings": n, "average_score": round(sum(r["score"] for r in rows) / n, 1) if n else None,
            "by_status": {s: by_status.get(s, 0) for s in ("healthy", "needs_improvement", "critical")},
            "trend": [{"day": d, "average": round(sum(v) / len(v), 1), "count": len(v)} for d, v in sorted(by_day.items())][-30:],
            "top_issues": [{"section": s, "issue": k, "count": c} for (s, k), c in issues.most_common(8)],
            "components": {k: round(sum(v) / len(v) * 100) for k, v in comps.items()},
            "activity": counts}


# ---------------------------------------------------------------- policies
def get_policy(user_id, marketplace):
    row = db().execute("SELECT data FROM policies WHERE user_id=? AND marketplace=?", (user_id, marketplace)).fetchone()
    return json.loads(row["data"]) if row else None


def set_policy(user_id, marketplace, data):
    with _lock:
        db().execute("INSERT OR REPLACE INTO policies VALUES(?,?,?)", (user_id, marketplace, json.dumps(data)))
        db().commit()


def reset_policy(user_id, marketplace):
    with _lock:
        db().execute("DELETE FROM policies WHERE user_id=? AND marketplace=?", (user_id, marketplace))
        db().commit()


# ---------------------------------------------------------------- tracking (competitors, retailers)
def snapshot(user_id, kind, group_key, item_key, name, data):
    """Save a snapshot and return the previous one for the same item (or None)."""
    prev = db().execute("SELECT data, created FROM tracked WHERE user_id=? AND kind=? AND item_key=? ORDER BY created DESC LIMIT 1",
                        (user_id, kind, item_key)).fetchone()
    with _lock:
        db().execute("INSERT INTO tracked(user_id,kind,group_key,item_key,name,data,created) VALUES(?,?,?,?,?,?,?)",
                     (user_id, kind, group_key, item_key, name, json.dumps(data, default=str), time.time()))
        db().commit()
    return ({**json.loads(prev["data"]), "_created": prev["created"]} if prev else None)


def latest_tracked(user_id, kind):
    rows = db().execute("""SELECT t.* FROM tracked t JOIN (SELECT item_key, MAX(created) m FROM tracked WHERE user_id=? AND kind=?
                           GROUP BY item_key) x ON x.item_key=t.item_key AND x.m=t.created WHERE t.user_id=? AND t.kind=?
                           ORDER BY t.created DESC""", (user_id, kind, user_id, kind)).fetchall()
    return [{**dict(r), "data": json.loads(r["data"])} for r in rows]


def tracked_history(user_id, kind, since_days=30):
    rows = db().execute("SELECT item_key, name, group_key, data, created FROM tracked WHERE user_id=? AND kind=? AND created>? ORDER BY created",
                        (user_id, kind, time.time() - since_days * 86400)).fetchall()
    return [{**dict(r), "data": json.loads(r["data"])} for r in rows]


# ------------------------------------------------------------------ photo reuse index
def index_image(user_id, source, title, url, emb):
    """Remember a product photo's CNN embedding, so the same photo on another listing can be recognised."""
    import numpy as np
    e = np.asarray(emb, dtype=np.float32)
    e = e / max(float(np.linalg.norm(e)), 1e-6)
    with _lock:
        db().execute("INSERT INTO image_index(user_id,source,title,url,emb,created) VALUES(?,?,?,?,?,?)",
                     (user_id, source, title, url, e.astype(np.float16).tobytes(), time.time()))
        db().commit()


def similar_images(emb, min_sim=0.95, exclude_url=None, limit=5000):
    import numpy as np
    rows = db().execute("SELECT user_id, source, title, url, emb, created FROM image_index ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    if not rows:
        return []
    e = np.asarray(emb, dtype=np.float32); e = e / max(float(np.linalg.norm(e)), 1e-6)
    M = np.stack([np.frombuffer(r["emb"], dtype=np.float16).astype(np.float32) for r in rows])
    sims = M @ e
    out = []
    for r, s in zip(rows, sims):
        if s >= min_sim and not (exclude_url and r["url"] == exclude_url):
            out.append({"user_id": r["user_id"], "source": r["source"], "title": r["title"], "url": r["url"],
                        "similarity": round(float(s), 3), "created": r["created"]})
    return sorted(out, key=lambda x: -x["similarity"])[:10]
