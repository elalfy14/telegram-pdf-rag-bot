"""Per-user limits so a public bot can't burn the owner's Groq key.

All numbers are env vars with safe defaults. The owner (OWNER_CHAT_ID) is exempt.
Usage is stored in data/_usage.json, one record per day (Cairo time, UTC+2).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone

COSTS = {"ask": 1, "page": 0, "explain": 2, "quiz": 2, "translate": 2, "export": 1,
         "summary": 4, "keypoints": 4, "voice": 1, "image": 2}
_lock = threading.Lock()


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def cfg() -> dict:
    return {
        "units": _int("DAILY_UNITS", 40),              # per user per day (an answer = 1, summary = 4)
        "global_units": _int("GLOBAL_DAILY_UNITS", 3000),
        "files": _int("DAILY_FILES", 6),                # uploads per user per day
        "images": _int("DAILY_IMAGES", 10),
        "max_docs": _int("MAX_DOCS_PER_USER", 5),       # stored at once
        "max_pages": _int("MAX_PDF_PAGES", 200),
        "max_mb": _int("MAX_FILE_MB", 20),
        "ocr_pages": _int("MAX_OCR_PAGES", 12),
        "voice_seconds": _int("MAX_VOICE_SECONDS", 120),
    }


def owner_id() -> str:
    return os.environ.get("OWNER_CHAT_ID", "").strip()


def is_owner(chat_id: int) -> bool:
    return bool(owner_id()) and str(chat_id) == owner_id()


def today() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%d")


class Usage:
    def __init__(self, data_dir: str):
        self.path = os.path.join(data_dir, "_usage.json")

    def _load(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            data = {}
        if data.get("day") != today():
            data = {"day": today(), "users": {}, "totals": data.get("totals", {})}
        return data

    def _save(self, data: dict) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)

    def _user(self, data: dict, chat_id: int) -> dict:
        return data["users"].setdefault(str(chat_id), {"units": 0, "files": 0, "images": 0})

    def charge(self, chat_id: int, kind: str, count_key: str = "units", amount: int | None = None) -> str | None:
        """Try to spend. Returns None if allowed, else an Arabic message explaining the limit."""
        if is_owner(chat_id):
            return None
        c = cfg()
        amount = COSTS.get(kind, 1) if amount is None else amount
        limit = c[count_key]
        with _lock:
            data = self._load()
            user = self._user(data, chat_id)
            total = sum(u["units"] for u in data["users"].values())
            if count_key == "units" and total + amount > c["global_units"]:
                return "البوت وصل للحد اليومي الكلي. جرّب بكرة 🙏"
            if user[count_key] + amount > limit:
                what = {"units": "عدد الأسئلة", "files": "رفع الملفات", "images": "الصور"}[count_key]
                return (f"وصلت للحد اليومي في {what} ({limit}). "
                        "بيتجدد كل يوم الساعة 12 بالليل بتوقيت القاهرة 🌙")
            user[count_key] += amount
            data["totals"][data["day"]] = data["totals"].get(data["day"], 0) + (amount if count_key == "units" else 0)
            self._save(data)
        return None

    def refund(self, chat_id: int, kind: str, count_key: str = "units", amount: int | None = None) -> None:
        if is_owner(chat_id):
            return
        with _lock:
            data = self._load()
            user = self._user(data, chat_id)
            user[count_key] = max(0, user[count_key] - (COSTS.get(kind, 1) if amount is None else amount))
            self._save(data)

    def remaining(self, chat_id: int) -> int:
        data = self._load()
        return max(0, cfg()["units"] - self._user(data, chat_id)["units"])

    def stats(self) -> dict:
        data = self._load()
        users_today = data["users"]
        base = os.path.dirname(self.path)
        total_users = len([d for d in os.listdir(base) if d.isdigit() or d.lstrip("-").isdigit()]) if os.path.isdir(base) else 0
        return {
            "day": data["day"],
            "users_today": len(users_today),
            "units_today": sum(u["units"] for u in users_today.values()),
            "files_today": sum(u["files"] for u in users_today.values()),
            "images_today": sum(u["images"] for u in users_today.values()),
            "total_users": total_users,
        }
