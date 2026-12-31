"""Offline end-to-end test for the whole Telegram bot.

No Telegram token and no Groq key needed: a fake Telegram Bot API and the fake
Groq server (from test_offline.py) run on localhost, and the real handlers run.

    python test_bot_offline.py                    # uses the first PDF in ./pdfs
    python test_bot_offline.py path\\to\\file.pdf
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl

import bot
import limits
import llm
from test_offline import RECEIVED, RECEIVED_AUDIO, FakeGroq

TG_PORT, GROQ_PORT = 8766, 8765
TOKEN = "123456:TEST-TOKEN"
CHAT_ID = 42


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.updates: list[dict] = []
        self.sent: list[str] = []
        self.markups = 0
        self.docs: list[bytes] = []
        self.edits = 0
        self.files: dict[str, bytes] = {}
        self.message_id = 100
        self.uid = 0

    def push(self, update: dict) -> None:
        with self.lock:
            self.uid += 1
            update["update_id"] = self.uid
            self.updates.append(update)


STATE = State()
FILE_PATHS = {"F1": "documents/doc.pdf", "SCAN": "documents/scan.pdf",
              "IMG": "photos/photo.jpg", "VOICE": "voice/voice.oga"}


def _msg(text=None, **extra) -> dict:
    STATE.message_id += 1
    body = {"message_id": STATE.message_id, "date": int(time.time()),
            "chat": {"id": CHAT_ID, "type": "private"},
            "from": {"id": CHAT_ID, "is_bot": False, "first_name": "Adel"}}
    if text is not None:
        body["text"] = text
        if text.startswith("/"):
            body["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    body.update(extra)
    return body


class FakeTelegram(BaseHTTPRequestHandler):
    def log_message(self, *_a):
        pass

    def _json(self, payload) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        for suffix in ("doc.pdf", "scan.pdf", "photo.jpg", "voice.oga"):
            if "/file/bot" in self.path and self.path.endswith(suffix):
                raw = STATE.files[suffix]
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
        self._json({"ok": True, "result": True})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) or b""
        method = self.path.rsplit("/", 1)[-1]
        ctype = self.headers.get("Content-Type", "")
        body = {}
        if "multipart" not in ctype:
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = dict(parse_qsl(raw.decode("utf-8", "replace")))
        if method == "getMe":
            return self._json({"ok": True, "result": {"id": 1, "is_bot": True, "first_name": "T",
                                                     "username": "test_bot"}})
        if method == "getUpdates":
            with STATE.lock:
                pending, STATE.updates = STATE.updates, []
            if not pending:
                time.sleep(0.2)
            return self._json({"ok": True, "result": pending})
        if method == "getFile":
            path = FILE_PATHS.get(body.get("file_id", "F1"), "documents/doc.pdf")
            return self._json({"ok": True, "result": {"file_id": body.get("file_id"), "file_unique_id": "U",
                                                     "file_size": 1000, "file_path": path}})
        if method == "sendMessage":
            with STATE.lock:
                STATE.sent.append(body.get("text", ""))
                if body.get("reply_markup"):
                    STATE.markups += 1
            return self._json({"ok": True, "result": _msg(body.get("text", ""))})
        if method == "sendDocument":
            with STATE.lock:
                STATE.docs.append(raw)
            return self._json({"ok": True, "result": _msg("doc")})
        if method == "editMessageReplyMarkup":
            with STATE.lock:
                STATE.edits += 1
        return self._json({"ok": True, "result": True})


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(("PASS  " if ok else "FAIL  ") + label + (f"  ({detail})" if detail else ""))
    return ok


async def wait_for(pred, timeout: float, label: str) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        await asyncio.sleep(0.15)
    print(f"FAIL  انتهى الوقت وأنا مستني: {label}")
    return False


async def say(text: str, needle: str, timeout: float = 30) -> str:
    """Send a text message and wait for a new bot message containing `needle`."""
    start = len(STATE.sent)
    STATE.push({"message": _msg(text=text)})
    await wait_for(lambda: any(needle in m for m in STATE.sent[start:]), timeout, text)
    return next((m for m in STATE.sent[start:] if needle in m), "")


async def run(pdf: str) -> bool:
    ok = True
    tmp = tempfile.mkdtemp(prefix="bot-test-")
    app = bot.build_application(TOKEN, base_url=f"http://127.0.0.1:{TG_PORT}/bot",
                                base_file_url=f"http://127.0.0.1:{TG_PORT}/file/bot", brain=bot.Brain(tmp))
    await app.initialize()
    await app.updater.start_polling(poll_interval=0.1, timeout=1)
    await app.start()
    try:
        # PDF upload
        start = len(STATE.sent)
        STATE.push({"message": _msg(document={"file_id": "F1", "file_unique_id": "U1", "file_name": "attention.pdf",
                                              "file_size": os.path.getsize(pdf), "mime_type": "application/pdf"})})
        await wait_for(lambda: any("قريت" in m for m in STATE.sent[start:]), 60, "ack")
        ok &= check("استلام PDF وفهرسته + أزرار", any("قريت" in m for m in STATE.sent[start:]) and STATE.markups >= 1)

        a = await say("What optimizer did they use?", "المصدر")
        ok &= check("سؤال عادي: إجابة + مرجع صفحة", "، صفحة" in a and "attention.pdf — صفحة" in a, a[:60].replace("\n", " "))
        n_before = len(RECEIVED)
        a = await say("and the warmup?", "المصدر")
        ok &= check("سؤال متابعة: المحادثة اتبعتت للموديل", len(RECEIVED[-1]["messages"]) >= 4)

        a = await say("لخص الملف", "SUMMARY_TASK")
        ok &= check("تلخيص map-reduce + مرجع صفحات", "SUMMARY_TASK" in a and "صفحات" in a, a[:50])
        a = await say("اهم النقاط", "keypoints")
        ok &= check("نقاط رئيسية", "keypoints" in a)
        a = await say("اعملي اسئلة امتحان", "QUIZ_TASK")
        ok &= check("أسئلة امتحان", "QUIZ_TASK" in a)
        a = await say("ترجم صفحة 3 للعربي", "TRANSLATE_TASK")
        ok &= check("ترجمة صفحة", "TRANSLATE_TASK" in a and "صفحة 3" in a)
        a = await say("اشرح ببساطة optimizer", "EXPLAIN_TASK")
        ok &= check("اشرح ببساطة", "EXPLAIN_TASK" in a)
        a = await say("صفحة 5", "📃")
        ok &= check("عرض صفحة محددة", "صفحة 5" in a and len(a) > 200)

        docs_before = len(STATE.docs)
        await say("صدّر الملخص", "ملف نصي")
        await wait_for(lambda: len(STATE.docs) > docs_before, 20, "document")
        ok &= check("تصدير الملخص كملف txt", len(STATE.docs) > docs_before)

        # image
        start = len(STATE.sent)
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (300, 200), "white").save(buf, "JPEG")
        STATE.files["photo.jpg"] = buf.getvalue()
        STATE.push({"message": _msg(photo=[{"file_id": "IMG", "file_unique_id": "UI", "width": 300,
                                            "height": 200, "file_size": 1000}])})
        await wait_for(lambda: any("قريت الصورة" in m for m in STATE.sent[start:]), 30, "image ack")
        ok &= check("قراءة صورة بالـ vision", any("450 EGP" in m for m in STATE.sent[start:]))
        a = await say("what is the invoice total 450?", "المصدر")
        ok &= check("سؤال عن الصورة: مرجع 'صورة 1'", "صورة 1" in a, a[-30:].replace("\n", " "))

        # files + buttons
        start_edits = STATE.edits
        a = await say("/files", "ملفاتك")
        STATE.push({"callback_query": {"id": "1", "chat_instance": "x", "data": "sel:0",
                                       "from": {"id": CHAT_ID, "is_bot": False, "first_name": "A"},
                                       "message": _msg("x")}})
        await wait_for(lambda: STATE.edits > start_edits, 20, "callback")
        ok &= check("/files بأزرار + اختيار ملف", STATE.edits > start_edits)

        # voice
        STATE.files["voice.oga"] = b"OggS" + b"\0" * 500
        start = len(STATE.sent)
        STATE.push({"message": _msg(voice={"file_id": "VOICE", "file_unique_id": "UV", "duration": 5,
                                           "mime_type": "audio/ogg", "file_size": 504})})
        await wait_for(lambda: any("المصدر" in m for m in STATE.sent[start:]), 30, "voice")
        ok &= check("فويس: اتنقل لنص واتجاوب عليه",
                    any("سمعتك" in m for m in STATE.sent[start:]) and len(RECEIVED_AUDIO) == 1
                    and any("المصدر" in m for m in STATE.sent[start:]))

        # scanned pdf -> OCR
        start = len(STATE.sent)
        STATE.push({"message": _msg(document={"file_id": "SCAN", "file_unique_id": "US", "file_name": "scan.pdf",
                                              "file_size": 1000, "mime_type": "application/pdf"})})
        await wait_for(lambda: any("بالـ OCR" in m for m in STATE.sent[start:]), 40, "ocr")
        ok &= check("PDF ممسوح اتقرا بالـ OCR", any("بالـ OCR" in m for m in STATE.sent[start:]))

        # refuse non-PDF
        start = len(STATE.sent)
        STATE.push({"message": _msg(document={"file_id": "F2", "file_unique_id": "U2", "file_name": "n.docx",
                                              "file_size": 100, "mime_type": "application/msword"})})
        await wait_for(lambda: len(STATE.sent) > start, 20, "refuse")
        ok &= check("بيرفض اللي مش PDF/صورة", "مش PDF" in " ".join(STATE.sent[start:]))

        ok &= check("بيانات المستخدم في فولدر خاص بيه",
                    os.path.isfile(os.path.join(tmp, str(CHAT_ID), "state.json")))
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()
    return ok


def test_limits() -> bool:
    tmp = tempfile.mkdtemp(prefix="limits-")
    os.environ["DAILY_UNITS"] = "3"
    os.environ["OWNER_CHAT_ID"] = "999"
    u = limits.Usage(tmp)
    first = [u.charge(1, "ask") for _ in range(3)]
    fourth = u.charge(1, "ask")
    other = u.charge(2, "ask")
    owner = all(u.charge(999, "summary") is None for _ in range(5))
    heavy = u.charge(3, "summary")          # costs 4 > 3
    s = u.stats()
    ok = check("حد يومي: 3 أسئلة تعدي والرابع يتقفل برسالة", first == [None] * 3 and fourth and "اليومي" in fourth)
    ok &= check("مستخدم تاني مش متأثر + المالك بلا حد", other is None and owner)
    ok &= check("الملخص بيتحسب بـ 4 نقاط", heavy is not None)
    ok &= check("إحصائيات المالك", s["users_today"] >= 2 and s["units_today"] >= 4, str(s))
    os.environ.pop("DAILY_UNITS"); os.environ.pop("OWNER_CHAT_ID")
    return ok


def main() -> int:
    pdf = sys.argv[1] if len(sys.argv) > 1 else None
    if not pdf:
        found = bot.rag.collect_pdfs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdfs"))
        pdf = found[0] if found else None
    if not pdf or not os.path.isfile(pdf):
        print("محتاج ملف PDF: python test_bot_offline.py path\\to\\file.pdf")
        return 1
    with open(pdf, "rb") as fh:
        STATE.files["doc.pdf"] = fh.read()
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, "PDF")      # image-only PDF = a "scan"
    STATE.files["scan.pdf"] = buf.getvalue()

    llm.CALL_GAP_SECONDS = 0
    groq = ThreadingHTTPServer(("127.0.0.1", GROQ_PORT), FakeGroq)
    tg = ThreadingHTTPServer(("127.0.0.1", TG_PORT), FakeTelegram)
    for server in (groq, tg):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["GROQ_API_KEY"] = "test-key"
    os.environ["GROQ_BASE_URL"] = f"http://127.0.0.1:{GROQ_PORT}/v1"
    os.environ.setdefault("DAILY_UNITS", "500")

    ok = asyncio.run(run(pdf))
    os.environ.pop("DAILY_UNITS", None)
    ok &= test_limits()
    groq.shutdown()
    tg.shutdown()
    print("\nالنتيجة:", "كله تمام ✅" if ok else "فيه فشل ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
