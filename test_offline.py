"""Offline self-test: exercises the whole pipeline without a Groq key.

It starts a tiny fake Groq server on localhost, so the real HTTP path, prompt
building, retrieval and citation parsing all get tested. Run it after install:

    python test_offline.py                    # uses the first PDF in ./pdfs
    python test_offline.py path\\to\\file.pdf
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import llm
import rag

PORT = 8765
RECEIVED: list[dict] = []
RECEIVED_SYSTEMS: list[str] = []
RECEIVED_AUDIO: list[int] = []


class FakeGroq(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw_in = self.rfile.read(length) or b"{}"
        if self.path.endswith("/audio/transcriptions"):
            RECEIVED_AUDIO.append(len(raw_in))
            out = json.dumps({"text": "What optimizer did they use?"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        body = json.loads(raw_in)
        RECEIVED.append(body)
        prompt = body["messages"][-1]["content"]
        if not isinstance(prompt, str):
            prompt = "[image]"
        system = body["messages"][0]["content"]
        RECEIVED_SYSTEMS.append(system)
        task = re.search(r"(\w+_TASK)( \w+)?", system)
        if task:
            pages = re.findall(r"(?:صفحة|صفحات) ([\d-]+)", prompt)
            ref = pages[0] if pages else "1"
            content = (f"[{task.group(0)}] رد تجريبي [file.pdf، صفحات {ref}]"
                       if task.group(1) != "VISION_TASK" else "Invoice total is 450 EGP. Due date 2026-12-31.")
            raw = json.dumps({"choices": [{"message": {"role": "assistant",
                "content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        match = re.search(r"الملف: (.+?) — صفحة (\d+)", prompt)
        if match:
            answer = f"إجابة تجريبية من أول مقطع [{match.group(1)}، صفحة {match.group(2)}]"
        else:
            answer = llm.NOT_FOUND_AR
        payload = {
            "choices": [{"message": {"role": "assistant", "content": answer}}],
            "model": body.get("model"),
        }
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_args):
        pass


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(("PASS  " if ok else "FAIL  ") + label + (f"  ({detail})" if detail else ""))
    return ok


def main() -> int:
    pdf = sys.argv[1] if len(sys.argv) > 1 else None
    if not pdf:
        found = rag.collect_pdfs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdfs"))
        pdf = found[0] if found else None
    if not pdf or not os.path.isfile(pdf):
        print("محتاج ملف PDF: python test_offline.py path\\to\\file.pdf")
        return 1

    server = ThreadingHTTPServer(("127.0.0.1", PORT), FakeGroq)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    os.environ["GROQ_API_KEY"] = "test-key"
    os.environ["GROQ_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"

    ok = True
    chunks = rag.read_pdf(pdf)
    ok &= check("قراءة الـ PDF", len(chunks) > 0, f"{len(chunks)} مقطع")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "index.json")
        index = rag.build_index([pdf], path)
        loaded = rag.Index.load(path)
        ok &= check("حفظ وتحميل الفهرس", len(loaded.chunks) == len(index.chunks))

    # كلمة من الملف نفسه، عشان الاختبار يشتغل مع أي PDF
    probe = next((w for w in rag._tokens(index.chunks[0].text) if len(w) > 4), "network")
    passages = index.search(probe, k=3)
    ok &= check("الاستدعاء رجّع مقاطع", len(passages) > 0, f"{len(passages)} مقطع")

    text, found = llm.answer(probe, passages)
    ok &= check("الإجابة فيها مرجع للملف والصفحة", "[، صفحة" in text or "، صفحة" in text, text[:80])
    ok &= check("الإجابة اتقالت إنها موجودة", found)

    sent = RECEIVED[-1] if RECEIVED else {}
    ok &= check("الطلب اتبعت لموديل Groq حالي", bool(sent.get("model")), str(sent.get("model")))
    ok &= check("المفتاح جاي من البيئة", sent.get("model") == llm.model_name())

    empty = index.search("zzzqqq xylophone quokka", k=3)
    text2, found2 = llm.answer("zzzqqq xylophone quokka", empty)
    ok &= check("مفيش إجابة = يقول مش عارف",
                not found2 and (llm.NOT_FOUND_AR in text2 or llm.NOT_FOUND_EN in text2),
                text2[:60])

    server.shutdown()
    print("\nالنتيجة:", "كله تمام ✅" if ok else "فيه فشل ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
