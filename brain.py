"""Brain: everything the bot knows how to do, with no Telegram objects inside.

Per-chat data lives in data/<chat_id>/ : pdfs/, index.json, state.json
(selected file, conversation memory, cached summaries).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from functools import lru_cache

import llm
import rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TOP_K = 6
ALL = "__all__"
MAX_HISTORY = 6
PAGE_SHOW_CHARS = 3200
QUIZ_CHARS = 7000
TRANSLATE_CHARS = 5000


def safe_filename(name: str) -> str:
    name = os.path.basename(name or "document.pdf")
    name = re.sub(r"[^\w\u0600-\u06FF.\- ]+", "_", name).strip() or "document.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name[:120]


def source_label(file: str, pages: str) -> str:
    """'image-2.jpg' -> 'صورة 2'; 'a.pdf','5' -> 'a.pdf — صفحة 5'."""
    m = re.fullmatch(r"image-(\d+)\.\w+", file)
    if m:
        return f"صورة {m.group(1)}"
    if not pages:
        return file
    return f"{file} — " + (f"صفحة {pages}" if "-" not in pages else f"صفحات {pages}")


@dataclass
class Reply:
    text: str
    sources: list[tuple[str, str]] = field(default_factory=list)   # (file, "5" or "3-7")
    document: tuple[str, bytes] | None = None                      # (filename, bytes)
    remember: bool = False                                         # store in conversation memory


# ---------------------------------------------------------------------------
# Intent detection (Arabic + English)
# ---------------------------------------------------------------------------

_INTENTS = (
    ("export", ("صدر", "export", "ملف نصي", "txt", "حملي الملخص", "نزلي الملخص")),
    ("quiz", ("اسئله امتحان", "اسئله اختبار", "اختبرني", "امتحني", "quiz", "exam question", "test me", "mcq")),
    ("keypoints", ("نقاط رئيسيه", "اهم النقاط", "النقاط المهمه", "نقاط مهمه", "key point", "main point", "key takeaway")),
    ("translate", ("ترجم", "ترجمه", "translate", "translation")),
    ("explain", ("اشرح", "بسط", "بسطلي", "explain", "eli5", "in simple")),
)
_PAGE_RE = re.compile(r"(?:صفحه|صفحة|page|pg|p\.)\s*(\d{1,4})")


def _norm(text: str) -> str:
    return rag.normalize(text)


def page_number(text: str) -> int | None:
    m = _PAGE_RE.search(_norm(text))
    return int(m.group(1)) if m else None


def detect_intent(text: str) -> str:
    n = _norm(text)
    for name, words in _INTENTS:
        if any(_norm(w) in n for w in words):
            return name
    if llm.is_summary_request(text):
        return "summary"
    if page_number(text) and len(n.split()) <= 4:
        return "page"
    return "ask"


def prepare_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """Downscale big images (saves tokens and stays under limits). Needs Pillow; skips if absent."""
    try:
        import io
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        img.load()
        if max(img.size) > 2000 or mime not in ("image/jpeg", "image/png") or len(data) > 4_000_000:
            img = img.convert("RGB")
            img.thumbnail((2000, 2000))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=88)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        pass
    return data, mime


# ---------------------------------------------------------------------------
# Brain
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _pages_cached(path: str, mtime: float) -> list[tuple[int, str]]:
    return rag.read_pages(path)


class Brain:
    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir

    # -- paths / state -----------------------------------------------------
    def chat_dir(self, chat_id: int) -> str:
        return os.path.join(self.data_dir, str(chat_id))

    def pdf_dir(self, chat_id: int) -> str:
        return os.path.join(self.chat_dir(chat_id), "pdfs")

    def index_path(self, chat_id: int) -> str:
        return os.path.join(self.chat_dir(chat_id), "index.json")

    def _state_path(self, chat_id: int) -> str:
        return os.path.join(self.chat_dir(chat_id), "state.json")

    def state(self, chat_id: int) -> dict:
        try:
            with open(self._state_path(chat_id), encoding="utf-8") as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            st = {}
        st.setdefault("selected", None)
        st.setdefault("history", [])
        st.setdefault("summaries", {})
        return st

    def save_state(self, chat_id: int, st: dict) -> None:
        os.makedirs(self.chat_dir(chat_id), exist_ok=True)
        st["history"] = st["history"][-MAX_HISTORY:]
        with open(self._state_path(chat_id), "w", encoding="utf-8") as fh:
            json.dump(st, fh, ensure_ascii=False)

    # -- documents ---------------------------------------------------------
    def add_pdf(self, chat_id: int, source_path: str, filename: str) -> tuple[int, int, str]:
        os.makedirs(self.pdf_dir(chat_id), exist_ok=True)
        stored = safe_filename(filename)
        target = os.path.join(self.pdf_dir(chat_id), stored)
        if os.path.abspath(source_path) != os.path.abspath(target):
            shutil.copyfile(source_path, target)
        paths = rag.collect_pdfs(self.pdf_dir(chat_id))
        index = rag.build_index(paths, self.index_path(chat_id))
        mine = [c for c in index.chunks if c.file == stored]
        st = self.state(chat_id)
        st["selected"] = stored            # newest upload becomes the active file
        st["history"] = []
        st["summaries"].pop(stored, None)
        self.save_state(chat_id, st)
        return len({c.page for c in mine}), len(mine), stored

    def _register_text_doc(self, chat_id: int, stored: str, pages: list[str]) -> tuple[int, int, str]:
        """Save OCR text as '<stored>.txt' (pages split by form feed), index, select it."""
        os.makedirs(self.pdf_dir(chat_id), exist_ok=True)
        with open(os.path.join(self.pdf_dir(chat_id), stored + ".txt"), "w", encoding="utf-8") as fh:
            fh.write("\f".join(pages))
        paths = rag.collect_pdfs(self.pdf_dir(chat_id))
        index = rag.build_index(paths, self.index_path(chat_id))
        mine = [c for c in index.chunks if c.file == stored]
        st = self.state(chat_id)
        st["selected"] = stored
        st["history"] = []
        st["summaries"].pop(stored, None)
        self.save_state(chat_id, st)
        return len({c.page for c in mine}), len(mine), stored

    def next_image_name(self, chat_id: int, ext: str = "jpg") -> str:
        n = 1
        existing = set(self.list_docs(chat_id))
        while f"image-{n}.{ext}" in existing:
            n += 1
        return f"image-{n}.{ext}"

    def add_image(self, chat_id: int, data: bytes, mime: str, ext: str = "jpg") -> tuple[int, int, str]:
        data, mime = prepare_image(data, mime)
        text = llm.read_image(data, mime)
        stored = self.next_image_name(chat_id, ext)
        if not text.strip():
            return 0, 0, stored
        return self._register_text_doc(chat_id, stored, [text])

    def ocr_pdf(self, chat_id: int, pdf_path: str, stored: str, max_pages: int,
                progress=None) -> tuple[int, int, str]:
        """Scanned PDF: pull each page's embedded image, OCR it with the vision model."""
        reader = rag.PdfReader(pdf_path)
        pages: list[str] = []
        total = min(len(reader.pages), max_pages)
        for i in range(total):
            text = ""
            try:
                imgs = list(reader.pages[i].images)
            except Exception:
                imgs = []
            if imgs:
                biggest = max(imgs, key=lambda im: len(im.data))
                mime = "image/png" if biggest.name.lower().endswith("png") else "image/jpeg"
                data, mime = prepare_image(biggest.data, mime)
                text = llm.read_image(data, mime)
            pages.append(text)
            if progress:
                progress(i + 1, total)
        if not any(p.strip() for p in pages):
            return 0, 0, stored
        old = os.path.join(self.pdf_dir(chat_id), stored)
        if os.path.isfile(old):                 # keep only the OCR text version
            os.remove(old)
        return self._register_text_doc(chat_id, stored, pages)

    def list_docs(self, chat_id: int) -> list[str]:
        return [rag.doc_name(p) for p in rag.collect_pdfs(self.pdf_dir(chat_id))]

    def latest_doc(self, chat_id: int) -> str | None:
        paths = rag.collect_pdfs(self.pdf_dir(chat_id))
        return rag.doc_name(max(paths, key=os.path.getmtime)) if paths else None

    def select(self, chat_id: int, which: str | None) -> None:
        st = self.state(chat_id)
        st["selected"] = which
        st["history"] = []
        self.save_state(chat_id, st)

    def active(self, chat_id: int) -> str | None:
        """File name, ALL, or None when there are no files."""
        docs = self.list_docs(chat_id)
        if not docs:
            return None
        sel = self.state(chat_id)["selected"]
        if sel == ALL:
            return ALL
        return sel if sel in docs else self.latest_doc(chat_id)

    def remove(self, chat_id: int, name: str) -> bool:
        path = self.doc_path(chat_id, name)
        if not os.path.isfile(path):
            return False
        os.remove(path)
        paths = rag.collect_pdfs(self.pdf_dir(chat_id))
        if paths:
            rag.build_index(paths, self.index_path(chat_id))
        elif os.path.isfile(self.index_path(chat_id)):
            os.remove(self.index_path(chat_id))
        st = self.state(chat_id)
        st["selected"] = None
        st["history"] = []
        st["summaries"].pop(name, None)
        self.save_state(chat_id, st)
        return True

    def clear(self, chat_id: int) -> int:
        removed = len(self.list_docs(chat_id))
        shutil.rmtree(self.chat_dir(chat_id), ignore_errors=True)
        return removed

    def reset_memory(self, chat_id: int) -> None:
        st = self.state(chat_id)
        st["history"] = []
        self.save_state(chat_id, st)

    def load_index(self, chat_id: int) -> rag.Index | None:
        if not os.path.isfile(self.index_path(chat_id)):
            return None
        return rag.Index.load(self.index_path(chat_id))

    def doc_path(self, chat_id: int, name: str) -> str:
        path = os.path.join(self.pdf_dir(chat_id), name)
        return path if os.path.isfile(path) else path + ".txt"

    def _pages(self, chat_id: int, name: str) -> list[tuple[int, str]]:
        path = self.doc_path(chat_id, name)
        return _pages_cached(path, os.path.getmtime(path))

    # -- file resolution ---------------------------------------------------
    def _target_file(self, chat_id: int, text: str) -> str | None:
        """A file named in the text wins; otherwise the active file (None if ALL)."""
        n = _norm(text)
        for name in self.list_docs(chat_id):
            stem = _norm(os.path.splitext(name)[0])
            if len(stem) >= 3 and stem in n:
                return name
        act = self.active(chat_id)
        return None if act in (None, ALL) else act

    def _single_or_none(self, chat_id: int, text: str) -> str | None:
        """For whole-file features: pick one file. With 'all' selected, use the latest."""
        return self._target_file(chat_id, text) or self.latest_doc(chat_id)

    # -- main entry --------------------------------------------------------
    def handle(self, chat_id: int, text: str, intent: str | None = None) -> Reply:
        if not self.list_docs(chat_id):
            return Reply("ابعتلي ملف PDF الأول وبعدين اسألني عنه 📄")
        intent = intent or detect_intent(text)
        fn = getattr(self, f"_do_{intent}", self._do_ask)
        reply = fn(chat_id, text)
        if reply.remember:
            st = self.state(chat_id)
            st["history"].append([text, reply.text])
            self.save_state(chat_id, st)
        return reply

    # -- features ----------------------------------------------------------
    def _do_ask(self, chat_id: int, text: str) -> Reply:
        index = self.load_index(chat_id)
        if index is None:
            return Reply("ابعتلي ملف PDF الأول وبعدين اسألني عنه 📄")
        target = self._target_file(chat_id, text)
        files = {target} if target else None
        history = [tuple(h) for h in self.state(chat_id)["history"]]
        query = text
        if history and len(rag.tokenize(text)) < 5:      # short follow-up: borrow context
            query = history[-1][0] + " " + text
        passages = index.search(query, k=TOP_K, files=files)
        if not passages and llm.has_arabic(text):
            # سؤال عربي على ملف إنجليزي: البحث هنا بالكلمات، فبنترجم السؤال ونبحث تاني
            alt = llm.search_query(text)
            if alt and alt.lower() != text.lower():
                passages = index.search(alt, k=TOP_K, files=files)
        answer, found = llm.answer(text, passages, history)
        if not found:
            answer = answer.rstrip() + (
                "\n\nجرّب تسأل بكلمات موجودة في الملف، أو قولي رقم الصفحة وأنا أعرضهالك."
                if llm.has_arabic(text) else
                "\n\nTry wording it with words that appear in the document, or name a page number."
            )
        sources: list[tuple[str, str]] = []
        if found:
            for chunk, _score in passages:
                key = (chunk.file, str(chunk.page))
                if key not in sources:
                    sources.append(key)
        return Reply(answer, sources, remember=found)

    def _do_page(self, chat_id: int, text: str) -> Reply:
        name = self._single_or_none(chat_id, text)
        no = page_number(text)
        pages = dict(self._pages(chat_id, name))
        total = rag.page_count(self.doc_path(chat_id, name))
        if no not in pages:
            return Reply(f"صفحة {no} مفيهاش نص (الملف {total} صفحة)." if no and no <= total
                         else f"الملف {name} فيه {total} صفحة بس.")
        body = pages[no]
        cut = body[:PAGE_SHOW_CHARS] + ("\n…" if len(body) > PAGE_SHOW_CHARS else "")
        return Reply(f"📃 {name} — صفحة {no}:\n\n{cut}", [(name, str(no))])

    def _whole_file(self, chat_id: int, text: str, mode: str) -> Reply:
        name = self._single_or_none(chat_id, text)
        pages = self._pages(chat_id, name)
        if not pages:
            return Reply("الملف ده مفيهوش نص أقدر أقراه. لو صورة ممسوحة محتاج OCR.")
        no = page_number(text)
        note = ""
        if no:                                   # "لخص صفحة 5"
            pages = [(p, t) for p, t in pages if p == no]
            if not pages:
                return Reply(f"صفحة {no} مفيهاش نص.")
        elif self.active(chat_id) == ALL:
            note = f"(مختار «كل الملفات»، فاخترت آخر ملف: {name})\n\n"
        st = self.state(chat_id)
        cached = st["summaries"].get(name) if (mode == "summary" and not no) else None
        if cached and llm.has_arabic(text) == llm.has_arabic(cached):
            summary = cached
        else:
            summary = llm.summarize_pages(text, name, pages, mode=mode)
            if mode == "summary" and not no:
                st["summaries"][name] = summary
                self.save_state(chat_id, st)
        first, last = pages[0][0], pages[-1][0]
        rng = str(first) if first == last else f"{first}-{last}"
        return Reply(note + summary, [(name, rng)])

    def _do_summary(self, chat_id: int, text: str) -> Reply:
        return self._whole_file(chat_id, text, "summary")

    def _do_keypoints(self, chat_id: int, text: str) -> Reply:
        return self._whole_file(chat_id, text, "keypoints")

    def _do_export(self, chat_id: int, text: str) -> Reply:
        name = self._single_or_none(chat_id, text)
        st = self.state(chat_id)
        summary = st["summaries"].get(name)
        if not summary:
            reply = self._whole_file(chat_id, "لخص الملف", "summary")
            summary = reply.text
        stem = os.path.splitext(name)[0]
        content = f"ملخص: {name}\n{'=' * 30}\n\n{summary}\n"
        return Reply("ده الملخص كملف نصي 👇", [(name, "")],
                     document=(f"summary-{stem}.txt", content.encode("utf-8-sig")))

    def _do_quiz(self, chat_id: int, text: str) -> Reply:
        name = self._single_or_none(chat_id, text)
        pages = self._pages(chat_id, name)
        if not pages:
            return Reply("الملف ده مفيهوش نص أقدر أعمل منه أسئلة.")
        no = page_number(text)
        if no:
            pages = [(p, t) for p, t in pages if p == no] or pages
        budget = QUIZ_CHARS // max(len(pages), 1)
        body = "\n".join(f"[صفحة {p}]\n{t[:max(budget, 350)]}" for p, t in pages)[:QUIZ_CHARS]
        lang = "عربي" if llm.has_arabic(text) else "English"
        system = (
            "QUIZ_TASK. اعمل امتحان من النص اللي قدامك بس: 5 أسئلة اختيار من متعدد (أ، ب، ج، د) "
            "وبعدها قسم 'الإجابات' فيه الإجابة الصح لكل سؤال مع المرجع [الملف، صفحة رقم]. "
            f"اكتب بالغة: {lang}. ممنوع أي معلومة من برا النص."
        )
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": f"الملف: {name}\n{body}"}],
                       temperature=0.4, max_tokens=1500, attempts=5, reasoning_effort="low")
        return Reply(out.strip(), [(name, "")])

    def _do_translate(self, chat_id: int, text: str) -> Reply:
        name = self._single_or_none(chat_id, text)
        pages = self._pages(chat_id, name)
        n = _norm(text)
        no = page_number(text)
        if no:
            src = dict(pages).get(no, "")
            label = str(no)
            if not src:
                return Reply(f"صفحة {no} مفيهاش نص.")
        else:
            st = self.state(chat_id)
            src = st["summaries"].get(name)
            if not src:
                src = llm.summarize_pages("لخص", name, pages)
                st["summaries"][name] = src
                self.save_state(chat_id, st)
            label = ""
        if "انجليز" in n or "english" in n:
            target = "English"
        elif "عربي" in n or "arabic" in n or "عربى" in n:
            target = "العربية"
        else:                                   # opposite of the source language
            target = "English" if llm.has_arabic(src) else "العربية"
        chunk, trimmed = src[:TRANSLATE_CHARS], len(src) > TRANSLATE_CHARS
        system = (f"TRANSLATE_TASK. ترجم النص ده للغة: {target}. ترجمة أمينة، حافظ على الأرقام والأسماء "
                  "والمصطلحات التقنية (اكتبها بالإنجليزي بين قوسين لو لازم). مفيش شرح ولا مقدمة.")
        out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": chunk}],
                       temperature=0.1, max_tokens=2000, attempts=5, reasoning_effort="low").strip()
        if trimmed:
            out += "\n\n(الترجمة لأول جزء بس لأن النص طويل)"
        return Reply(out, [(name, label)] if label else [(name, "")])

    def _do_explain(self, chat_id: int, text: str) -> Reply:
        name = self._target_file(chat_id, text)
        no = page_number(text)
        if no and (name or self.latest_doc(chat_id)):
            name = name or self.latest_doc(chat_id)
            body = dict(self._pages(chat_id, name)).get(no, "")
            cites = [(name, str(no))]
        else:
            index = self.load_index(chat_id)
            topic = re.sub(r"اشرح|ببساطه|ببساطة|لي|explain|simply|simple|in", " ", text, flags=re.I)
            passages = index.search(topic, k=4, files={name} if name else None)
            body = "\n\n".join(f"[{c.file}، صفحة {c.page}]\n{c.text}" for c, _ in passages)
            cites = []
            for c, _ in passages:
                if (c.file, str(c.page)) not in cites:
                    cites.append((c.file, str(c.page)))
        if not body.strip():
            return Reply(llm.NOT_FOUND_AR if llm.has_arabic(text) else llm.NOT_FOUND_EN)
        lang = "عربي (مصري بسيط)" if llm.has_arabic(text) else "English"
        system = (
            "EXPLAIN_TASK. اشرح اللي في النص ده ببساطة كأنك بتشرح لطالب مبتدئ: جمل قصيرة، "
            "كلمة بكلمة لو في مصطلح صعب، ومثال من الحياة لو ينفع. اعتمد على النص بس، واذكر "
            f"المرجع [الملف، صفحة رقم]. لو النص مفيهوش الإجابة قول إنك مش لاقيها. اللغة: {lang}."
        )
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": f"النص:\n{body[:6000]}\n\nالطلب: {text}"}],
                       temperature=0.3, max_tokens=1200, attempts=5, reasoning_effort="low")
        return Reply(out.strip(), cites, remember=True)
