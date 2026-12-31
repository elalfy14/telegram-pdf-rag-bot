"""Groq chat call + prompt building.

The API key is read from the GROQ_API_KEY environment variable, or from a
.env file next to this file. It is never written into the code.
"""

from __future__ import annotations

import json
import os
import time

import requests

from rag import Chunk, has_arabic

DEFAULT_MODEL = "openai/gpt-oss-120b"   # current Groq production model (Dec 2026)
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
TIMEOUT = 60

NOT_FOUND_AR = "مش لاقي الإجابة في الملفات اللي عندي."
NOT_FOUND_EN = "I don't know - that isn't in the documents I have."

SYSTEM_PROMPT = """انت مساعد بيجاوب على أسئلة من مستندات المستخدم بس.

القواعد:
1. جاوب من المقاطع المرفقة بس. ممنوع تعتمد على أي معرفة من برا المستندات.
2. لو الإجابة مش موجودة صريح في المقاطع، اكتب الجملة دي لوحدها من غير أي زيادة: {not_found}
3. كل معلومة تقولها لازم يبقى بعدها المرجع بالشكل ده: [اسم الملف، صفحة رقم] — بالأرقام زي ما هي مكتوبة في المقاطع.
4. جاوب بنفس لغة السؤال: سؤال عربي = إجابة عربية، سؤال إنجليزي = إجابة إنجليزية.
5. خليك مختصر ومباشر. مفيش مقدمات ولا تكرار للسؤال.
6. لو السؤال متابعة لمحادثة سابقة، استخدم المحادثة عشان تفهم قصده، لكن المعلومات نفسها من المقاطع بس."""


class GroqError(RuntimeError):
    pass


def load_env_file(path: str) -> None:
    """Minimal .env reader: KEY=value lines, '#' comments. Real env wins."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


def load_env() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    load_env_file(os.path.join(here, ".env"))


def api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqError(
            "مفيش GROQ_API_KEY. اعمل ملف .env فيه GROQ_API_KEY=gsk_... "
            "أو حط المتغير في البيئة."
        )
    return key


def model_name() -> str:
    return os.environ.get("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def base_url() -> str:
    return os.environ.get("GROQ_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def build_messages(question: str, passages: list[tuple[Chunk, float]],
                   history: list[tuple[str, str]] | None = None) -> list[dict]:
    lang = "ar" if has_arabic(question) else "en"
    not_found = NOT_FOUND_AR if lang == "ar" else NOT_FOUND_EN
    blocks = []
    for i, (chunk, _score) in enumerate(passages, start=1):
        blocks.append(
            f"[مقطع {i}] الملف: {chunk.file} — صفحة {chunk.page}\n{chunk.text}"
        )
    context = "\n\n".join(blocks) if blocks else "(مفيش مقاطع)"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(not_found=not_found)}]
    for q, a in (history or [])[-3:]:
        msgs.append({"role": "user", "content": q[:500]})
        msgs.append({"role": "assistant", "content": a[:700]})
    msgs.append({
        "role": "user",
        "content": f"المقاطع:\n\n{context}\n\n---\nالسؤال: {question}",
    })
    return msgs


def chat(messages: list[dict], temperature: float = 0.1, max_tokens: int = 700,
         attempts: int = 3, reasoning_effort: str | None = None,
         model: str | None = None) -> str:
    payload = {
        "model": model or model_name(),
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if reasoning_effort and (model or model_name()).startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = reasoning_effort
    headers = {
        "Authorization": f"Bearer {api_key()}",
        "Content-Type": "application/json",
    }
    url = f"{base_url()}/chat/completions"

    last_error = ""
    for attempt in range(attempts):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT)
        except requests.RequestException as exc:
            last_error = f"مشكلة في الاتصال: {exc}"
        else:
            if resp.status_code == 200:
                data = resp.json()
                message = data["choices"][0]["message"]
                content = (message.get("content") or "").strip()
                if not content:  # some reasoning models put text elsewhere
                    content = (message.get("reasoning") or "").strip()
                return content
            if resp.status_code in (429, 500, 502, 503):
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                try:
                    wait = float(resp.headers.get("retry-after", ""))
                except ValueError:
                    wait = 3 * (attempt + 1)
                time.sleep(min(max(wait, 1), 40))
                continue
            if resp.status_code == 401:
                raise GroqError("المفتاح مش مقبول (401). راجع GROQ_API_KEY.")
            raise GroqError(f"Groq رجّع خطأ HTTP {resp.status_code}: {resp.text[:500]}")
    if last_error.startswith("HTTP 429"):
        raise GroqError("الضغط على Groq عالي دلوقتي (حد الاستخدام المجاني). جرّب تاني بعد دقيقة.")
    raise GroqError(f"Groq مش راضي يرد بعد {attempts} محاولات. آخر خطأ: {last_error}")


def answer(question: str, passages: list[tuple[Chunk, float]],
           history: list[tuple[str, str]] | None = None) -> tuple[str, bool]:
    """Return (answer_text, found). found=False means nothing in the documents."""
    lang_ar = has_arabic(question)
    if not passages:
        return (NOT_FOUND_AR if lang_ar else NOT_FOUND_EN), False
    text = chat(build_messages(question, passages, history))
    not_found = NOT_FOUND_AR if lang_ar else NOT_FOUND_EN
    found = not_found not in text and text.strip() != ""
    return text, found


QUERY_BRIDGE_SYSTEM = (
    "QUERY_BRIDGE. حوّل سؤال المستخدم لسؤال بحث قصير بالإنجليزي (٤ لـ ١٢ كلمة). "
    "سيب المصطلحات التقنية والأسماء إنجليزي زي ما هي. اكتب سؤال البحث بس، من غير أي كلام زيادة."
)


def search_query(question: str) -> str:
    """English search query for an Arabic question, so the lexical index can match it."""
    try:
        out = chat([{"role": "system", "content": QUERY_BRIDGE_SYSTEM},
                    {"role": "user", "content": question}],
                   temperature=0.0, max_tokens=60, attempts=1, reasoning_effort="low")
    except Exception:
        return ""
    lines = (out or "").strip().strip('"').splitlines()
    return lines[0].strip() if lines else ""


def list_models() -> list[str]:
    resp = requests.get(
        f"{base_url()}/models",
        headers={"Authorization": f"Bearer {api_key()}"},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return sorted(m["id"] for m in resp.json().get("data", []))


# ---------------------------------------------------------------------------
# Summaries (map-reduce over page groups)
# ---------------------------------------------------------------------------

_SUMMARY_WORDS = (
    "لخص", "تلخيص", "ملخص", "خلاصه", "اختصر", "summar", "tl;dr", "tldr", "overview",
    "about what", "what is this", "what's this", "what is it about", "is about",
    "عن ايه", "بيتكلم عن", "بتتكلم عن", "فكره الملف", "موضوع الملف", "محتوي الملف",
)
BATCH_CHARS = 4500        # text per map call (keeps each call small for free-tier limits)
MAX_BATCHES = 14          # bigger files are sampled evenly instead of read fully
REDUCE_GROUP_CHARS = 9000
CALL_GAP_SECONDS = 1.0

MAP_SYSTEM = (
    "SUMMARY_TASK map. انت بتلخص جزء من مستند. اكتب 3 لـ 6 نقاط قصيرة من النص اللي قدامك بس، "
    "وحافظ على الأرقام والأسماء والمصطلحات زي ما هي. ممنوع تضيف أي معلومة من برا النص. "
    "من غير مقدمة. اكتب النقاط بنفس لغة النص الأصلي."
)
REDUCE_SYSTEM = (
    "SUMMARY_TASK reduce. قدامك ملخصات أجزاء من نفس المستند، كل جزء عليه أرقام صفحاته. "
    "اكتب ملخص واحد متماسك للمستند كله: سطر عن موضوعه، وبعدها أهم النقاط في 5 لـ 10 نقاط. "
    "بعد كل نقطة حط المرجع بالشكل [{file}، صفحات من-إلى] زي ما هو مكتوب على الجزء. "
    "اعتمد على الملخصات بس، ولا تضيف حاجة من برا. "
    "اكتب الإجابة بنفس لغة سؤال المستخدم: {lang}."
)


KEYPOINTS_SYSTEM = (
    "SUMMARY_TASK keypoints. قدامك ملخصات أجزاء من نفس المستند، كل جزء عليه أرقام صفحاته. "
    "اكتب 8 لـ 12 نقطة رئيسية مرقمة، كل نقطة جملة واحدة واضحة، وبعدها المرجع [{file}، صفحات من-إلى]. "
    "اعتمد على الملخصات بس. اكتب بنفس لغة سؤال المستخدم: {lang}."
)


def is_summary_request(question: str) -> bool:
    from rag import normalize
    q = normalize(question)
    if len(q.split()) > 14:          # long, specific questions are normal Q&A
        return False
    return any(normalize(w) in q for w in _SUMMARY_WORDS)


def _batches(pages: list[tuple[int, str]]) -> tuple[list[tuple[int, int, str]], bool]:
    """Group pages into (first_page, last_page, text) batches. Second value: sampled?"""
    total = sum(len(t) for _, t in pages)
    sampled = total > BATCH_CHARS * MAX_BATCHES
    cap_per_page = None
    if sampled:
        cap_per_page = max(300, (BATCH_CHARS * MAX_BATCHES) // max(len(pages), 1))
    out: list[tuple[int, int, str]] = []
    cur, first, last = "", None, None
    for page_no, text in pages:
        if cap_per_page:
            text = text[:cap_per_page]
        pieces = [text[i:i + BATCH_CHARS] for i in range(0, len(text), BATCH_CHARS)] or [""]
        for piece in pieces:
            if cur and len(cur) + len(piece) > BATCH_CHARS:
                out.append((first, last, cur))
                cur, first = "", None
            if first is None:
                first = page_no
            last = page_no
            cur += f"\n[صفحة {page_no}]\n{piece}"
    if cur:
        out.append((first, last, cur))
    return out, sampled


def _range(a: int, b: int) -> str:
    return f"{a}" if a == b else f"{a}-{b}"


def summarize_pages(question: str, filename: str, pages: list[tuple[int, str]],
                    progress=None, mode: str = "summary") -> str:
    """Map-reduce summary. `progress(done, total)` is called after each map step."""
    if not pages:
        return NOT_FOUND_AR if has_arabic(question) else NOT_FOUND_EN
    lang = "عربي" if has_arabic(question) else "English"
    batches, sampled = _batches(pages)

    partial: list[tuple[int, int, str]] = []
    for i, (a, b, text) in enumerate(batches, start=1):
        out = chat(
            [{"role": "system", "content": MAP_SYSTEM},
             {"role": "user", "content": f"صفحات {_range(a, b)}:\n{text}"}],
            temperature=0.1, max_tokens=900, attempts=5, reasoning_effort="low",
        )
        partial.append((a, b, out.strip()))
        if progress:
            progress(i, len(batches))
        if i < len(batches):
            time.sleep(CALL_GAP_SECONDS)

    def block(a, b, t):
        return f"[{filename}، صفحات {_range(a, b)}]\n{t}"

    # fold partial summaries until they fit one reduce call
    while sum(len(t) for _, _, t in partial) > REDUCE_GROUP_CHARS and len(partial) > 1:
        merged, group, size = [], [], 0
        for item in partial + [None]:
            if item is None or (group and size + len(item[2]) > REDUCE_GROUP_CHARS):
                if group:
                    a, b = group[0][0], group[-1][1]
                    body = "\n\n".join(block(*g) for g in group)
                    t = chat(
                        [{"role": "system", "content": MAP_SYSTEM},
                         {"role": "user", "content": body}],
                        temperature=0.1, max_tokens=900, attempts=5, reasoning_effort="low")
                    merged.append((a, b, t.strip()))
                    time.sleep(CALL_GAP_SECONDS)
                group, size = [], 0
            if item is not None:
                group.append(item)
                size += len(item[2])
        if len(merged) >= len(partial):   # cannot shrink further
            break
        partial = merged

    body = "\n\n".join(block(*p) for p in partial)
    final = chat(
        [{"role": "system", "content": (KEYPOINTS_SYSTEM if mode == "keypoints" else REDUCE_SYSTEM).format(file=filename, lang=lang)},
         {"role": "user", "content": f"{body}\n\n---\nطلب المستخدم: {question}"}],
        temperature=0.2, max_tokens=1400, attempts=5, reasoning_effort="low",
    ).strip()
    if sampled:
        final += ("\n\n(الملف كبير، فالملخص مبني على عينة من كل الصفحات."
                  if lang == "عربي" else
                  "\n\n(The file is large, so this summary samples every page.)")
    return final


# ---------------------------------------------------------------------------
# Vision (images and scanned PDFs): OCR + description with a Groq vision model
# ---------------------------------------------------------------------------

DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"   # Groq preview vision model, Dec 2026
VISION_SYSTEM = (
    "VISION_TASK. اقرا الصورة. 1) اكتب كل النص الظاهر فيها حرفيًا بنفس لغته وترتيبه (OCR)، "
    "والجداول كصفوف نصية. 2) لو فيها رسم أو صورة من غير نص، اكتب سطر 'وصف الصورة:' ووصفها بدقة "
    "(إيه الموجود، أرقام، عناوين، ألوان مهمة). ممنوع تخمّن كلمة مش واضحة: اكتب [غير واضح]. "
    "مفيش مقدمة ولا تعليق منك."
)


def vision_model() -> str:
    return os.environ.get("GROQ_VISION_MODEL", DEFAULT_VISION_MODEL).strip() or DEFAULT_VISION_MODEL


def read_image(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    """OCR + description of one image. Returns plain text."""
    import base64
    data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
    messages = [
        {"role": "system", "content": VISION_SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": "اقرا الصورة دي."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]},
    ]
    return chat(messages, temperature=0.0, max_tokens=2500, attempts=5, model=vision_model()).strip()


# ---------------------------------------------------------------------------
# Speech to text (voice notes): Groq Whisper
# ---------------------------------------------------------------------------

DEFAULT_STT_MODEL = "whisper-large-v3-turbo"   # Groq production model, Dec 2026 (100 MB max)


def transcribe(audio: bytes, filename: str = "voice.ogg") -> str:
    """Transcribe a voice note (Arabic or English, auto-detected)."""
    data = {"model": os.environ.get("GROQ_STT_MODEL", DEFAULT_STT_MODEL).strip() or DEFAULT_STT_MODEL,
            "response_format": "json", "temperature": "0"}
    lang = os.environ.get("STT_LANGUAGE", "").strip()
    if lang:
        data["language"] = lang
    last = ""
    for attempt in range(4):
        try:
            resp = requests.post(
                f"{base_url()}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key()}"},
                files={"file": (filename, audio)}, data=data, timeout=120,
            )
        except requests.RequestException as exc:
            last = str(exc)
            time.sleep(2 * (attempt + 1))
            continue
        if resp.status_code == 200:
            return (resp.json().get("text") or "").strip()
        if resp.status_code in (429, 500, 502, 503):
            last = f"HTTP {resp.status_code}"
            try:
                wait = float(resp.headers.get("retry-after", ""))
            except ValueError:
                wait = 3 * (attempt + 1)
            time.sleep(min(max(wait, 1), 30))
            continue
        if resp.status_code == 401:
            raise GroqError("المفتاح مش مقبول (401). راجع GROQ_API_KEY.")
        raise GroqError(f"مقدرتش أفهم الصوت (HTTP {resp.status_code}): {resp.text[:200]}")
    raise GroqError("الضغط على Groq عالي أو النت واقع. جرّب تاني بعد دقيقة." if "429" in last
                    else f"مقدرتش أوصل لـ Groq: {last}")
