"""RAG core: PDF -> pages -> chunks -> BM25 index -> retrieval.

No paid APIs, no heavy libraries: pypdf for text, plain Python for everything else.
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from pypdf import PdfReader

CHUNK_SIZE = 750       # characters per chunk
CHUNK_OVERLAP = 150    # characters shared between neighbours
PHRASE_BONUS = 4.0     # extra score for a chunk that contains two query words side by side
K1 = 1.5               # BM25 term-frequency saturation
B = 0.75               # BM25 length normalisation

# ---------------------------------------------------------------------------
# Arabic / English text normalisation
# ---------------------------------------------------------------------------

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_AR_PUNCT = "،؛؟٫٬٪ـ«»“”…\u200f\u200e\u061f"
_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")
_ARABIC_LETTER = re.compile(r"[\u0600-\u06FF]")

_STOPWORDS = set(
    """
    a an and are as at be been by for from has have how i if in into is it its of on or
    that the their there these this to was were what when where which who why will with
    does do did can could should would you your we our they them he she his her
    """.split()
) | set(
    """
    في من على عن الى إلى مع هذا هذه ذلك تلك هو هي هم ان أن إن ما لا لم لن قد كل بعض
    كان كانت يكون تكون التي الذي الذين اللي اي إيه ايه كام كم كيف ليه ليش متى اين أين
    ولا او أو ثم حتى بين عند لكن بس يعني ده دي دا ممكن عايز عاوز فيه فيها منه منها
    علما علمًا ايضا أيضًا كذلك حيث غير سوى نحو خلال بعد قبل الان الآن
    """.split()
)


_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}


def normalize(text: str) -> str:
    """Fold Arabic presentation forms, drop diacritics, unify letters, lowercase."""
    text = unicodedata.normalize("NFKC", text)  # PDF Arabic often uses presentation forms
    text = text.translate(_DIGITS)
    text = text.replace("\u0640", "")           # tatweel
    text = _DIACRITICS.sub("", text)
    for src, dst in (("إ", "ا"), ("أ", "ا"), ("آ", "ا"), ("ٱ", "ا"),
                     ("ى", "ي"), ("ؤ", "و"), ("ئ", "ي"), ("ة", "ه")):
        text = text.replace(src, dst)
    text = text.translate({ord(c): " " for c in _AR_PUNCT})
    return text.lower()


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(normalize(text))
            if len(t) > 1 and t not in _STOPWORDS]


def tokenize(text: str) -> list[str]:
    """Tokens used for scoring.

    Some Arabic PDFs extract text in visual order, so a word can come out
    reversed ("ةرهاقلا" instead of "القاهرة"). For Arabic-script words we also
    index the reversed spelling, which keeps retrieval working on those files.
    """
    out: list[str] = []
    for tok in _tokens(text):
        out.append(tok)
        if len(tok) > 3 and _ARABIC_LETTER.search(tok):
            out.append(tok[::-1])
    return out


def has_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if _ARABIC_LETTER.match(c)) / len(letters) > 0.4


# ---------------------------------------------------------------------------
# PDF -> chunks
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    file: str      # file name, e.g. "contract.pdf"
    page: int      # 1-based page number
    text: str


def _split(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    pieces, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start:end]
            cuts = [window.rfind(sep) for sep in ("\n\n", ". ", "؟ ", "! ", "\n")]
            cut = max(cuts)
            if cut > size * 0.4:  # only break on a boundary that keeps the chunk useful
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return pieces


def doc_name(path: str) -> str:
    """Display name: 'photo.jpg.txt' (OCR'd image / scanned pdf) -> 'photo.jpg'."""
    base = os.path.basename(path)
    return base[:-4] if base.lower().endswith(".txt") else base


def read_txt_pages(path: str) -> list[tuple[int, str]]:
    with open(path, encoding="utf-8") as fh:
        parts = fh.read().split("\f")
    return [(i, t.strip()) for i, t in enumerate(parts, start=1) if t.strip()]


def page_count(path: str) -> int:
    if path.lower().endswith(".txt"):
        with open(path, encoding="utf-8") as fh:
            return fh.read().count("\f") + 1
    return len(PdfReader(path).pages)


def read_pdf(path: str) -> list[Chunk]:
    name = doc_name(path)
    if path.lower().endswith(".txt"):
        return [Chunk(file=name, page=n, text=piece)
                for n, text in read_txt_pages(path) for piece in _split(text)]
    reader = PdfReader(path)
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # a broken page should not kill the whole file
            raw = ""
        for piece in _split(raw):
            chunks.append(Chunk(file=name, page=page_no, text=piece))
    return chunks


def read_pages(path: str) -> list[tuple[int, str]]:
    """[(page_no, cleaned_text)] for pages that have text. Used for summaries."""
    if path.lower().endswith(".txt"):
        return read_txt_pages(path)
    reader = PdfReader(path)
    out: list[tuple[int, str]] = []
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{2,}", "\n", raw).strip()
        if raw:
            out.append((page_no, raw))
    return out


_OCR_TXT = re.compile(r"\.(pdf|jpe?g|png|webp)\.txt$", re.I)   # OCR output only, not any .txt


def collect_pdfs(pdf_dir: str) -> list[str]:
    if not os.path.isdir(pdf_dir):
        return []
    return sorted(
        os.path.join(pdf_dir, f)
        for f in os.listdir(pdf_dir)
        if f.lower().endswith(".pdf") or _OCR_TXT.search(f)
    )


# ---------------------------------------------------------------------------
# Index + retrieval
# ---------------------------------------------------------------------------

class Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.docs = [tokenize(c.text) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.flat = [" " + re.sub(r"\s+", " ", normalize(c.text)) + " " for c in chunks]
        self.df: Counter = Counter()
        for d in self.docs:
            self.df.update(set(d))
        self.n_docs = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n_docs) if self.n_docs else 0.0

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {"version": 1, "chunks": [c.__dict__ for c in self.chunks]}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Index":
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls([Chunk(**c) for c in payload["chunks"]])

    # -- retrieval ---------------------------------------------------------
    def search(self, question: str, k: int = 6, per_page: int = 2,
               files: set[str] | None = None) -> list[tuple[Chunk, float]]:
        q_terms = tokenize(question)
        if not q_terms or not self.chunks:
            return []
        qtf = Counter(q_terms)
        bigrams = [
            f" {a} {b} " for a, b in zip(_tokens(question), _tokens(question)[1:])
        ]
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self.tf):
            if files is not None and self.chunks[i].file not in files:
                continue
            dl = len(self.docs[i])
            if not dl:
                continue
            score = 0.0
            for term, q_count in qtf.items():
                f = tf.get(term)
                if not f:
                    continue
                idf = math.log(1 + (self.n_docs - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += q_count * idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * dl / self.avgdl))
            if score > 0:
                flat = self.flat[i]
                score += PHRASE_BONUS * sum(1 for bg in bigrams if bg in flat)
                scored.append((score, i))
        scored.sort(reverse=True)
        # keep at most `per_page` chunks from one page so one dense page can't
        # eat the whole context window
        picked, per_page_count = [], Counter()
        for score, i in scored:
            chunk = self.chunks[i]
            key = (chunk.file, chunk.page)
            if per_page_count[key] >= per_page:
                continue
            per_page_count[key] += 1
            picked.append((chunk, round(score, 3)))
            if len(picked) == k:
                break
        return picked


def build_index(pdf_paths: list[str], index_path: str) -> Index:
    chunks: list[Chunk] = []
    for path in pdf_paths:
        chunks.extend(read_pdf(path))
    index = Index(chunks)
    index.save(index_path)
    return index
