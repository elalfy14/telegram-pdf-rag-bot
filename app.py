"""pdf-rag-bot: ask questions about your own PDFs, answered by Groq.

Usage (Windows):
    python app.py index                 # index every PDF in ./pdfs
    python app.py index --pdf C:\\path\\file.pdf
    python app.py ask "سؤالي"
    python app.py chat
"""

from __future__ import annotations

import argparse
import os
import sys

import llm
import rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "pdfs")
INDEX_PATH = os.path.join(BASE_DIR, "index", "index.json")


def _utf8_console() -> None:
    """Windows cmd sometimes defaults to cp1256/cp437 and chokes on Arabic."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _pdf_paths(arg: str | None) -> list[str]:
    if not arg:
        return rag.collect_pdfs(PDF_DIR)
    if os.path.isdir(arg):
        return rag.collect_pdfs(arg)
    return [arg]


def cmd_index(args) -> int:
    paths = _pdf_paths(args.pdf)
    if not paths:
        print(f"مفيش ملفات PDF. حط الملفات في: {PDF_DIR}")
        return 1
    index = rag.build_index(paths, INDEX_PATH)
    for path in paths:
        chunks = [c for c in index.chunks if c.file == os.path.basename(path)]
        pages = len({c.page for c in chunks})
        print(f"  ✓ {os.path.basename(path)} — {pages} صفحة فيها نص، {len(chunks)} مقطع")
    print(f"\nاتعمل فهرس لـ {len(index.chunks)} مقطع في: {INDEX_PATH}")
    return 0


def _load_index() -> rag.Index | None:
    if not os.path.isfile(INDEX_PATH):
        return None
    newest_pdf = max(
        (os.path.getmtime(p) for p in rag.collect_pdfs(PDF_DIR)), default=0
    )
    if newest_pdf > os.path.getmtime(INDEX_PATH):
        print("(الملفات اتغيرت — بعمل فهرس جديد)")
        paths = rag.collect_pdfs(PDF_DIR)
        return rag.build_index(paths, INDEX_PATH) if paths else None
    return rag.Index.load(INDEX_PATH)


def ask_once(index: rag.Index, question: str, k: int, show_chunks: bool,
             retrieval_only: bool) -> int:
    passages = index.search(question, k=k)
    if show_chunks or retrieval_only:
        print("\nأقرب مقاطع:")
        for chunk, score in passages:
            print(f"  [{score:>6.2f}] {chunk.file} — صفحة {chunk.page}")
            print("      " + chunk.text[:200].replace("\n", " ") + " ...")
        if retrieval_only:
            return 0

    try:
        text, found = llm.answer(question, passages)
    except llm.GroqError as exc:
        print(f"\nمشكلة في Groq: {exc}")
        return 2

    print("\nالإجابة:\n" + text)
    if found and passages:
        print("\nالمصادر:")
        seen = set()
        for chunk, _score in passages:
            key = (chunk.file, chunk.page)
            if key in seen:
                continue
            seen.add(key)
            print(f"  - {chunk.file} — صفحة {chunk.page}")
    return 0


def cmd_ask(args) -> int:
    index = _load_index()
    if index is None:
        print("مفيش فهرس. شغّل الأول: python app.py index")
        return 1
    return ask_once(index, args.question, args.k, args.show_chunks, args.retrieval_only)


def cmd_chat(args) -> int:
    index = _load_index()
    if index is None:
        print("مفيش فهرس. شغّل الأول: python app.py index")
        return 1
    print("اسأل أي حاجة عن ملفاتك. اكتب خروج أو exit عشان تطلع.\n")
    while True:
        try:
            question = input("سؤالك: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit", "خروج", "خروج."}:
            return 0
        if not question:
            continue
        ask_once(index, question, args.k, args.show_chunks, args.retrieval_only)
        print()


def cmd_models(args) -> int:
    try:
        for name in llm.list_models():
            print(name)
    except llm.GroqError as exc:
        print(f"مشكلة في Groq: {exc}")
        return 2
    except Exception as exc:  # network / auth
        print(f"مش عارف أجيب الموديلات: {exc}")
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    llm.load_env()

    parser = argparse.ArgumentParser(description="اسأل ملفات PDF بتاعتك")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="ابني الفهرس من ملفات PDF")
    p_index.add_argument("--pdf", help="ملف PDF واحد أو فولدر (الافتراضي: ./pdfs)")
    p_index.set_defaults(func=cmd_index)

    for name, func, help_text in (
        ("ask", cmd_ask, "اسأل سؤال واحد"),
        ("chat", cmd_chat, "اسأل أسئلة كتير في نفس الجلسة"),
    ):
        p = sub.add_parser(name, help=help_text)
        if name == "ask":
            p.add_argument("question", help="السؤال")
        p.add_argument("-k", "--k", type=int, default=6, help="عدد المقاطع المستخدمة (افتراضي 6)")
        p.add_argument("--show-chunks", action="store_true", help="اطبع المقاطع اللي اتجابت")
        p.add_argument("--retrieval-only", action="store_true", help="من غير Groq: اعرض المقاطع بس")
        p.set_defaults(func=func)

    p_models = sub.add_parser("models", help="اعرض موديلات Groq المتاحة لمفتاحك")
    p_models.set_defaults(func=cmd_models)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
