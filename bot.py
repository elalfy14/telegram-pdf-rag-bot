"""Telegram bot: PDFs, photos and voice notes in, cited answers out.

    python bot.py            # start the bot (long polling)
    python bot.py --check    # show which keys / limits are configured

Public by default: every chat gets its own folder, its own limits, its own memory.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application, ApplicationBuilder, CallbackQueryHandler, CommandHandler,
    ContextTypes, MessageHandler, filters,
)

import limits
import llm
import rag
import tg_net
from brain import ALL, DATA_DIR, Brain, Reply, detect_intent, safe_filename, source_label  # noqa: F401

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_MESSAGE_CHARS = 3800
_CHAT_LOCKS: dict[int, asyncio.Lock] = {}
_GROQ_SLOTS = asyncio.Semaphore(3)      # at most 3 Groq jobs at once across all users


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    parts, current = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            parts.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            parts.append(current)
            current = line
        else:
            current += line
    if current:
        parts.append(current)
    return parts or [""]


def _allowed(update: Update) -> bool:
    """Public by default. ALLOWED_CHAT_IDS is an optional private-mode switch."""
    allowed = os.environ.get("ALLOWED_CHAT_IDS", "").strip()
    if not allowed:
        return True
    ids = {x.strip() for x in allowed.split(",") if x.strip()}
    chat = update.effective_chat
    return chat is not None and (str(chat.id) in ids or limits.is_owner(chat.id))


# ---------------------------------------------------------------------------
# Texts and keyboards
# ---------------------------------------------------------------------------

VERSION = "2.1"

WELCOME = (
    "أهلًا 👋 أنا بوت بيقرا ملفاتك ويجاوب منها.\n\n"
    "ابعتلي: 📄 PDF  |  🖼 صورة  |  🎙 فويس\n"
    "وبعدها اسأل، وأنا أرد من الملف بس ومعاه رقم الصفحة.\n\n"
    "جرّب تقول:\n"
    "• «لخص الملف» / «النقاط الرئيسية»\n"
    "• «اعملي أسئلة امتحان»\n"
    "• «ترجم الملخص للإنجليزي» / «ترجم صفحة 3»\n"
    "• «اشرح ببساطة [موضوع]»\n"
    "• «صفحة 5» — أعرضلك نص الصفحة\n"
    "• «صدّر الملخص» — ملف نصي\n"
    "• أي سؤال عادي، وممكن تكمّل عليه بسؤال تاني\n\n"
    "الأوامر: /files الملفات  •  /all ابحث في كلها  •  /summary  /keypoints  /quiz\n"
    "/translate  /explain  /page  /export  /reset (انسى المحادثة)  /clear (امسح كل حاجة)  /usage"
)
HELP_NOTE = (
    "\n\nملاحظات: الحد الأقصى للملف {mb} ميجا و{pages} صفحة. عندك {units} نقطة استخدام النهارده "
    "(سؤال = 1، ملخص = 4). الـ PDF الممسوح والصور بتتقرا بالذكاء الاصطناعي (أول {ocr} صفحات)."
)


def home_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📝 لخّص", callback_data="cmd:summary"),
         InlineKeyboardButton("🔑 نقاط رئيسية", callback_data="cmd:keypoints")],
        [InlineKeyboardButton("🧪 اختبرني", callback_data="cmd:quiz"),
         InlineKeyboardButton("🌐 ترجم", callback_data="cmd:translate")],
        [InlineKeyboardButton("📤 صدّر الملخص", callback_data="cmd:export"),
         InlineKeyboardButton("📁 ملفاتي", callback_data="cmd:files")],
    ])


def files_keyboard(brain: Brain, chat_id: int) -> InlineKeyboardMarkup:
    docs, active = brain.list_docs(chat_id), brain.active(chat_id)
    rows = []
    for i, name in enumerate(docs):
        mark = "✅ " if active == name else ""
        rows.append([InlineKeyboardButton(f"{mark}{name[:40]}", callback_data=f"sel:{i}"),
                     InlineKeyboardButton("🗑", callback_data=f"del:{i}")])
    rows.append([InlineKeyboardButton(("✅ " if active == ALL else "") + "🔎 ابحث في كل الملفات",
                                      callback_data="sel:all")])
    return InlineKeyboardMarkup(rows)


COMMAND_TEXT = {      # what each quick action "says", so language detection works
    "summary": "لخص الملف", "keypoints": "النقاط الرئيسية للملف",
    "quiz": "اعملي أسئلة امتحان", "translate": "ترجم الملخص", "export": "صدّر الملخص",
}


def _brain(context) -> Brain:
    return context.application.brain


def _usage(context) -> limits.Usage:
    return context.application.usage


# ---------------------------------------------------------------------------
# Core: run one feature with limits, locks, friendly errors
# ---------------------------------------------------------------------------

async def send_reply(message, reply: Reply) -> None:
    body = reply.text
    labels = [source_label(f, p) for f, p in reply.sources]
    if labels:
        body += "\n\n📄 المصدر:\n" + "\n".join(f"• {x}" for x in dict.fromkeys(labels))
    for part in split_message(body):
        await message.reply_text(part)
    if reply.document:
        name, data = reply.document
        await message.reply_document(io.BytesIO(data), filename=name)


async def run_feature(message, context, chat_id: int, text: str, intent: str | None = None) -> None:
    brain, usage = _brain(context), _usage(context)
    intent = intent or detect_intent(text)
    if not brain.list_docs(chat_id):
        await message.reply_text("ابعتلي ملف PDF أو صورة الأول وبعدين اسألني 📄")
        return
    blocked = usage.charge(chat_id, intent)
    if blocked:
        await message.reply_text(blocked)
        return
    wait = None
    if intent in ("summary", "keypoints", "quiz", "translate", "explain"):
        wait = await message.reply_text("⏳ ثواني، بقرا الملف كله…")
    await message.chat.send_action(ChatAction.TYPING)
    lock = _CHAT_LOCKS.setdefault(chat_id, asyncio.Lock())
    try:
        async with lock, _GROQ_SLOTS:
            reply = await asyncio.to_thread(brain.handle, chat_id, text, intent)
    except llm.GroqError as exc:
        usage.refund(chat_id, intent)
        await message.reply_text(f"⚠️ {exc}")
        return
    except Exception as exc:           # never leave the user hanging
        usage.refund(chat_id, intent)
        print("خطأ:", repr(exc))
        await message.reply_text("حصلت مشكلة غير متوقعة، جرّب تاني. لو اتكررت ابعت /reset.")
        return
    finally:
        if wait:
            try:
                await wait.delete()
            except Exception:
                pass
    await send_reply(message, reply)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    c = limits.cfg()
    text = WELCOME + HELP_NOTE.format(mb=c["max_mb"], pages=c["max_pages"], units=c["units"], ocr=c["ocr_pages"])
    text += f"\n\nالإصدار {VERSION}"

    await update.message.reply_text(text, reply_markup=home_keyboard())


async def cmd_files(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    brain, chat_id = _brain(context), update.effective_chat.id
    docs = brain.list_docs(chat_id)
    if not docs:
        await update.message.reply_text("مفيش ملفات لسه. ابعتلي PDF أو صورة وأنا أجهزها.")
        return
    await update.message.reply_text(
        f"ملفاتك ({len(docs)}). دوس على ملف تشتغل عليه، أو 🗑 تمسحه:",
        reply_markup=files_keyboard(brain, chat_id))


async def cmd_all(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    _brain(context).select(update.effective_chat.id, ALL)
    await update.message.reply_text("تمام، هبحث في كل ملفاتك 🔎. ولو عايز ملف واحد: /files")


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    removed = _brain(context).clear(update.effective_chat.id)
    await update.message.reply_text(
        f"مسحت {removed} ملف وكل بياناتك. ابعت ملف جديد لما تحب." if removed else "مفيش حاجة أمسحها أصلاً.")


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    _brain(context).reset_memory(update.effective_chat.id)
    await update.message.reply_text("نسيت المحادثة السابقة، ابدأ سؤال جديد 🧼 (الملفات زي ما هي).")


async def cmd_usage(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    left = _usage(context).remaining(update.effective_chat.id)
    who = "غير محدود (انت المالك)" if limits.is_owner(update.effective_chat.id) else f"{left} من {limits.cfg()['units']}"
    await update.message.reply_text(f"النقاط المتبقية النهارده: {who}\nسؤال = 1، ملخص/نقاط = 4، باقي المميزات = 2.")


async def cmd_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(f"الـ chat id بتاعك: {update.effective_chat.id}")


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not limits.is_owner(update.effective_chat.id):
        return
    s = _usage(context).stats()
    await update.message.reply_text(
        f"📊 إحصائيات {s['day']}\nمستخدمين النهارده: {s['users_today']}\nإجمالي المستخدمين: {s['total_users']}\n"
        f"نقاط مستخدمة: {s['units_today']}\nملفات مرفوعة: {s['files_today']}\nصور: {s['images_today']}")


def _feature_command(intent: str):
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _allowed(update):
            return
        arg = " ".join(context.args or [])
        base = COMMAND_TEXT.get(intent, {"explain": "اشرح ببساطة", "page": "صفحة"}.get(intent, ""))
        if intent == "page" and not arg.strip().isdigit():
            await update.message.reply_text("اكتب رقم الصفحة، مثلًا: /page 5")
            return
        if intent == "explain" and not arg:
            await update.message.reply_text("اكتب الموضوع، مثلًا: /explain الـ VLAN  أو  اشرح ببساطة صفحة 4")
            return
        await run_feature(update.message, context, update.effective_chat.id, f"{base} {arg}".strip(), intent)
    return handler


# ---------------------------------------------------------------------------
# Incoming content: PDFs, images, voice, text
# ---------------------------------------------------------------------------

async def _ocr_or_fail(message, context, chat_id, tmp_path, stored) -> None:
    c, usage, brain = limits.cfg(), _usage(context), _brain(context)
    pages = min(rag.page_count(tmp_path), c["ocr_pages"])
    blocked = usage.charge(chat_id, "image", "units", pages)
    if blocked:
        await message.reply_text("الملف ده شكله ممسوح (صور) ومحتاج قراءة بالذكاء الاصطناعي، " + blocked)
        return
    await message.reply_text(f"الملف شكله صور ممسوحة 🖼. هقراه بالذكاء الاصطناعي (أول {pages} صفحة)، استنى شوية…")
    try:
        async with _GROQ_SLOTS:
            n_pages, n_chunks, _ = await asyncio.to_thread(brain.ocr_pdf, chat_id, tmp_path, stored, c["ocr_pages"])
    except llm.GroqError as exc:
        await message.reply_text(f"⚠️ {exc}")
        return
    if not n_chunks:
        await message.reply_text("معرفتش أطلع نص من الملف ده. جرّب تبعت صفحاته كصور.")
        return
    await message.reply_text(f"قريت {stored} بالـ OCR ✅ ({n_pages} صفحة). اسألني أي حاجة فيه.",
                             reply_markup=home_keyboard())


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    message, chat_id = update.message, update.effective_chat.id
    doc = message.document
    name = doc.file_name or "document.pdf"
    if (doc.mime_type or "").startswith("image/"):
        await handle_image(update, context, doc, doc.mime_type)
        return
    if not ((doc.mime_type == "application/pdf") or name.lower().endswith(".pdf")):
        await message.reply_text("مش PDF ولا صورة. ابعت PDF أو صورة وأنا أقراها.")
        return
    c, brain = limits.cfg(), _brain(context)
    if doc.file_size and doc.file_size > min(c["max_mb"], 20) * 1024 * 1024:
        await message.reply_text(f"الملف أكبر من {min(c['max_mb'], 20)} ميجا. قسّمه أو ابعت نسخة أصغر.")
        return
    stored = safe_filename(name)
    if stored not in brain.list_docs(chat_id) and len(brain.list_docs(chat_id)) >= c["max_docs"]:
        await message.reply_text(f"عندك {c['max_docs']} ملفات بالفعل. امسح واحد من /files أو /clear.")
        return
    blocked = _usage(context).charge(chat_id, "file", "files", 1)
    if blocked:
        await message.reply_text(blocked)
        return
    await message.chat.send_action(ChatAction.TYPING)
    tmp_path = os.path.join(BASE_DIR, f".incoming-{chat_id}-{doc.file_unique_id}.pdf")
    try:
        await (await doc.get_file()).download_to_drive(tmp_path)
        total_pages = rag.page_count(tmp_path)
        if total_pages > c["max_pages"]:
            await message.reply_text(f"الملف {total_pages} صفحة، والحد {c['max_pages']}. ابعت جزء منه.")
            return
        async with _GROQ_SLOTS:
            pages, chunks, stored = await asyncio.to_thread(brain.add_pdf, chat_id, tmp_path, name)
        if chunks == 0:
            await _ocr_or_fail(message, context, chat_id, tmp_path, stored)
            return
    except Exception as exc:
        print("خطأ في الملف:", repr(exc))
        await message.reply_text("مش عارف أقرا الملف ده. تأكد إنه PDF سليم ومش متحمي بباسورد.")
        return
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    await message.reply_text(
        f"تمام، قريت {stored} ✅\n{pages} صفحة فيها نص، {chunks} مقطع.\nاسألني أو اختار من تحت:",
        reply_markup=home_keyboard())


async def handle_image(update: Update, context, file_obj, mime: str) -> None:
    message, chat_id = update.message, update.effective_chat.id
    c, brain, usage = limits.cfg(), _brain(context), _usage(context)
    if getattr(file_obj, "file_size", 0) and file_obj.file_size > min(c["max_mb"], 15) * 1024 * 1024:
        await message.reply_text("الصورة كبيرة قوي. ابعتها بحجم أصغر.")
        return
    if len(brain.list_docs(chat_id)) >= c["max_docs"]:
        await message.reply_text(f"عندك {c['max_docs']} ملفات بالفعل. امسح واحد من /files أو /clear.")
        return
    blocked = usage.charge(chat_id, "image", "images", 1)
    if not blocked:
        blocked = usage.charge(chat_id, "image")
        if blocked:
            usage.refund(chat_id, "image", "images", 1)
    if blocked:
        await message.reply_text(blocked)
        return
    await message.chat.send_action(ChatAction.TYPING)
    try:
        data = bytes(await (await file_obj.get_file()).download_as_bytearray())
        ext = "png" if "png" in mime else "jpg"
        async with _GROQ_SLOTS:
            n_pages, n_chunks, stored = await asyncio.to_thread(brain.add_image, chat_id, data, mime, ext)
    except llm.GroqError as exc:
        usage.refund(chat_id, "image", "images", 1); usage.refund(chat_id, "image")
        await message.reply_text(f"⚠️ {exc}")
        return
    except Exception as exc:
        print("خطأ في الصورة:", repr(exc))
        await message.reply_text("معرفتش أقرا الصورة دي. جرّب صورة أوضح.")
        return
    if not n_chunks:
        await message.reply_text("مش لاقي نص ولا حاجة واضحة في الصورة دي.")
        return
    preview = " ".join((brain._pages(chat_id, stored)[0][1]).split())[:300]
    await message.reply_text(f"قريت الصورة ✅ ({source_label(stored, '1')})\n\n«{preview}…»\n\nاسألني عنها أو لخّصها:",
                             reply_markup=home_keyboard())
    if message.caption:
        await run_feature(message, context, chat_id, message.caption)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    await handle_image(update, context, update.message.photo[-1], "image/jpeg")


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    message, chat_id = update.message, update.effective_chat.id
    voice = message.voice or message.audio
    c, usage = limits.cfg(), _usage(context)
    if voice.duration and voice.duration > c["voice_seconds"]:
        await message.reply_text(f"الفويس طويل. الحد {c['voice_seconds']} ثانية.")
        return
    blocked = usage.charge(chat_id, "voice")
    if blocked:
        await message.reply_text(blocked)
        return
    await message.chat.send_action(ChatAction.TYPING)
    try:
        data = bytes(await (await voice.get_file()).download_as_bytearray())
        async with _GROQ_SLOTS:
            text = await asyncio.to_thread(llm.transcribe, data, "voice.ogg")
    except llm.GroqError as exc:
        usage.refund(chat_id, "voice")
        await message.reply_text(f"⚠️ {exc}")
        return
    except Exception as exc:
        usage.refund(chat_id, "voice")
        print("خطأ في الفويس:", repr(exc))
        await message.reply_text("معرفتش أسمع الفويس ده. جرّب تبعته تاني أو اكتب السؤال.")
        return
    if not text:
        usage.refund(chat_id, "voice")
        await message.reply_text("مسمعتش كلام واضح في الفويس. جرّب تاني.")
        return
    await message.reply_text(f"🎙 سمعتك: «{text}»")
    await run_feature(message, context, chat_id, text)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    question = (update.message.text or "").strip()
    if question:
        await run_feature(update.message, context, update.effective_chat.id, question)


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    chat_id = update.effective_chat.id
    await query.answer()
    if not _allowed(update):
        return
    brain, data = _brain(context), query.data or ""
    kind, _, arg = data.partition(":")
    docs = brain.list_docs(chat_id)
    if kind == "sel":
        brain.select(chat_id, ALL if arg == "all" else (docs[int(arg)] if int(arg) < len(docs) else None))
        await query.edit_message_reply_markup(files_keyboard(brain, chat_id))
    elif kind == "del":
        if int(arg) < len(docs):
            brain.remove(chat_id, docs[int(arg)])
        if brain.list_docs(chat_id):
            await query.edit_message_reply_markup(files_keyboard(brain, chat_id))
        else:
            await query.edit_message_text("مسحت الملف. مفيش ملفات دلوقتي، ابعتلي واحد جديد.")
    elif kind == "cmd":
        if arg == "files":
            await query.message.reply_text("ملفاتك:", reply_markup=files_keyboard(brain, chat_id)) if docs else \
                await query.message.reply_text("مفيش ملفات لسه.")
        elif arg in COMMAND_TEXT:
            await run_feature(query.message, context, chat_id, COMMAND_TEXT[arg], arg)


async def on_error(update, context: ContextTypes.DEFAULT_TYPE) -> None:
    print("خطأ:", repr(context.error))


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

async def on_start(app: Application) -> None:
    me = await app.bot.get_me()
    print(f"✅ البوت اشتغل: @{me.username} — نسخة {VERSION} — ابعتله /start في تليجرام")


def build_application(token: str, base_url: str | None = None, base_file_url: str | None = None,
                      brain: Brain | None = None) -> Application:
    """base_url / base_file_url are only overridden by the offline tests."""
    proxy = os.environ.get("TELEGRAM_PROXY", "").strip() or None
    timeout = float(os.environ.get("TELEGRAM_TIMEOUT", "40") or 40)
    mode = tg_net.pick_mode(proxy, (base_url or "https://api.telegram.org/bot").rsplit("/bot", 1)[0])
    print(f"اتصال تليجرام: {mode}" + (f" (بروكسي: {proxy})" if proxy else ""))
    req, upd_req = tg_net.make_requests(mode, timeout, proxy)
    builder = (ApplicationBuilder().token(token).post_init(on_start).request(req)
               .get_updates_request(upd_req).concurrent_updates(True))
    if base_url:
        builder = builder.base_url(base_url)
    if base_file_url:
        builder = builder.base_file_url(base_file_url)
    app = builder.build()
    app.brain = brain or Brain()
    app.usage = limits.Usage(app.brain.data_dir)
    app.add_handler(CommandHandler(["start", "help"], cmd_start))
    for name, fn in (("files", cmd_files), ("all", cmd_all), ("clear", cmd_clear), ("reset", cmd_reset),
                     ("usage", cmd_usage), ("id", cmd_id), ("stats", cmd_stats)):
        app.add_handler(CommandHandler(name, fn))
    for intent in ("summary", "keypoints", "quiz", "translate", "explain", "page", "export"):
        app.add_handler(CommandHandler(intent, _feature_command(intent)))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    return app


def check() -> int:
    llm.load_env()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    print("TELEGRAM_BOT_TOKEN:", "موجود ✅" if token else "ناقص ❌")
    print("GROQ_API_KEY:", "موجود ✅" if os.environ.get("GROQ_API_KEY", "").strip() else "ناقص ❌")
    print("موديل النص:", llm.model_name(), "| الصور:", llm.vision_model(), "| الصوت:", llm.DEFAULT_STT_MODEL)
    print("OWNER_CHAT_ID:", limits.owner_id() or "مش محدد (مفيش /stats)")
    print("الحدود:", limits.cfg())
    print("بروكسي:", os.environ.get("TELEGRAM_PROXY", "").strip() or "مفيش")
    print("فولدر البيانات:", DATA_DIR)
    return 0 if token else 1


def main() -> int:
    _utf8_console()
    llm.load_env()
    if "--check" in sys.argv:
        return check()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("مفيش TELEGRAM_BOT_TOKEN. حطه في ملف .env أو في البيئة.")
        return 1
    if not os.environ.get("GROQ_API_KEY", "").strip():
        print("تحذير: مفيش GROQ_API_KEY، البوت مش هيعرف يجاوب.")
    print("البوت بيشتغل… (Ctrl+C عشان توقفه)")
    build_application(token).run_polling(bootstrap_retries=-1, timeout=30, drop_pending_updates=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
