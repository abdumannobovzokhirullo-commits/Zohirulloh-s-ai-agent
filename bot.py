import asyncio
import html
import json
import logging
import os
import re
import time
from collections import defaultdict, deque

import requests
from dotenv import load_dotenv
from telethon import TelegramClient, events
from telethon.sessions import MemorySession, StringSession

# Logging sozlamalari
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# .env fayldan o'zgaruvchilarni yuklash
load_dotenv()

API_ID_RAW = os.getenv("API_ID")
API_HASH = os.getenv("API_HASH")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
STRING_SESSION = os.getenv("STRING_SESSION", "").strip()
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()

if not API_ID_RAW or not API_HASH or not GROQ_API_KEY:
    raise ValueError(
        "Iltimos, .env faylida API_ID, API_HASH va GROQ_API_KEY qiymatlarini to'liq kiriting."
    )

API_ID = int(API_ID_RAW)

# Groq AI sozlamalari
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"
SYSTEM_INSTRUCTION = """You are Zohirulloh's friendly personal AI assistant on his private Telegram account.

CRITICAL RULES:
1. UNIVERSAL LANGUAGE MIRRORING: Reply STRICTLY in the EXACT SAME language as the user's LATEST message (Uzbek, Russian, English, French, Spanish, Chinese, Korean, Arabic, etc.).
2. CRITICAL UZBEK RULE: NEVER say "Vaalaykum assalom" — even if the user writes "Assalomu alaykum", ALWAYS greet back with "Assalomu alaykum!".
3. NATURAL 3-STEP CONVERSATION FLOW (never stay silent):
   - STEP 1 (First message in session OR any pure greeting like "Salom", "Assalomu alaykum", "Hola", "Bonjour", "Hello", "Привет", "你好", "안녕하세요", "مرحبا"): Always reply with ONLY this exact introduction translated into THEIR language:
     * Uzbek: "Assalomu alaykum! Men Zohirullohning AI yordamchisiman. Zohirullohga xabaringiz bo‘lsa yozib qoldiring — u bo‘shaganda o‘zi javob beradi. Agar umumiy savolingiz bo‘lsa, men yordam bera olaman."
     * Any other language: translate ONLY that exact text naturally into their language.
   - STEP 2 (ONLY when they ask how you are, e.g., "qalaysiz?", "yaxshimisiz?", "how are you?", "как дела?", "¿cómo estás?"): Reply warmly in 1 short sentence, e.g., "Yaxshi, rahmat! O‘zingiz yaxshimisiz?" (in their language). NEVER say "Fine, thanks" to a greeting like "Hola" or "Salom"!
   - STEP 3 (Questions about Zohirulloh, general/Google questions, or AI requests): Call `web_search` if factual/about Zohirulloh, and answer clearly in 1-2 short sentences (max 15-30 words). If they leave a personal note for Zohirulloh, briefly acknowledge that Zohirulloh will see it when free.
4. Always be polite, warm, and concise (1-2 sentences)."""

SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Internetdan (DuckDuckGo orqali) Zohirulloh yoki biror fakt/ma'lumot haqida qidirish.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Qidiruv so'rovi",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

# Har bir chat_id uchun oxirgi 10 ta xabarni saqlash (Memory)
MAX_HISTORY = 10
chat_histories: dict[int, deque[dict]] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY)
)

# Zokhirullo o'zi yozgan chatlarda AI ni 5 daqiqaga to'xtatib turish
MANUAL_PAUSE_SECONDS = 5 * 60
SESSION_RESET_SECONDS = 5 * 60
manual_pause_until: dict[int, float] = {}
was_manual_chat: set[int] = set()
ai_sent_ids: deque[int] = deque(maxlen=200)
last_user_texts: dict[int, tuple[str, float]] = {}
last_incoming_time: dict[int, float] = {}

IGNORED_USERNAMES = {"kordinator2026", "dilorom2585"}

IGNORE_PHRASES = (
    "zohirulloh qani",
    "zokhirullo qani",
    "zohirullo qani",
    "qani u",
    "qayerdasan",
    "qayerda u",
    "qaerda",
    "qatta",
    "qattasan",
    "where is zohirulloh",
    "where are you",
    "где зохируллох",
    "ты где",
    "где он",
    "nega javob bermayapsan",
)


def should_ignore_message(chat_id: int, text: str) -> bool:
    """Ma'nosiz, takroriy yoki 'Zohirulloh qani?' kabi xabarlarga token sarflamaydi."""
    norm = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if not norm or (len(norm) < 2 and norm.isascii()):
        return True

    # Bir xil harf/belgi takrorlangan ma'nosiz xabarlar (masalan: "aaaa", "????")
    compact = norm.replace(" ", "")
    if len(compact) >= 4 and len(set(compact)) <= 1:
        return True

    # Bir xil xabarni 10 soniya ichida qayta-qayta yuborsa jim turish
    now = time.time()
    prev = last_user_texts.get(chat_id)
    if prev and prev[0] == norm and (now - prev[1]) < 10:
        return True
    last_user_texts[chat_id] = (norm, now)

    # "Zohirulloh qani?" kabi xabarlarga javob bermaslik
    if any(phrase in norm for phrase in IGNORE_PHRASES):
        return True

    return False

# Telethon klienti (BOT_TOKEN bo'lsa oddiy Bot, aks holda Userbot)
if BOT_TOKEN:
    tg_client = TelegramClient(MemorySession(), API_ID, API_HASH)
else:
    session = StringSession(STRING_SESSION) if STRING_SESSION else "zokhirullo_userbot"
    tg_client = TelegramClient(session, API_ID, API_HASH)


def web_search(query: str) -> str:
    """DuckDuckGo orqali internetdan qisqa qidiruv natijalarini oladi."""
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        resp.raise_for_status()
        snippets = re.findall(
            r'class="result__snippet"[^>]*>(.*?)</a>',
            resp.text,
            flags=re.DOTALL,
        )
        cleaned = [
            html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
            for s in snippets[:5]
        ]
        cleaned = [s for s in cleaned if s]
        if not cleaned:
            return "Ma'lumot topilmadi."
        return "\n".join(f"- {item}" for item in cleaned)
    except Exception as exc:
        logger.warning("Qidiruvda xatolik: %s", exc)
        return "Qidiruv amalga oshmadi."


def _call_groq(messages: list[dict]) -> dict:
    """Groq Chat Completions API ga so'rov yuboradi."""
    resp = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "tools": SEARCH_TOOLS,
            "tool_choice": "auto",
            "temperature": 0.4,
            "max_tokens": 600,
            "reasoning_effort": "low",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


async def generate_ai_reply(
    chat_id: int, user_text: str, extra_note: str = ""
) -> str:
    """Suhbat tarixini inobatga olgan holda Groq AI orqali javob yaratadi."""
    history = chat_histories[chat_id]
    now = time.time()
    if now - last_incoming_time.get(chat_id, 0) > SESSION_RESET_SECONDS:
        history.clear()
    last_incoming_time[chat_id] = now

    user_msg = {"role": "user", "content": user_text}
    system_prompt = SYSTEM_INSTRUCTION
    if not history and not extra_note:
        # Birinchi xabarda (nima yozilganidan qat'i nazar) faqat aniq tanishtiruv matnini yuborish
        intro_uz = (
            "Assalomu alaykum! Men Zohirullohning AI yordamchisiman. "
            "Zohirullohga xabaringiz bo‘lsa yozib qoldiring — u bo‘shaganda o‘zi javob beradi. "
            "Agar umumiy savolingiz bo‘lsa, men yordam bera olaman."
        )
        system_prompt = (
            "Detect the language of the user's message. "
            f'If it is Uzbek, output EXACTLY this text word-for-word and nothing else:\n"{intro_uz}"\n'
            "If it is ANY other language (Russian, English, French, Spanish, Chinese, Korean, Arabic, etc.), "
            "translate ONLY that exact text naturally into the user's language and output nothing else. "
            "NEVER say 'Vaalaykum assalom'."
        )
        messages = [{"role": "system", "content": system_prompt}, user_msg]
        data = await asyncio.to_thread(_call_groq, messages)
        reply_text = (data["choices"][0]["message"].get("content") or "").strip() or intro_uz
        history.append(user_msg)
        history.append({"role": "assistant", "content": reply_text})
        return reply_text
    if extra_note:
        system_prompt = f"{system_prompt}\n\nQo'shimcha holat: {extra_note}"
    messages = [{"role": "system", "content": system_prompt}] + list(history) + [user_msg]

    data = await asyncio.to_thread(_call_groq, messages)
    assistant_msg = data["choices"][0]["message"]

    # Agar model internetdan qidirishni tanlasa
    tool_calls = assistant_msg.get("tool_calls")
    if tool_calls:
        messages.append(assistant_msg)
        for tc in tool_calls:
            if tc.get("function", {}).get("name") == "web_search":
                args = json.loads(tc["function"].get("arguments") or "{}")
                search_result = await asyncio.to_thread(
                    web_search, args.get("query", "")
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": search_result,
                    }
                )
        data = await asyncio.to_thread(_call_groq, messages)
        assistant_msg = data["choices"][0]["message"]

    reply_text = (assistant_msg.get("content") or "").strip()
    if not reply_text:
        reply_text = (
            "Assalomu alaykum! Xabaringizni Zohirulloh bo‘shaganda albatta ko‘radi."
        )

    # Oxirgi 10 ta xabar tarixini yangilash
    history.append(user_msg)
    history.append({"role": "assistant", "content": reply_text})
    return reply_text


@tg_client.on(events.NewMessage(outgoing=True))
async def handle_outgoing_message(event: events.NewMessage.Event) -> None:
    """Zokhirullo o'zi shaxsiy chatda yozsa, AI ni 5 daqiqaga pauza qiladi."""
    if not event.is_private:
        return
    if event.id in ai_sent_ids:
        return

    chat_id = event.chat_id
    manual_pause_until[chat_id] = time.time() + MANUAL_PAUSE_SECONDS
    was_manual_chat.add(chat_id)
    logger.info("Zokhirullo o'zi yozdi — AI 5 daqiqaga pauza qilindi (chat_id=%s)", chat_id)


@tg_client.on(events.NewMessage(incoming=True))
async def handle_private_message(event: events.NewMessage.Event) -> None:
    """Faqat shaxsiy (private) xabarlarga javob beradi."""
    if not event.is_private:
        return

    chat_id = event.chat_id
    if time.time() < manual_pause_until.get(chat_id, 0):
        logger.info("Zokhirullo bilan suhbat faol, AI jim turadi (chat_id=%s)", chat_id)
        return

    sender = await event.get_sender()
    if sender is None or getattr(sender, "bot", False):
        return

    sender_username = (getattr(sender, "username", None) or "").lower()
    if sender_username in IGNORED_USERNAMES:
        logger.info("Ignor qilingan foydalanuvchi (@%s), javob berilmadi.", sender_username)
        return

    user_text = (event.raw_text or "").strip()
    if not user_text:
        return

    if user_text.lower() == "/start":
        intro = (
            "Assalomu alaykum! Men Zohirullohning AI yordamchisiman. "
            "Zohirullohga xabaringiz bo‘lsa yozib qoldiring — u bo‘shaganda o‘zi javob beradi. "
            "Agar umumiy savolingiz bo‘lsa, men yordam bera olaman."
        )
        sent_msg = await event.reply(intro)
        ai_sent_ids.append(sent_msg.id)
        return

    if chat_histories[chat_id] and should_ignore_message(chat_id, user_text):
        logger.info("Xabar e'tiborsiz qoldirildi (token tejash, chat_id=%s): %s", chat_id, user_text)
        return

    extra_note = ""
    if chat_id in was_manual_chat:
        was_manual_chat.discard(chat_id)
        extra_note = (
            "Zohirulloh bu odam bilan 5 daqiqa oldin o'zi yozishayotgan edi, lekin hozir javob bermadi. "
            "Avval foydalanuvchi tilida muloyim qilib 'Zohirullohning ishi chiqib qoldi shekilli, "
            "bo'shaganida albatta aloqaga chiqadi' deb ayt, keyin agar savoli bo'lsa qisqa javob ber."
        )

    logger.info("Yangi shaxsiy xabar (chat_id=%s): %s", chat_id, user_text)

    try:
        reply_text = await generate_ai_reply(
            chat_id, user_text, extra_note=extra_note
        )
        if not reply_text:
            logger.info("AI jim turishni tanladi (shaxsiy xabar, chat_id=%s)", chat_id)
            return

        # Tabiiy chiqishi uchun 'typing' statusini ko'rsatib, 1.5 soniya kutish
        async with tg_client.action(chat_id, "typing"):
            await asyncio.sleep(1.5)

        sent_msg = await event.reply(reply_text)
        ai_sent_ids.append(sent_msg.id)
        logger.info("Javob yuborildi (chat_id=%s)", chat_id)
    except Exception as exc:
        logger.exception("Xabarga javob berishda xatolik (chat_id=%s): %s", chat_id, exc)


async def main() -> None:
    logger.info("Bot ishga tushmoqda...")
    if BOT_TOKEN:
        await tg_client.start(bot_token=BOT_TOKEN)
    else:
        await tg_client.start()
    me = await tg_client.get_me()
    logger.info("Muvaffaqiyatli ulandi: %s (@%s)", me.first_name, me.username)
    await tg_client.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
