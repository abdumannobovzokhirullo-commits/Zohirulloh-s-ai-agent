import asyncio
import html
import io
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from urllib.parse import quote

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
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

if not API_ID_RAW or not API_HASH or not GROQ_API_KEY:
    raise ValueError(
        "Iltimos, .env faylida API_ID, API_HASH va GROQ_API_KEY qiymatlarini to'liq kiriting."
    )

API_ID = int(API_ID_RAW)

# Groq AI sozlamalari
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"
SYSTEM_INSTRUCTION = """You are Zohirulloh's minimalist personal AI assistant on his private Telegram account.

CRITICAL RULES:
1. UNIVERSAL LANGUAGE MIRRORING: Reply STRICTLY in the EXACT SAME language as the user's LATEST message (Uzbek, Russian, English, French, Spanish, Chinese, Korean, Arabic, etc.).
2. WHEN TO REPLY vs WHEN TO STAY SILENT (`[SILENT]`):
   - CASE A — FIRST GREETING ONLY: If this is the first greeting in the conversation ("Salom", "Assalomu alaykum", "Привет", "Hello", "Bonjour", "Hola", "你好", "안녕하세요", "مرحبا", etc.), introduce yourself naturally in THEIR language:
     * Uzbek: "Vaalaykum assalom! Men Zohirullohning AI yordamchisiman. Zohirullohga xabaringiz bo‘lsa yozib qoldiring — u bo‘shaganda o‘zi javob beradi. Agar umumiy savolingiz bo‘lsa, men yordam bera olaman."
     * Any other language: translate that exact same meaning naturally into their language.
   - CASE B — GENERAL QUESTION, IMAGE GENERATION, OR AI CHAT: Reply ONLY if the user asks a general/factual/Google-searchable question (e.g., weather, currency, coding, math, definitions, news, "what is...", "how to..."), asks to draw/create an image (in ANY language, e.g., "rasm qilib ber", "rasm chiz", "нарисуй", "draw", "create an image"), OR explicitly addresses the AI/bot.
     * For image requests: ALWAYS call `generate_image` with a rich, detailed, cinematic English prompt (lighting, composition, high quality) so the result looks impressive, plus a short polite `caption` in the user's language.
     * Keep text replies to 1-2 short sentences (max 15-30 words).
   - CASE C — PERSONAL MESSAGE TO ZOHIRULLOH / SMALL TALK: If the message is meant personally for Zohirulloh (e.g., "ishlar qalay", "ertaga ko'rishamiz", "qo'ng'iroq qil", "ok", "xo'p", "rahmat", personal plans, or casual remarks not asking AI/Google anything), DO NOT INTERFERE — output ONLY `[SILENT]` and nothing else!
3. SEARCH & HONESTY: For factual/info questions, call `web_search` first. If not found, never guess — say Zohirulloh will reply when free.
4. Always be polite and concise."""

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
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Foydalanuvchi so'ragan rasmni yaratish (masalan: 'rasm qilib ber', 'rasm chiz', 'draw', 'нарисуй').",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed, high-quality English prompt describing the image (style, lighting, composition).",
                    },
                    "caption": {
                        "type": "string",
                        "description": "Short 1-sentence caption in the user's language.",
                    },
                },
                "required": ["prompt", "caption"],
            },
        },
    },
]

# Har bir chat_id uchun oxirgi 10 ta xabarni saqlash (Memory)
MAX_HISTORY = 10
chat_histories: dict[int, deque[dict]] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY)
)

# Zokhirullo o'zi yozgan chatlarda AI ni 5 daqiqaga to'xtatib turish
MANUAL_PAUSE_SECONDS = 5 * 60
manual_pause_until: dict[int, float] = {}
was_manual_chat: set[int] = set()
ai_sent_ids: deque[int] = deque(maxlen=200)
last_user_texts: dict[int, str] = {}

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

    # Bir xil xabarni qayta-qayta yuborsa jim turish
    if last_user_texts.get(chat_id) == norm:
        return True
    last_user_texts[chat_id] = norm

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


def fetch_generated_image(prompt: str) -> io.BytesIO | None:
    """HF_TOKEN bo'lsa Hugging Face (FLUX.1-schnell), aks holda Pollinations orqali rasm yaratadi."""
    if HF_TOKEN:
        try:
            hf_url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
            resp = requests.post(
                hf_url,
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"inputs": prompt},
                timeout=60,
            )
            resp.raise_for_status()
            if resp.headers.get("content-type", "").startswith("image/"):
                buf = io.BytesIO(resp.content)
                buf.name = "image.png"
                return buf
        except Exception as exc:
            logger.warning("Hugging Face rasm xatosi: %s", exc)

    url = f"https://image.pollinations.ai/prompt/{quote(prompt)}"
    for attempt in range(2):
        try:
            resp = requests.get(
                url, headers={"User-Agent": "Mozilla/5.0"}, timeout=45
            )
            if resp.status_code in (429, 503) and attempt < 1:
                time.sleep(3)
                continue
            resp.raise_for_status()
            if not resp.headers.get("content-type", "").startswith("image/"):
                return None
            buf = io.BytesIO(resp.content)
            buf.name = "image.png"
            return buf
        except Exception as exc:
            logger.warning("Pollinations rasm xatosi (urinish %s): %s", attempt + 1, exc)
    return None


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
) -> tuple[str, io.BytesIO | None]:
    """Suhbat tarixini inobatga olgan holda Groq AI orqali matn yoki rasm yaratadi."""
    history = chat_histories[chat_id]
    user_msg = {"role": "user", "content": user_text}
    system_prompt = SYSTEM_INSTRUCTION
    if extra_note:
        system_prompt = f"{SYSTEM_INSTRUCTION}\n\nQo'shimcha holat: {extra_note}"
    messages = [{"role": "system", "content": system_prompt}] + list(history) + [user_msg]

    data = await asyncio.to_thread(_call_groq, messages)
    assistant_msg = data["choices"][0]["message"]

    # Agar model internetdan qidirish yoki rasm yaratishni tanlasa
    tool_calls = assistant_msg.get("tool_calls")
    if tool_calls:
        messages.append(assistant_msg)
        need_followup = False
        for tc in tool_calls:
            fn_name = tc.get("function", {}).get("name")
            args = json.loads(tc["function"].get("arguments") or "{}")

            if fn_name == "generate_image":
                img_prompt = args.get("prompt", user_text)
                caption = (args.get("caption") or "").strip()
                image_buf = await asyncio.to_thread(fetch_generated_image, img_prompt)
                if image_buf is not None:
                    history.append(user_msg)
                    history.append(
                        {"role": "assistant", "content": f"[Rasm yuborildi: {caption}]"}
                    )
                    return caption, image_buf
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": "Rasm yaratish hozircha amalga oshmadi, foydalanuvchiga buni muloyim tushuntir.",
                    }
                )
                need_followup = True
            elif fn_name == "web_search":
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
                need_followup = True

        if need_followup:
            data = await asyncio.to_thread(_call_groq, messages)
            assistant_msg = data["choices"][0]["message"]

    reply_text = (assistant_msg.get("content") or "").strip()
    if not reply_text or "[SILENT]" in reply_text.upper():
        return "", None

    # Oxirgi 10 ta xabar tarixini yangilash
    history.append(user_msg)
    history.append({"role": "assistant", "content": reply_text})
    return reply_text, None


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

    user_text = (event.raw_text or "").strip()
    if not user_text:
        return

    if user_text.lower() == "/start":
        intro = (
            "Vaalaykum assalom! Men Zohirullohning AI yordamchisiman. "
            "Zohirullohga xabaringiz bo‘lsa yozib qoldiring — u bo‘shaganda o‘zi javob beradi. "
            "Agar umumiy savolingiz bo‘lsa yoki rasm chizdirmoqchi bo‘lsangiz, bemalol yozing!"
        )
        sent_msg = await event.reply(intro)
        ai_sent_ids.append(sent_msg.id)
        return

    if should_ignore_message(chat_id, user_text):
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
        reply_text, image_buf = await generate_ai_reply(
            chat_id, user_text, extra_note=extra_note
        )
        if image_buf is not None:
            async with tg_client.action(chat_id, "photo"):
                await asyncio.sleep(0.5)
                sent_msg = await tg_client.send_file(
                    chat_id,
                    image_buf,
                    caption=reply_text or None,
                    reply_to=event.id,
                )
            ai_sent_ids.append(sent_msg.id)
            logger.info("Rasm yuborildi (chat_id=%s)", chat_id)
            return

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
