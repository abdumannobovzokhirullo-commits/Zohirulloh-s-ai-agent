import os
from dotenv import load_dotenv
from telethon.sync import TelegramClient
from telethon.sessions import StringSession

load_dotenv()

api_id = int(os.getenv("API_ID", "0"))
api_hash = os.getenv("API_HASH", "")

if not api_id or not api_hash:
    raise ValueError("Avval .env faylida API_ID va API_HASH qiymatlarini kiriting.")

with TelegramClient(StringSession(), api_id, api_hash) as client:
    print("\nQuyidagi STRING_SESSION qiymatini .env fayliga (yoki server Environment Variables ga) qo'ying:\n")
    print(client.session.save())
    print("\nDIQQAT: Bu kodni hech kimga ko'rsatmang!")
