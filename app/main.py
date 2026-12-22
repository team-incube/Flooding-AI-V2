from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()  # obot_rag reads its keys from the environment, so load .env before importing it

from app.api.chat_API import router as chat_router  # noqa: E402
from obot_rag.router import router as obot_router  # noqa: E402

app = FastAPI(title="Flooding AI")
app.include_router(obot_router)
app.include_router(chat_router)