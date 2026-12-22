from fastapi import APIRouter
from pydantic import BaseModel, Field

from obot_rag.router import ChatRequest, bot_chat

router = APIRouter(prefix="/ai", tags=["chat"])


class UserInput(BaseModel):
    user_input: str = Field(min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    response: str


@router.post("/chat")
def chat(request: UserInput) -> ChatResponse:
    result = bot_chat("peulreoding", ChatRequest(message=request.user_input))
    return ChatResponse(response=result["answer"])