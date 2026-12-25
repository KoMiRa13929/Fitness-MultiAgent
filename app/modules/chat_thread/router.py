from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.modules.auth.models import User
from app.modules.auth.security import get_current_user
from .schemas import ChatHistoryResponse, ChatThreadCreate, ChatThreadResponse
from .service import ChatThreadService

router = APIRouter(prefix="/api/v1/chat-threads", tags=["会话管理"])


def get_service(request: Request, session: AsyncSession = Depends(get_session)):
    return ChatThreadService(session, request.app.state.agent)


@router.post("", response_model=ChatThreadResponse)
async def create_chat_thread(
    request: ChatThreadCreate,
    user: User = Depends(get_current_user),
    service: ChatThreadService = Depends(get_service),
):
    return await service.add(user.id, request.title)


@router.get("", response_model=list[ChatThreadResponse])
async def list_by_user(
    user: User = Depends(get_current_user),
    service: ChatThreadService = Depends(get_service),
):
    return await service.list_by_user(user.id)


@router.delete("/{thread_id}", status_code=204)
async def remove(
    thread_id: str,
    user: User = Depends(get_current_user),
    service: ChatThreadService = Depends(get_service),
):
    await service.remove(user.id, thread_id)


@router.patch("/{thread_id}", response_model=ChatThreadResponse)
async def rename(
    thread_id: str,
    request: ChatThreadCreate,
    user: User = Depends(get_current_user),
    service: ChatThreadService = Depends(get_service),
):
    return await service.rename(user.id, thread_id, request.title)


@router.get("/{thread_id}/messages", response_model=ChatHistoryResponse)
async def get_chat_history(
    thread_id: str,
    user: User = Depends(get_current_user),
    service: ChatThreadService = Depends(get_service),
):
    return await service.get_chat_history(user.id, thread_id)
