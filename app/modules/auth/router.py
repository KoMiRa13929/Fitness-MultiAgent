from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.infra.database import get_session
from .models import User
from .schemas import AuthResponse, AuthUser, Credentials
from .security import COOKIE_NAME, create_access_token, get_current_user, hash_password, verify_password

router = APIRouter(prefix="/api/v1/auth", tags=["账号认证"])


def set_session_cookie(response: Response, user_id: int) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=create_access_token(user_id),
        max_age=86400 * settings.auth.token_expire_days,
        httponly=True,
        secure=settings.auth.cookie_secure,
        samesite="lax",
        path="/",
    )


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(credentials: Credentials, response: Response, session: AsyncSession = Depends(get_session)):
    username = credentials.username.strip().casefold()
    exists = await session.scalar(select(User.id).where(func.lower(User.username) == username))
    if exists is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="用户名已被使用")
    user = User(username=username, password_hash=hash_password(credentials.password))
    session.add(user)
    try:
        await session.commit()
        await session.refresh(user)
    except IntegrityError:
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="用户名已被使用")
    set_session_cookie(response, user.id)
    return AuthResponse(user=AuthUser(id=user.id, username=user.username, display_name=user.username))


@router.post("/login", response_model=AuthResponse)
async def login(credentials: Credentials, response: Response, session: AsyncSession = Depends(get_session)):
    username = credentials.username.strip().casefold()
    user = await session.scalar(select(User).where(func.lower(User.username) == username))
    if user is None or not verify_password(credentials.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")
    set_session_cookie(response, user.id)
    return AuthResponse(user=AuthUser(id=user.id, username=user.username, display_name=user.username))


@router.get("/me", response_model=AuthResponse)
async def me(user: User = Depends(get_current_user)):
    return AuthResponse(user=AuthUser(id=user.id, username=user.username, display_name=user.username))


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(response: Response):
    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        secure=settings.auth.cookie_secure,
        samesite="lax",
    )
