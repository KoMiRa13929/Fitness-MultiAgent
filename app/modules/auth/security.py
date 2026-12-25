from datetime import datetime, timedelta, timezone

import jwt
from fastapi import HTTPException, Request, status
from pwdlib import PasswordHash

from app.core.config import settings
from app.infra.database import AsyncSessionFactory
from .models import User

COOKIE_NAME = "fitness_session"
password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    return password_hash.verify(password, hashed)


def create_access_token(user_id: int) -> str:
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=settings.auth.token_expire_days)
    return jwt.encode({"sub": str(user_id), "iat": now, "exp": expires}, settings.auth.jwt_secret, algorithm="HS256")


async def get_current_user(request: Request) -> User:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="请先登录")
    try:
        payload = jwt.decode(token, settings.auth.jwt_secret, algorithms=["HS256"])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="登录已失效，请重新登录")
    # Release the authentication read transaction before the chat service starts a write.
    async with AsyncSessionFactory() as session:
        user = await session.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="账号不存在，请重新登录")
    return user
