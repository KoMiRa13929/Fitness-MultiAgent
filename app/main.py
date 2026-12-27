from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging, get_logger
from app.agents.orchestrator import init_fitness_agent
import uvicorn
import asyncio
from sqlalchemy import text
from app.infra.database import engine
from app.modules.auth.models import User
from app.modules.chat_thread.models import ChatThread
from app.modules.knowledge.models import FitnessDocument, FitnessDocumentChunk

# 初始化日志系统
configure_logging(settings.logging.level)

logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"【{settings.app.name}】应用启动中...")
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import init_checkpointer, close_checkpointer

    try:
        # 1.初始化数据库连接池
        await check_database()
        # 2.为当前无迁移框架的项目确保账号表存在
        async with engine.begin() as connection:
            await connection.run_sync(User.__table__.create, checkfirst=True)
            await connection.run_sync(ChatThread.__table__.create, checkfirst=True)
            await connection.run_sync(FitnessDocument.__table__.create, checkfirst=True)
            await connection.run_sync(FitnessDocumentChunk.__table__.create, checkfirst=True)
            await connection.execute(text("""
                DO $$ BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'fk_chat_threads_user_id_users'
                    ) THEN
                        ALTER TABLE chat_threads
                        ADD CONSTRAINT fk_chat_threads_user_id_users
                        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE;
                    END IF;
                END $$;
            """))
            await connection.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_chat_threads_user_id ON chat_threads (user_id)"
            ))
        # 3.初始化Checkpointer
        checkpointer = await init_checkpointer()
        # 4.初始化Agent,并将其保存在FastAPI的全局State中，一切进入FastAPI的请求都共享这个State
        app.state.agent = await init_fitness_agent(checkpointer)
        yield
    finally:
        logger.info("应用关闭中... ")
        # 4.关闭数据库连接池
        await close_database()
        # 5.关闭Checkpointer连接池
        await close_checkpointer()


app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan
)

# CORS配置，解决跨域问题，让浏览器把后端已经处理好的响应，放行给前端 JS 读取。
# 如果没有这个配置的话 前端fetch给浏览器的，后端还是能处理，但是后端的处理结果无法渲染到前端
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health/live", summary="存活检查")
async def health_check() -> dict[str, str]:
    logger.info("执行健康检查")
    return {"status": "ok"}

@app.get("/health/ready", summary="就绪检查")
async def readiness():
    try:
        # 检查数据库是否正常，限制超时时间
        async with asyncio.timeout(3):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "ok"
        }

    except Exception:
        logger.exception("数据库健康检查失败")

        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "database": "error"
            }
        )

# 统一处理异常信息，发现是ChatThreadNotFound，返回对应的错误状态码和错误信息
@app.exception_handler(ApplicationError)
def handle_exception(request: Request, exc: ApplicationError):
    logger.error(f"处理异常, 请求路径: {request.url}, 异常信息: {exc}")
    return JSONResponse(
        status_code=exc.status_code,  # http状态码
        content={
            "code": exc.code,        # 错误码， error_code
            "message": exc.message     # 错误消息，error_message
        }
    )


from app.modules.auth.router import router as auth_router
from app.modules.chat_thread.router import router as chat_thread_router
from app.modules.chat.router import router as chat_router
app.include_router(chat_router)
app.include_router(chat_thread_router)
app.include_router(auth_router)


if __name__ == "__main__":
    import sys
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop= "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
