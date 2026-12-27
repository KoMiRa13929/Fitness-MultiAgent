from fastapi.sse import ServerSentEvent
from langchain.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.chat_thread.repository import ChatThreadRepository
from app.modules.chat_thread.exceptions import ChatThreadNotFound
from .schema import ChatRequest


class ChatService:

    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.agent = agent
        self.repository = ChatThreadRepository(session)

    async def chat_stream(self, user_id: int, request: ChatRequest):
        """实现Agent流式对话的函数"""

        # 1.校验，判断当前thread_id是否属于当前用户
        chat_thread = await self.repository.required_owner(user_id, request.thread_id)
        if not chat_thread:
            # 指定会话不属于当前用户
            raise ChatThreadNotFound()

        inputs = {"messages": [HumanMessage(request.message)]}
        config = {"configurable": {"thread_id": request.thread_id}}

        # 只发送主图的最终回复，跳过规划和工具调用的中间结果。
        async for update in self.agent.astream(inputs, config, stream_mode="updates"):
            for message in update.get("finish", {}).get("messages", []):
                yield ServerSentEvent(data=message.text, event="message")
        yield ServerSentEvent(data="END", event="done")
