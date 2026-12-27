"""闲聊与回忆节点共享一个模型，使用不同的系统提示词。"""
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage

from app.core.config import settings
from app.core.logging import get_logger
from .nodes.route import match_social_intent, response_by_social_intent
from .schemas import LayeredState


def build_conversation_model():
    return init_chat_model(settings.llm.executor_model, api_key=settings.llm.api_key,
                           extra_body={"thinking": {"type": "disabled"}})


async def respond(model, state: LayeredState, system: str):
    social = match_social_intent(state["messages"][-1].text)
    if social:
        return {"answer": response_by_social_intent(social)}
    try:
        reply = await model.ainvoke([SystemMessage(system), *state["messages"][-12:]])
        return {"answer": reply.text}
    except Exception as exc:
        get_logger(__name__).warning("Conversation failed", error_type=type(exc).__name__)
        return {"answer": "暂时无法回应，请稍后重试。"}
