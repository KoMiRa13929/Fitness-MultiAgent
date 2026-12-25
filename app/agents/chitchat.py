from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import StateGraph

from app.core.config import settings
from .schemas import FitnessAgentState

SYSTEM_MESSAGE = """
你是“动起来”的 AI 训练搭子，负责处理与运动训练无关的普通聊天。
1. 友好自然地回复，最多两句话。
2. 不假装有个人经历、情感、实时信息或外部能力。
3. 不回答医疗诊断、治疗等高风险专业建议。
4. 自然地引导用户回到训练目标、运动习惯或训练安排。
5. 超出能力范围时如实说明。
""".strip()


class ChitchatState(FitnessAgentState):
    chitchat_count: int


MAX_COUNT = 2


class ChitChatWorkflow:
    def __init__(self):
        self.model = init_chat_model(
            settings.llm.chat_model,
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
        )

    def chitchat(self, state: ChitchatState):
        count = state.get("chitchat_count", 0)
        if state.get("previous_workflow") != "chitchat":
            count = 0
        if count >= MAX_COUNT:
            return {"messages": [AIMessage("我主要帮你安排一般健身训练。告诉我目标、器材和可用时间，我们从适合你的计划开始。")]}
        response = self.model.invoke([SystemMessage(SYSTEM_MESSAGE)] + state["messages"])
        return {"messages": [response], "chitchat_count": count + 1}

    def build_chitchat_graph(self):
        builder = StateGraph(ChitchatState)
        builder.add_node("chitchat", self.chitchat)
        builder.set_entry_point("chitchat")
        builder.set_finish_point("chitchat")
        return builder.compile(checkpointer=True)


def init_chitchat_agent():
    return ChitChatWorkflow().build_chitchat_graph()


def build_conversation_agent():
    from app.core.logging import get_logger
    from .intent_router import match_social_intent, response_by_social_intent

    model = init_chat_model(settings.llm.executor_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})

    async def converse(state):
        social = match_social_intent(state["messages"][-1].text)
        if social:
            return {"answer": response_by_social_intent(social)}
        system = SYSTEM_MESSAGE
        if state["active_workflow"] == "memory":
            system = "仅根据当前会话中的用户消息回答回忆问题，未提供的信息请说明不知道。不要推测，不提供新建议。"
        try:
            reply = await model.ainvoke([SystemMessage(system), *state["messages"][-12:]])
            return {"answer": reply.text}
        except Exception as exc:
            get_logger(__name__).warning("Conversation failed", error_type=type(exc).__name__)
            return {"answer": "暂时无法回应，请稍后重试。"}

    return converse
