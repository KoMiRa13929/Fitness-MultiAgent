"""仅供 AGENT_MODE=legacy 使用的旧版路由和闲聊逻辑。"""
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.constants import END
from langgraph.types import Command

from app.core.config import settings
from app.core.logging import get_logger
from .nodes.chitchat import SYSTEM_MESSAGE
from .nodes.route import match_social_intent, response_by_social_intent
from .schemas import FitnessAgentState, Intent, RouteResult

logger = get_logger(__name__)

SYSTEM_PROMPT = """
你是健身训练助手的意图识别节点，请判断用户消息应该交给哪个工作流。

intent只能从以下选项中选择：
- workout_plan：训练目标、动作选择、训练计划、器材和运动习惯咨询
- safety：伤病、疼痛、慢性病、孕期、术后或其他需要医疗专业人员评估的问题
- human_handoff：用户明确要求人工服务
- chitchat：与训练无关的普通聊天
- fallback：无法判断用户意图
""".strip()


class IntentRouter:
    def __init__(self):
        model = init_chat_model(
            settings.llm.chat_model,
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
        )
        self.route_model = model.with_structured_output(RouteResult).with_config({"tags": ["nostream"]})

    def route(self, query: str, context: str) -> RouteResult | str:
        intent = match_social_intent(query)
        if intent:
            return response_by_social_intent(intent)
        try:
            result: RouteResult = self.route_model.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"用户问题：{query}\n历史上下文：{context}"),
            ])
        except Exception:
            logger.exception("健身助手意图识别失败")
            result = RouteResult(intent="fallback", reason="意图识别出现异常")
        logger.info("意图识别完成", intent=result.intent, reason=result.reason)
        return result


def route_node(state: FitnessAgentState, router: IntentRouter) -> Command[Intent]:
    previous_workflow = state.get("active_workflow", "")
    messages = state["messages"]
    previous_ai_message = find_previous_ai_message(messages)
    context = f"上一轮工作流：{previous_workflow}\n上一轮回复：{previous_ai_message}"
    result = router.route(messages[-1].text, context)

    if isinstance(result, str):
        return Command(
            update={
                "active_workflow": "chitchat",
                "previous_workflow": previous_workflow,
                "messages": [AIMessage(content=result)],
            },
            goto=END,
        )

    return Command(
        update={
            "active_workflow": result.intent,
            "previous_workflow": previous_workflow,
        },
        goto=result.intent,
    )


def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    for message in reversed(messages[:-1]):
        if isinstance(message, AIMessage) and not message.tool_calls and message.text:
            return message.text
    return ""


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



def message_node(handler):
    def respond(state):
        return {"messages": [AIMessage(content=handler(state)["answer"])]}

    return respond
