from langchain_core.messages import AIMessage, BaseMessage
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Command

from .chitchat import init_chitchat_agent
from .fitness_coach import init_fitness_coach
from .intent_router import router
from .schemas import FitnessAgentState, Intent


def route_node(state: FitnessAgentState) -> Command[Intent]:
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


def safety_node(state: FitnessAgentState):
    return {
        "messages": [
            AIMessage(
                "我不能诊断或治疗伤病。如果训练时出现胸痛、眩晕、呼吸困难或明显疼痛，请立即停止运动并寻求医疗帮助。"
                "有慢性病、孕期、术后或既往伤病时，开始训练前请咨询医生或合格专业人士。"
            )
        ]
    }


def human_handoff_node(state: FitnessAgentState):
    return {
        "messages": [
            AIMessage("目前没有人工教练在线接入。你可以告诉我训练目标、器材和可用时间，我会先提供一般训练建议。")
        ]
    }


def fallback_node(state: FitnessAgentState):
    return {
        "messages": [
            AIMessage("我可以帮你安排训练计划、选择适合现有器材的动作，或调整训练频率。你现在最想解决什么？")
        ]
    }


async def init_fitness_agent(checkpointer):
    from app.core.config import settings
    if settings.app.agent_mode == "layered":
        return await build_layered_graph(checkpointer)
    if settings.app.agent_mode == "plan_execute":
        from app.agents.plan_execute import init_plan_execute
        return await init_plan_execute(checkpointer)
    builder = StateGraph(FitnessAgentState)
    builder.add_node("route", route_node)
    builder.add_node("workout_plan", await init_fitness_coach())
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("safety", safety_node)
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "route")
    for node in ("workout_plan", "chitchat", "safety", "human_handoff", "fallback"):
        builder.add_edge(node, END)

    return builder.compile(checkpointer=checkpointer)


async def build_layered_graph(checkpointer):
    """The parent graph owns memory and publishes one final reply for every route."""
    from .chitchat import build_conversation_agent
    from .intent_router import LayeredRouter
    from .knowledge import build_knowledge_agent
    from .plan_execute import init_executor, init_plan_execute
    from .schemas import LayeredState

    classifier = LayeredRouter()
    execute = await init_executor()

    async def classify(state):
        intent = await classifier.classify(state)
        return {"previous_workflow": state.get("active_workflow"), "active_workflow": intent,
                "steps": 0, "observations": [], "tools_blocked": False, "answer": ""}

    async def training_agent(workflow):
        child = await init_plan_execute(False, execute=execute, workflow=workflow)

        async def run(state):
            result = await child.ainvoke({"messages": state["messages"]})
            return {"answer": result["messages"][-1].text, "steps": result["steps"],
                    "observations": result["observations"], "tools_blocked": result["tools_blocked"]}

        return run

    def fixed(handler):
        def respond(state):
            return {"answer": handler(state)["messages"][0].text}
        return respond

    def finish(state):
        return {"messages": [AIMessage(content=state["answer"] or "暂时无法回应，请稍后重试。")]}

    conversation = build_conversation_agent()
    agents = {
        "knowledge": build_knowledge_agent(execute),
        "workout_plan": await training_agent("workout_plan"),
        "adjustment": await training_agent("adjustment"),
        "chitchat": conversation,
        "memory": conversation,
        "safety": fixed(safety_node),
        "human_handoff": fixed(human_handoff_node),
        "fallback": fixed(fallback_node),
    }
    graph = StateGraph(LayeredState)
    graph.add_node("route", classify)
    graph.add_node("finish", finish)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda state: state["active_workflow"], list(agents))
    for name, agent in agents.items():
        graph.add_node(name, agent)
        graph.add_edge(name, "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
