"""统一编排 LangGraph 主图、训练子图和兼容模式。节点实现位于 nodes 和 training_nodes。"""
from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from .conversation import build_conversation_model
from .nodes import adjustment, workout_plan
from .nodes.chitchat import build_chitchat
from .nodes.fallback import fallback
from .nodes.finish import finish
from .nodes.human_handoff import human_handoff
from .nodes.knowledge import build_knowledge_agent
from .nodes.memory import build_memory
from .nodes.route import build_route
from .nodes.safety import safety
from .schemas import AgentState, FitnessAgentState, LayeredState
from .training_nodes import execute as execution
from .training_nodes.finish import finish as training_finish
from .training_nodes.plan import MAX_TOOLS, build_plan
from .training_nodes.start_turn import start_turn


async def init_fitness_agent(checkpointer):
    if settings.app.agent_mode == "layered":
        return await build_layered_graph(checkpointer)
    if settings.app.agent_mode == "plan_execute":
        return await init_plan_execute(checkpointer)
    return await build_legacy_graph(checkpointer)


async def build_layered_graph(checkpointer):
    """每轮选择一个分支，只有主图保存会话记忆。"""
    classify = build_route()
    execute = await execution.init_executor()
    model = build_conversation_model()
    # 两个训练子图共享执行器，但各有独立的规划提示词和首步策略。
    workout = await init_plan_execute(False, execute=execute, workflow="workout_plan")
    adjust = await init_plan_execute(False, execute=execute, workflow="adjustment")

    branches = {
        "knowledge": build_knowledge_agent(execute),
        "workout_plan": workout_plan.build_workout_plan(workout),
        "adjustment": adjustment.build_adjustment(adjust),
        "chitchat": build_chitchat(model),
        "memory": build_memory(model),
        "safety": safety,
        "human_handoff": human_handoff,
        "fallback": fallback,
    }
    graph = StateGraph(LayeredState)
    graph.add_node("route", classify)
    graph.add_node("finish", finish)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda state: state["active_workflow"], list(branches))
    for name, node in branches.items():
        graph.add_node(name, node)
        graph.add_edge(name, "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


def after_plan(state: AgentState):
    if state["decision"]["action"] == "tool" and state["steps"] < MAX_TOOLS:
        return "execute"
    return "finish"


async def init_plan_execute(checkpointer, *, execute=None, workflow=None):
    """训练子图也可在 plan_execute 模式下独立运行。"""
    instructions = {
        "workout_plan": workout_plan.INSTRUCTIONS,
        "adjustment": adjustment.INSTRUCTIONS,
    }.get(workflow, "")
    planner = build_plan(instructions=instructions, require_first_tool=workflow == "workout_plan")
    if execute is None:
        execute = await execution.init_executor()

    graph = StateGraph(AgentState)
    graph.add_node("start_turn", start_turn)
    graph.add_node("plan", planner)
    graph.add_node("execute", execute)
    graph.add_node("finish", training_finish)
    graph.add_edge(START, "start_turn")
    graph.add_edge("start_turn", "plan")
    graph.add_conditional_edges("plan", after_plan, ["execute", "finish"])
    graph.add_edge("execute", "plan")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


async def build_legacy_graph(checkpointer):
    from langgraph.types import Command
    from .schemas import Intent
    from . import legacy
    from .fitness_coach import init_fitness_coach

    router = legacy.IntentRouter()

    def classify(state: FitnessAgentState) -> Command[Intent]:
        return legacy.route_node(state, router)

    chat = StateGraph(legacy.ChitchatState)
    chat.add_node("chitchat", legacy.ChitChatWorkflow().chitchat)
    chat.add_edge(START, "chitchat")
    chat.add_edge("chitchat", END)

    graph = StateGraph(FitnessAgentState)
    graph.add_node("route", classify)
    graph.add_node("workout_plan", await init_fitness_coach())
    graph.add_node("chitchat", chat.compile(checkpointer=True))
    graph.add_node("safety", legacy.message_node(safety))
    graph.add_node("human_handoff", legacy.message_node(human_handoff))
    graph.add_node("fallback", legacy.message_node(fallback))
    graph.add_edge(START, "route")
    for name in ("workout_plan", "chitchat", "safety", "human_handoff", "fallback"):
        graph.add_edge(name, END)
    return graph.compile(checkpointer=checkpointer)
