"""统一编排 LangGraph 主图和训练子图。节点实现位于 nodes 和 training_nodes。"""
from langgraph.graph import END, START, StateGraph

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
from .schemas import AgentState, LayeredState
from .training_nodes import execute as execution
from .training_nodes.finish import finish as training_finish
from .training_nodes.plan import MAX_TOOLS, build_plan
from .training_nodes.start_turn import start_turn


async def init_fitness_agent(checkpointer):
    """每轮选择一个分支，只有主图保存会话记忆。"""
    classify = build_route()
    execute = await execution.init_executor()
    model = build_conversation_model()
    # 两个训练子图共享执行器，但各有独立的规划提示词和首步策略。
    workout = build_training_subgraph(
        execute, instructions=workout_plan.INSTRUCTIONS, require_first_tool=True,
    )
    adjust = build_training_subgraph(
        execute, instructions=adjustment.INSTRUCTIONS, require_first_tool=False,
    )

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


def build_training_subgraph(execute, *, instructions: str, require_first_tool: bool):
    """只处理当前轮，共享主图的执行器，历史消息由主图传入。"""
    planner = build_plan(instructions=instructions, require_first_tool=require_first_tool)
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
    return graph.compile(checkpointer=False)
