from typing import Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

# 路由意图常量
Intent = Literal[
    "chitchat",
    "workout_plan",
    "safety",
    "human_handoff",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


class FitnessAgentState(MessagesState):
    """健身咨询主图状态"""

    previous_workflow: Intent
    active_workflow: Intent

# The legacy graph has a narrower set of destinations.
LayeredIntent = Literal[
    "knowledge", "workout_plan", "adjustment", "memory",
    "chitchat", "safety", "human_handoff", "fallback",
]


class RoutingDecision(BaseModel):
    intent: LayeredIntent


class LayeredState(MessagesState):
    active_workflow: LayeredIntent
    previous_workflow: LayeredIntent | None
    answer: str
    observations: list[str]
    steps: int
    tools_blocked: bool
