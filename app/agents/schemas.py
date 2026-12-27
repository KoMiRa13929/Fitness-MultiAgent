from typing import Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, ConfigDict, Field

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
    """旧版主图状态。"""

    previous_workflow: Intent
    active_workflow: Intent


# 分层主图的八个业务分支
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


class Decision(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    action: Literal["tool", "answer"]
    text: str = Field(min_length=1, description="Next tool task or final answer")


class ToolRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str
    arguments: dict[str, Any]


class AgentState(MessagesState):
    """训练子图状态，只有 messages 会跨轮累积。"""

    observations: list[str]
    steps: int
    tools_blocked: bool
    decision: dict[str, str]
