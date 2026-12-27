from typing import Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, ConfigDict, Field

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
