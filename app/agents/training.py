"""训练子图只传回结果，避免把历史消息重复写入主图。"""
from .schemas import AgentState


def training_update(result: AgentState):
    return {
        "answer": result["messages"][-1].text,
        "steps": result["steps"],
        "observations": result["observations"],
        "tools_blocked": result["tools_blocked"],
    }
