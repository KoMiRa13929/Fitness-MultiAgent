from langchain_core.messages import AIMessage

from ..schemas import LayeredState


def finish(state: LayeredState):
    """每轮只由主图写入一次最终消息，供 SSE 和 Checkpointer 使用。"""
    return {"messages": [AIMessage(content=state["answer"] or "暂时无法回应，请稍后重试。")]}
