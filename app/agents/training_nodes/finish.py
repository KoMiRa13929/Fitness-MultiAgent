from langchain_core.messages import AIMessage

from ..schemas import AgentState


def finish(state: AgentState):
    decision = state["decision"]
    answer = decision["text"] if decision["action"] == "answer" else ""
    return {"messages": [AIMessage(content=answer or "抱歉，暂时无法获得足够的信息，请稍后重试。")]}
