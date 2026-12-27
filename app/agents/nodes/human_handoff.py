from ..schemas import LayeredState


def human_handoff(state: LayeredState):
    return {"answer": "目前没有人工教练在线接入。你可以告诉我训练目标、器材和可用时间，我会先提供一般训练建议。"}
