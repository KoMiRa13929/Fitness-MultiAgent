from ..schemas import LayeredState


def fallback(state: LayeredState):
    return {"answer": "我可以帮你安排训练计划、选择适合现有器材的动作，或调整训练频率。你现在最想解决什么？"}
