from ..schemas import LayeredState
from ..training import training_update

INSTRUCTIONS = (
    "\n你负责修改已有计划。保留未改变的限制和偏好，说明调整项。"
    "遇到需要新知识的调整先检索，找不到原计划时先询问。"
)


def build_adjustment(child):
    async def adjustment(state: LayeredState):
        result = await child.ainvoke({"messages": state["messages"]})
        return training_update(result)

    return adjustment
