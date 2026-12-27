from ..schemas import LayeredState
from ..training import training_update

INSTRUCTIONS = (
    "\n你负责制定个人训练计划。第一步必须选择 tool，按个人条件提出检索任务。"
    "资料或个人信息不足时先询问关键条件，不虚构个人情况。"
)


def build_workout_plan(child):
    async def workout_plan(state: LayeredState):
        result = await child.ainvoke({"messages": state["messages"]})
        return training_update(result)

    return workout_plan
