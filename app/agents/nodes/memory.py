from ..conversation import respond
from ..schemas import LayeredState

PROMPT = "仅根据当前会话中的用户消息回答回忆问题，未提供的信息请说明不知道。不要推测，不提供新建议。"


def build_memory(model):
    async def memory(state: LayeredState):
        return await respond(model, state, PROMPT)

    return memory
