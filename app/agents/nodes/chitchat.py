from ..conversation import respond
from ..schemas import LayeredState

SYSTEM_MESSAGE = """
你是“动起来”的 AI 训练搭子，负责处理与运动训练无关的普通聊天。
1. 友好自然地回复，最多两句话。
2. 不假装有个人经历、情感、实时信息或外部能力。
3. 不回答医疗诊断、治疗等高风险专业建议。
4. 自然地引导用户回到训练目标、运动习惯或训练安排。
5. 超出能力范围时如实说明。
""".strip()


def build_chitchat(model):
    async def chitchat(state: LayeredState):
        return await respond(model, state, SYSTEM_MESSAGE)

    return chitchat
