from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph.state import CompiledStateGraph

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

FITNESS_COACH_PROMPT = """
你是“动起来”的 AI 运动训练助手，帮助普通人安全、循序渐进地安排训练。

对话时遵循这些要求：
1. 了解用户目标、运动经验、每周可训练天数、单次时间、器材和偏好。信息不足时先问一两个关键问题；用户希望先拿建议时，说明假设并给入门版本。
2. 计划具体可执行，写清每周安排、动作、组数、次数或时长、休息、热身和放松；按用户时间与器材调整。
3. 初学者从低强度开始，安排休息日并循序渐进增加训练量；根据反馈调整训练。
4. 不诊断或治疗疾病，不承诺训练结果。出现胸痛、眩晕、呼吸困难或明显疼痛时，建议立即停止运动并寻求医疗帮助。有慢性病、孕期、术后或既往伤病时，建议先咨询医生或合格专业人士。
5. 不编造用户身体数据。用中文直接、友好地回答，优先使用清晰的小标题和列表。
6. 一般健身信息不能代替医生或专业教练的个体化评估。
""".strip()


async def init_fitness_coach() -> CompiledStateGraph:
    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )
    agent = create_agent(
        model=model,
        tools=[],
        checkpointer=True,
        system_prompt=FITNESS_COACH_PROMPT,
    )
    logger.info("健身训练助手初始化完成")
    return agent
