from ..schemas import LayeredState


def safety(state: LayeredState):
    return {"answer": "我不能诊断或治疗伤病。如果训练时出现胸痛、眩晕、呼吸困难或明显疼痛，请立即停止运动并寻求医疗帮助。有慢性病、孕期、术后或既往伤病时，开始训练前请咨询医生或合格专业人士。"}
