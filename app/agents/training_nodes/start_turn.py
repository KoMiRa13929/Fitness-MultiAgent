from ..schemas import AgentState


def start_turn(state: AgentState):
    return {"observations": [], "steps": 0, "tools_blocked": False, "decision": {}}
