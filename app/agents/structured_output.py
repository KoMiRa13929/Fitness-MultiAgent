"""路由、知识问答、规划和执行共用的输入构造与结构化输出校验。"""
import json

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.core.logging import get_logger

logger = get_logger(__name__)
MAX_ATTEMPTS = 3


class InvalidOutput(ValueError):
    """A correctable model error. Messages must not contain untrusted output."""


def model_input(state, **context):
    # Keep prior prose as data so it cannot serve as examples of the JSON protocol.
    recent = state["messages"][-12:]
    history = [{"role": m.type, "text": m.text} for m in recent[:-1]]
    return json.dumps({"history": history, "question": recent[-1].text, **context}, ensure_ascii=False)


def validation_hint(exc):
    if isinstance(exc, InvalidOutput):
        return str(exc)
    if isinstance(exc, OutputParserException):
        exc = exc.__cause__
    if isinstance(exc, ValidationError):
        fields = [f"{e['loc'][0]} ({e['type']})" for e in exc.errors(include_input=False)
                  if e["loc"] and e["loc"][0] in {"action", "text", "name", "arguments"}]
        if fields:
            return "请修正字段 " + "、".join(fields)
    return "须输出完整的单个 JSON 对象，字段名称与类型必须符合示例，不加解释或代码围栏。"


async def generate_validated(model, schema, instruction, payload, validate):
    """Retry only local validation failures, never a model transport or MCP call."""
    feedback = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = await model.ainvoke([
                SystemMessage(content=instruction + feedback),
                HumanMessage(content=payload),
            ])
            result = schema.model_validate(result)
            validate(result)
            return result
        except (OutputParserException, ValidationError, InvalidOutput) as exc:
            logger.warning("Invalid structured response", schema=schema.__name__,
                           attempt=attempt, error_type=type(exc).__name__)
            if attempt == MAX_ATTEMPTS:
                raise InvalidOutput("模型输出多次未通过校验") from exc
            feedback = "\n上次生成未通过校验。" + validation_hint(exc) + " 请按原任务重新生成。"
