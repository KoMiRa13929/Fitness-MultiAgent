"""生成并校验 MCP 请求，调用工具并记录观察结果。"""
import json
import os

import jsonschema
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.core.config import settings
from app.core.logging import get_logger
from ..schemas import AgentState, ToolRequest
from ..structured_output import InvalidOutput, generate_validated, model_input

logger = get_logger(__name__)


def validate_tool(request, schemas):
    if request.name not in schemas:
        raise InvalidOutput("name 必须选自 tools 中列出的工具名。")
    schema = schemas[request.name]
    try:
        jsonschema.validate(request.arguments, schema)
    except jsonschema.ValidationError as exc:
        if exc.validator == "required":
            missing = [k for k in schema.get("required", []) if k not in request.arguments]
            if missing:
                raise InvalidOutput("arguments 缺少必填字段 " + "、".join(missing)) from exc
        path = ".".join(str(key) for key in exc.path if key in schema.get("properties", {}))
        field = f"arguments.{path}" if path else "arguments"
        raise InvalidOutput(f"{field} 未满足 {exc.validator} 约束，请按 input_schema 补全并修正参数。") from exc


async def init_executor():
    default = {"rag": {"url": "http://127.0.0.1:8002/mcp", "transport": "streamable_http"}}
    servers = json.loads(os.getenv("MCP_SERVERS_JSON", json.dumps(default)))
    client = MultiServerMCPClient(servers)
    discovered = await client.get_tools()
    allowed = {n.strip() for n in os.getenv("MCP_ALLOWED_TOOLS", "search_knowledge").split(",")}
    selected = [t for t in discovered if t.name in allowed]
    tools = {t.name: t for t in selected}
    if not tools or len(tools) != len(selected):
        raise RuntimeError("No allowed MCP tools or duplicate tool names")
    schemas = {}
    specs = []
    for tool in selected:
        if tool.name != "search_knowledge":
            continue
        schema = tool.args_schema if isinstance(tool.args_schema, dict) else tool.get_input_schema().model_json_schema()
        schema = {**schema, "additionalProperties": False}
        schemas[tool.name] = schema
        specs.append({"name": tool.name, "description": tool.description, "input_schema": schema})
    if "search_knowledge" not in tools:
        raise RuntimeError("The fitness executor requires search_knowledge")
    executor = init_chat_model(model=settings.llm.executor_model, api_key=settings.llm.api_key,
                              extra_body={"thinking": {"type": "disabled"}})
    executor = executor.with_structured_output(ToolRequest, method="json_mode")

    async def execute(state: AgentState):
        prompt = ('按工具定义只输出 JSON 对象，格式为 {"name":"search_knowledge",'
                  '"arguments":{"query":"中文检索词","hypothetical":"中文假设答案"}}。'
                  "Use Chinese query and hypothetical fields in arguments. For HyDE generate a short hypothetical answer, not evidence.")
        payload = model_input(state, task=state["decision"]["text"], tools=specs)
        try:
            request = await generate_validated(
                executor, ToolRequest, prompt, payload, lambda req: validate_tool(req, schemas)
            )
        except Exception as exc:
            logger.warning("Executor failed", error_type=type(exc).__name__)
            return {"observations": state["observations"] + ["工具请求生成或校验失败，本次未执行检索。"],
                    "tools_blocked": True}

        try:
            result = await tools[request.name].ainvoke(request.arguments)
            if isinstance(result, list):
                result = "\n".join(block.get("text", "") for block in result if isinstance(block, dict))
            observation = str(result)[:12000]
        except Exception as exc:
            logger.warning("Tool execution failed", error_type=type(exc).__name__)
            return {"observations": state["observations"] + ["工具执行失败，本次未获得检索证据。"],
                    "steps": state["steps"] + 1, "tools_blocked": True}
        return {"observations": state["observations"] + [observation], "steps": state["steps"] + 1}

    return execute
