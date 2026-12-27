import os
import unittest
from unittest.mock import patch

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agents.orchestrator import init_plan_execute
from app.agents.schemas import Decision, ToolRequest
from app.agents.training_nodes import execute, plan
from app.rag.chunking import child_chunks


class StubModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.inputs = []
    def with_structured_output(self, schema, *, method=None):
        return self
    async def ainvoke(self, messages):
        self.inputs.append(messages)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value
class StubTool:
    name = "search_knowledge"
    description = "Search knowledge"
    args_schema = {"type": "object", "properties": {"query": {"type": "string"},
                   "hypothetical": {"type": "string"}}, "required": ["query", "hypothetical"]}
    def __init__(self):
        self.calls = 0
    async def ainvoke(self, arguments):
        self.calls += 1
        return '[{"source":"manual","page":1,"content":"evidence"}]'
class StubClient:
    def __init__(self, tool):
        self.tool = tool
    async def get_tools(self):
        return [self.tool]
class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def run_turn(self, planner, executor, tool):
        with (
            patch.dict(os.environ, {"MCP_ALLOWED_TOOLS": "search_knowledge", "MCP_SERVERS_JSON": "{}"}),
            patch.object(execute, "MultiServerMCPClient", return_value=StubClient(tool)),
            patch.object(plan, "init_chat_model", return_value=planner),
            patch.object(execute, "init_chat_model", return_value=executor),
        ):
            graph = await init_plan_execute(MemorySaver())
            return await graph.ainvoke({"messages": [HumanMessage(content="跑步")]},
                                       {"configurable": {"thread_id": "retry-test"}})

    async def test_planner_repairs_invalid_output(self):
        planner = StubModel([OutputParserException("malformed"), {"action": "answer", "text": " "},
                             Decision(action="answer", text="ok")])
        state = await self.run_turn(planner, StubModel([]), StubTool())
        self.assertEqual(state["messages"][-1].text, "ok")
        self.assertEqual(len(state["messages"]), 2)
        self.assertIn("上次生成未通过校验", planner.inputs[1][0].content)
        self.assertIn("text (string_too_short)", planner.inputs[2][0].content)

    async def test_executor_corrects_before_invoking_once(self):
        planner = StubModel([Decision(action="tool", text="search"),
                             Decision(action="answer", text="ok")])
        executor = StubModel([ToolRequest(name="unknown", arguments={}),
                              ToolRequest(name="search_knowledge", arguments={"query": "q"}),
                              ToolRequest(name="search_knowledge", arguments={"query": "q", "hypothetical": "h"})])
        tool = StubTool()
        state = await self.run_turn(planner, executor, tool)
        self.assertIn("工具名", executor.inputs[1][0].content)
        self.assertIn("缺少必填字段 hypothetical", executor.inputs[2][0].content)
        self.assertEqual((state["steps"], tool.calls), (1, 1))

    async def test_invalid_tool_request_exhausts_budget(self):
        planner = StubModel([Decision(action="tool", text="search"),
                             Decision(action="answer", text="无法获取证据")])
        executor = StubModel([ToolRequest(name="search_knowledge", arguments={"query": 1, "hypothetical": "h"})] * 4)
        tool = StubTool()
        state = await self.run_turn(planner, executor, tool)
        self.assertEqual(len(executor.inputs), 3)
        self.assertEqual((state["steps"], tool.calls), (0, 0))
        self.assertTrue(state["tools_blocked"])

    async def test_planner_stops_after_three_attempts(self):
        planner = StubModel([OutputParserException("malformed")] * 4)
        state = await self.run_turn(planner, StubModel([]), StubTool())
        self.assertEqual(len(planner.inputs), 3)
        self.assertIn("暂时无法完成规划", state["messages"][-1].text)

    async def test_planner_cannot_call_a_fourth_tool(self):
        planner = StubModel([Decision(action="tool", text="search")] * 4 + [
            Decision(action="answer", text="done")
        ])
        executor = StubModel([ToolRequest(
            name="search_knowledge", arguments={"query": "q", "hypothetical": "h"}
        )] * 4)
        tool = StubTool()
        state = await self.run_turn(planner, executor, tool)
        self.assertEqual((state["steps"], tool.calls), (3, 3))
        self.assertIn("本轮不能再使用工具", planner.inputs[-1][0].content)
        self.assertEqual(state["messages"][-1].text, "done")

    async def test_two_turns(self):
        tool = StubTool()
        planner = StubModel([Decision(action="tool", text="search"),
                             Decision(action="answer", text="first answer"),
                             Decision(action="answer", text="second answer")])
        executor = StubModel([ToolRequest(name="search_knowledge",
                             arguments={"query": "q", "hypothetical": "h"})])
        with patch.dict(os.environ, {"MCP_ALLOWED_TOOLS": "search_knowledge", "MCP_SERVERS_JSON": "{}"}):
            with patch.object(execute, "MultiServerMCPClient", return_value=StubClient(tool)):
                with (
                    patch.object(plan, "init_chat_model", return_value=planner),
                    patch.object(execute, "init_chat_model", return_value=executor),
                ):
                    graph = await init_plan_execute(MemorySaver())
                    config = {"configurable": {"thread_id": "test"}}
                    first = await graph.ainvoke({"messages": [HumanMessage(content="q")]}, config)
                    second = await graph.ainvoke({"messages": [HumanMessage(content="q2")]}, config)
        self.assertEqual(tool.calls, 1)
        self.assertEqual(first["messages"][-1].content, "first answer")
        self.assertEqual(second["messages"][-1].content, "second answer")
        self.assertEqual(len(second["messages"]), 4)
        self.assertEqual(second["observations"], [])
    def test_chunks(self):
        self.assertEqual(child_chunks("abcdefghij", 4, 1), ["abcd", "defg", "ghij"])
