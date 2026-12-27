"""Routing, tool constraints and shared thread memory, without external calls."""
import json
import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agents import conversation, orchestrator
from app.agents.nodes import knowledge, route
from app.agents.training_nodes import execute, plan
from app.core.config import settings


class FakeModel:
    def __init__(self, responses):
        self.ainvoke = AsyncMock(side_effect=responses)

    def with_structured_output(self, schema, **kwargs):
        return self


class LayeredTests(unittest.IsolatedAsyncioTestCase):
    async def make_graph(self, routes=(), knowledge_answers=(), plans=(), adjustments=(),
                         chat=(), tool_output=None):
        self.router = FakeModel([{"intent": value} for value in routes])
        self.writer = FakeModel(knowledge_answers)
        self.planner = FakeModel(plans)
        self.adjuster = FakeModel(adjustments)
        self.chat = FakeModel(chat)
        if tool_output is None:
            tool_output = {"steps": 1, "observations": [json.dumps([
                {"source": "测试指南", "page": 8, "content": "示例材料"}
            ])]}
        self.execute = AsyncMock(return_value=tool_output)
        with (
            patch.object(settings.app, "agent_mode", "layered"),
            patch.object(route, "init_chat_model", return_value=self.router),
            patch.object(knowledge, "init_chat_model", return_value=self.writer),
            patch.object(conversation, "init_chat_model", return_value=self.chat),
            patch.object(execute, "init_executor", AsyncMock(return_value=self.execute)),
            patch.object(plan, "init_chat_model", side_effect=[self.planner, self.adjuster]),
        ):
            self.graph = await orchestrator.init_fitness_agent(MemorySaver())

    async def turn(self, question, thread="one"):
        return await self.graph.ainvoke(
            {"messages": [HumanMessage(question)]}, {"configurable": {"thread_id": thread}}
        )

    async def test_branch_topology_and_fallback_stream(self):
        await self.make_graph(["fallback"])
        graph = self.graph.get_graph()
        branches = {"knowledge", "workout_plan", "adjustment", "chitchat", "memory",
                    "safety", "human_handoff", "fallback"}
        self.assertEqual({e.target for e in graph.edges if e.source == "route"}, branches)
        self.assertEqual({e.source for e in graph.edges if e.target == "finish"}, branches)
        updates = [update async for update in self.graph.astream(
            {"messages": [HumanMessage("帮我订机票")]},
            {"configurable": {"thread_id": "fallback-test"}}, stream_mode="updates",
        )]
        self.assertEqual([list(update) for update in updates], [["route"], ["fallback"], ["finish"]])
        self.assertEqual(len(updates[-1]["finish"]["messages"]), 1)
        self.execute.assert_not_awaited()

    async def test_memory_and_chitchat_use_distinct_prompts(self):
        await self.make_graph(["chitchat", "memory"], chat=[AIMessage("我是训练搭子"), AIMessage("蓝鲸")])
        await self.turn("我叫蓝鲸，你是谁？")
        await self.turn("我叫什么？")
        first, second = self.chat.ainvoke.await_args_list
        self.assertIn("普通聊天", first.args[0][0].content)
        self.assertIn("回忆问题", second.args[0][0].content)
        self.assertIn("蓝鲸", second.args[0][1].content)

    async def test_citations_and_memory_reset(self):
        await self.make_graph(["knowledge", "memory"], [
            {"answer": "不可靠的引用", "references": [99]},
            {"answer": "已找到", "references": [1, 1]},
        ], chat=[AIMessage("蓝鲸")])
        first = await self.turn("我叫蓝鲸。怎么跑步？")
        self.assertEqual(first["answer"].count("《测试指南》第 8 页"), 1)
        self.assertEqual(self.writer.ainvoke.await_count, 2)
        second = await self.turn("我叫什么？")
        self.assertEqual(second["previous_workflow"], "knowledge")
        self.assertEqual(second["answer"], "蓝鲸")
        self.assertEqual(second["steps"], 0)
        self.assertEqual(second["observations"], [])
        self.assertEqual(len(second["messages"]), 4)
        self.execute.assert_awaited_once()
        self.planner.ainvoke.assert_not_awaited()

    async def test_training_then_adjustment(self):
        await self.make_graph(["workout_plan", "adjustment"], plans=[
            {"action": "answer", "text": "跳过检索"},
            {"action": "tool", "text": "查询动作"},
            {"action": "answer", "text": "每周三次"},
        ], adjustments=[{"action": "answer", "text": "改成两次"}])
        first = await self.turn("每周三天帮我排个训练计划")
        self.assertEqual(first["answer"], "每周三次")
        self.assertEqual(first["steps"], 1)
        second = await self.turn("改为两天")
        self.assertEqual(second["answer"], "改成两次")
        self.assertEqual([m.text for m in second["messages"]],
                         ["每周三天帮我排个训练计划", "每周三次", "改为两天", "改成两次"])
        self.assertIn("每周三次", self.adjuster.ainvoke.await_args.args[0][-1].text)
        self.assertEqual(second["steps"], 0)
        self.execute.assert_awaited_once()

    async def test_static_routes_and_thread_isolation(self):
        await self.make_graph()
        for message, expected in [("你好", "chitchat"), ("跑步时出现胸痛，帮我加量", "safety"),
                                  ("转人工", "human_handoff")]:
            result = await self.turn(message, thread=expected)
            self.assertEqual(result["active_workflow"], expected)
            self.assertEqual(len(result["messages"]), 2)
            self.assertIsNone(result["previous_workflow"])
        self.router.ainvoke.assert_not_awaited()
        self.execute.assert_not_awaited()

    async def test_no_unverified_answer_when_tool_fails(self):
        await self.make_graph(["knowledge"], tool_output={
            "observations": ["failed"], "steps": 1, "tools_blocked": True})
        result = await self.turn("怎样练肩？")
        self.assertIn("不可用", result["answer"])
        self.writer.ainvoke.assert_not_awaited()

    async def test_empty_retrieval(self):
        await self.make_graph(["knowledge"], tool_output={"observations": ["[]"], "steps": 1})
        result = await self.turn("怎么做这个动作？")
        self.assertIn("没有提供足够依据", result["answer"])
        self.writer.ainvoke.assert_not_awaited()
