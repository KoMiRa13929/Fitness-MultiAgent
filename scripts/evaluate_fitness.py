"""Run from agent-service. Uses a temporary account and billable model calls."""
import argparse
import asyncio
import json
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import psycopg
from langgraph.checkpoint.postgres import PostgresSaver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.config import settings
from app.rag.inference import RERANK_MODEL

DIR = ROOT / "data/evaluation"
CASES = DIR / "fitness30.json"
BASE = "http://127.0.0.1:5173/api/v1/"


def resolve_gold(db, cases):
    rows = db.execute("""SELECT c.id, d.file_name, c.page_number, c.content
        FROM fitness_documents d JOIN fitness_document_chunks c ON c.document_id=d.id""").fetchall()
    for case in cases:
        for ref in case["gold"]:
            matches = [i for i, f, page, s in rows if f == ref["file"] and page == ref["page"]
                       and "".join(s.split()).startswith(ref["anchor"])]
            if len(matches) != 1:
                raise ValueError(f"Gold mismatch in case {case['id']}")
            ref["parent_id"] = matches[0]


def parse_calls(state, steps):
    calls = []
    for item in state["observations"][:steps]:
        try:
            hits = json.loads(item)
            if not isinstance(hits, list):
                raise ValueError()
            calls.append([dict(parent_id=h["parent_id"], source=h["source"],
                page=h["page"], score=h["score"]) for h in hits if h["content"].strip()])
        except (ValueError, KeyError, TypeError):
            calls.append([])
    if len(calls) != steps:
        raise ValueError("Missing observations")
    return calls


def ask(c, saver, case):
    tid = c.post("chat-threads", json={"title": "检索评测"}).raise_for_status().json()["id"]
    result = dict(case, calls=[], steps=0, done=False, answer="", error=None)
    try:
        event = ""
        t0 = time.perf_counter()
        try:
            with c.stream("POST", "chat", json={"thread_id": tid, "message": case["query"]}) as r:
                result["status"] = r.status_code
                r.raise_for_status()
                for line in r.iter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data = json.loads(line[5:].strip())
                        if event == "message":
                            result.setdefault("first_s", time.perf_counter() - t0)
                            result["answer"] += data
                        elif event == "done" and data == "END":
                            result["done"] = True
                            break
        except (httpx.HTTPError, ValueError) as exc:
            result["error"] = type(exc).__name__
        result["elapsed_s"] = time.perf_counter() - t0
        checkpoint = saver.get({"configurable": {"thread_id": tid, "checkpoint_ns": ""}})
        if not checkpoint:
            raise RuntimeError("No checkpoint")
        state = checkpoint["channel_values"]
        steps = state["steps"]
        result["workflow"] = state.get("active_workflow")
        result["steps"] = steps
        result["blocked"] = state.get("tools_blocked", False)
        result["calls"] = parse_calls(state, steps)
        result["reply_ok"] = bool(result["done"] and result["answer"].strip() and not any(
            err in result["answer"] for err in ("暂时无法完成规划", "暂时无法获得足够的信息")))
        return result
    finally:
        c.delete(f"chat-threads/{tid}").raise_for_status()


def run(out, count):
    cases = json.loads(CASES.read_text(encoding="utf-8"))[:count]
    with psycopg.connect(settings.db.checkpoint_url, autocommit=True) as db, \
            PostgresSaver.from_conn_string(settings.db.checkpoint_url) as saver, \
            httpx.Client(base_url=BASE, timeout=120, trust_env=False) as c:
        resolve_gold(db, cases)
        active = "SELECT collection_name,embedding_model FROM fitness_active_index WHERE id=1"
        index, embedding = db.execute(active).fetchone()
        meta = dict(started=datetime.now().astimezone().isoformat(), collection=index, agent_mode=settings.app.agent_mode,
                    planner=settings.llm.planner_model, executor=settings.llm.executor_model,
                    embedding=embedding, reranker=RERANK_MODEL, base=BASE)
        username = "eval_" + secrets.token_hex(12)
        uid = c.post("auth/register", json={"username": username,
            "password": secrets.token_urlsafe(24)}).raise_for_status().json()["user"]["id"]
        try:
            with out.open("x", encoding="utf-8") as stream:
                for case in cases:
                    if db.execute(active).fetchone() != (index, embedding):
                        raise RuntimeError("Collection changed")
                    result = ask(c, saver, case)
                    result["run"] = meta
                    print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                    print(case["id"], round(result["elapsed_s"], 2), result["reply_ok"], result["workflow"],
                          [len(x) for x in result["calls"]], flush=True)
        finally:
            removed = db.execute("""DELETE FROM users WHERE username=%s AND id=%s
                AND NOT EXISTS (SELECT 1 FROM chat_threads WHERE user_id=users.id)""",
                (username, uid)).rowcount
            print("Temporary accounts removed", removed)


async def run_executor(out, count):
    """Give the actual graph executor one retrieval task per question, bypassing only planning."""
    from app.agents.plan_execute import init_plan_execute
    from langchain_core.messages import HumanMessage
    graph = await init_plan_execute(None)
    executor = graph.get_graph().nodes["execute"].data
    cases = json.loads(CASES.read_text(encoding="utf-8"))[:count]
    with psycopg.connect(settings.db.checkpoint_url, autocommit=True) as db, out.open("x", encoding="utf-8") as stream:
        resolve_gold(db, cases)
        active = "SELECT collection_name,embedding_model FROM fitness_active_index WHERE id=1"
        index, embedding = db.execute(active).fetchone()
        meta = dict(started=datetime.now().astimezone().isoformat(), collection=index, agent_mode=settings.app.agent_mode, mode="executor",
                    executor=settings.llm.executor_model, embedding=embedding, reranker=RERANK_MODEL)
        for case in cases:
            if db.execute(active).fetchone() != (index, embedding):
                raise RuntimeError("Collection changed")
            query = case["query"]
            state = {"messages": [HumanMessage(content=query)], "steps": 0, "observations": [],
                     "tools_blocked": False, "decision": {"action": "tool", "text": query}}
            started = time.perf_counter()
            update = await executor.ainvoke(state)
            elapsed = time.perf_counter() - started
            steps = update.get("steps", 0)
            calls = parse_calls(update, steps)
            result = dict(case, run=meta, calls=calls, steps=steps, elapsed_s=elapsed,
                          blocked=update.get("tools_blocked", False))
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            print(case["id"], round(elapsed, 2), [len(x) for x in calls], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=range(1,31), default=30)
    parser.add_argument("--out", type=Path, default=DIR / (datetime.now().strftime("run_%Y%m%d_%H%M%S") + ".jsonl"))
    parser.add_argument("--executor", action="store_true", help="Evaluate the MCP retrieval path with a fixed tool task")
    args = parser.parse_args()
    if args.executor:
        asyncio.run(run_executor(args.out, args.count))
    else:
        run(args.out, args.count)
