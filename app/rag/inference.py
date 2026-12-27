"""DashScope embedding and independent cross-document reranking."""
import asyncio
import math
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
EMBED_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-v4")
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "qwen3-rerank")

"""
    对异步HTTP(POST)请求的统一封装，供 Embedding 和 Reranker 模型调用。
"""
async def post(url: str, key: str, body: dict) -> dict:
    if not key:
        raise RuntimeError("Missing DashScope API key")
    async with httpx.AsyncClient(timeout=60) as client: #创建了一个异步http客户端对象client
        for attempt in range(4):
            try:
                r = await client.post(url, headers={"Authorization": f"Bearer {key}"}, json=body)
                if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                    r.raise_for_status()
                    return r.json()
            except httpx.TransportError:
                if attempt == 3:
                    raise
            await asyncio.sleep(2 ** attempt)

"""
    调用 Embedding 模型，将一批文本转换成对应的向量列表。
    示例：
        input :  ["如何增肌", "如何减脂"]
        output : [
                    [0.12, 0.34, 0.56],  # 如何增肌
                    [0.56, 0.78, 0.90]   # 如何减脂
                 ]
"""
async def embed(texts: list[str]) -> list[list[float]]:
    url = os.environ["RAG_EMBEDDING_URL"]
    key = os.getenv("RAG_EMBEDDING_KEY") or os.getenv("DASHSCOPE_API_KEY")

    data = await post(url, key, {"model": EMBED_MODEL, "input": texts})

    rows = sorted(data["data"], key=lambda row: row["index"])

    if [row["index"] for row in rows] != list(range(len(texts))):
        raise ValueError("Invalid embedding response")

    return [row["embedding"] for row in rows]

"""
    调用重排序模型，对召回的候选父块进行相关性打分，返回最相关的前 K 个父块。
    示例：
        input :  query = "如何增肌",
                 candidates = [
                        {"source": "文档A", "content": "跑步提高心肺功能"},
                        {"source": "文档B", "content": "增肌需要力量训练"},
                        {"source": "文档C", "content": "增肌需要补充蛋白质"}
                ],
                limit = 2,
                
        output : [
                    {"source": "文档B", "content": "增肌需要力量训练", "score": 0.98},
                    {"source": "文档C", "content": "增肌需要补充蛋白质", "score": 0.92}
                 ]
"""
async def rerank(query: str, candidates: list[dict], limit: int) -> list[dict]:
    if not candidates:
        return []
    key = os.getenv("RAG_RERANK_KEY") or os.getenv("DASHSCOPE_API_KEY")

    # 拼接文档标题和正文
    docs = [f"{item['source']}\n{item['content']}" for item in candidates]

    data = await post(
        os.environ["RAG_RERANK_URL"],
        key,
        {
            "model": RERANK_MODEL,
            "input":
                {
                    "query": query,
                    "documents": docs
                },
            "parameters":
                {
                    "top_n": min(limit, len(docs)),
                    "return_documents": False
                },
        }
    )

    ranked = []
    seen = set()

    for row in data["output"]["results"]:
        i, score = row["index"], float(row["relevance_score"])
        if i in seen or not 0 <= i < len(docs) or not math.isfinite(score):
            raise ValueError("Invalid reranker response")
        seen.add(i)
        ranked.append({**candidates[i], "score": score})

    return sorted(ranked, key=lambda item: -item["score"])[:limit]
