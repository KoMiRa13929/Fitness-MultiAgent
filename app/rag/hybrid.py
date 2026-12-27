"""Hybrid retrieval against a single published knowledge snapshot."""
import asyncio
import os
import re
from collections import defaultdict

from sqlalchemy import or_, select, text

from app.infra.database import AsyncSessionFactory
from app.modules.knowledge.models import FitnessDocument, FitnessDocumentChunk
from app.rag.inference import EMBED_MODEL, embed, rerank

"""
    提取用户问题中的关键词，用于 PostgreSQL 关键词检索
    示例：
        input :  query = "如何增肌？BMI是多少？"
        output : ["如何", "何增", "增肌", "bmi", "是多", "多少"]
"""
def terms(query: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+", query.lower())
    tokens = []
    for w in words:
        if len(w) > 1 and '\u4e00' <= w[0] <= '\u9fff':
            tokens.extend(w[i:i+2] for i in range(len(w)-1))
        else:
            tokens.append(w)
    return list(dict.fromkeys(tokens))[:40]

"""
    实现RRF算法
"""
def reciprocal_rank(*rankings: list[int]) -> list[int]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))

"""
    创建并返回一个 Milvus 向量数据库客户端对象
"""
def milvus():
    from pymilvus import MilvusClient
    return MilvusClient(uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
                        token=os.getenv("MILVUS_TOKEN", ""), timeout=15)

"""
    在 Milvus 中进行向量检索，召回子块，并返回对应的父块 ID 列表。
    示例：
        input :  query = "fitness_knowledge",
                 vectors = [
                               [0.12, 0.34, 0.56],  # 原始Query向量
                               [0.78, 0.23, 0.45]   # HyDE假设性答案向量
                           ]
        output : [
                    [12, 35, 12],  # 原始Query召回结果
                    [35, 48]       # HyDE召回结果
                 ]
"""
def search_children(collection: str, vectors: list[list[float]]) -> list[list[int]]:
    client = milvus()
    try:
        hits = client.search(collection_name=collection, data=vectors, limit=40,
                             search_params={"metric_type": "COSINE", "params": {"ef": 96}},
                             output_fields=["parent_id"], consistency_level="Strong")
        return [[int(hit["entity"]["parent_id"]) for hit in group] for group in hits]
    finally:
        client.close()

"""
    input : 原始问题、HyDE假设性答案和返回数量，
    output : 是经过混合检索、RRF 融合、回表查询、Reranker 精排后的 Top K父块列表。
"""
async def retrieve(query: str, hypothetical: str, limit: int = 5) -> list[dict]:
    if not query.strip() or not 1 <= limit <= 20:
        raise ValueError("Invalid query or limit")
    vectors = await embed(list(dict.fromkeys([query, hypothetical.strip() or query])))
    keywords = terms(query)
    async with AsyncSessionFactory() as session:
        await session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        result = await session.execute(text(
            "SELECT collection_name, embedding_model FROM fitness_active_index WHERE id=1"))
        collection, model = result.one()
        if model != EMBED_MODEL:
            raise RuntimeError("Rebuild the fitness index after changing the embedding model")
        dense = await asyncio.to_thread(search_children, collection, vectors)
        lexical = []
        if keywords:
            conditions = [FitnessDocumentChunk.content.ilike(f"%{word}%") for word in keywords]
            candidates = (await session.scalars(
                select(FitnessDocumentChunk).where(or_(*conditions)))).all()
            lexical = [p.id for p in sorted(candidates, key=lambda p: (
                -sum(p.content.lower().count(w) for w in keywords), p.id))[:40]]
        ranked = reciprocal_rank(*dense, lexical)[:30]
        if not ranked:
            return []
        rows = (await session.execute(
            select(FitnessDocumentChunk, FitnessDocument)
            .join(FitnessDocument, FitnessDocumentChunk.document_id == FitnessDocument.id)
            .where(FitnessDocumentChunk.id.in_(ranked)))).all()
    by_id = {p.id: dict(parent_id=p.id, source=d.title, page=p.page_number, content=p.content)
             for p, d in rows}
    return await rerank(query, [by_id[i] for i in ranked if i in by_id], limit)
