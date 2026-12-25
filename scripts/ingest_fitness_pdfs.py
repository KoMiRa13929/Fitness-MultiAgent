"""Append to or rebuild the Chinese fitness corpus from sources.json."""
import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import psycopg
from pymilvus import DataType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.config import settings
from app.infra.database import engine
from app.modules.knowledge.models import FitnessDocument, FitnessDocumentChunk
from app.rag.chunking import child_chunks
from app.rag.hybrid import milvus, search_children
from app.rag.inference import EMBED_MODEL, embed, rerank

SOURCE = ROOT / "data/raw/fitness_zh"
CACHE = ROOT / "data/parsed/fitness_zh"


def split_page(page):
    text = re.sub(r"image content|\*\*|\x00|\x60{3}", "", page)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines()
                     if line.strip() and "......" not in line and "……" not in line[:2])
    while text:
        end = min(800, len(text))
        if end < len(text):
            boundary = max(text.rfind(mark, 400, end) for mark in "。；！？\n")
            if boundary >= 400:
                end = boundary + 1
        part = text[:end].strip()
        if len(re.findall(r"[\u4e00-\u9fff]", part)) >= 10:
            yield part
        if end == len(text):
            break
        text = text[end-100:]


def chinese_body(page):
    """Drop translation lines and long English prose joined to Chinese by OCR."""
    lines = []
    for line in page.splitlines():
        if re.search(r"[\u4e00-\u9fff]", line):
            line = re.sub(r"[A-Za-z][A-Za-zé ,.'’/\-]{8,}", " ", line)
            lines.append(line.strip())
    return "\n".join(lines)


def read_corpus(existing):
    entries = json.loads((SOURCE / "sources.json").read_text(encoding="utf-8"))
    if not entries or len({d["sha256"] for d in entries}) != len(entries):
        raise ValueError("Expected a non-empty manifest of distinct PDFs")
    if not set(existing.items()) <= {(d["file"], d["sha256"]) for d in entries}:
        raise ValueError("Append requires retaining all previously indexed PDFs")
    for i, doc in enumerate(entries, 1):
        path = SOURCE / f"{i:02}.pdf"
        if doc["file"] != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != doc["sha256"]:
            raise ValueError(f"Invalid manifest entry: {path}")
    entries = [d for d in entries if d["file"] not in existing]
    if not entries:
        return [], []
    subprocess.run([os.environ["MINERU_PYTHON"], "-X", "utf8", str(ROOT / "scripts/mineru_pages.py"),
                    str(SOURCE), str(CACHE)], check=True,
                   env={**os.environ, "MINERU_TELEMETRY_DISABLED": "1"})
    docs, parents = [], []
    for d in entries:
        suffix = ".ocr.json" if d.get("ocr") else ".json"
        pages = json.loads((CACHE / (d["sha256"] + suffix)).read_text(encoding="utf-8"))
        if d.get("chinese_only"):
            pages = [chinese_body(page) for page in pages]
        excluded = set(d.get("exclude_pages", []))
        uid = uuid4()
        docs.append((uid, d["title"], d["file"], str(SOURCE / d["file"]), d["sha256"], len(pages)))
        parts = [(n, part) for n, page in enumerate(pages, 1)
                 if n not in excluded for part in split_page(page)]
        if not parts:
            raise ValueError(f"No Chinese chunks for {d['file']}")
        parents.extend((uid, j, n, part) for j, (n, part) in enumerate(parts))
    return docs, parents


async def vectors_for(children):
    sem = asyncio.Semaphore(3)

    async def batch(items):
        async with sem:
            return await embed([item[1] for item in items])

    groups = await asyncio.gather(*(batch(children[i:i+10]) for i in range(0, len(children), 10)))
    return [vec for group in groups for vec in group]


def stage_index(name, rows):
    client = milvus()
    try:
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("parent_id", DataType.INT64)
        schema.add_field("content", DataType.VARCHAR, max_length=4096)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=len(rows[0]["vector"]))
        indexes = client.prepare_index_params()
        indexes.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE",
                          params={"M": 16, "efConstruction": 160})
        client.create_collection(collection_name=name, schema=schema, index_params=indexes,
                                 consistency_level="Strong")
        for i in range(0, len(rows), 200):
            client.insert(collection_name=name, data=rows[i:i+200])
        client.flush(collection_name=name, timeout=90)
        actual = client.query(collection_name=name, filter="", output_fields=["id", "parent_id"],
                              limit=len(rows), consistency_level="Strong")
        if {(r["id"], r["parent_id"]) for r in actual} != {(r["id"], r["parent_id"]) for r in rows}:
            raise RuntimeError("Milvus child verification failed")
    finally:
        client.close()


def previous_children(conn, parents):
    name, model = conn.execute(
        "SELECT collection_name, embedding_model FROM fitness_active_index WHERE id=1"
    ).fetchone()
    if model != EMBED_MODEL:
        raise ValueError("Embedding model changed. Use --replace to rebuild all vectors.")
    client = milvus()
    try:
        rows = client.query(collection_name=name, filter="", limit=16384,
                            output_fields=["id", "parent_id", "content", "vector"],
                            consistency_level="Strong")
    finally:
        client.close()
    expected = sorted((p[0], s) for p in parents for s in child_chunks(p[-1]))
    if not expected or sorted((r["parent_id"], r["content"]) for r in rows) != expected:
        raise RuntimeError("Existing Milvus children disagree with PostgreSQL")
    return [dict(id=r["id"], parent_id=r["parent_id"], content=r["content"],
                 vector=list(r["vector"])) for r in rows]


def publish(conn, name, docs, parents, append):
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS fitness_active_index (
            id smallint PRIMARY KEY CHECK (id=1), collection_name text NOT NULL,
            embedding_model text NOT NULL, published_at timestamptz DEFAULT now())""")
        cur.execute("LOCK TABLE fitness_documents, fitness_document_chunks IN SHARE ROW EXCLUSIVE MODE")
        if not append:
            cur.execute("DELETE FROM fitness_document_chunks")
            cur.execute("DELETE FROM fitness_documents")
        cur.executemany("""INSERT INTO fitness_documents
            (id,title,file_name,source_path,sha256,page_count) VALUES (%s,%s,%s,%s,%s,%s)""", docs)
        cur.executemany("""INSERT INTO fitness_document_chunks
            (id,document_id,chunk_index,page_number,content) VALUES (%s,%s,%s,%s,%s)""", parents)
        cur.execute("""INSERT INTO fitness_active_index (id,collection_name,embedding_model)
            VALUES (1,%s,%s) ON CONFLICT(id) DO UPDATE SET collection_name=excluded.collection_name,
            embedding_model=excluded.embedding_model,published_at=now()""", (name, EMBED_MODEL))


async def rebuild(append):
    async with engine.begin() as cx:
        for table in (FitnessDocument, FitnessDocumentChunk):
            await cx.run_sync(table.__table__.create, checkfirst=True)
    await engine.dispose()
    name = "fitness_zh_" + uuid4().hex[:12]
    with psycopg.connect(settings.db.checkpoint_url, autocommit=True) as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(hashtext('fitness_zh_rebuild'))").fetchone()[0]:
            raise RuntimeError("Rebuild already running")
        old_docs, old_parents, old_rows = [], [], []
        if append:
            old_docs = conn.execute(
                "SELECT id,title,file_name,sha256 FROM fitness_documents").fetchall()
        docs, raw = read_corpus({d[2]: d[3] for d in old_docs})
        if not docs:
            print("No new PDFs")
            return
        if old_docs:
            old_parents = conn.execute(
                "SELECT id,document_id,content FROM fitness_document_chunks").fetchall()
            old_rows = previous_children(conn, old_parents)
        items = [(i, s) for i, parent in enumerate(raw) for s in child_chunks(parent[-1])]
        print(f"{len(docs)} PDFs, {len(raw)} parents, {len(items)} children", flush=True)
        vectors = await vectors_for(items)
        start = max((r["id"] for r in old_rows), default=-1) + 1
        ids = conn.execute("""SELECT nextval(pg_get_serial_sequence('fitness_document_chunks','id'))
                              FROM generate_series(1,%s)""", (len(raw),)).fetchall()
        parents = [(key, *p) for (key,), p in zip(ids, raw, strict=True)]
        rows = old_rows + [
            dict(id=j, parent_id=parents[i][0], content=s, vector=v)
            for j, ((i, s), v) in enumerate(zip(items, vectors, strict=True), start=start)
        ]
        print(f"Staging {name}", flush=True)
        await asyncio.to_thread(stage_index, name, rows)
        query = "跳绳运动前如何热身"
        hits = search_children(name, await embed([query]))[0]
        by_id = {row[0]: row for row in old_parents + parents}
        titles = {d[0]: d[1] for d in old_docs + docs}
        candidates = [dict(source=titles[by_id[k][1]], content=by_id[k][-1])
                      for k in dict.fromkeys(hits)]
        if not await rerank(query, candidates, 5):
            raise RuntimeError("Empty retrieval before publish")
        publish(conn, name, docs, parents, append)
        print(f"Published {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--append", action="store_true", help="Add new PDFs and reuse existing vectors")
    mode.add_argument("--replace", action="store_true", help="Rebuild the entire manifest")
    asyncio.run(rebuild(parser.parse_args().append))
