"""Score recorded runs without calling any models or modifying the knowledge base."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def score(row):
    gold = {ref["parent_id"] for ref in row["gold"]}
    hits = row["calls"][0][:5] if row["calls"] else []
    # Duplicate hits occupy their rank but cannot earn repeated credit.
    top = [h["parent_id"] for h in hits]
    ranks = [n for n, key in enumerate(top, 1) if key in gold and key not in top[:n-1]]
    dcg = sum(1 / math.log2(n + 1) for n in ranks)
    ideal = sum(1 / math.log2(n + 1) for n in range(1, min(5, len(gold)) + 1))
    return {"recall@5": len(ranks) / len(gold), "rr@5": 1 / ranks[0] if ranks else 0,
            "ndcg@5": dcg / ideal, "hit@5": int(bool(ranks)), "full@5": int(len(ranks) == len(gold))}


def describe(rows):
    metrics = [score(row) for row in rows]
    avg = {k: statistics.mean(m[k] for m in metrics) for k in metrics[0]}
    latency = sorted(row["elapsed_s"] for row in rows)
    calls = [hits for row in rows for hits in row["calls"]]
    return {
        **avg, "count": len(rows), "triggered": sum(r["steps"] > 0 for r in rows),
        "calls": len(calls), "nonempty_calls": sum(bool(h) for h in calls),
        "usable_tool_rate": sum(bool(h) for h in calls) / len(calls) if calls else None,
        "replies": sum(r["reply_ok"] for r in rows) if "reply_ok" in rows[0] else None,
        "mean_s": statistics.mean(latency), "median_s": statistics.median(latency),
        "p95_s": latency[math.ceil(0.95 * len(rows)) - 1],
        "min_s": latency[0], "max_s": latency[-1],
    }


def read(path):
    data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    assert len(set(r["id"] for r in data)) == len(data)
    assert all(len(r["calls"]) == r["steps"] for r in data)
    return data


def report(agent_path, executor_path, prefix):
    a, e = read(agent_path), read(executor_path)
    assert len(a) == len(e) and len({r["run"]["collection"] for r in a+e}) == 1
    for x, y in zip(a, e, strict=True):
        assert all(x[k] == y[k] for k in ("query", "id", "gold"))
    groups = {"agent": a, "executor": e, "agent_with_tool": [x for x in a if x["steps"]],
              "agent_without_tool": [x for x in a if not x["steps"]],
              "executor_single": [x for x in e if len(x["gold"]) == 1],
              "executor_multi": [x for x in e if len(x["gold"]) > 1]}
    summary = {k: describe(rows) for k, rows in groups.items() if rows}
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["题号","问题","目标父块 ID","目标 PDF 与页码","聊天耗时秒","实际工具次数","非空结果次数",
                      "聊天首次召回父块 ID","聊天 Recall@5","聊天 RR@5","聊天 nDCG@5","执行器召回父块 ID",
                      "执行器 Recall@5","执行器 RR@5","执行器 nDCG@5","执行器前五来源及页码"])
        for x,y in zip(a,e,strict=True):
            line = [x["id"], x["query"], " / ".join(str(g["parent_id"]) for g in x["gold"]),
                    " / ".join(f"{g['file']} p{g['page']}" for g in x["gold"]), round(x["elapsed_s"], 3),
                    x["steps"], sum(bool(h) for h in x["calls"])]
            for row in (x,y):
                hits = row["calls"][0][:5] if row["calls"] else []
                scores = score(row)
                line.append(" / ".join(str(h["parent_id"]) for h in hits))
                line.extend(round(scores[k], 6) for k in ("recall@5","rr@5","ndcg@5"))
            line.append(" / ".join(f"{h['source']} p{h['page']}" for h in hits))
            out.writerow(line)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("agent", type=Path)
    p.add_argument("executor", type=Path)
    p.add_argument("output_prefix", type=Path)
    args = p.parse_args()
    report(args.agent, args.executor, args.output_prefix)
