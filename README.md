# 动起来 · 健身咨询服务

在 backend/agent-service 下运行命令。FastAPI 使用 8001，独立的 FastMCP 服务使用 8002。先启动 PostgreSQL、etcd、MinIO 和 Milvus。账号、会话和 LangGraph 检查点存储在 PostgreSQL。

## 环境与启动

项目的 .env 设置 AGENT_MODE=layered，PLANNER_MODEL=deepseek-v4-pro，EXECUTOR_MODEL=deepseek-flash。DEEPSEEK_API_KEY 用于规划与执行。DASHSCOPE_API_KEY 从系统环境或 .env 读取，供 text-embedding-v4 和 qwen3-rerank 使用。也可以分别设置 RAG_EMBEDDING_KEY、RAG_RERANK_KEY。修改 MCP_PORT 后同步修改 MCP_SERVERS_JSON 里的地址。

```dotenv
RAG_EMBEDDING_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings
RAG_EMBEDDING_MODEL=text-embedding-v4
RAG_RERANK_URL=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RAG_RERANK_MODEL=qwen3-rerank
MILVUS_URI=http://127.0.0.1:19530
MCP_PORT=8002
MCP_SERVERS_JSON='{"rag":{"url":"http://127.0.0.1:8002/mcp","transport":"streamable_http"}}'
```

首次部署运行 `uv sync --locked`。在两个终端按顺序启动：

```powershell
.\.venv\Scripts\python.exe -m app.mcp_server
```

```powershell
.\.venv\Scripts\python.exe -m app.main
```

主服务在启动时发现 MCP 工具。规划器每次决定执行一个任务或给出答复，执行器生成符合工具 schema 的参数，每轮最多调用三次工具。SSE 在 finish 时发送整段最终答案。检索同时嵌入原问题和 HyDE 假设，使用 HNSW 召回子块，与 PostgreSQL 关键词结果按父块 ID 进行 RRF 融合。最多取 30 个候选父块交给重排模型，默认返回 5 项及来源页码。

## 分层 Agent

所有节点的注册、条件分支和循环都在 [orchestrator.py](app/agents/orchestrator.py) 中编排。
[主图节点](app/agents/nodes/) 和 [训练子图节点](app/agents/training_nodes/) 按节点名各自存放在同名 Python 文件中。
主图的 `finish` 将回复写入会话，子图的 `finish` 只向调用方返回结果。

默认模式为 `AGENT_MODE=layered`。主图根据本轮问题、历史消息与上轮分支选择一个处理节点。每轮重置检索次数和检索结果，只有主图把历史消息和最终回复写入 PostgreSQL 检查点。切换模式后请重启主服务，`plan_execute` 可运行原来的独立规划图，`legacy` 保留早期路由。

| 节点 | 处理方式 |
|---|---|
| knowledge | 强制经执行器调用 search_knowledge，模型选择证据编号，服务校验编号并拼接标题、页码。无结果或检索失败时明确告知用户 |
| workout_plan | 单独的 Plan-and-Execute 子图，先规划检索任务，将工具结果交给规划器继续决策 |
| adjustment | 独立的计划调整子图，基于会话中的原计划和变化条件按需检索 |
| memory、chitchat | 回忆对话或进行简短交流，不检索。常用问候直接回复 |
| safety、human_handoff、fallback | 安全提示、人工服务说明和兜底回复 |

路由器使用执行模型进行结构化分类。单步规划和知识问答使用规划模型。输出解析与参数校验最多尝试三次，重试校验时不会调用外部工具。引用编号检查只保证来源存在，不能验证生成的每句话都由原文支持。

## 重做同一组 30 题评测

题目保存在 `data/evaluation/fitness30.json`。启动服务后运行以下命令，若输出文件已存在，请改用新文件名。前两个命令会调用模型，第三个命令离线评分。每道聊天题使用独立会话，跑完会删除测试账号和会话。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_fitness.py --out data/evaluation/new_run.jsonl
.\.venv\Scripts\python.exe scripts/evaluate_fitness.py --executor --out data/evaluation/new_exec.jsonl
.\.venv\Scripts\python.exe scripts/score_fitness.py data/evaluation/new_run.jsonl data/evaluation/new_exec.jsonl data/evaluation/new_scores
```

## 只重建中文语料

data/raw/fitness_zh/sources.json 是唯一清单，记录中文 PDF 的标题、来源和 SHA-256。本次收录 40 份，文件从 01.pdf 开始连续编号。原件保留原字形，索引正文用 OpenCC 转简体。MinerU 4 使用独立 Python 3.12 环境，本机路径已写入 .env 的 MINERU_PYTHON 和 MINERU_HOME。新机器可执行：

```powershell
uv venv --python 3.12 .miner
uv pip install --python .miner/Scripts/python.exe mineru==4.4.6 opencc-python-reimplemented==0.1.7
.miner\Scripts\mineru-kit.exe models download --tier basic --source modelscope
```

将 MINERU_PYTHON 指向新解释器，MINERU_HOME 与模型下载目录保持一致。默认使用 flash 文本模式。扫描件在清单中设 `ocr=true`，使用 basic OCR。两种模式按原件哈希分别缓存到 data/parsed/fitness_zh。中英对照资料可设 `chinese_only=true` 过滤英文译文，`exclude_pages` 按从 1 开始的 PDF 页码排除目录等无关内容。变更解析逻辑后需要移走对应缓存。

```powershell
.\.venv\Scripts\python.exe scripts/ingest_fitness_pdfs.py --append
```

追加时保留旧文件及清单条目，在清单末尾添加新文件。`--append` 保留已有文档及父块 ID，复用已有子块向量，只对新增内容做向量化。需要重新解析已有文件或更换向量模型时，使用 `--replace` 全量替换 fitness_documents 和 fitness_document_chunks。父块按页切分，最多 800 字符，重叠 100 字符。子块最多 300 字符，重叠 60 字符。每次构建一个独立的 fitness_zh_* 集合，写入实际向量和 parent_id。子块映射、向量检索及重排均成功后，事务内更新两张知识表和 fitness_active_index 中的集合指针。重建后可通过 SELECT * FROM fitness_active_index 查看当前集合。旧版或中途失败的 Milvus 集合不会自动删除。
