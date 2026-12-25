FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:python3.12-bookworm-slim /usr/local/bin/uv /usr/local/bin/uv
WORKDIR /srv
COPY uv.lock .
RUN --mount=type=cache,target=/root/.cache/uv \
    python -c "import tomllib; pkgs=tomllib.load(open('uv.lock','rb'))['package']; print(*[p['name']+'=='+p['version'] for p in pkgs if p['name'] in 'asyncpg sqlalchemy structlog mcp pymilvus httpx pydantic-settings pydantic python-dotenv'.split()],sep=chr(10))" > /tmp/mcp.txt && \
    uv pip install --system -r /tmp/mcp.txt
COPY app/ app/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MCP_HOST=0.0.0.0 MCP_PORT=8002
USER 65532:65532
EXPOSE 8002
CMD ["python", "-m", "app.mcp_server"]
