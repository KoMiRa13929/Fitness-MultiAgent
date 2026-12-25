"""Local MCP server exposing the RAG pipeline over streamable HTTP."""
import json
import os
from typing import Annotated

from pydantic import Field
from mcp.server.fastmcp import FastMCP
from app.rag.hybrid import retrieve

mcp = FastMCP(
    "fitness-rag",
    host=os.getenv("MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MCP_PORT", "8002")),
    stateless_http=True,
)

@mcp.tool()
async def search_knowledge(
    query: Annotated[str, Field(pattern=r"\S", max_length=2000)],
    hypothetical: Annotated[str, Field(pattern=r"\S", max_length=3000)],
) -> str:
    """Search fitness knowledge. hypothetical is a short hypothetical answer for HyDE, not evidence."""
    if not query.strip() or not hypothetical.strip() or len(query) > 2000 or len(hypothetical) > 3000:
        raise ValueError("Invalid query or hypothetical answer")
    return json.dumps(await retrieve(query, hypothetical), ensure_ascii=False)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
