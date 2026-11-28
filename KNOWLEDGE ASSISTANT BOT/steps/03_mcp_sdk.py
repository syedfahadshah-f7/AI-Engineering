"""
Part B - Step 3: the same exchanges, through the official MCP SDK

    uv run python steps/03_mcp_sdk.py

Roles:
    MCP SERVER : src/server/main.py   (MCPServer "wandering-kettle-rag", 3 tools)
    MCP CLIENT : this file            (ClientSession over stdio)

The SDK hides the subprocess, JSON, ids and the notification. What is left:
    session.initialize()   session.list_tools()   session.call_tool(name, args)

The server runs with RAG_DEBUG=1 and its stderr is shown, so you can SEE the
call arrive on the server side and the answer travel back.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SERVER = StdioServerParameters(
    command=sys.executable,
    args=["-m", "server.main"],
    env={**os.environ, "RAG_DEBUG": "1"},   # server prints [DEBUG] lines to stderr
)


def header(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72, flush=True)


async def traced_call(session: ClientSession, name: str, args: dict) -> str:
    """Call one tool and print each leg of the round trip."""
    print(f"  (1) CLIENT  builds   tools/call  name={name!r} arguments={json.dumps(args)}", flush=True)
    print("  (2) SDK     sends it as one JSON-RPC line on the server's stdin", flush=True)
    print("  (3) SERVER  log (stderr) ->", flush=True)
    result = await session.call_tool(name, args)
    await asyncio.sleep(0.2)   # let the server's stderr line flush before we print
    text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
    print(f"  (4) CLIENT  receives CallToolResult  is_error={result.is_error}  "
          f"blocks={len(result.content)}  chars={len(text)}", flush=True)
    for line in text.splitlines()[:6]:
        print(f"      | {line}")
    return text


async def main() -> None:
    header("MCP SDK client  <->  MCP server 'wandering-kettle-rag'")

    async with stdio_client(SERVER, errlog=sys.stderr) as (read, write):
        async with ClientSession(read, write) as session:

            header("[1] session.initialize()  = initialize + notifications/initialized")
            info = await session.initialize()
            print(f"  server name : {info.server_info.name}")
            print(f"  protocol    : {info.protocol_version}")

            header("[2] session.list_tools()  = tools/list  (discovery)")
            for tool in (await session.list_tools()).tools:
                first = (tool.description or "").strip().splitlines()[0]
                print(f"  - {tool.name:<15} args={list(tool.input_schema.get('properties', {}))}")
                print(f"    {first}")

            header("[3] trace: search(query='nut allergy', top_k=2)")
            await traced_call(session, "search", {"query": "nut allergy", "top_k": 2})

            header("[4] trace: list_documents()")
            await traced_call(session, "list_documents", {})

            header("[5] trace: get_document(name='menu_food.txt')")
            await traced_call(session, "get_document", {"name": "menu_food.txt"})

            header("[6] trace: a tool error comes back as data, not a crash")
            await traced_call(session, "get_document", {"name": "secret_recipes.txt"})

    header("connection closed by leaving the 'async with' blocks")


if __name__ == "__main__":
    asyncio.run(main())
