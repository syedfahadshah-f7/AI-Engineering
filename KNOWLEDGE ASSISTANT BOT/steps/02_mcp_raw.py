"""
Part B - Step 2: speaking MCP as raw JSON-RPC (no SDK on the client side)

    uv run python steps/02_mcp_raw.py

MCP over stdio is just:
    - start the server as a child process
    - write ONE line of JSON to its stdin
    - read ONE line of JSON from its stdout
A newline ends a message. The message itself is ordinary JSON-RPC 2.0.

Exchanges shown:
    1. initialize                 (request  -> response)   handshake
    2. notifications/initialized  (notification, no id, no reply)
    3. tools/list                 discovery: what tools exist + their schemas
    4. tools/call search          invocation: run a tool with arguments
    5. tools/call bad tool        what an error looks like
Every line is also saved to traces/mcp_raw_trace.jsonl for the report.
"""

import json
import subprocess
import sys
from pathlib import Path

PROTOCOL_VERSION = "2025-06-18"
MAX_RAW_CHARS = 420
ROOT = Path(__file__).parent.parent
TRACE_FILE = ROOT / "traces" / "mcp_raw_trace.jsonl"
_trace = []

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def send(proc: subprocess.Popen, message: dict) -> None:
    """Write the message as one line of JSON + newline."""
    line = json.dumps(message, ensure_ascii=False)
    print("\n-- client -> server ---------------------------------")
    print(show(line))
    _trace.append({"direction": "client->server", "message": message})
    proc.stdin.write(line + "\n")    # the newline is the message boundary
    proc.stdin.flush()               # without flush the server never sees it


def receive(proc: subprocess.Popen) -> dict:
    """Read one line from the server's stdout and parse it."""
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("the server exited without answering")
    print("\n-- server -> client ---------------------------------")
    print(show(line.rstrip("\n")))
    message = json.loads(line)
    _trace.append({"direction": "server->client", "message": message})
    return message


def show(line: str) -> str:
    if len(line) <= MAX_RAW_CHARS:
        return line
    return f"{line[:MAX_RAW_CHARS]}\n   ... (cut for display; full line is {len(line)} chars)"


def explain(text: str) -> None:
    print(f"   >> {text}")


def header(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def main() -> None:
    header("[0] start the MCP server as a child process")
    explain(f"command: {Path(sys.executable).name} -m server.main")
    explain("it loads the embedding model first, so this takes a few seconds")
    proc = subprocess.Popen(
        [sys.executable, "-m", "server.main"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,          # stdout = the wire
        stderr=subprocess.DEVNULL,       # stderr = server logs, kept off the wire
        text=True,
        encoding="utf-8",
    )

    try:
        # ---- 1. initialize -------------------------------------------------
        header("[1] initialize - both sides agree on version + capabilities")
        send(proc, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "raw-client", "version": "0.1.0"},
            },
        })
        r = receive(proc)
        explain(f"request id=1 -> response id={r['id']}  (ids pair requests with answers)")
        explain(f"server name: {r['result']['serverInfo']['name']}, protocol: {r['result']['protocolVersion']}")
        explain(f"server capabilities: {list(r['result']['capabilities'])}")

        # ---- 2. initialized notification -------------------------------------
        header("[2] notifications/initialized - 'I'm ready' (no id = no reply)")
        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        explain("a notification has no id, so we must NOT wait for a reply")

        # ---- 3. tools/list ---------------------------------------------------
        header("[3] tools/list - DISCOVERY: what can this server do?")
        send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        r = receive(proc)
        for tool in r["result"]["tools"]:
            props = list(tool["inputSchema"].get("properties", {}))
            print(f"   - {tool['name']:<15} args={props}  required={tool['inputSchema'].get('required', [])}")
        explain("name + description + inputSchema is exactly what we later hand to the LLM")

        # ---- 4. tools/call ---------------------------------------------------
        header("[4] tools/call - INVOCATION: run 'search' with arguments")
        send(proc, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "search", "arguments": {"query": "can I bring a dog", "top_k": 1}},
        })
        r = receive(proc)
        content = r["result"]["content"]
        explain(f"isError={r['result'].get('isError', False)}, {len(content)} content block(s) of type '{content[0]['type']}'")
        for text_line in content[0]["text"].splitlines()[:5]:
            print(f"   | {text_line}")

        # ---- 5. error case -----------------------------------------------------
        header("[5] tools/call with a tool that does not exist")
        send(proc, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "book_table", "arguments": {"people": 2}},
        })
        r = receive(proc)
        explain("the server refuses cleanly - the client (or agent) must handle this")

    finally:
        header("[6] shut down - closing stdin sends EOF, the server exits")
        proc.stdin.close()
        proc.wait(timeout=20)
        explain(f"server exit code: {proc.returncode}")
        TRACE_FILE.parent.mkdir(exist_ok=True)
        TRACE_FILE.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in _trace), encoding="utf-8")
        explain(f"full trace saved to {TRACE_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
