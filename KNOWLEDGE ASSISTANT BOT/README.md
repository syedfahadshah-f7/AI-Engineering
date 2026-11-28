# Knowledge Assistant Bot — The Wandering Kettle

Assignment 3 (AI Engineering): **RAG + MCP + an iterative ReAct agent**, built on top of
[mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch).

A question-answering assistant for a fictional café. It searches the café's documents with
vector search (ChromaDB), exposes that search through an MCP server, lets an LLM pick the
tools, and finally runs a hand-written ReAct loop that keeps calling tools until it has
enough evidence.

| File | What it is |
|---|---|
| `README.md` | setup + how to run each part (this file) |
| `docs/REPORT.md` / `docs/REPORT.docx` | the written report |
| `traces/` | saved outputs and JSON traces used as evidence in the report |

---

## 1. Setup (once)

Needs **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**. Works on Windows, macOS and Linux.

```bash
cd "KNOWLEDGE ASSISTANT BOT"
uv sync                          # installs everything into .venv (CPU-only torch)
cp .env.example .env             # then put your GROQ_API_KEY in .env
uv run rag-index                 # builds ChromaDB: 7 whole files + 35 sections
```

**LLM choice** — one OpenAI-compatible client, two providers:

| Provider | Setting | Notes |
|---|---|---|
| Groq (default) | `LLM_PROVIDER=groq`, `GROQ_API_KEY=...` | free key, fast, model `openai/gpt-oss-120b` |
| Ollama (local) | `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen3:4b` | run `ollama pull qwen3:4b` first, no key |

The first run downloads the embedding model `intfloat/multilingual-e5-small` (~470 MB).

---

## 2. Run it, part by part

| Part | Command | What you see |
|---|---|---|
| A.1–A.4 | `uv run python steps/01_chromadb.py` | load → embed → store → search, 10 test questions with a relevance verdict, keyword-vs-semantic table, cosine distance by hand |
| A.5 | `uv run python steps/01b_retrieval_improvement.py` | whole files vs section chunks + metadata: accuracy and context size side by side |
| B.6–B.7 | `uv run python steps/02_mcp_raw.py` | raw JSON-RPC lines: `initialize`, `notifications/initialized`, `tools/list`, `tools/call`, an error |
| B.8–B.10 | `uv run python steps/03_mcp_sdk.py` | the same with the SDK, with each tool call traced client → server → client |
| C.12–C.15 | `uv run python steps/04_rag.py` | 6 café questions + 1 unanswerable, each showing the 5-stage flow |
| C.15 | `uv run python steps/04_rag.py --naive` | starter-style prompt vs guarded prompt on the unanswerable question |
| D | `uv run python steps/05_react_agent.py` | the challenge request (cat + outside + food + allergies), every iteration printed |
| D | `uv run python steps/05_react_agent.py --simple` | a one-fact question: one search, then it stops |
| D | `uv run python steps/05_react_agent.py --faults` | scripted bad decisions → every safeguard fires |
| D | `uv run python steps/05_react_agent.py --max-steps 2` | the max-iteration safe stop |
| all | `uv run rag-client` | interactive chat with the finished agent |
| tests | `uv run pytest` | 18 offline tests (no API key needed) |

Tip: `RAG_DEBUG=1` makes the server log every tool call it receives (to stderr).

---

## 3. Project layout

```
KNOWLEDGE ASSISTANT BOT/
├── data/documents/        7 café .txt files (the knowledge base)
├── src/
│   ├── server/            config, indexer (+ chunking), MCP server (3 tools)
│   ├── client/            MCP connection helper + interactive chat
│   └── agent/             LLM helper + the ReAct loop
├── steps/                 one runnable script per assignment part
├── tests/                 pytest: indexer, MCP tools, ReAct loop (fake LLM)
├── traces/                saved outputs / JSON traces (evidence)
└── docs/                  report
```

## 4. What changed from the starter repo

- **Retrieval improvement:** documents are split into sections at their CAPITAL headings, each with
  `source` + `section` metadata. Top-1 context shrinks ~78% and the exact section is found 9/10 times.
- **Search tool upgrades:** optional `source` filter (metadata `where`), input validation, clean `ToolError`s.
  `list_documents` now also lists each file's sections.
- **LLM:** Ollama-only client replaced by an OpenAI-compatible helper (Groq or Ollama).
- **Grounding safeguards (Part C):** strict answer-only-from-context prompt with a fixed "not found"
  sentence, plus forced retrieval when the model skips the tool.
- **ReAct agent (Part D):** hand-written loop with history, max steps, unknown-tool / bad-args /
  tool-error / repeated-call handling, and two stopping checks (no evidence yet, citing unread files).
- Runs natively on Windows (the server is launched with `sys.executable`, no Docker required).
