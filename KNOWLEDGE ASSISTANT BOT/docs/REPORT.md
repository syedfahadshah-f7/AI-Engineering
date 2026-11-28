# Building a Knowledge Assistant Bot — The Wandering Kettle

AI Engineering · Assignment 3 · RAG + MCP + ReAct Agent

## 1. Architecture

The system has three layers. Each one has a single job.

```
user question
   -> LLM (Groq gpt-oss-120b) decides which tool to call
   -> MCP client (ClientSession) --JSON-RPC over stdio--> MCP server "wandering-kettle-rag"
   -> server runs run_search() -> ChromaDB (multilingual-e5-small vectors)
   <- passages come back as a tool result -> LLM writes a grounded answer
```

| Layer | Files | Responsibility |
|---|---|---|
| Retrieval | `src/server/indexer.py`, `run_search()` | load, chunk, embed, store, search |
| MCP | `src/server/main.py`, `src/client/connection.py` | tool discovery (`tools/list`) and invocation (`tools/call`) |
| LLM / agent | `src/agent/llm.py`, `src/agent/react.py` | choosing tools, the ReAct loop, grounded answers |

The starter repo needed Docker and Ollama. Here the server is started with `sys.executable`, so it runs natively on Windows. The LLM goes through one OpenAI-compatible client, so either Groq or a local Ollama model works.

## 2. Part A — RAG pipeline

**How it works.** *Load:* `load_text_files()` reads the 7 `.txt` files. *Embed:* `intfloat/multilingual-e5-small` turns text into a 384-dimensional vector. Stored text gets the prefix `passage:` and questions get `query:`, because E5 was trained that way. *Store:* `collection.add()` saves the id, text and metadata. ChromaDB calls the embedding function itself. *Search:* `collection.query()` embeds the question and returns the `top_k` nearest vectors by cosine distance.

**Concepts.** The *embedding model* maps meaning to vectors, so similar sentences end up pointing in similar directions. The *vector database* stores those vectors and finds nearest neighbours quickly. *Similarity search* ranks by cosine distance (1 − cos θ). We checked this by hand: ChromaDB reported 0.194215 and numpy gave 0.194215. *Top-k* keeps only the k closest results. That trades recall (more chance to include the answer) against noise and prompt length.

**Test questions** (`steps/01_chromadb.py`, whole-file index, top_k = 3). All 10 questions returned the expected file in first place. Five examples:

| Question | Top hit (distance) | Relevant? |
|---|---|---|
| What time do you close on Friday? | hours_access.txt (0.199) | Yes |
| Do you have oat milk? | allergens.txt (0.194) | Yes |
| Can I bring my dog? | faq.txt (0.217) | Yes |
| Are the almond croissants safe for a nut allergy? | allergens.txt (0.155) | Yes |
| Where can I plug in my laptop? | faq.txt (0.228) | Yes, but weakly separated |

Observation: the distances are tightly bunched (≈0.19–0.24). One vector per whole file mixes many topics, so the margin between the right file and the wrong ones is small, and the LLM still receives about 1,600 characters per hit.

**Semantic vs keyword.** Take "Is it okay to come with my *puppy*?" None of the keywords appear in any file, so keyword matching finds nothing. Semantic search returns `faq.txt > ANIMALS`, because *puppy* ≈ *dog*. The same happens with "settle the bill with my phone" (it finds PAYMENT, which mentions QR apps) and with an Urdu version of the dog question.

**Improvement: section chunking + metadata** (`steps/01b_retrieval_improvement.py`). Each file is split at its CAPITALISED headings into 35 sections. Each section keeps its file title and carries `{source, section}` metadata.

| Metric (10 questions) | Before: whole files | After: sections |
|---|---|---|
| hit@1 correct file | 10/10 | 10/10 |
| hit@1 exact section | n/a | 9/10 |
| average characters sent to the LLM (top_k = 3) | 4,391 | 987 (−78%) |

The single miss was "plug in my laptop", which landed on *IS THERE WIRELESS INTERNET?* instead of *POWER OUTLETS*. The metadata also makes filtering possible (`source="allergens.txt"` keeps all three hits inside that file). Changing top_k from 1 to 3 picks up both halves of "wifi **and** pay by card?".

## 3. Part B — MCP

**Initialization exchange** (`steps/02_mcp_raw.py`, raw JSON lines over stdio):

```
-> {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"raw-client","version":"0.1.0"}}}
<- {"jsonrpc":"2.0","id":1,"result":{"capabilities":{"tools":{...},...},"protocolVersion":"2025-06-18","serverInfo":{"name":"wandering-kettle-rag"}}}
-> {"jsonrpc":"2.0","method":"notifications/initialized"}        (no id = notification, no reply)
```

`tools/list` is **discovery**: the server returns every tool's name, description and JSON `inputSchema`, which is exactly what we later hand to the LLM. `tools/call` is **invocation**: it runs one named tool with arguments, and the result comes back in a typed `content` array with an `isError` flag.

**Server, client, tools** (`steps/03_mcp_sdk.py`). The server is `MCPServer("wandering-kettle-rag")` in `src/server/main.py`. The client is `ClientSession` over `stdio_client`. The tools are `search(query, top_k, source)`, `list_documents()` and `get_document(name)`.

**Traced tool call** (sanitized):

```
(1) client  session.call_tool("search", {"query": "can I bring a dog", "top_k": 1})
(2) wire -> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search","arguments":{"query":"can I bring a dog","top_k":1}}}
(3) server  [DEBUG] search(query='can I bring a dog', top_k=1)  -> run_search() -> ChromaDB
(4) wire <- {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"[1] source: faq.txt | section: ANIMALS | distance: 0.16\n...Dogs are welcome on the small terrace..."}],"isError":false}}
```

An unknown tool returns `{"result":{"content":[{"text":"Unknown tool: book_table"}],"isError":true}}`, so the client can handle the failure instead of crashing.

**MCP vs the tool.** MCP is the *contract*: how a client finds out which tools exist, what arguments they take, and how to call them and read the result. It does not search anything. The search is `run_search()`, ordinary Python and ChromaDB that works without MCP (Part A calls it directly). `@mcp.tool()` only publishes it. If we replaced ChromaDB with SQL, no client code would change.

## 4. Part C — LLM + RAG

**Sequence** (`steps/04_rag.py`):

1. User question.
2. The LLM receives the question plus the MCP tool definitions (converted to function-calling format) and returns a *tool call*, e.g. `search({"query":"mocha price"})`.
3. The application, not the LLM, runs `session.call_tool()` over MCP.
4. The passages come back with their source and section.
5. A second LLM call answers using only those passages and cites them.

| Question (topic) | Answer (abridged) |
|---|---|
| Close on Saturday? (hours) | 22:00 (hours_access.txt > WHEN WE ARE OPEN) |
| Mocha price? (drinks) | $4.60 (menu_drinks.txt > ESPRESSO BAR) |
| Vegan food? (diet) | hummus sandwich, mushroom toast without butter, rice porridge, yuzu soda |
| Laptop for hours? (FAQ) | yes; one order every 90 min; no laptops after 6 pm Fri/Sat |
| From the station? (directions) | weak: the model called `list_documents` and only pointed to GETTING HERE |
| Who founded it? (story) | weak: "founded by its owner". Same cause: one call, so no chance to follow up |

**Missing information.** Asked "Do you have live music on Friday nights, and how much is the cover charge?", the assistant replied *"Sorry, I don't have that information in the café documents."* We also tested the starter-style prompt (`--naive`). gpt-oss-120b declined there too, so no fabrication was observed. Smaller models are less reliable, so we kept two safeguards. At **prompt level**: answer only from the passages, use a fixed "not found" sentence, cite sources, never guess prices or policies. At **application level**: if the model skips the tool, the app runs `search` anyway. A further option we measured: unrelated hits all had a distance ≥ 0.21, while relevant hits were ≤ 0.18, so a distance threshold could refuse before the LLM is ever called.

## 5. Part D — Iterative ReAct agent

**Implementation** (`src/agent/react.py`, hand-written, no framework). Each iteration:

- **Reason:** `llm.chat(messages, tools)`. The LLM sees the whole history and returns a tool call or plain text.
- **Act:** the app validates the choice (does the tool exist? are the arguments valid JSON? do they match the schema?) and executes it with `session.call_tool()`.
- **Observe:** the result is appended as a `tool` message.
- **Stop:** plain text with no tool call is the final answer.

Safeguards:

- `MAX_STEPS = 6`, with a safe stop message when it runs out.
- Errors for an unknown tool, malformed arguments and tool failures are fed back as observations.
- Identical repeated calls are skipped.
- Each observation is capped at 2,500 characters.
- Two stopping checks: an answer given before any document content was read is rejected once, and so is an answer that cites a file never actually read.

**Trace for the challenge request** (`traces/react_challenge.json`, 6 iterations):

| # | Selected tool + arguments | Observation (short) | Next decision (from the reasoning) |
|---|---|---|---|
| 1 | `list_documents {}` | 7 files + section names | three parts → check ANIMALS in faq.txt |
| 2 | `search {"query":"cat outside seating","source":"faq.txt"}` | ANIMALS: dogs welcome on terrace, not inside; assistance animals anywhere | "no mention of cats" → search for cat |
| 3 | `search {"query":"cat","source":"faq.txt"}` | same ANIMALS section, still dogs only | cats not covered → get the food menu |
| 4 | `get_document {"name":"menu_food.txt"}` | full food menu | food done → look up allergies |
| 5 | `search {"query":"allergy","source":"allergens.txt"}` | NUTS, EGGS, WITHOUT ANIMAL PRODUCTS, KITCHEN | all parts covered → answer |
| 6 | final answer | — | stop |

The final answer listed **confirmed** facts, each with a source (terrace for dogs, full food menu, nut, egg and plant-based notes, shared kitchen surface). Under **not covered** it said: *"Whether cats are allowed on the outdoor terrace or inside the café; the documents only mention dogs and assistance animals."* It did not stretch the dog rule to cover cats.

**Other runs.** *Stops early:* "What time do you close on Sunday?" took one search and finished at 17:00 (3 iterations). *Multiple dependent calls:* "Who founded the café?" went `list_documents` → `search(story.txt)` → "Mira Halloran, spring 2016". This is the question one-shot RAG could not answer. *Safeguards* (`--faults`, scripted LLM): premature answer → unknown tool → broken JSON → missing argument → missing file → valid call → repeated call → final answer. Every error was handled without a crash. `--max-steps 2` produced the safe stop message.

**One-shot vs ReAct.** One-shot (Part C) makes one decision and one tool call, then answers. If that first choice is poor, the answer is poor, as the founder question showed. ReAct puts the decision inside a loop: each observation goes back into the context, so the model can notice a gap ("no mention of cats") and act on it before answering. Reasoning happens in the LLM call, action in the app's MCP call, and observation in the appended tool message.

**Limitation and fix.** The context grows with every iteration, because every observation stays in the history. The agent also spends a step on `list_documents` almost every time. Fixes: summarise or drop old observations once they have been used, and put the file/section list straight into the system prompt so no discovery call is needed. A smaller local model would also pick tools less reliably; a router that maps each sub-question to a likely `source` filter would help there.

## 6. Reproducibility

`uv sync` → `uv run rag-index` → run `steps/01…05`. `uv run pytest` runs 18 offline tests covering the indexer, the MCP tools and every path through the ReAct loop with a fake LLM, and all of them pass. The full terminal outputs and JSON traces are in `traces/`.
