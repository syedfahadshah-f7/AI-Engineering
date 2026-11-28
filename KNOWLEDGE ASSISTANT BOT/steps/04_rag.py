"""
Part C - Step 4: LLM + RAG through MCP (one-shot tool use)

    uv run python steps/04_rag.py                 # 6 café questions + 1 unanswerable
    uv run python steps/04_rag.py --ask "..."     # your own question
    uv run python steps/04_rag.py --naive         # unanswerable question, starter prompt vs guarded prompt

For every question the sequence is:
    [1] user question
    [2] LLM tool decision      (LLM gets the question + MCP tool definitions)
    [3] MCP tool invocation    (the APP calls tools/call - the LLM never runs code)
    [4] retrieved context      (passages come back from ChromaDB via the server)
    [5] LLM response           (LLM writes the answer from that context only)

This is ONE tool call per question. Part D turns it into a loop.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from server.quiet import quiet_logs  # noqa: E402

quiet_logs()

from agent import llm  # noqa: E402
from client.connection import mcp_session  # noqa: E402

from _questions import RAG_QUESTIONS, UNANSWERABLE  # noqa: E402

NOT_FOUND = "Sorry, I don't have that information in the café documents."

# Safeguard 1 (prompt level): answer only from context, fixed refusal sentence, cite sources.
GUARDED_SYSTEM = f"""You are the question-answering assistant of the café "The Wandering Kettle".
Use the search tool to look things up. Answer ONLY from the passages the tool returns.
- If the passages do not contain the answer, say exactly: "{NOT_FOUND}"
  You may then mention closely related facts that ARE in the passages.
- Never guess prices, times, menu items or policies.
- Keep it short and cite in plain text like (faq.txt > ANIMALS)."""

# The starter's original style, for comparison only.
NAIVE_SYSTEM = "You are a helpful assistant for a café. Use the search tool if useful."


def show(tag: str, text: str) -> None:
    print(f"  {tag:<24} {text}")


async def ask(session, tools: list[dict], question: str, system: str) -> str:
    print("\n" + "=" * 76)
    show("[1] user question", question)

    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]

    # ---- [2] LLM decides whether / how to call a tool ------------------------
    decision = llm.chat(messages, tools=tools)
    calls = decision.tool_calls or []
    if calls:
        name = calls[0].function.name
        args = json.loads(calls[0].function.arguments or "{}")
        show("[2] LLM tool decision", f"{name}({json.dumps(args)})")
    else:
        # Safeguard 2 (application level): never answer café questions without
        # evidence. If the model skipped the tool, the app searches anyway.
        name, args = "search", {"query": question, "top_k": 3}
        show("[2] LLM tool decision", "no tool chosen -> app forces search() as a safeguard")

    # ---- [3] the application executes the call over MCP ---------------------
    show("[3] MCP tool invocation", f"session.call_tool({name!r}, {args})")
    result = await session.call_tool(name, args)
    context = "\n".join(c.text for c in result.content if getattr(c, "text", None))

    # ---- [4] what came back ----------------------------------------------
    hits = [l for l in context.splitlines() if l.startswith("[") and "source:" in l]
    show("[4] retrieved context", f"{len(context)} chars, is_error={result.is_error}")
    for h in hits:
        print(f"  {'':<24}   {h}")

    # ---- [5] LLM writes the answer from the tool result ---------------------
    #      A fresh prompt: system rules + retrieved passages + the question.
    answer_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"[Reference passages]\n{context}\n\n[Question]\n{question}"},
    ]
    answer = (llm.chat(answer_messages).content or "").strip()
    print("  [5] LLM response:")
    for line in answer.splitlines():
        print(f"      {line}")
    return answer


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", help="ask one question of your own")
    parser.add_argument("--naive", action="store_true", help="compare starter-style prompt vs guarded prompt")
    opts = parser.parse_args()

    print(f"LLM: {llm.provider()} / {llm.model_name()}")
    async with mcp_session() as session:
        mcp_tools = (await session.list_tools()).tools
        tools = llm.mcp_tools_to_openai(mcp_tools)
        print(f"MCP tools offered to the LLM: {[t.name for t in mcp_tools]}")

        if opts.ask:
            await ask(session, tools, opts.ask, GUARDED_SYSTEM)
        elif opts.naive:
            print("\n### Unanswerable question - NAIVE prompt (starter style)")
            await ask(session, tools, UNANSWERABLE, NAIVE_SYSTEM)
            print("\n### Same question - GUARDED prompt")
            await ask(session, tools, UNANSWERABLE, GUARDED_SYSTEM)
        else:
            for q in RAG_QUESTIONS:
                await ask(session, tools, q, GUARDED_SYSTEM)
            print("\n### Question whose answer is NOT in the documents")
            answer = await ask(session, tools, UNANSWERABLE, GUARDED_SYSTEM)
            flagged = NOT_FOUND.lower()[:40] in answer.lower()
            print(f"\n  -> assistant admitted the information is missing: {flagged}")


if __name__ == "__main__":
    asyncio.run(main())
