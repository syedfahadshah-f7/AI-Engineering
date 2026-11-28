"""
Interactive chat with the café assistant (the finished product)

    uv run rag-client            # ReAct agent, shows each iteration
    uv run rag-client --quiet    # answers only

Connects to the MCP server once, then every question goes through the
iterative ReAct agent from Part D.
"""

import argparse
import asyncio

from server.quiet import quiet_logs

quiet_logs()

from agent import llm, react  # noqa: E402
from client.connection import mcp_session  # noqa: E402


def print_step(step: react.Step) -> None:
    if step.action == react.FINAL and step.status == "final":
        return
    if step.action == react.FINAL:
        print(f"   [{step.n}] (answer rejected by app check: {step.status})")
        return
    status = "" if step.status == "ok" else f"  <- {step.status}"
    print(f"   [{step.n}] {step.action}({step.args}){status}")


async def chat(quiet: bool) -> None:
    print("=== The Wandering Kettle assistant ===")
    print(f"LLM: {llm.provider()} / {llm.model_name()}   (type 'quit' to leave)\n")
    async with mcp_session() as session:
        tools = (await session.list_tools()).tools
        print(f"Connected to MCP server. Tools: {[t.name for t in tools]}\n")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            if question.lower() in ("quit", "exit"):
                break
            result = await react.run_agent(question, session, on_step=None if quiet else print_step)
            print(f"\nAssistant:\n{result.answer}\n")
    print("Bye.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quiet", action="store_true")
    asyncio.run(chat(p.parse_args().quiet))


if __name__ == "__main__":
    main()
