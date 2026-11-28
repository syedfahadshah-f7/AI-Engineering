"""
Part D - Step 5: the iterative ReAct agent

    uv run python steps/05_react_agent.py                 # the challenge request (cat + outside + food + allergy)
    uv run python steps/05_react_agent.py --simple        # a one-fact question: stops after one tool call
    uv run python steps/05_react_agent.py --ask "..."     # your own question
    uv run python steps/05_react_agent.py --faults        # scripted bad decisions -> shows every safeguard
    uv run python steps/05_react_agent.py --max-steps 2   # watch the max-iteration safe stop

Each iteration prints:
    THOUGHT      the LLM's reasoning           (Reason)
    ACTION/ARGS  the tool it picked            (Act - executed by THIS app via MCP)
    OBSERVATION  what the tool returned        (Observe - fed back into the history)
The full trace is saved to traces/ as JSON for the report.
"""

import argparse
import asyncio
import json
import sys
import textwrap
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from server.quiet import quiet_logs  # noqa: E402

quiet_logs()

from agent import llm, react  # noqa: E402
from client.connection import mcp_session  # noqa: E402

from _questions import CHALLENGE  # noqa: E402

TRACES = Path(__file__).parent.parent / "traces"
SIMPLE = "What time do you close on Sunday?"


def print_step(step: react.Step) -> None:
    badge = {"ok": "", "final": "  [FINAL ANSWER]"}.get(step.status, f"  [{step.status.upper()}]")
    print(f"\n--- iteration {step.n}{badge} " + "-" * 40)
    if step.thought:
        print(textwrap.fill(step.thought, 96, initial_indent="  THOUGHT     : ", subsequent_indent=" " * 16))
    if step.action == react.FINAL and step.status != "final":
        print("  ACTION      : tried to give a final answer")
        print(f"  APP CHECK   : {step.observation}")
    elif step.action != react.FINAL:
        print(f"  ACTION      : {step.action}")
        print(f"  ARGS        : {json.dumps(step.args, ensure_ascii=False)}")
        obs = step.observation.strip().splitlines()
        print(f"  OBSERVATION : {obs[0] if obs else ''}")
        for line in obs[1:7]:
            print(f"                {line}")
        if len(obs) > 7:
            print(f"                ... ({len(obs) - 7} more lines)")
    else:
        print("  ACTION      : final_answer  -> the loop stops")


async def run(question: str, max_steps: int, label: str) -> None:
    print("=" * 76)
    print(f"QUESTION: {question}")
    print(f"LLM: {llm.provider()} / {llm.model_name()}   max_steps={max_steps}")
    print("=" * 76)
    async with mcp_session() as session:
        started = time.time()
        result = await react.run_agent(question, session, max_steps=max_steps, on_step=print_step)

    print("\n" + "=" * 76)
    print(f"FINAL ANSWER  (stopped by: {result.stopped_by}, {len(result.steps)} iterations, "
          f"{time.time() - started:.1f}s)")
    print("=" * 76)
    print(result.answer)

    TRACES.mkdir(exist_ok=True)
    out = TRACES / f"react_{label}.json"
    out.write_text(json.dumps({"question": result.question, "stopped_by": result.stopped_by,
                               "answer": result.answer, "steps": [asdict(s) for s in result.steps]},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n(trace saved to traces/{out.name})")


def install_scripted_llm() -> None:
    """Replace the LLM with scripted replies that make every kind of mistake."""
    from types import SimpleNamespace as NS

    def call(i, name, raw_args):
        return NS(id=f"call_{i}", function=NS(name=name, arguments=raw_args))

    def msg(content, *calls):
        return NS(content=content, tool_calls=list(calls) or None, reasoning=None)

    script = iter([
        msg("Answer straight away from memory.  Cats are fine everywhere!"),                    # premature stop
        msg("I'll book a table.", call(1, "book_table", '{"people": 2}')),                        # unknown tool
        msg("Search, but with broken JSON.", call(2, "search", '{"query": "pets", ')),            # malformed JSON
        msg("Search with wrong argument types.", call(3, "search", '{"top_k": "three"}')),        # missing/typed args
        msg("Read a file that does not exist.", call(4, "get_document", '{"name": "menu.txt"}')),  # tool error
        msg("Search for the pet policy.", call(5, "search", '{"query": "pets", "top_k": 1}')),     # good call
        msg("Search again, identically.", call(6, "search", '{"query": "pets", "top_k": 1}')),     # repeated call
        msg("Confirmed by the café documents:\n- Dogs are welcome on the terrace (source: faq.txt > ANIMALS)\n"
            "Not covered by the documents:\n- Cats are not mentioned; please ask the café."),
    ])
    llm.chat = lambda *a, **k: next(script)
    llm.provider = lambda: "scripted"
    llm.model_name = lambda: "fake LLM that makes every mistake on purpose"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ask")
    p.add_argument("--simple", action="store_true")
    p.add_argument("--faults", action="store_true")
    p.add_argument("--max-steps", type=int, default=react.MAX_STEPS)
    a = p.parse_args()

    if a.faults:
        install_scripted_llm()
        asyncio.run(run("(scripted) Can I bring my pet?", 8, "faults"))
    elif a.simple:
        asyncio.run(run(SIMPLE, a.max_steps, "simple"))
    elif a.ask:
        asyncio.run(run(a.ask, a.max_steps, "custom"))
    else:
        label = "challenge" if a.max_steps == react.MAX_STEPS else f"challenge_max{a.max_steps}"
        asyncio.run(run(CHALLENGE, a.max_steps, label))


if __name__ == "__main__":
    main()
