"""
Iterative ReAct agent (Part D)

The loop is written out by hand on purpose - no framework hides it:

    while steps < MAX_STEPS:
        decision = ask_llm(messages, available_tools)      # REASON
        if decision is final_answer:
            return decision
        result = execute_selected_mcp_tool(decision)       # ACT  (the APP runs it)
        messages += [tool_call, tool_result]               # OBSERVE
    return safe_stop_message

How the LLM "chooses an action": we send the MCP tool definitions with every
request (native tool calling). The reply either
    - contains tool_calls  -> it wants a tool, with these arguments
    - contains only text   -> that text is its final answer
The LLM never executes anything; this file validates the choice and makes the
real MCP call.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from agent import llm

MAX_STEPS = 6
MAX_OBSERVATION_CHARS = 2500        # cap each observation so the context can't explode
EVIDENCE_TOOLS = {"search", "get_document"}   # tools that return actual document content
FINAL = "final_answer"

SYSTEM_PROMPT = """You are the assistant for the café "The Wandering Kettle".
You know NOTHING about this café yourself. Every fact must come from its documents,
which you can only read through the tools.

How to work:
- Split a multi-part question into its parts and look up EACH part with its own tool call.
- Before each tool call, write one short sentence saying what is still missing.
- Read every tool result before deciding the next step. Never repeat an identical call.
- list_documents only shows file and section NAMES, not their content. Never answer from names.
- If a result is weak or off-topic, rephrase the query or read the whole file with get_document.
- Stop calling tools only when every part is confirmed by a document or clearly not covered.

Final answer (plain text, no tool call):
- Use only facts that appear in tool results. Never invent menu items, prices or policies.
- Something close but different is NOT confirmed (a rule about dogs is not a rule about cats).
- Use exactly this layout:
Confirmed by the café documents:
- <fact> (source: <file> > <SECTION>)
Not covered by the documents:
- <what could not be confirmed, and suggest asking the café directly>"""


@dataclass
class Step:
    """One iteration of the loop, kept for the printed and saved trace."""
    n: int
    thought: str = ""
    action: str = ""
    args: dict | None = None
    observation: str = ""
    status: str = "ok"
    # status values: ok | final | unknown_tool | bad_args | tool_error | repeated
    #                | premature_stop | unsupported_citation


@dataclass
class AgentResult:
    question: str
    answer: str = ""
    steps: list[Step] = field(default_factory=list)
    stopped_by: str = "final_answer"      # or "max_steps"


# =============================================================================
# Helpers
# =============================================================================

_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "null": type(None)}


def validate_args(schema: dict, args) -> str | None:
    """Small JSON-schema check: object, required keys, no unknown keys, basic types."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return f"missing required argument(s): {missing}"
    unknown = [k for k in args if k not in props]
    if unknown:
        return f"unknown argument(s): {unknown}. Allowed: {list(props)}"
    for key, value in args.items():
        spec = props[key]
        allowed = [spec["type"]] if "type" in spec else [s.get("type") for s in spec.get("anyOf", [])]
        py_types = []
        for name in allowed:
            t = _JSON_TYPES.get(name)
            py_types += list(t) if isinstance(t, tuple) else [t] if t else []
        if py_types and (not isinstance(value, tuple(py_types)) or (isinstance(value, bool) and bool not in py_types)):
            return f"argument '{key}' should be {' or '.join(allowed)}, got {type(value).__name__} ({value!r})"
    return None


def get_thought(message) -> str:
    """The model's reasoning: the provider's reasoning field, else its visible text."""
    # gpt-oss (Groq) and qwen3 (Ollama) return their reasoning in a separate field.
    text = getattr(message, "reasoning", None) or ""
    if not text and message.tool_calls:
        text = message.content or ""
    text = " ".join(str(text).split())
    return text if len(text) <= 400 else text[:400] + " ..."


def cited_files(answer: str) -> set[str]:
    return set(re.findall(r"[\w-]+\.txt", answer))


def _shorten(text: str) -> str:
    if len(text) <= MAX_OBSERVATION_CHARS:
        return text
    return text[:MAX_OBSERVATION_CHARS] + f"\n...[cut, {len(text) - MAX_OBSERVATION_CHARS} more chars]"


# =============================================================================
# The loop
# =============================================================================

async def run_agent(question: str, session, max_steps: int = MAX_STEPS,
                    on_step: Callable[[Step], None] | None = None) -> AgentResult:
    """
    session : an initialised MCP ClientSession - the app executes tools through it
    on_step : optional callback after each iteration (used to print the trace live)
    """
    mcp_tools = (await session.list_tools()).tools              # discovery (tools/list)
    tools_by_name = {t.name: t for t in mcp_tools}
    llm_tools = llm.mcp_tools_to_openai(mcp_tools)

    # The history. Every iteration appends the LLM's decision + the tool results.
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    result = AgentResult(question=question)
    seen_calls: set[str] = set()
    evidence_files: set[str] = set()     # files whose CONTENT we actually observed
    pushed_back = False

    def record(step: Step) -> None:
        result.steps.append(step)
        if on_step:
            on_step(step)

    for n in range(1, max_steps + 1):
        # ---- REASON: the LLM looks at the whole history and decides ------------
        message = llm.chat(messages, tools=llm_tools)
        thought = get_thought(message)
        calls = message.tool_calls or []

        # ---- No tool call = the LLM wants to stop and answer ----------------
        if not calls:
            answer = (message.content or "").strip()
            step = Step(n=n, thought=thought, action=FINAL)
            unsupported = cited_files(answer) - evidence_files

            # Safeguards on stopping (each applied once, then we trust the model):
            if not evidence_files and not pushed_back:
                step.status, pushed_back = "premature_stop", True
                step.observation = ("You have not read any document content yet. Use search or "
                                    "get_document for each part of the question before answering.")
            elif unsupported and not pushed_back:
                step.status, pushed_back = "unsupported_citation", True
                step.observation = (f"You cited {sorted(unsupported)} but never read their content "
                                    f"(only {sorted(evidence_files) or 'nothing'}). Look them up or remove those claims.")
            else:
                step.status = "final"
                result.answer = answer
                record(step)
                return result

            messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": f"[Agent check] {step.observation}"})
            record(step)
            continue

        # ---- ACT: the APPLICATION executes every tool the LLM asked for -------
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in calls],
        })
        for i, call in enumerate(calls):
            step = Step(n=n, thought=thought if i == 0 else "(same turn, parallel call)",
                        action=call.function.name)
            try:
                step.args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as e:
                step.args = {"_raw": call.function.arguments}
                step.status = "bad_args"
                step.observation = f"ERROR: arguments were not valid JSON ({e.msg}). Send a JSON object."

            if step.status == "ok":
                if step.action not in tools_by_name:
                    step.status = "unknown_tool"
                    step.observation = (f"ERROR: there is no tool called '{step.action}'. "
                                        f"Available tools: {list(tools_by_name)}")
                elif (problem := validate_args(tools_by_name[step.action].input_schema, step.args)):
                    step.status = "bad_args"
                    step.observation = f"ERROR: malformed arguments for {step.action}: {problem}"
                else:
                    signature = f"{step.action}:{json.dumps(step.args, sort_keys=True)}"
                    if signature in seen_calls:
                        step.status = "repeated"
                        step.observation = ("NOTE: you already made exactly this call; its result is above. "
                                            "Use it, try a different query, or answer.")
                    else:
                        seen_calls.add(signature)
                        try:
                            tool_result = await session.call_tool(step.action, step.args)   # MCP tools/call
                            text = "\n".join(c.text for c in tool_result.content if getattr(c, "text", None))
                            if tool_result.is_error:
                                step.status = "tool_error"
                                step.observation = f"TOOL ERROR: {text}"
                            else:
                                step.observation = _shorten(text)
                                if step.action in EVIDENCE_TOOLS:
                                    evidence_files |= cited_files(text) or {step.args.get("name", "")}
                        except Exception as e:           # server crashed / transport problem
                            step.status = "tool_error"
                            step.observation = f"TOOL ERROR: {type(e).__name__}: {e}"

            # ---- OBSERVE: the result goes back into the history -----------------
            messages.append({"role": "tool", "tool_call_id": call.id, "content": step.observation})
            record(step)

    # ---- Safety net: out of iterations ----------------------------------------
    result.stopped_by = "max_steps"
    result.answer = (f"I stopped after {max_steps} iterations without enough confirmed evidence to "
                     f"answer safely. Documents I did read: {sorted(evidence_files) or 'none'}. "
                     "Please check with the café directly.")
    return result
