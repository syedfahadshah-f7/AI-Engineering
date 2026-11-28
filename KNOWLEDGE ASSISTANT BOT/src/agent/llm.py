"""
LLM helper

One OpenAI-compatible client works for both providers:
    Groq   (cloud)  https://api.groq.com/openai/v1
    Ollama (local)  http://localhost:11434/v1

So the rest of the code never cares which one is running.
"""

import os
import sys
import time

from openai import (APIConnectionError, APITimeoutError, BadRequestError, OpenAI,
                    RateLimitError)

from server.config import CONFIG, LLM_DEFAULTS

_client: OpenAI | None = None


def provider() -> str:
    return CONFIG["llm_provider"].lower()


def model_name() -> str:
    return CONFIG["llm_model"] or LLM_DEFAULTS[provider()]["model"]


def get_client() -> OpenAI:
    """Create the client once. Groq needs a key; Ollama ignores it."""
    global _client
    if _client is None:
        p = provider()
        if p not in LLM_DEFAULTS:
            sys.exit(f"Unknown LLM_PROVIDER '{p}'. Use 'groq' or 'ollama'.")
        api_key = os.environ.get("GROQ_API_KEY") if p == "groq" else "ollama"
        if not api_key:
            sys.exit("GROQ_API_KEY is not set. Put it in .env or set LLM_PROVIDER=ollama.")
        _client = OpenAI(base_url=LLM_DEFAULTS[p]["base_url"], api_key=api_key)
    return _client


def chat(messages: list[dict], tools: list[dict] | None = None,
         json_mode: bool = False, temperature: float = 0.0):
    """
    One call to the LLM. Returns the assistant message object.

    tools      -> native tool calling (used in Part C)
    json_mode  -> force a JSON object reply (used by the ReAct agent in Part D)
    """
    kwargs = {"model": model_name(), "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    # Retry transient problems (rate limits, network, a model reply the API
    # rejects such as invalid JSON in json mode). Real bugs still raise.
    for attempt in range(3):
        try:
            return get_client().chat.completions.create(**kwargs).choices[0].message
        except (RateLimitError, APIConnectionError, APITimeoutError, BadRequestError) as e:
            if attempt == 2:
                raise
            print(f"  (LLM call failed: {type(e).__name__}, retrying...)", file=sys.stderr)
            time.sleep(2 * (attempt + 1))


def mcp_tools_to_openai(mcp_tools: list) -> list[dict]:
    """
    Repack MCP tool definitions into the function-calling format LLM APIs expect.

    MCP:     Tool(name, description, input_schema)
    OpenAI:  {"type": "function", "function": {"name", "description", "parameters"}}
    """
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]
