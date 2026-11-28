"""
The ReAct loop, with a scripted fake LLM and the real MCP server object.
No network or API key needed.
"""

from types import SimpleNamespace as NS

import pytest

from agent import react
from server.main import mcp


class InProcessSession:
    """Looks like an MCP ClientSession but calls the server object directly."""

    async def list_tools(self):
        return NS(tools=await mcp.list_tools())

    async def call_tool(self, name, args):
        try:
            return await mcp.call_tool(name, args)
        except Exception as e:          # the real stdio server turns these into is_error results
            return NS(is_error=True, content=[NS(text=str(e))])


def call(i, name, raw):
    return NS(id=f"c{i}", function=NS(name=name, arguments=raw))


def msg(content="", *calls):
    return NS(content=content, tool_calls=list(calls) or None, reasoning=None)


@pytest.fixture
def scripted(monkeypatch):
    def install(*replies):
        it = iter(replies)
        monkeypatch.setattr(react.llm, "chat", lambda *a, **k: next(it))
    return install


async def test_multiple_tool_calls_then_answer(scripted):
    scripted(
        msg("pets?", call(1, "search", '{"query": "pets", "top_k": 1}')),
        msg("food?", call(2, "get_document", '{"name": "menu_food.txt"}')),
        msg("Confirmed: dogs on terrace (source: faq.txt > ANIMALS), menu in menu_food.txt"),
    )
    result = await react.run_agent("cat + food?", InProcessSession())
    assert result.stopped_by == "final_answer"
    assert [s.action for s in result.steps] == ["search", "get_document", "final_answer"]
    assert "Dogs are welcome" in result.steps[0].observation


async def test_errors_are_fed_back_not_raised(scripted):
    scripted(
        msg("", call(1, "book_table", "{}")),
        msg("", call(2, "search", '{"query": ')),
        msg("", call(3, "search", '{"top_k": 2}')),
        msg("", call(4, "get_document", '{"name": "nope.txt"}')),
        msg("", call(5, "search", '{"query": "dog", "top_k": 1}')),
        msg("", call(6, "search", '{"query": "dog", "top_k": 1}')),
        msg("Dogs on terrace (source: faq.txt > ANIMALS)"),
    )
    result = await react.run_agent("dog?", InProcessSession(), max_steps=8)
    statuses = [s.status for s in result.steps]
    assert statuses == ["unknown_tool", "bad_args", "bad_args", "tool_error", "ok", "repeated", "final"]


async def test_answer_without_evidence_is_pushed_back(scripted):
    scripted(
        msg("Cats are welcome everywhere."),                         # no evidence yet -> rejected
        msg("", call(1, "search", '{"query": "animals", "top_k": 1}')),
        msg("Only dogs and assistance animals are mentioned (source: faq.txt > ANIMALS)"),
    )
    result = await react.run_agent("cat?", InProcessSession())
    assert result.steps[0].status == "premature_stop"
    assert result.steps[-1].status == "final"


async def test_citing_an_unread_file_is_pushed_back(scripted):
    scripted(
        msg("", call(1, "search", '{"query": "dog", "top_k": 1}')),
        msg("Dogs ok (faq.txt). Vegan food exists (allergens.txt)."),     # allergens.txt never read
        msg("", call(2, "search", '{"query": "vegan", "source": "allergens.txt", "top_k": 1}')),
        msg("Dogs ok (faq.txt). Vegan food exists (allergens.txt)."),
    )
    result = await react.run_agent("dog + vegan?", InProcessSession())
    assert result.steps[1].status == "unsupported_citation"
    assert result.stopped_by == "final_answer"


async def test_max_steps_gives_safe_stop(scripted):
    scripted(*[msg("", call(i, "search", f'{{"query": "q{i}", "top_k": 1}}')) for i in range(10)])
    result = await react.run_agent("loop forever", InProcessSession(), max_steps=3)
    assert result.stopped_by == "max_steps"
    assert "stopped after 3 iterations" in result.answer


def test_validate_args():
    schema = {"properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}
    assert react.validate_args(schema, {"query": "x", "top_k": 2}) is None
    assert "missing" in react.validate_args(schema, {"top_k": 2})
    assert "unknown" in react.validate_args(schema, {"query": "x", "colour": "red"})
    assert "should be integer" in react.validate_args(schema, {"query": "x", "top_k": "2"})
    assert "should be integer" in react.validate_args(schema, {"query": "x", "top_k": True})
