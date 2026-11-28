"""The MCP tools, called directly on the server object (no subprocess)."""

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from server.main import mcp


async def _text(name, args):
    result = await mcp.call_tool(name, args)
    return result.content[0].text


async def test_three_tools_are_exposed():
    names = {t.name for t in await mcp.list_tools()}
    assert names == {"search", "list_documents", "get_document"}


async def test_search_finds_the_right_section():
    text = await _text("search", {"query": "Can I bring my dog?", "top_k": 1})
    assert "faq.txt" in text and "ANIMALS" in text


async def test_search_matches_meaning_not_words():
    text = await _text("search", {"query": "is it okay to come with my puppy", "top_k": 1})
    assert "ANIMALS" in text


async def test_search_metadata_filter():
    text = await _text("search", {"query": "milk", "top_k": 3, "source": "allergens.txt"})
    assert "menu_drinks.txt" not in text and text.count("allergens.txt") == 3


async def test_list_documents_shows_sections():
    text = await _text("list_documents", {})
    assert "faq.txt:" in text and "ANIMALS" in text


async def test_get_document_returns_whole_file():
    text = await _text("get_document", {"name": "menu_food.txt"})
    assert text.startswith("The Wandering Kettle - Food Menu")


@pytest.mark.parametrize("name,args", [
    ("get_document", {"name": "nope.txt"}),
    ("search", {"query": "x", "top_k": 50}),
    ("search", {"query": "x", "source": "nope.txt"}),
])
async def test_bad_input_is_a_tool_error(name, args):
    with pytest.raises(ToolError):
        await mcp.call_tool(name, args)
