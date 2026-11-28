"""Chunking + indexing (Part A)."""

from server.indexer import split_into_sections


def test_both_collections_are_built(built_index):
    assert built_index["documents"] == 7
    assert built_index["chunks"] > built_index["documents"]


def test_sections_are_split_at_capital_headings():
    text = "The Cafe - FAQ\n\nANIMALS\n\nDogs ok.\n\nPAYMENT\n\nCash only."
    chunks = split_into_sections("faq.txt", text)
    assert [c["metadata"]["section"] for c in chunks] == ["ANIMALS", "PAYMENT"]
    assert chunks[0]["id"] == "faq.txt#0"
    assert chunks[0]["text"].startswith("The Cafe - FAQ > ANIMALS")   # title kept for context


def test_menu_lines_are_not_headings():
    text = "Menu\n\nESPRESSO BAR\n\nEspresso - $2.80\nMocha - $4.60"
    chunks = split_into_sections("menu.txt", text)
    assert len(chunks) == 1 and "Mocha - $4.60" in chunks[0]["text"]
