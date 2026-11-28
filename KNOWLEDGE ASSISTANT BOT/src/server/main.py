"""
The MCP server

Exposes three tools over ChromaDB, spoken as JSON-RPC 2.0 over stdio:

    search(query, top_k, source)   semantic search over the café sections
    list_documents()               which files (and sections) exist
    get_document(name)             one whole file by exact name

MCP itself only describes and transports these calls. The real work
(embedding + vector search) happens in the plain Python below.

Debug:  set RAG_DEBUG=1 to log what the server does to stderr.
"""

import os
import sys

from server.quiet import quiet_logs

quiet_logs()  # must run before the ML libraries are imported

import chromadb  # noqa: E402
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from server.config import CONFIG  # noqa: E402

DEBUG = os.environ.get("RAG_DEBUG", "").lower() in ("1", "true", "yes")


def debug_log(message: str) -> None:
    """stdout is the JSON-RPC wire, so logs MUST go to stderr."""
    if DEBUG:
        print(f"[DEBUG] {message}", file=sys.stderr)


mcp = MCPServer("wandering-kettle-rag", log_level="WARNING")
quiet_logs()  # again, after MCPServer set up its own log handler

EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(model_name=CONFIG["embedding_model"])
E5_QUERY_PREFIX = "query: "
E5_DOCUMENT_PREFIX = "passage: "

_client = None
_collections: dict = {}


def get_collection(name: str):
    """Open a ChromaDB collection lazily (first call only), then reuse it."""
    global _client
    if name not in _collections:
        if _client is None:
            _client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
        _collections[name] = _client.get_collection(name, embedding_function=EMBEDDING_FUNCTION)
        debug_log(f"opened collection '{name}'")
    return _collections[name]


def run_search(query: str, top_k: int = 3, source: str | None = None,
               collection_name: str | None = None) -> list[dict]:
    """
    The underlying retrieval logic, with no MCP involved.
    Returns [{"source", "section", "distance", "text"}, ...] closest first.
    """
    collection = get_collection(collection_name or CONFIG["search_collection"])
    where = {"source": source} if source else None   # metadata filter
    results = collection.query(
        query_texts=[E5_QUERY_PREFIX + query],
        n_results=top_k,
        where=where,
    )
    hits = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0],
                               results["distances"][0]):
        hits.append({
            "source": meta.get("source", "unknown"),
            "section": meta.get("section", ""),
            "distance": round(float(dist), 3),
            "text": doc.removeprefix(E5_DOCUMENT_PREFIX),
        })
    return hits


# =============================================================================
# MCP tools. The docstring + type hints become the tool definition the LLM reads.
# =============================================================================

@mcp.tool()
def search(query: str, top_k: int = 3, source: str | None = None) -> str:
    """
    Semantic search over the documents of the café "The Wandering Kettle".

    Use this for any question about the menu, prices, opening hours, location,
    pets/animals, seating, wifi, payment, allergies and dietary needs, staff
    rules, or the history of the café. Ask about ONE topic per call.

    Args:
        query: What to look for, e.g. "can I bring a dog" or "nut allergy"
        top_k: How many sections to return, 1 to 8 (default 3)
        source: Optional exact file name to search inside, e.g. "allergens.txt"

    Returns:
        Matching sections with source file, section name and distance
        (smaller distance = closer match).
    """
    debug_log(f"search(query={query!r}, top_k={top_k}, source={source!r})")

    if not query or not query.strip():
        raise ToolError("query must be a non-empty string")
    if not 1 <= int(top_k) <= 8:
        raise ToolError("top_k must be between 1 and 8")
    if source and source not in get_collection(CONFIG["whole_collection"]).get()["ids"]:
        raise ToolError(f"unknown source '{source}'. Call list_documents to see valid names.")

    hits = run_search(query, int(top_k), source)
    if not hits:
        return "No matching passages were found."

    blocks = [
        f"[{i}] source: {h['source']} | section: {h['section']} | distance: {h['distance']:.2f}\n{h['text']}"
        for i, h in enumerate(hits, 1)
    ]
    return "\n\n".join(blocks)


@mcp.tool()
def list_documents() -> str:
    """
    List the café document files and the section headings inside each one.

    Use this to discover what information exists before searching or
    before calling get_document.
    """
    debug_log("list_documents()")
    chunks = get_collection(CONFIG["chunk_collection"]).get(include=["metadatas"])
    by_file: dict[str, list[str]] = {}
    for meta in sorted(chunks["metadatas"], key=lambda m: (m["source"], m["chunk"])):
        by_file.setdefault(meta["source"], []).append(meta["section"])
    return "\n".join(f"{name}: {', '.join(sections)}" for name, sections in by_file.items())


@mcp.tool()
def get_document(name: str) -> str:
    """
    Return one café document in full, by its exact file name (e.g. "faq.txt").

    Use this when you already know which file you need. To find something
    by meaning, use search instead.
    """
    debug_log(f"get_document(name={name!r})")
    result = get_collection(CONFIG["whole_collection"]).get(ids=[name])
    if not result["documents"]:
        # Raised errors come back to the client as an MCP result with isError=true.
        raise ToolError(f"There is no document named '{name}'. Call list_documents first.")
    return result["documents"][0].removeprefix(E5_DOCUMENT_PREFIX)


if __name__ == "__main__":
    debug_log(f"MCP server starting, ChromaDB at {CONFIG['chroma_path']}")
    mcp.run()  # start speaking JSON-RPC over stdio
