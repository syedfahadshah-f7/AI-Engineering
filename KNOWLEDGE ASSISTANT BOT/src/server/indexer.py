"""
The indexer

Reads the café text files and stores them in ChromaDB twice:

  1. "documents" collection - one vector per WHOLE file (starter baseline)
  2. "chunks" collection    - one vector per SECTION, with metadata
                              (our Part A.5 retrieval improvement)

Run:  uv run rag-index
"""

import re
from pathlib import Path

from server.quiet import quiet_logs

quiet_logs()  # keep the output clean; must run before the ML imports

import chromadb  # noqa: E402
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # noqa: E402

from server.config import CONFIG  # noqa: E402

EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(model_name=CONFIG["embedding_model"])

# E5 models are trained with these markers. Stored text gets "passage: ",
# questions get "query: ". Skipping them noticeably hurts ranking.
E5_DOCUMENT_PREFIX = "passage: "

# A section heading in these files is a short line written in CAPITALS,
# e.g. "WITHOUT MILK" or "CAN I STAY AND WORK?"
HEADING = re.compile(r"^[A-Z][A-Z0-9 ,'&?/-]{2,}$")


# =============================================================================
# Loading
# =============================================================================

def load_text_files(documents_path: Path) -> list[dict]:
    """Read every .txt file. Returns [{"filename": ..., "content": ...}, ...]."""
    files = []
    for txt_file in sorted(documents_path.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        files.append({"filename": txt_file.name, "content": content})
        print(f"  read: {txt_file.name} ({len(content)} chars)")
    return files


# =============================================================================
# Chunking (the improvement)
# =============================================================================

def split_into_sections(filename: str, content: str) -> list[dict]:
    """
    Split one file into sections at its CAPITALISED headings.

    Each chunk keeps the document title in front of it, so a chunk like
    "WITHOUT MILK ..." still says it belongs to the allergy notes.
    """
    lines = content.strip().splitlines()
    title = lines[0].strip() if lines else filename

    sections, current_heading, current_lines = [], "INTRO", []
    for line in lines[1:]:
        stripped = line.strip()
        if HEADING.match(stripped):
            if any(l.strip() for l in current_lines):
                sections.append((current_heading, current_lines))
            current_heading, current_lines = stripped, []
        else:
            current_lines.append(line)
    if any(l.strip() for l in current_lines):
        sections.append((current_heading, current_lines))

    chunks = []
    for i, (heading, body) in enumerate(sections):
        text = f"{title} > {heading}\n" + "\n".join(body).strip()
        chunks.append({
            "id": f"{filename}#{i}",
            "text": text,
            "metadata": {"source": filename, "section": heading, "chunk": i},
        })
    return chunks


# =============================================================================
# Building the collections
# =============================================================================

def _fresh_collection(client, name: str):
    """Drop a collection if it exists and create it again (ids would clash otherwise)."""
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    return client.create_collection(name=name, embedding_function=EMBEDDING_FUNCTION)


def index_documents(documents_path: Path, chroma_path: Path) -> dict:
    """Build both collections. Returns how many items went into each."""
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    if not files:
        print("Warning: no text files found")
        return {"documents": 0, "chunks": 0}

    client = chromadb.PersistentClient(path=str(chroma_path))

    # -- Baseline: one file = one vector ------------------------------------
    print("\n[2] Baseline collection: one vector per whole file")
    whole = _fresh_collection(client, CONFIG["whole_collection"])
    whole.add(
        ids=[f["filename"] for f in files],
        documents=[E5_DOCUMENT_PREFIX + f["content"] for f in files],
        metadatas=[{"source": f["filename"], "section": "WHOLE FILE", "chunk": 0} for f in files],
    )
    print(f"  -> {whole.count()} vectors")

    # -- Improvement: one section = one vector, plus metadata ---------------
    print("\n[3] Improved collection: one vector per section (+ source/section metadata)")
    chunks = [c for f in files for c in split_into_sections(f["filename"], f["content"])]
    chunk_col = _fresh_collection(client, CONFIG["chunk_collection"])
    chunk_col.add(
        ids=[c["id"] for c in chunks],
        documents=[E5_DOCUMENT_PREFIX + c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"  -> {chunk_col.count()} vectors")

    print(f"\n=== Done: {whole.count()} files, {chunk_col.count()} sections ===")
    return {"documents": whole.count(), "chunks": chunk_col.count()}


def main() -> None:
    """Entry point for `uv run rag-index`."""
    index_documents(CONFIG["documents_path"], CONFIG["chroma_path"])


if __name__ == "__main__":
    main()
