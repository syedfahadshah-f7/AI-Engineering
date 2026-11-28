"""
Part A - Step 1: the RAG retrieval pipeline, on its own (no MCP, no LLM)

    uv run python steps/01_chromadb.py

The four stages, labelled in the output:
    [LOAD]    read the .txt files from data/documents
    [EMBED]   the embedding model turns text into 384-number vectors
    [STORE]   ChromaDB keeps those vectors (in memory here)
    [SEARCH]  the question is embedded too, and the closest vectors come back

Then it runs the test questions, judges relevance, compares semantic search
with plain keyword matching, and recomputes one distance by hand.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from server.quiet import quiet_logs  # noqa: E402

quiet_logs()

import chromadb  # noqa: E402
import numpy as np  # noqa: E402
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # noqa: E402

from _questions import RETRIEVAL_TESTS  # noqa: E402

DOCUMENTS_PATH = Path(__file__).parent.parent / "data" / "documents"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DOCUMENT_PREFIX, QUERY_PREFIX = "passage: ", "query: "   # E5 expects these markers
TOP_K = 3


def line(title: str = "") -> None:
    print("\n" + "=" * 76 + (f"\n{title}\n" + "=" * 76 if title else ""))


def main() -> None:
    # ------------------------------------------------------------------ LOAD
    line("[LOAD] read every .txt file - one file = one document")
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCUMENTS_PATH.glob("*.txt"))}
    for name, text in files.items():
        print(f"  {name:<20} {len(text):>5} chars")

    # ----------------------------------------------------------------- EMBED
    line("[EMBED] the embedding model turns text into vectors")
    embed = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    sample = embed(["query: Do you have oat milk?"])[0]
    print(f"  model      : {EMBEDDING_MODEL}")
    print(f"  one vector : {len(sample)} numbers, e.g. {[round(float(x), 3) for x in sample[:5]]} ...")
    print("  similar meaning -> vectors that point in a similar direction")

    # ----------------------------------------------------------------- STORE
    line("[STORE] ChromaDB stores text + vector + id (embedding happens on add)")
    collection = chromadb.Client().create_collection(name="cafe", embedding_function=embed)
    collection.add(
        ids=list(files),
        documents=[DOCUMENT_PREFIX + t for t in files.values()],
        metadatas=[{"source": n} for n in files],
    )
    print(f"  stored {collection.count()} documents in collection 'cafe' (in memory)")

    # ---------------------------------------------------------------- SEARCH
    line(f"[SEARCH] {len(RETRIEVAL_TESTS)} test questions, top_k={TOP_K}")
    verdicts = {"RELEVANT": 0, "PARTLY": 0, "NOT RELEVANT": 0}
    for i, (question, expected, _section) in enumerate(RETRIEVAL_TESTS, 1):
        res = collection.query(query_texts=[QUERY_PREFIX + question], n_results=TOP_K)
        ids, dists = res["ids"][0], res["distances"][0]
        verdict = "RELEVANT" if ids[0] == expected else "PARTLY" if expected in ids else "NOT RELEVANT"
        verdicts[verdict] += 1
        print(f"\n  Q{i}: {question}")
        for rank, (doc_id, d) in enumerate(zip(ids, dists), 1):
            print(f"      {rank}. {doc_id:<20} distance {d:.3f}")
        print(f"      expected {expected} -> {verdict}")
    print(f"\n  Summary: {verdicts}")
    print("  Note: whole files come back, so the right answer is buried in ~1,500 chars of text.")

    # ---------------------------------------------- semantic vs keyword search
    line("[WHY SEMANTIC?] keyword matching vs vector search")
    stop = {"where", "can", "i", "in", "my", "the", "a", "do", "you", "is", "to", "it",
            "with", "okay", "come", "want", "because", "something", "there", "any"}
    examples = [
        ("Is it okay to come with my puppy?", "faq.txt"),
        ("I want something warm to drink because it is freezing outside", "menu_drinks.txt"),
        ("Can I settle the bill with my phone?", "faq.txt"),
        ("کیا میں اپنا کتا ساتھ لا سکتا ہوں؟  (Urdu: can I bring my dog?)", "faq.txt"),
    ]
    print(f"  {'question':<58} {'keyword best':<18} {'semantic best':<16} expected")
    for question, expected in examples:
        words = [w for w in re.findall(r"[a-z]+", question.split("(")[0].lower()) if w not in stop]
        scores = {n: sum(len(re.findall(rf"\b{w}\b", t.lower())) for w in words) for n, t in files.items()}
        best_kw = max(scores, key=scores.get) if max(scores.values()) > 0 else "(no match)"
        sem = collection.query(query_texts=[QUERY_PREFIX + question], n_results=1)["ids"][0][0]
        print(f"  {question[:56]:<58} {best_kw:<18} {sem:<16} {expected}")
    print("\n  'puppy', 'warm', 'freezing', 'bill' and Urdu words never appear in the files,")
    print("  so keyword matching misses. The embedding matches on MEANING:")
    print("  puppy ~ dogs, settle the bill with my phone ~ QR payment apps.")

    # ------------------------------------------- distance, worked out by hand
    line("[DISTANCE] ChromaDB's distance = cosine distance = 1 - cos(angle)")
    q = "Do you have oat milk?"
    res = collection.query(query_texts=[QUERY_PREFIX + q], n_results=1, include=["distances", "embeddings"])
    qv = np.array(embed([QUERY_PREFIX + q])[0])
    dv = np.array(res["embeddings"][0][0])
    manual = 1 - qv @ dv / (np.linalg.norm(qv) * np.linalg.norm(dv))
    print(f"  top hit            : {res['ids'][0][0]}")
    print(f"  reported by Chroma : {res['distances'][0][0]:.6f}")
    print(f"  computed by numpy  : {manual:.6f}")
    print("  smaller = closer. top_k simply keeps the k smallest distances.")


if __name__ == "__main__":
    main()
