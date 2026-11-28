"""
Part A.5 - Retrieval improvement: section chunking + metadata

    uv run rag-index                                # builds both collections
    uv run python steps/01b_retrieval_improvement.py

BEFORE  "documents" collection: 1 vector per whole file (starter design)
AFTER   "chunks"    collection: 1 vector per section, metadata {source, section}

What we measure on the same 10 questions:
  - hit@1 file      : is the top result from the right file?
  - hit@1 section   : is the top result the exact section with the answer?
  - context size    : how many characters top_k results would push into the LLM
Then two extras that metadata and top_k make possible.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from server.quiet import quiet_logs  # noqa: E402

quiet_logs()

from server.config import CONFIG  # noqa: E402
from server.main import run_search  # noqa: E402

from _questions import RETRIEVAL_TESTS  # noqa: E402

TOP_K = 3


def main() -> None:
    print("=" * 96)
    print("Part A.5  BEFORE (whole files) vs AFTER (section chunks + metadata)")
    print("=" * 96)
    print(f"{'question':<46} {'BEFORE top-1':<20} {'AFTER top-1 (file > section)':<44}")

    stats = {"before_file": 0, "after_file": 0, "after_section": 0, "before_chars": 0, "after_chars": 0}
    for question, exp_file, exp_section in RETRIEVAL_TESTS:
        before = run_search(question, TOP_K, collection_name=CONFIG["whole_collection"])
        after = run_search(question, TOP_K, collection_name=CONFIG["chunk_collection"])

        stats["before_file"] += before[0]["source"] == exp_file
        stats["after_file"] += after[0]["source"] == exp_file
        stats["after_section"] += after[0]["section"] == exp_section
        stats["before_chars"] += sum(len(h["text"]) for h in before)
        stats["after_chars"] += sum(len(h["text"]) for h in after)

        ok = "OK " if after[0]["section"] == exp_section else "-- "
        print(f"{question[:44]:<46} {before[0]['source']:<20} {ok}{after[0]['source']} > {after[0]['section']}")

    n = len(RETRIEVAL_TESTS)
    print("\n" + "-" * 96)
    print(f"{'metric':<40} {'BEFORE':>14} {'AFTER':>14}")
    print(f"{'hit@1 correct file':<40} {stats['before_file']:>11}/{n} {stats['after_file']:>11}/{n}")
    print(f"{'hit@1 exact section':<40} {'n/a (whole file)':>14} {stats['after_section']:>11}/{n}")
    print(f"{'avg chars sent to LLM (top_k=3)':<40} {stats['before_chars'] // n:>14} {stats['after_chars'] // n:>14}")
    print(f"{'reduction in context size':<40} {'':>14} {100 - 100 * stats['after_chars'] // stats['before_chars']:>13}%")

    # ---- Extra 1: what top-1 actually looks like ---------------------------
    q = "Are the almond croissants safe for a nut allergy?"
    print("\n" + "=" * 96)
    print(f"What the LLM would read for: {q}")
    print("=" * 96)
    b = run_search(q, 1, collection_name=CONFIG["whole_collection"])[0]
    a = run_search(q, 1, collection_name=CONFIG["chunk_collection"])[0]
    print(f"BEFORE ({len(b['text'])} chars, whole {b['source']}):\n  {b['text'][:160].strip()!r} ...")
    print(f"AFTER  ({len(a['text'])} chars, {a['source']} > {a['section']}):\n  {a['text']!r}")

    # ---- Extra 2: metadata filter ----------------------------------------
    q = "milk"
    print("\n" + "=" * 96)
    print(f"Metadata filter: search '{q}' with and without source='allergens.txt'")
    print("=" * 96)
    for label, src in (("no filter", None), ("source=allergens.txt", "allergens.txt")):
        hits = run_search(q, 3, source=src)
        print(f"  {label:<22} " + " | ".join(f"{h['source']}>{h['section']} ({h['distance']:.2f})" for h in hits))

    # ---- Extra 3: changing top_k on a two-topic question --------------------
    q = "Is there wifi and can I pay by card?"
    print("\n" + "=" * 96)
    print(f"Changing top_k on a two-part question: {q}")
    print("=" * 96)
    for k in (1, 3):
        hits = run_search(q, k)
        print(f"  top_k={k}: " + " | ".join(f"{h['source']}>{h['section']}" for h in hits))
    print("  top_k=1 can only cover one topic; a slightly larger k picks up both parts.")


if __name__ == "__main__":
    main()
