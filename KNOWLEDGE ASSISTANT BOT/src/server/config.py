"""
Settings

Every value can be overridden with an environment variable (or a .env file).
Kept as one plain dictionary so it is easy to read.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# The project root, two levels above this file.
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Pick up GROQ_API_KEY / LLM_PROVIDER etc. from a local .env if one exists.
load_dotenv(PROJECT_ROOT / ".env")

CONFIG = {
    # Where the café text files live
    "documents_path": Path(os.environ.get(
        "RAG_DOCUMENTS_PATH", PROJECT_ROOT / "data" / "documents"
    )),

    # Where ChromaDB keeps its data on disk
    "chroma_path": Path(os.environ.get(
        "RAG_CHROMA_PATH", PROJECT_ROOT / "chroma_db"
    )),

    # Two collections live side by side so we can compare them (Part A.5):
    #   documents -> one vector per whole file   (the starter's baseline)
    #   chunks    -> one vector per section      (our improvement)
    "whole_collection": "documents",
    "chunk_collection": "chunks",

    # Which collection the MCP search tool uses. "chunks" = the improvement.
    "search_collection": os.environ.get("RAG_SEARCH_COLLECTION", "chunks"),

    # Multilingual embedding model, downloaded from Hugging Face on first use.
    "embedding_model": "intfloat/multilingual-e5-small",

    # ---- LLM -------------------------------------------------------------
    # "groq"   -> cloud, needs GROQ_API_KEY, fast and good at tool calling
    # "ollama" -> fully local, needs `ollama serve` + a pulled model
    "llm_provider": os.environ.get("LLM_PROVIDER", "groq"),
    "llm_model": os.environ.get("LLM_MODEL", ""),  # empty -> provider default
}

LLM_DEFAULTS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b"},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3:4b"},
}
