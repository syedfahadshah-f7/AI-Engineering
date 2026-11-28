"""Build a fresh ChromaDB index in a temp folder before the tests run."""

import os
import tempfile
from pathlib import Path

# Point the whole app at a throwaway database BEFORE server.config is imported.
_TMP = tempfile.mkdtemp(prefix="kettle_test_db_")
os.environ["RAG_CHROMA_PATH"] = _TMP

import pytest  # noqa: E402

from server.config import CONFIG  # noqa: E402
from server.indexer import index_documents  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def built_index():
    counts = index_documents(Path(CONFIG["documents_path"]), Path(CONFIG["chroma_path"]))
    yield counts
