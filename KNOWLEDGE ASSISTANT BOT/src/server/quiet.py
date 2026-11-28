"""
Keep the terminal readable for the demo.

Hugging Face, httpx and sentence-transformers print a lot of INFO lines and
progress bars while loading the embedding model. None of it matters here.
"""

import logging
import os
import sys
import warnings


def quiet_logs() -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)
    for name in ("httpx", "huggingface_hub", "sentence_transformers", "chromadb", "urllib3", "mcp"):
        logging.getLogger(name).setLevel(logging.ERROR)
    # Windows consoles default to cp1252; make sure UTF-8 text prints.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
