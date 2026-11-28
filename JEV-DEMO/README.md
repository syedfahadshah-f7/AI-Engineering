# JEV vs OpenAI Benchmark Demo

A small local demo that compares `typesafe/jev-1.13` against `openai/gpt-6-luna-pro` through OpenRouter, measures wall-clock latency, and displays reported token usage and cost in a browser UI.

## What it does

- Runs a FastAPI backend on localhost.
- Calls both models through OpenRouter in parallel.
- Collects latency, token usage, and API-reported cost.
- Shows side-by-side results and a trial history in the browser.

## Setup

1. Create and activate your Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file from `.env.example` and add your OpenRouter API key.

## Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in Chrome.

## Notes

- The demo uses OpenRouter's chat completions endpoint.
- `OPENROUTER_HTTP_REFERER` and `OPENROUTER_APP_TITLE` are optional but recommended.
- If the JEV model slug changes on OpenRouter, update the default model field in the UI or the backend request.
