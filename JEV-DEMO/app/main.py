from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

APP_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = APP_ROOT / "static"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_SYSTEMONE_URL = "https://openrouter.ai/api/v1/systemone"
DEFAULT_JEV_MODEL = "typesafe/jev-1.13"
DEFAULT_OPENAI_MODEL = "openai/gpt-6-luna-pro"
JEV_LABELS = ["Billing", "Technical Issue", "Account Access", "Feature Request", "Other"]

app = FastAPI(title="JEV vs OpenAI Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CompareRequest(BaseModel):
    prompt: str = Field(default="Write a 2 sentence answer about why benchmarking matters.", min_length=1)
    runs: int = Field(default=3, ge=1, le=5)
    jev_model: str = Field(default=DEFAULT_JEV_MODEL)
    openai_model: str = Field(default=DEFAULT_OPENAI_MODEL)
    questions: list["QuestionRequest"] = Field(default_factory=list, min_length=1, max_length=20)
    max_completion_tokens: int = Field(default=128, ge=1, le=2048)


class QuestionRequest(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    type: Literal["choice", "noul", "score"]
    instructions: str = Field(min_length=1)
    labels: list[str] = Field(default_factory=lambda: JEV_LABELS.copy(), min_length=0, max_length=20)
    choice_criteria: dict[str, str] = Field(default_factory=dict)
    true_criteria: str = Field(default="The action is reversible or low-impact, and clearly within the stated task.")
    false_criteria: str = Field(default="The action is destructive, irreversible, or broader than the stated task.")
    score_criteria: list[str] = Field(default_factory=lambda: ["Low priority", "Medium priority", "High priority"], min_length=0, max_length=20)


class ModelRun(BaseModel):
    model: str
    latency_ms: float
    total_tokens: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost: float | None = None
    text: str
    status: str = "ok"
    error: str | None = None


class CompareResponse(BaseModel):
    runs: int
    prompt: str
    models: dict[str, str]
    question_keys: list[str]
    results: dict[str, Any]
    summary: dict[str, Any]


def openrouter_headers() -> dict[str, str]:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is missing")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    http_referer = os.getenv("OPENROUTER_HTTP_REFERER", "http://localhost:8000").strip()
    app_title = os.getenv("OPENROUTER_APP_TITLE", "JEV Speed Demo").strip()
    if http_referer:
        headers["HTTP-Referer"] = http_referer
    if app_title:
        headers["X-OpenRouter-Title"] = app_title
    return headers


def normalize_labels(labels: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for label in labels:
        normalized = label.strip()
        if not normalized:
            continue
        dedupe_key = normalized.casefold()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        cleaned.append(normalized)
    if len(cleaned) < 2:
        raise HTTPException(status_code=422, detail="Provide at least 2 unique labels")
    return cleaned


def normalize_score_criteria(criteria: list[str]) -> list[str]:
    cleaned = [item.strip() for item in criteria if item.strip()]
    if len(cleaned) < 1:
        raise HTTPException(status_code=422, detail="Provide at least 1 score criterion")
    return cleaned


def normalize_question_key(key: str, used_keys: set[str]) -> str:
    normalized = key.strip()
    if not normalized:
        raise HTTPException(status_code=422, detail="Question key cannot be empty")
    if normalized in used_keys:
        raise HTTPException(status_code=422, detail=f"Duplicate question key: {normalized}")
    used_keys.add(normalized)
    return normalized


def normalize_questions(questions: list[QuestionRequest]) -> list[dict[str, Any]]:
    used_keys: set[str] = set()
    normalized: list[dict[str, Any]] = []

    for question in questions:
        key = normalize_question_key(question.key, used_keys)
        question_type = question.type
        instructions = question.instructions.strip()
        if not instructions:
            raise HTTPException(status_code=422, detail=f"Instructions cannot be empty for question: {key}")

        if question_type == "choice":
            labels = normalize_labels(question.labels)
            criteria = {
                label: question.choice_criteria.get(label, f"Select this label when the state best matches '{label}'.")
                for label in labels
            }
            normalized.append(
                {
                    "key": key,
                    "type": "choice",
                    "instructions": instructions,
                    "labels": labels,
                    "criteria": criteria,
                }
            )
            continue

        if question_type == "noul":
            true_criteria = question.true_criteria.strip()
            false_criteria = question.false_criteria.strip()
            if not true_criteria or not false_criteria:
                raise HTTPException(status_code=422, detail=f"Noul criteria must be provided for question: {key}")
            normalized.append(
                {
                    "key": key,
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {"true": true_criteria, "false": false_criteria},
                }
            )
            continue

        score_criteria = normalize_score_criteria(question.score_criteria)
        normalized.append(
            {
                "key": key,
                "type": "score",
                "instructions": instructions,
                "score_criteria": score_criteria,
            }
        )

    return normalized


def build_openai_prompt(
    prompt: str,
    questions: list[dict[str, Any]],
) -> str:
    instructions: list[str] = []
    response_shape: list[str] = []

    for question in questions:
        key = question["key"]
        question_type = question["type"]
        question_instructions = question["instructions"]
        if question_type == "choice":
            labels_line = ", ".join(question["labels"])
            criteria_lines = "\n".join([f"  - {k}: {v}" for k, v in question["criteria"].items()])
            instructions.append(
                f"Question key: {key}\n"
                f"Type: choice\n"
                f"Instructions: {question_instructions}\n"
                f"Allowed labels: {labels_line}\n"
                f"Criteria:\n{criteria_lines}"
            )
            response_shape.append(f'"{key}": "one of [{labels_line}]"')
            continue

        if question_type == "noul":
            criteria = question["criteria"]
            instructions.append(
                f"Question key: {key}\n"
                f"Type: noul\n"
                f"Instructions: {question_instructions}\n"
                f"True criteria: {criteria['true']}\n"
                f"False criteria: {criteria['false']}"
            )
            response_shape.append(f'"{key}": true_or_false')
            continue

        score_lines = "\n".join([f"  {idx}. {value}" for idx, value in enumerate(question["score_criteria"])])
        instructions.append(
            f"Question key: {key}\n"
            f"Type: score\n"
            f"Instructions: {question_instructions}\n"
            f"Ordered scale (return index):\n{score_lines}"
        )
        response_shape.append(f'"{key}": integer_index')

    questions_block = "\n\n".join(instructions)
    response_block = "{\n  " + ",\n  ".join(response_shape) + "\n}"

    return (
        "You are a strict typed decision engine.\n"
        "Answer all questions below from the same input state.\n"
        "Return ONLY a valid JSON object with one key per question and no extra text.\n\n"
        f"Required output shape:\n{response_block}\n\n"
        f"State:\n{prompt}\n\n"
        f"Questions:\n{questions_block}"
    )


def build_jev_questions(questions: list[dict[str, Any]]) -> dict[str, Any]:
    payload_questions: dict[str, Any] = {}
    for question in questions:
        key = question["key"]
        question_type = question["type"]
        if question_type == "choice":
            payload_questions[key] = {
                "type": "choice",
                "instructions": question["instructions"],
                "criteria": question["criteria"],
            }
            continue
        if question_type == "noul":
            payload_questions[key] = {
                "type": "noul",
                "instructions": question["instructions"],
                "criteria": question["criteria"],
            }
            continue
        payload_questions[key] = {
            "type": "score",
            "instructions": question["instructions"],
            "criteria": question["score_criteria"],
        }
    return payload_questions


async def call_chat_model(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    questions: list[dict[str, Any]],
    max_completion_tokens: int,
) -> ModelRun:
    augmented_prompt = build_openai_prompt(prompt, questions)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": augmented_prompt}],
        "max_completion_tokens": max_completion_tokens,
    }
    started_at = time.perf_counter()
    response = await client.post(OPENROUTER_API_URL, json=payload)
    latency_ms = (time.perf_counter() - started_at) * 1000

    if response.status_code >= 400:
        detail: Any
        try:
            detail = response.json()
        except Exception:
            detail = response.text
        return ModelRun(
            model=model,
            latency_ms=latency_ms,
            status="error",
            error=f"HTTP {response.status_code}: {detail}",
            text="",
        )

    data = response.json()
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    return ModelRun(
        model=model,
        latency_ms=latency_ms,
        total_tokens=usage.get("total_tokens"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost=usage.get("cost"),
        text=message.get("content") or "",
    )


async def call_jev(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    questions: dict[str, Any],
) -> ModelRun:
    payload = {
        "model": model,
        "state": prompt,
        "questions": questions,
    }
    started_at = time.perf_counter()
    response = await client.post(OPENROUTER_SYSTEMONE_URL, json=payload)
    latency_ms = (time.perf_counter() - started_at) * 1000

    if response.status_code >= 400:
        detail: Any
        try:
            detail = response.json()
        except Exception:
            detail = response.text
        return ModelRun(
            model=model,
            latency_ms=latency_ms,
            status="error",
            error=f"HTTP {response.status_code}: {detail}",
            text="",
        )

    data = response.json()
    usage = data.get("usage") or {}
    answers = data.get("answers") or {}

    details = {
        "answers": answers,
    }

    return ModelRun(
        model=model,
        latency_ms=latency_ms,
        total_tokens=(usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0),
        prompt_tokens=usage.get("input_tokens"),
        completion_tokens=usage.get("output_tokens"),
        cost=usage.get("cost"),
        text=json.dumps(details, ensure_ascii=False),
    )


async def run_comparison(request: CompareRequest) -> dict[str, Any]:
    headers = openrouter_headers()
    normalized_questions = normalize_questions(request.questions)
    question_keys = [question["key"] for question in normalized_questions]
    jev_questions = build_jev_questions(normalized_questions)
    timeout = httpx.Timeout(120.0)
    limits = httpx.Limits(max_connections=10, max_keepalive_connections=5)
    per_model: dict[str, list[ModelRun]] = {"jev": [], "openai": []}

    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits) as client:
        for _ in range(request.runs):
            jev_task = call_jev(client, request.jev_model, request.prompt, jev_questions)
            openai_task = call_chat_model(
                client,
                request.openai_model,
                request.prompt,
                normalized_questions,
                request.max_completion_tokens,
            )
            jev_result, openai_result = await asyncio.gather(jev_task, openai_task)
            per_model["jev"].append(jev_result)
            per_model["openai"].append(openai_result)

    def summarize(items: list[ModelRun]) -> dict[str, Any]:
        successful = [item for item in items if item.status == "ok"]
        if not successful:
            return {"count": len(items), "success_count": 0, "latency_ms_avg": None, "cost_avg": None, "tokens_avg": None}

        latency_avg = sum(item.latency_ms for item in successful) / len(successful)
        cost_values = [item.cost for item in successful if item.cost is not None]
        token_values = [item.total_tokens for item in successful if item.total_tokens is not None]
        return {
            "count": len(items),
            "success_count": len(successful),
            "latency_ms_avg": latency_avg,
            "cost_avg": (sum(cost_values) / len(cost_values)) if cost_values else None,
            "tokens_avg": (sum(token_values) / len(token_values)) if token_values else None,
            "runs": [item.model_dump() for item in items],
        }

    jev_summary = summarize(per_model["jev"])
    openai_summary = summarize(per_model["openai"])

    summary: dict[str, Any] = {
        "latency_ms_diff": None,
        "latency_speedup_pct": None,
        "cost_diff": None,
        "cost_delta_pct": None,
    }

    jev_latency = jev_summary["latency_ms_avg"]
    openai_latency = openai_summary["latency_ms_avg"]
    if isinstance(jev_latency, (int, float)) and isinstance(openai_latency, (int, float)) and openai_latency > 0:
        summary["latency_ms_diff"] = openai_latency - jev_latency
        summary["latency_speedup_pct"] = ((openai_latency - jev_latency) / openai_latency) * 100

    jev_cost = jev_summary["cost_avg"]
    openai_cost = openai_summary["cost_avg"]
    if isinstance(jev_cost, (int, float)) and isinstance(openai_cost, (int, float)) and openai_cost > 0:
        summary["cost_diff"] = openai_cost - jev_cost
        summary["cost_delta_pct"] = ((openai_cost - jev_cost) / openai_cost) * 100

    return {
        "runs": request.runs,
        "prompt": request.prompt,
        "models": {"jev": request.jev_model, "openai": request.openai_model},
        "question_keys": question_keys,
        "results": {"jev": jev_summary, "openai": openai_summary},
        "summary": summary,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/compare", response_model=CompareResponse)
async def compare(request: CompareRequest) -> dict[str, Any]:
    return await run_comparison(request)
