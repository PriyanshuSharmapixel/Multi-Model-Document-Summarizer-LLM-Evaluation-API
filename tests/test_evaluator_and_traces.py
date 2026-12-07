"""Tests for ROUGE / LLM-as-a-judge evaluator and SQLite/JSONL trace logger."""

import json
from pathlib import Path

from app.core.config import Settings
from app.schemas.models import ModelProvider
from app.services.evaluator import EvaluatorService
from app.services.llm_service import LLMService
from app.services.prompt_registry import PromptRegistry
from app.services.trace_logger import TraceLogger


def test_evaluator_computes_rouge_grounding_and_fallback_judge(tmp_path: Path) -> None:
    settings = Settings(
        prompts_dir=Path("prompts"),
        trace_db_path=tmp_path / "traces.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
        gemini_api_key=None,
        judge_provider="gemini",
    )
    registry = PromptRegistry(settings.prompts_dir)
    llm = LLMService(settings, registry)
    evaluator = EvaluatorService(settings, llm)

    document = (
        "The platform team migrated inference workloads to AWS EC2 instances using Docker "
        "and PyTorch, reducing p95 latency by 41% while logging prompts and responses."
    )
    reference = (
        "Migrating inference workloads to AWS EC2 with Docker and PyTorch cut p95 latency "
        "by 41% and added prompt logging."
    )
    candidate = (
        "The platform team migrated inference workloads to AWS EC2 with Docker and PyTorch, "
        "reducing p95 latency by 41%."
    )

    metrics = evaluator.evaluate(
        document=document,
        candidate_summary=candidate,
        latency_ms=125.4,
        reference_summary=reference,
        run_judge=True,
    )

    assert metrics.latency_ms == 125.4
    assert 0.0 < metrics.compression_ratio < 1.0
    assert metrics.lexical_grounding >= 0.8
    assert metrics.rouge is not None
    assert metrics.rouge.rouge1 > 0.5
    assert metrics.judge is not None
    assert 1.0 <= metrics.judge.faithfulness <= 5.0
    assert 1.0 <= metrics.judge.conciseness <= 5.0
    assert 1.0 <= metrics.judge.overall <= 5.0


def test_trace_logger_records_and_filters_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"
    jsonl_path = tmp_path / "traces.jsonl"
    logger = TraceLogger(db_path=db_path, jsonl_path=jsonl_path)

    ok_rec = logger.log(
        endpoint="/api/v1/summarize",
        provider=ModelProvider.MOCK.value,
        model_name="mock-llm",
        prompt_version="v2",
        rendered_prompt="Summarize doc",
        input_chars=400,
        chunks_count=1,
        raw_response="Summary output",
        latency_ms=12.5,
        status="ok",
    )
    err_rec = logger.log(
        endpoint="/api/v1/summarize",
        provider=ModelProvider.GEMINI.value,
        model_name="gemini-4-hydrogen",
        prompt_version="v3",
        rendered_prompt="Summarize doc",
        input_chars=400,
        chunks_count=0,
        raw_response=None,
        latency_ms=3.1,
        status="error",
        error_type="MissingAPIKeyError",
        error_detail="GEMINI_API_KEY is not configured.",
    )

    assert len(logger.list_traces()) == 2
    errors = logger.list_traces(status="error")
    assert len(errors) == 1
    assert errors[0].trace_id == err_rec.trace_id
    assert errors[0].error_type == "MissingAPIKeyError"

    fetched = logger.get_trace(ok_rec.trace_id)
    assert fetched is not None
    assert fetched.raw_response == "Summary output"

    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["status"] == "error"
