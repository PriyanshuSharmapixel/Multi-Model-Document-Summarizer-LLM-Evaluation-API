"""FastAPI REST endpoints for summarization, content generation, comparison, evaluation, and tracing."""

from __future__ import annotations

from dataclasses import dataclass
import time
import traceback
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.core.config import Settings, get_settings
from app.schemas.models import (
    CompareModelsRequest,
    CompareModelsResponse,
    EvaluateRequest,
    EvaluateResponse,
    GenerateContentRequest,
    GenerateContentResponse,
    HealthResponse,
    ModelComparisonItem,
    ModelProvider,
    PromptTemplateInfo,
    SummarizeRequest,
    SummarizeResponse,
    TraceRecord,
)
from app.services.evaluator import EvaluatorService
from app.services.hf_summarizer import HFSummarizerService
from app.services.llm_service import LLMService, MissingAPIKeyError
from app.services.prompt_registry import PromptNotFoundError, PromptRegistry
from app.services.trace_logger import TraceLogger

router = APIRouter(prefix="/api/v1", tags=["Summarizer & Evaluation API"])


@dataclass
class ServiceContainer:
    """Holds initialized service singletons for the FastAPI application."""

    settings: Settings
    prompt_registry: PromptRegistry
    hf_summarizer: HFSummarizerService
    llm_service: LLMService
    evaluator: EvaluatorService
    trace_logger: TraceLogger


def build_service_container(settings: Settings | None = None) -> ServiceContainer:
    """Instantiate all core services from settings."""
    cfg = settings or get_settings()
    prompts = PromptRegistry(cfg.prompts_dir)
    hf_service = HFSummarizerService(cfg)
    llm_service = LLMService(cfg, prompts)
    evaluator = EvaluatorService(cfg, llm_service)
    tracer = TraceLogger(cfg.trace_db_path, cfg.trace_jsonl_path)
    return ServiceContainer(
        settings=cfg,
        prompt_registry=prompts,
        hf_summarizer=hf_service,
        llm_service=llm_service,
        evaluator=evaluator,
        trace_logger=tracer,
    )


def get_services(request: Request) -> ServiceContainer:
    """Retrieve initialized ServiceContainer from `app.state` (lazy-init fallback for tests)."""
    container = getattr(request.app.state, "services", None)
    if container is None:
        container = build_service_container()
        request.app.state.services = container
    return container


def _execute_summarization(
    services: ServiceContainer,
    *,
    document: str,
    provider: ModelProvider,
    model_name: str | None,
    prompt_version: str,
    max_length: int,
    min_length: int,
    chunk_size: int,
    chunk_overlap: int,
    temperature: float,
    endpoint: str,
) -> tuple[str, str, int, float, str, dict]:
    """Run summarization on HF or LLM backend and always write a trace log."""
    trace_id = str(uuid.uuid4())
    resolved_model = services.llm_service.resolve_model_name(provider, model_name)
    rendered_prompt = f"[pending prompt_version={prompt_version}]"
    start = time.perf_counter()

    try:
        if provider == ModelProvider.HUGGINGFACE:
            result = services.hf_summarizer.summarize(
                document=document,
                model_name=resolved_model,
                max_length=max_length,
                min_length=min_length,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            summary = result.summary
            chunks_processed = result.chunks_processed
            rendered_prompt = result.rendered_prompt
            resolved_model = result.model_name
            metadata = {"device": result.device, "architecture": "encoder-decoder"}
        else:
            result = services.llm_service.summarize(
                document=document,
                provider=provider,
                model_name=resolved_model,
                prompt_version=prompt_version,
                max_length=max_length,
                min_length=min_length,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                temperature=temperature,
            )
            summary = result.text
            chunks_processed = result.chunks_processed
            rendered_prompt = result.rendered_prompt
            resolved_model = result.model_name
            metadata = {"architecture": "prompt-llm", "temperature": temperature}

        latency_ms = (time.perf_counter() - start) * 1000.0
        services.trace_logger.log(
            trace_id=trace_id,
            endpoint=endpoint,
            provider=provider.value,
            model_name=resolved_model,
            prompt_version=prompt_version,
            rendered_prompt=rendered_prompt,
            input_chars=len(document),
            chunks_count=chunks_processed,
            raw_response=summary,
            latency_ms=latency_ms,
            status="ok",
        )
        return trace_id, summary, chunks_processed, latency_ms, resolved_model, metadata

    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        services.trace_logger.log(
            trace_id=trace_id,
            endpoint=endpoint,
            provider=provider.value,
            model_name=resolved_model,
            prompt_version=prompt_version,
            rendered_prompt=rendered_prompt,
            input_chars=len(document),
            chunks_count=0,
            raw_response=None,
            latency_ms=latency_ms,
            status="error",
            error_type=type(exc).__name__,
            error_detail=f"{exc}\n{traceback.format_exc(limit=4)}",
        )
        raise


@router.get("/health", response_model=HealthResponse)
def health_check(services: ServiceContainer = Depends(get_services)) -> HealthResponse:
    """Return service health, available prompt versions, and provider readiness."""
    prompts = [f"{p.task}:{p.version}" for p in services.prompt_registry.list_prompts()]
    return HealthResponse(
        status="ok",
        app_name=services.settings.app_name,
        version=services.settings.app_version,
        environment=services.settings.app_env,
        available_prompts=prompts,
        configured_providers={
            "huggingface": True,
            "mock": True,
            "gemini": bool(services.settings.gemini_api_key),
            "openai": bool(services.settings.openai_api_key),
            "anthropic": bool(services.settings.anthropic_api_key),
        },
    )


@router.get("/prompts", response_model=list[PromptTemplateInfo])
def list_prompts(
    task: str | None = Query(default=None, description="Optional task filter: summarize, generate, judge"),
    services: ServiceContainer = Depends(get_services),
) -> list[PromptTemplateInfo]:
    """List all versioned prompt templates."""
    return services.prompt_registry.list_prompts(task=task)


@router.post("/prompts/reload", response_model=list[PromptTemplateInfo])
def reload_prompts(services: ServiceContainer = Depends(get_services)) -> list[PromptTemplateInfo]:
    """Reload prompt YAML templates from disk."""
    services.prompt_registry.reload()
    return services.prompt_registry.list_prompts()


@router.post("/summarize", response_model=SummarizeResponse)
def summarize_document(
    payload: SummarizeRequest,
    services: ServiceContainer = Depends(get_services),
) -> SummarizeResponse:
    """Summarize a long document using an Encoder-Decoder (BART/T5) or LangChain LLM."""
    try:
        trace_id, summary, chunks_processed, latency_ms, resolved_model, metadata = (
            _execute_summarization(
                services,
                document=payload.document,
                provider=payload.provider,
                model_name=payload.model_name,
                prompt_version=payload.prompt_version,
                max_length=payload.max_length,
                min_length=payload.min_length,
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
                temperature=payload.temperature,
                endpoint="/api/v1/summarize",
            )
        )
    except PromptNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Summarization failed: {exc}",
        ) from exc

    return SummarizeResponse(
        trace_id=trace_id,
        provider=payload.provider,
        model_name=resolved_model,
        prompt_version=payload.prompt_version,
        summary=summary,
        chunks_processed=chunks_processed,
        input_chars=len(payload.document),
        output_chars=len(summary),
        compression_ratio=round(len(summary) / max(len(payload.document), 1), 4),
        latency_ms=round(latency_ms, 2),
        metadata=metadata,
    )


@router.post("/generate", response_model=GenerateContentResponse)
def generate_content(
    payload: GenerateContentRequest,
    services: ServiceContainer = Depends(get_services),
) -> GenerateContentResponse:
    """Generate structured content (brief, blog, takeaways, Q&A) from a source document."""
    if payload.provider == ModelProvider.HUGGINGFACE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content generation requires a prompt-based LLM provider (gemini, openai, anthropic, or mock).",
        )

    trace_id = str(uuid.uuid4())
    resolved_model = services.llm_service.resolve_model_name(payload.provider, payload.model_name)
    start = time.perf_counter()

    try:
        result = services.llm_service.generate_content(
            document=payload.document,
            output_format=payload.output_format,
            audience=payload.audience,
            tone=payload.tone,
            provider=payload.provider,
            model_name=resolved_model,
            prompt_version=payload.prompt_version,
            max_words=payload.max_words,
            temperature=payload.temperature,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        services.trace_logger.log(
            trace_id=trace_id,
            endpoint="/api/v1/generate",
            provider=payload.provider.value,
            model_name=result.model_name,
            prompt_version=payload.prompt_version,
            rendered_prompt=result.rendered_prompt,
            input_chars=len(payload.document),
            chunks_count=result.chunks_processed,
            raw_response=result.text,
            latency_ms=latency_ms,
            status="ok",
        )
        return GenerateContentResponse(
            trace_id=trace_id,
            provider=payload.provider,
            model_name=result.model_name,
            prompt_version=payload.prompt_version,
            output_format=payload.output_format,
            content=result.text,
            chunks_processed=result.chunks_processed,
            latency_ms=round(latency_ms, 2),
            metadata={"audience": payload.audience, "tone": payload.tone},
        )
    except (PromptNotFoundError, MissingAPIKeyError) as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        services.trace_logger.log(
            trace_id=trace_id,
            endpoint="/api/v1/generate",
            provider=payload.provider.value,
            model_name=resolved_model,
            prompt_version=payload.prompt_version,
            rendered_prompt=f"[generate format={payload.output_format.value}]",
            input_chars=len(payload.document),
            chunks_count=0,
            raw_response=None,
            latency_ms=latency_ms,
            status="error",
            error_type=type(exc).__name__,
            error_detail=str(exc),
        )
        code = status.HTTP_404_NOT_FOUND if isinstance(exc, PromptNotFoundError) else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        services.trace_logger.log(
            trace_id=trace_id,
            endpoint="/api/v1/generate",
            provider=payload.provider.value,
            model_name=resolved_model,
            prompt_version=payload.prompt_version,
            rendered_prompt=f"[generate format={payload.output_format.value}]",
            input_chars=len(payload.document),
            chunks_count=0,
            raw_response=None,
            latency_ms=latency_ms,
            status="error",
            error_type=type(exc).__name__,
            error_detail=f"{exc}\n{traceback.format_exc(limit=4)}",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Content generation failed: {exc}",
        ) from exc


@router.post("/compare", response_model=CompareModelsResponse)
def compare_models(
    payload: CompareModelsRequest,
    services: ServiceContainer = Depends(get_services),
) -> CompareModelsResponse:
    """Compare Encoder-Decoder and prompt-based LLM models on the same document."""
    comparison_id = str(uuid.uuid4())
    results: list[ModelComparisonItem] = []

    for target in payload.models:
        resolved_model = services.llm_service.resolve_model_name(target.provider, target.model_name)
        try:
            trace_id, summary, chunks_processed, latency_ms, resolved_model, _ = (
                _execute_summarization(
                    services,
                    document=payload.document,
                    provider=target.provider,
                    model_name=resolved_model,
                    prompt_version=payload.prompt_version,
                    max_length=payload.max_length,
                    min_length=payload.min_length,
                    chunk_size=services.settings.default_chunk_size,
                    chunk_overlap=services.settings.default_chunk_overlap,
                    temperature=target.temperature,
                    endpoint="/api/v1/compare",
                )
            )
            metrics = services.evaluator.evaluate(
                document=payload.document,
                candidate_summary=summary,
                latency_ms=latency_ms,
                reference_summary=payload.reference_summary,
                run_judge=payload.run_judge,
            )
            results.append(
                ModelComparisonItem(
                    trace_id=trace_id,
                    provider=target.provider,
                    model_name=resolved_model,
                    prompt_version=payload.prompt_version,
                    summary=summary,
                    chunks_processed=chunks_processed,
                    metrics=metrics,
                    status="ok",
                )
            )
        except Exception as exc:
            results.append(
                ModelComparisonItem(
                    trace_id=str(uuid.uuid4()),
                    provider=target.provider,
                    model_name=resolved_model,
                    prompt_version=payload.prompt_version,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    successful = [r for r in results if r.status == "ok" and r.metrics is not None]
    fastest_model = None
    winner_by_overall = None

    if successful:
        fastest = min(successful, key=lambda r: r.metrics.latency_ms)  # type: ignore[union-attr]
        fastest_model = f"{fastest.provider.value}:{fastest.model_name}"

        judged = [r for r in successful if r.metrics and r.metrics.judge is not None]
        if judged:
            winner = max(judged, key=lambda r: r.metrics.judge.overall)  # type: ignore[union-attr]
        else:
            winner = max(successful, key=lambda r: r.metrics.lexical_grounding)  # type: ignore[union-attr]
        winner_by_overall = f"{winner.provider.value}:{winner.model_name}"

    return CompareModelsResponse(
        comparison_id=comparison_id,
        prompt_version=payload.prompt_version,
        input_chars=len(payload.document),
        winner_by_overall=winner_by_overall,
        fastest_model=fastest_model,
        results=results,
    )


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate_summary(
    payload: EvaluateRequest,
    services: ServiceContainer = Depends(get_services),
) -> EvaluateResponse:
    """Evaluate a candidate summary with ROUGE, grounding, compression, and LLM-as-a-judge."""
    trace_id = str(uuid.uuid4())
    start = time.perf_counter()
    metrics = services.evaluator.evaluate(
        document=payload.document,
        candidate_summary=payload.candidate_summary,
        latency_ms=payload.latency_ms,
        reference_summary=payload.reference_summary,
        run_judge=payload.run_judge,
        judge_provider=payload.judge_provider,
        judge_model=payload.judge_model,
    )
    eval_ms = (time.perf_counter() - start) * 1000.0
    services.trace_logger.log(
        trace_id=trace_id,
        endpoint="/api/v1/evaluate",
        provider=(payload.judge_provider.value if payload.judge_provider else services.settings.judge_provider),
        model_name=payload.judge_model or services.settings.judge_model,
        prompt_version="judge:v1",
        rendered_prompt=f"[evaluate candidate_chars={len(payload.candidate_summary)}]",
        input_chars=len(payload.document),
        chunks_count=1,
        raw_response=metrics.model_dump_json(),
        latency_ms=eval_ms,
        status="ok",
    )
    return EvaluateResponse(trace_id=trace_id, metrics=metrics)


@router.get("/traces", response_model=list[TraceRecord])
def list_traces(
    status_filter: str | None = Query(default=None, alias="status"),
    provider: str | None = Query(default=None),
    prompt_version: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    services: ServiceContainer = Depends(get_services),
) -> list[TraceRecord]:
    """List logged prompt/response traces for debugging and error analysis."""
    return services.trace_logger.list_traces(
        status=status_filter,
        provider=provider,
        prompt_version=prompt_version,
        limit=limit,
    )


@router.get("/traces/{trace_id}", response_model=TraceRecord)
def get_trace(
    trace_id: str,
    services: ServiceContainer = Depends(get_services),
) -> TraceRecord:
    """Fetch a single trace record by ID."""
    record = services.trace_logger.get_trace(trace_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trace '{trace_id}' not found.",
        )
    return record
