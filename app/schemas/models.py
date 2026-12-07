"""Strict Pydantic v2 schemas for API requests, responses, evaluation, and tracing."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, model_validator


class ModelProvider(str, Enum):
    """Supported inference backends."""

    HUGGINGFACE = "huggingface"
    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    MOCK = "mock"


class ContentFormat(str, Enum):
    """Supported content generation output formats."""

    EXECUTIVE_BRIEF = "executive_brief"
    TECHNICAL_BLOG = "technical_blog"
    BULLET_TAKEAWAYS = "bullet_takeaways"
    QA_DIGEST = "qa_digest"


class ModelTarget(BaseModel):
    """Specification of a provider and model identifier."""

    provider: ModelProvider = Field(..., description="Backend model provider.")
    model_name: str | None = Field(
        default=None,
        description="Optional model identifier; defaults to provider setting when omitted.",
    )
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)


class SummarizeRequest(BaseModel):
    """Request payload for single-model long-document summarization."""

    document: str = Field(..., min_length=30, max_length=250_000)
    provider: ModelProvider = Field(default=ModelProvider.HUGGINGFACE)
    model_name: str | None = Field(default=None)
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")
    max_length: int = Field(default=160, ge=20, le=1024)
    min_length: int = Field(default=40, ge=5, le=512)
    chunk_size: int = Field(default=1800, ge=200, le=12000)
    chunk_overlap: int = Field(default=200, ge=0, le=2000)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)

    @model_validator(mode="after")
    def validate_lengths_and_chunks(self) -> SummarizeRequest:
        if self.min_length >= self.max_length:
            raise ValueError("min_length must be strictly less than max_length.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        return self


class SummarizeResponse(BaseModel):
    """Response payload for summarization."""

    trace_id: str
    provider: ModelProvider
    model_name: str
    prompt_version: str
    summary: str
    chunks_processed: int
    input_chars: int
    output_chars: int
    compression_ratio: float
    latency_ms: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerateContentRequest(BaseModel):
    """Request payload for prompt-driven content generation from a source document."""

    document: str = Field(..., min_length=30, max_length=250_000)
    output_format: ContentFormat = Field(default=ContentFormat.EXECUTIVE_BRIEF)
    audience: str = Field(default="engineering leadership", min_length=2, max_length=120)
    tone: str = Field(default="clear, objective, and concise", min_length=2, max_length=120)
    provider: ModelProvider = Field(default=ModelProvider.GEMINI)
    model_name: str | None = Field(default=None)
    prompt_version: str = Field(default="v1", pattern=r"^v\d+$")
    max_words: int = Field(default=250, ge=40, le=2000)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)


class GenerateContentResponse(BaseModel):
    """Response payload for content generation."""

    trace_id: str
    provider: ModelProvider
    model_name: str
    prompt_version: str
    output_format: ContentFormat
    content: str
    chunks_processed: int
    latency_ms: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class RougeScores(BaseModel):
    """ROUGE F1 scores comparing generated text against a reference summary."""

    rouge1: float = Field(..., ge=0.0, le=1.0)
    rouge2: float = Field(..., ge=0.0, le=1.0)
    rougeL: float = Field(..., ge=0.0, le=1.0)


class JudgeScores(BaseModel):
    """LLM-as-a-judge rubric evaluation scores."""

    faithfulness: float = Field(..., ge=1.0, le=5.0)
    conciseness: float = Field(..., ge=1.0, le=5.0)
    coherence: float = Field(..., ge=1.0, le=5.0)
    overall: float = Field(..., ge=1.0, le=5.0)
    judge_model: str
    rationale: str


class EvaluationMetrics(BaseModel):
    """Combined automatic and LLM-as-a-judge evaluation metrics."""

    latency_ms: float
    compression_ratio: float
    lexical_grounding: float = Field(..., ge=0.0, le=1.0)
    rouge: RougeScores | None = None
    judge: JudgeScores | None = None


class ModelComparisonItem(BaseModel):
    """Result for one model in a multi-model comparison."""

    trace_id: str
    provider: ModelProvider
    model_name: str
    prompt_version: str
    summary: str | None = None
    chunks_processed: int = 0
    metrics: EvaluationMetrics | None = None
    status: str = "ok"
    error: str | None = None


class CompareModelsRequest(BaseModel):
    """Compare an Encoder-Decoder model against prompt-based LLM APIs."""

    document: str = Field(..., min_length=30, max_length=250_000)
    reference_summary: str | None = Field(default=None, min_length=10)
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")
    max_length: int = Field(default=160, ge=20, le=1024)
    min_length: int = Field(default=40, ge=5, le=512)
    run_judge: bool = Field(default=True)
    models: list[ModelTarget] = Field(
        default_factory=lambda: [
            ModelTarget(provider=ModelProvider.HUGGINGFACE, model_name="sshleifer/distilbart-cnn-12-6"),
            ModelTarget(provider=ModelProvider.MOCK, model_name="mock-llm"),
        ],
        min_length=1,
        max_length=6,
    )

    @model_validator(mode="after")
    def validate_lengths(self) -> CompareModelsRequest:
        if self.min_length >= self.max_length:
            raise ValueError("min_length must be strictly less than max_length.")
        return self


class CompareModelsResponse(BaseModel):
    """Comparison summary across multiple models."""

    comparison_id: str
    prompt_version: str
    input_chars: int
    winner_by_overall: str | None = None
    fastest_model: str | None = None
    results: list[ModelComparisonItem]


class EvaluateRequest(BaseModel):
    """Evaluate an existing candidate summary against a source document (and optional reference)."""

    document: str = Field(..., min_length=30, max_length=250_000)
    candidate_summary: str = Field(..., min_length=5, max_length=25_000)
    reference_summary: str | None = Field(default=None, min_length=5)
    latency_ms: float = Field(default=0.0, ge=0.0)
    run_judge: bool = Field(default=True)
    judge_provider: ModelProvider | None = None
    judge_model: str | None = None


class EvaluateResponse(BaseModel):
    """Evaluation scores for a candidate summary."""

    trace_id: str
    metrics: EvaluationMetrics


class PromptTemplateInfo(BaseModel):
    """Metadata and template content for a versioned prompt."""

    task: str
    version: str
    description: str
    changelog: str
    system_prompt: str
    user_template: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    """Logged prompt/response trace record for debugging and error analysis."""

    trace_id: str
    timestamp: datetime
    endpoint: str
    provider: str
    model_name: str
    prompt_version: str
    rendered_prompt: str
    input_chars: int
    chunks_count: int
    raw_response: str | None = None
    latency_ms: float
    status: str
    error_type: str | None = None
    error_detail: str | None = None


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    app_name: str
    version: str
    environment: str
    available_prompts: list[str]
    configured_providers: dict[str, bool]
