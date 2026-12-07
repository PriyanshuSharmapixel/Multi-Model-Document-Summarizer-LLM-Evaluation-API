"""Automated evaluation engine: ROUGE, lexical grounding, conciseness, latency, and LLM-as-a-judge."""

from __future__ import annotations

import json
import re
from typing import Any

from rouge_score import rouge_scorer

from app.core.config import Settings
from app.schemas.models import EvaluationMetrics, JudgeScores, ModelProvider, RougeScores
from app.services.llm_service import LLMService, MissingAPIKeyError

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "they", "their", "but", "not", "can",
}


class EvaluatorService:
    """Computes quantitative NLP metrics and LLM-as-a-judge quality scores."""

    def __init__(self, settings: Settings, llm_service: LLMService) -> None:
        self.settings = settings
        self.llm_service = llm_service
        self._rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def compute_rouge(self, reference_summary: str, candidate_summary: str) -> RougeScores:
        """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
        scores = self._rouge.score(reference_summary, candidate_summary)
        return RougeScores(
            rouge1=round(scores["rouge1"].fmeasure, 4),
            rouge2=round(scores["rouge2"].fmeasure, 4),
            rougeL=round(scores["rougeL"].fmeasure, 4),
        )

    @staticmethod
    def compute_lexical_grounding(document: str, candidate_summary: str) -> float:
        """Measure fraction of non-stopword summary tokens grounded in the source document."""
        doc_tokens = {
            t for t in re.findall(r"[a-zA-Z0-9]{3,}", document.lower()) if t not in _STOPWORDS
        }
        cand_tokens = [
            t for t in re.findall(r"[a-zA-Z0-9]{3,}", candidate_summary.lower()) if t not in _STOPWORDS
        ]
        if not cand_tokens:
            return 0.0
        grounded = sum(1 for tok in cand_tokens if tok in doc_tokens)
        return round(grounded / len(cand_tokens), 4)

    @staticmethod
    def _parse_judge_json(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        else:
            brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if brace:
                cleaned = brace.group(0)
        return json.loads(cleaned)

    @staticmethod
    def _clamp_score(value: Any, default: float = 3.0) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return default
        return round(min(5.0, max(1.0, num)), 2)

    def run_llm_judge(
        self,
        document: str,
        candidate_summary: str,
        judge_provider: ModelProvider | None = None,
        judge_model: str | None = None,
    ) -> JudgeScores:
        """Evaluate faithfulness, conciseness, and coherence via LLM-as-a-judge."""
        provider = judge_provider or ModelProvider(self.settings.judge_provider)
        model_name = judge_model or self.settings.judge_model

        fallback_note = ""
        try:
            raw_json, resolved_model = self.llm_service.judge_summary(
                document=document,
                candidate_summary=candidate_summary,
                provider=provider,
                model_name=model_name,
            )
        except (MissingAPIKeyError, Exception) as exc:
            # Graceful fallback to deterministic mock judge when external key is absent or unavailable
            raw_json, resolved_model = self.llm_service.judge_summary(
                document=document,
                candidate_summary=candidate_summary,
                provider=ModelProvider.MOCK,
                model_name="mock-judge",
            )
            fallback_note = f" [Fallback from {provider.value}: {type(exc).__name__}]"

        try:
            parsed = self._parse_judge_json(raw_json)
        except (json.JSONDecodeError, TypeError):
            parsed = {
                "faithfulness": 3.5,
                "conciseness": 3.5,
                "coherence": 3.5,
                "rationale": f"Unparseable judge output: {raw_json[:180]}",
            }

        faithfulness = self._clamp_score(parsed.get("faithfulness"))
        conciseness = self._clamp_score(parsed.get("conciseness"))
        coherence = self._clamp_score(parsed.get("coherence"))
        overall = round((faithfulness + conciseness + coherence) / 3.0, 2)
        rationale = str(parsed.get("rationale", "No rationale returned.")) + fallback_note

        return JudgeScores(
            faithfulness=faithfulness,
            conciseness=conciseness,
            coherence=coherence,
            overall=overall,
            judge_model=resolved_model,
            rationale=rationale.strip(),
        )

    def evaluate(
        self,
        document: str,
        candidate_summary: str,
        latency_ms: float = 0.0,
        reference_summary: str | None = None,
        run_judge: bool = True,
        judge_provider: ModelProvider | None = None,
        judge_model: str | None = None,
    ) -> EvaluationMetrics:
        """Compute full evaluation bundle for a candidate summary."""
        compression = round(len(candidate_summary) / max(len(document), 1), 4)
        grounding = self.compute_lexical_grounding(document, candidate_summary)
        rouge = (
            self.compute_rouge(reference_summary, candidate_summary)
            if reference_summary
            else None
        )
        judge = (
            self.run_llm_judge(
                document=document,
                candidate_summary=candidate_summary,
                judge_provider=judge_provider,
                judge_model=judge_model,
            )
            if run_judge
            else None
        )
        return EvaluationMetrics(
            latency_ms=round(latency_ms, 2),
            compression_ratio=compression,
            lexical_grounding=grounding,
            rouge=rouge,
            judge=judge,
        )
