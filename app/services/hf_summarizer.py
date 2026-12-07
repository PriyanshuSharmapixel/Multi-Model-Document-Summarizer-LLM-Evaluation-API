"""Hugging Face Encoder-Decoder (BART / T5) summarization service using PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from threading import Lock
from typing import Any

from app.core.config import Settings
from app.services.chunker import chunk_document

logger = logging.getLogger(__name__)


@dataclass
class HFSummarizationResult:
    """Output from the Hugging Face Encoder-Decoder inference pipeline."""

    summary: str
    model_name: str
    chunks_processed: int
    device: str
    rendered_prompt: str


class HFSummarizerService:
    """Manages loading, caching, and map-reduce inference for BART/T5 models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cache: dict[str, tuple[Any, Any, str]] = {}
        self._lock = Lock()

    def _resolve_device(self) -> str:
        if self.settings.hf_device != "auto":
            return self.settings.hf_device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self, model_name: str) -> tuple[Any, Any, str]:
        with self._lock:
            if model_name in self._cache:
                return self._cache[model_name]

            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = self._resolve_device()
            local_only = not self.settings.allow_hf_model_download
            cache_dir = str(self.settings.hf_cache_dir)

            logger.info("Loading HF Seq2Seq model '%s' on device='%s'", model_name, device)
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                local_files_only=local_only,
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                local_files_only=local_only,
            )
            model.to(device)
            model.eval()
            self._cache[model_name] = (tokenizer, model, device)
            return tokenizer, model, device

    @staticmethod
    def _format_input_for_model(text: str, model: Any) -> str:
        model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
        if "t5" in model_type.lower():
            return f"summarize: {text}"
        return text

    def _generate_chunk(
        self,
        text: str,
        tokenizer: Any,
        model: Any,
        device: str,
        max_length: int,
        min_length: int,
    ) -> str:
        formatted = self._format_input_for_model(text, model)
        model_max_len = getattr(tokenizer, "model_max_length", 1024)
        if not isinstance(model_max_len, int) or model_max_len > 4096:
            model_max_len = 1024

        encoded = tokenizer(
            formatted,
            max_length=model_max_len,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        import torch

        effective_min = min(min_length, max(5, max_length - 10))
        with torch.no_grad():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=max_length,
                min_length=effective_min,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def summarize(
        self,
        document: str,
        model_name: str | None = None,
        max_length: int = 160,
        min_length: int = 40,
        chunk_size: int = 1800,
        chunk_overlap: int = 200,
    ) -> HFSummarizationResult:
        """Summarize a potentially long document via chunk-level map-reduce."""
        resolved_model = model_name or self.settings.default_hf_model
        tokenizer, model, device = self._load_model(resolved_model)

        chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError("Document produced no non-empty chunks.")

        if len(chunks) == 1:
            summary = self._generate_chunk(
                chunks[0], tokenizer, model, device, max_length=max_length, min_length=min_length
            )
            prompt_repr = self._format_input_for_model(chunks[0][:500], model)
            return HFSummarizationResult(
                summary=summary,
                model_name=resolved_model,
                chunks_processed=1,
                device=device,
                rendered_prompt=prompt_repr,
            )

        # Map phase: summarize each chunk
        chunk_max = max(60, min(max_length, 140))
        chunk_min = min(25, chunk_max - 10)
        partial_summaries = [
            self._generate_chunk(
                chunk, tokenizer, model, device, max_length=chunk_max, min_length=chunk_min
            )
            for chunk in chunks
        ]
        combined = "\n".join(partial_summaries)

        # Reduce phase: consolidate partial summaries into final concise output
        final_summary = self._generate_chunk(
            combined, tokenizer, model, device, max_length=max_length, min_length=min_length
        )
        return HFSummarizationResult(
            summary=final_summary,
            model_name=resolved_model,
            chunks_processed=len(chunks),
            device=device,
            rendered_prompt=f"[HF Map-Reduce x{len(chunks)} chunks] {combined[:500]}",
        )
