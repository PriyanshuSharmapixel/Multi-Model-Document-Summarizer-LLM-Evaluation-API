"""LangChain multi-provider prompt-based LLM service with offline mock fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import Settings
from app.schemas.models import ContentFormat, ModelProvider
from app.services.chunker import chunk_document
from app.services.prompt_registry import PromptRegistry


@dataclass
class LLMGenerationResult:
    """Output returned by a prompt-based LLM invocation."""

    text: str
    provider: ModelProvider
    model_name: str
    chunks_processed: int
    rendered_prompt: str


class MissingAPIKeyError(RuntimeError):
    """Raised when an external LLM provider is requested without a configured API key."""


class MockLLMClient:
    """Deterministic local LLM simulator for offline testing and benchmarking."""

    @staticmethod
    def _extract_key_sentences(text: str, max_words: int) -> str:
        # Strip prompt wrapper markers if present to inspect source text
        marker = "Document:"
        if marker in text:
            text = text.split(marker, 1)[1]
        elif "Source Document:" in text:
            text = text.split("Source Document:", 1)[1]

        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", text.strip())
            if len(s.strip().split()) >= 4
        ]
        if not sentences:
            words = text.strip().split()
            return " ".join(words[:max_words])

        selected: list[str] = []
        word_count = 0
        # Pick lead sentence and high-information sentences containing numbers/entities
        scored = []
        for idx, sent in enumerate(sentences):
            score = 2.0 if idx == 0 else 0.0
            score += min(len(re.findall(r"\b[A-Z][a-zA-Z0-9-]+\b", sent)), 4) * 0.4
            score += min(len(re.findall(r"\d+(?:\.\d+)?%?", sent)), 3) * 0.6
            scored.append((idx, score, sent))

        top_indices = {
            idx for idx, _, _ in sorted(scored, key=lambda x: x[1], reverse=True)
        }
        for idx, sent in enumerate(sentences):
            if idx not in top_indices and idx != 0:
                continue
            sent_words = len(sent.split())
            if word_count + sent_words > max_words and selected:
                break
            selected.append(sent)
            word_count += sent_words
            if word_count >= max_words:
                break
        return " ".join(selected) if selected else sentences[0]

    def invoke(self, system_prompt: str, user_prompt: str, max_words: int = 160) -> str:
        if "Respond strictly in JSON format" in user_prompt or "faithfulness" in system_prompt.lower():
            return self._mock_judge(user_prompt)
        if "Create a " in user_prompt and "Target Audience:" in user_prompt:
            return self._mock_content_generation(user_prompt, max_words)
        return self._extract_key_sentences(user_prompt, max_words=max_words)

    def _mock_content_generation(self, user_prompt: str, max_words: int) -> str:
        fmt_match = re.search(r"Create a (\S+) based", user_prompt)
        fmt = fmt_match.group(1) if fmt_match else "executive_brief"
        core = self._extract_key_sentences(user_prompt, max_words=max_words)
        if fmt == ContentFormat.BULLET_TAKEAWAYS.value:
            parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", core) if s.strip()]
            return "\n".join(f"- {p}" for p in parts[:5])
        if fmt == ContentFormat.QA_DIGEST.value:
            return f"Q: What are the core takeaways?\nA: {core}"
        if fmt == ContentFormat.TECHNICAL_BLOG.value:
            return f"## Technical Overview\n\n{core}"
        return f"Executive Brief: {core}"

    @staticmethod
    def _mock_judge(user_prompt: str) -> str:
        doc_match = re.search(
            r"Source Document:\s*(.*?)\s*Candidate Summary:\s*(.*?)\s*Respond strictly",
            user_prompt,
            re.DOTALL,
        )
        if not doc_match:
            return json.dumps(
                {
                    "faithfulness": 4.0,
                    "conciseness": 4.0,
                    "coherence": 4.0,
                    "rationale": "Mock judge fallback score.",
                }
            )
        source, candidate = doc_match.group(1), doc_match.group(2)
        src_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", source.lower()))
        cand_tokens = re.findall(r"[a-zA-Z0-9]{3,}", candidate.lower())
        overlap = sum(1 for t in cand_tokens if t in src_tokens) / max(len(cand_tokens), 1)
        faithfulness = round(min(5.0, max(1.0, 1.5 + 3.5 * overlap)), 2)

        ratio = len(candidate) / max(len(source), 1)
        if 0.08 <= ratio <= 0.45:
            conciseness = 4.6
        elif ratio < 0.08:
            conciseness = 3.8
        else:
            conciseness = round(max(1.5, 4.5 - (ratio - 0.45) * 3.0), 2)

        coherence = 4.4 if len(cand_tokens) >= 8 else 3.2
        return json.dumps(
            {
                "faithfulness": faithfulness,
                "conciseness": conciseness,
                "coherence": coherence,
                "rationale": (
                    f"Simulated judge: {overlap:.0%} lexical grounding and "
                    f"{ratio:.0%} compression ratio."
                ),
            }
        )


class LLMService:
    """Routes prompt-based summarization, generation, and judging via LangChain."""

    def __init__(self, settings: Settings, prompt_registry: PromptRegistry) -> None:
        self.settings = settings
        self.prompt_registry = prompt_registry
        self._mock_client = MockLLMClient()

    def resolve_model_name(self, provider: ModelProvider, model_name: str | None) -> str:
        if model_name:
            return model_name
        defaults = {
            ModelProvider.GEMINI: self.settings.default_gemini_model,
            ModelProvider.OPENAI: self.settings.default_openai_model,
            ModelProvider.ANTHROPIC: self.settings.default_anthropic_model,
            ModelProvider.HUGGINGFACE: self.settings.default_hf_model,
            ModelProvider.MOCK: "mock-llm",
        }
        return defaults[provider]

    def _build_chat_model(
        self,
        provider: ModelProvider,
        model_name: str,
        temperature: float,
    ) -> Any:
        if provider == ModelProvider.MOCK:
            return None

        if provider == ModelProvider.GEMINI:
            if not self.settings.gemini_api_key:
                raise MissingAPIKeyError(
                    "GEMINI_API_KEY is not configured. Set it in .env or use provider='mock'."
                )
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self.settings.gemini_api_key,
                temperature=temperature,
            )

        if provider == ModelProvider.OPENAI:
            if not self.settings.openai_api_key:
                raise MissingAPIKeyError(
                    "OPENAI_API_KEY is not configured. Set it in .env or use provider='mock'."
                )
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model_name,
                api_key=self.settings.openai_api_key,
                temperature=temperature,
            )

        if provider == ModelProvider.ANTHROPIC:
            if not self.settings.anthropic_api_key:
                raise MissingAPIKeyError(
                    "ANTHROPIC_API_KEY is not configured. Set it in .env or use provider='mock'."
                )
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=model_name,
                api_key=self.settings.anthropic_api_key,
                temperature=temperature,
            )

        raise ValueError(f"Unsupported LLM API provider: {provider}")

    def _invoke_single(
        self,
        provider: ModelProvider,
        model_name: str,
        temperature: float,
        system_prompt: str,
        user_prompt: str,
        max_words: int = 160,
    ) -> str:
        if provider == ModelProvider.MOCK:
            return self._mock_client.invoke(system_prompt, user_prompt, max_words=max_words)

        chat_model = self._build_chat_model(provider, model_name, temperature)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = chat_model.invoke(messages)
        content = getattr(response, "content", response)
        if isinstance(content, list):
            return "\n".join(str(part.get("text", part) if isinstance(part, dict) else part) for part in content).strip()
        return str(content).strip()

    def summarize(
        self,
        document: str,
        provider: ModelProvider,
        model_name: str | None = None,
        prompt_version: str = "v2",
        max_length: int = 160,
        min_length: int = 40,
        chunk_size: int = 4000,
        chunk_overlap: int = 250,
        temperature: float = 0.2,
    ) -> LLMGenerationResult:
        """Summarize a document (with map-reduce for long inputs) via a versioned prompt."""
        resolved_model = self.resolve_model_name(provider, model_name)
        chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError("Document produced no non-empty chunks.")

        if len(chunks) == 1:
            sys_prompt, usr_prompt = self.prompt_registry.render(
                "summarize",
                prompt_version,
                document=chunks[0],
                min_length=min_length,
                max_length=max_length,
            )
            output = self._invoke_single(
                provider, resolved_model, temperature, sys_prompt, usr_prompt, max_words=max_length
            )
            return LLMGenerationResult(
                text=output,
                provider=provider,
                model_name=resolved_model,
                chunks_processed=1,
                rendered_prompt=f"[SYSTEM]\n{sys_prompt}\n\n[USER]\n{usr_prompt}",
            )

        # Map phase
        chunk_outputs: list[str] = []
        last_prompt = ""
        for chunk in chunks:
            sys_prompt, usr_prompt = self.prompt_registry.render(
                "summarize",
                prompt_version,
                document=chunk,
                min_length=max(20, min_length // 2),
                max_length=max(60, max_length),
            )
            last_prompt = f"[SYSTEM]\n{sys_prompt}\n\n[USER]\n{usr_prompt}"
            chunk_outputs.append(
                self._invoke_single(
                    provider,
                    resolved_model,
                    temperature,
                    sys_prompt,
                    usr_prompt,
                    max_words=max_length,
                )
            )

        # Reduce phase
        combined = "\n\n".join(chunk_outputs)
        sys_prompt, usr_prompt = self.prompt_registry.render(
            "summarize",
            prompt_version,
            document=combined,
            min_length=min_length,
            max_length=max_length,
        )
        final_output = self._invoke_single(
            provider, resolved_model, temperature, sys_prompt, usr_prompt, max_words=max_length
        )
        return LLMGenerationResult(
            text=final_output,
            provider=provider,
            model_name=resolved_model,
            chunks_processed=len(chunks),
            rendered_prompt=f"[MAP-REDUCE x{len(chunks)}]\n{last_prompt[:1200]}",
        )

    def generate_content(
        self,
        document: str,
        output_format: ContentFormat,
        audience: str,
        tone: str,
        provider: ModelProvider,
        model_name: str | None = None,
        prompt_version: str = "v1",
        max_words: int = 250,
        temperature: float = 0.3,
    ) -> LLMGenerationResult:
        """Generate structured content grounded in a source document."""
        resolved_model = self.resolve_model_name(provider, model_name)
        chunks = chunk_document(document, chunk_size=6000, chunk_overlap=300)
        source_text = chunks[0] if len(chunks) == 1 else "\n\n".join(chunks[:4])

        sys_prompt, usr_prompt = self.prompt_registry.render(
            "generate",
            prompt_version,
            document=source_text,
            output_format=output_format.value,
            audience=audience,
            tone=tone,
            max_words=max_words,
        )
        output = self._invoke_single(
            provider, resolved_model, temperature, sys_prompt, usr_prompt, max_words=max_words
        )
        return LLMGenerationResult(
            text=output,
            provider=provider,
            model_name=resolved_model,
            chunks_processed=len(chunks),
            rendered_prompt=f"[SYSTEM]\n{sys_prompt}\n\n[USER]\n{usr_prompt}",
        )

    def judge_summary(
        self,
        document: str,
        candidate_summary: str,
        provider: ModelProvider,
        model_name: str | None = None,
    ) -> tuple[str, str]:
        """Run the LLM-as-a-judge rubric prompt and return `(raw_json_text, model_name)`."""
        resolved_model = self.resolve_model_name(provider, model_name)
        sys_prompt, usr_prompt = self.prompt_registry.render(
            "judge",
            "v1",
            document=document[:8000],
            candidate_summary=candidate_summary,
        )
        raw = self._invoke_single(
            provider,
            resolved_model,
            temperature=0.0,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            max_words=220,
        )
        return raw, resolved_model
