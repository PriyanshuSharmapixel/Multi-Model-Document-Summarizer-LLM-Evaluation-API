"""Integration tests for FastAPI endpoints, Pydantic validation, and tracing."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.api.routes import build_service_container
from app.core.config import Settings
from app.main import create_app
from app.services.hf_summarizer import HFSummarizationResult


SAMPLE_DOC = (
    "In Q3 2026, the Core ML Platform team migrated its document processing microservice "
    "to containerized Docker deployments on AWS EC2 c6i.2xlarge instances. Before this "
    "change, p95 summarization latency averaged 2,450 ms and memory spikes triggered "
    "three out-of-memory restarts per week. Introducing token-aware chunking with a "
    "1,800-character window, lazy Hugging Face model caching, and structured prompt "
    "logging lowered p95 latency by 41% to 1,440 ms and eliminated crashes."
)


def _make_test_client(tmp_path: Path) -> TestClient:
    app = create_app()
    settings = Settings(
        prompts_dir=Path("prompts"),
        trace_db_path=tmp_path / "traces.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
        gemini_api_key=None,
        openai_api_key=None,
        anthropic_api_key=None,
    )
    container = build_service_container(settings)

    # Stub HF weight download so tests stay fast and offline-safe while exercising the full route
    def fake_hf_summarize(
        document: str,
        model_name: str | None = None,
        max_length: int = 160,
        min_length: int = 40,
        chunk_size: int = 1800,
        chunk_overlap: int = 200,
    ) -> HFSummarizationResult:
        return HFSummarizationResult(
            summary=(
                "The Core ML Platform team moved its document microservice to Docker on AWS EC2, "
                "adding chunking and model caching to cut p95 latency by 41% to 1,440 ms."
            ),
            model_name=model_name or "sshleifer/distilbart-cnn-12-6",
            chunks_processed=1,
            device="cpu",
            rendered_prompt=document[:200],
        )

    container.hf_summarizer.summarize = fake_hf_summarize  # type: ignore[method-assign]
    app.state.services = container
    return TestClient(app)


def test_health_and_prompts_endpoints(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "summarize:v2" in body["available_prompts"]

    prompts_resp = client.get("/api/v1/prompts?task=summarize")
    assert prompts_resp.status_code == 200
    assert len(prompts_resp.json()) >= 3


def test_summarize_generate_compare_evaluate_and_traces(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    # 1. Summarize with HF encoder-decoder stub
    sum_hf = client.post(
        "/api/v1/summarize",
        json={
            "document": SAMPLE_DOC,
            "provider": "huggingface",
            "model_name": "sshleifer/distilbart-cnn-12-6",
            "prompt_version": "v2",
            "max_length": 120,
            "min_length": 30,
        },
    )
    assert sum_hf.status_code == 200
    assert sum_hf.json()["metadata"]["architecture"] == "encoder-decoder"

    # 2. Content generation with mock LLM
    gen_resp = client.post(
        "/api/v1/generate",
        json={
            "document": SAMPLE_DOC,
            "output_format": "bullet_takeaways",
            "provider": "mock",
            "prompt_version": "v1",
            "max_words": 120,
        },
    )
    assert gen_resp.status_code == 200
    assert "- " in gen_resp.json()["content"]

    # 3. Compare BART vs prompt-based LLM with ROUGE & Judge
    cmp_resp = client.post(
        "/api/v1/compare",
        json={
            "document": SAMPLE_DOC,
            "reference_summary": (
                "The Core ML Platform team deployed Docker on AWS EC2 with chunking and logging, "
                "reducing p95 latency by 41% to 1,440 ms."
            ),
            "prompt_version": "v3",
            "run_judge": True,
            "models": [
                {"provider": "huggingface", "model_name": "sshleifer/distilbart-cnn-12-6"},
                {"provider": "mock", "model_name": "mock-llm"},
            ],
        },
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert len(cmp_data["results"]) == 2
    assert cmp_data["winner_by_overall"] is not None
    assert cmp_data["fastest_model"] is not None
    assert cmp_data["results"][0]["metrics"]["rouge"]["rouge1"] > 0.3

    # 4. Trigger error trace (missing Gemini API key) and verify trace logging
    err_resp = client.post(
        "/api/v1/summarize",
        json={
            "document": SAMPLE_DOC,
            "provider": "gemini",
            "prompt_version": "v2",
        },
    )
    assert err_resp.status_code == 400

    traces_resp = client.get("/api/v1/traces?status=error")
    assert traces_resp.status_code == 200
    error_traces = traces_resp.json()
    assert len(error_traces) == 1
    assert error_traces[0]["error_type"] == "MissingAPIKeyError"


def test_pydantic_validation_rejects_invalid_bounds(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    bad_resp = client.post(
        "/api/v1/summarize",
        json={
            "document": SAMPLE_DOC,
            "provider": "mock",
            "max_length": 40,
            "min_length": 60,
        },
    )
    assert bad_resp.status_code == 422
