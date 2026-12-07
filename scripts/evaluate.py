"""CLI script for versioned prompt engineering & multi-model LLM evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

# Allow running directly as `python scripts/evaluate.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api.routes import build_service_container
from app.core.config import get_settings
from app.schemas.models import ModelProvider


def parse_model_spec(spec: str) -> tuple[ModelProvider, str | None]:
    if ":" in spec:
        prov, model = spec.split(":", 1)
        return ModelProvider(prov.strip().lower()), model.strip() or None
    return ModelProvider(spec.strip().lower()), None


def build_markdown_report(summary_rows: list[dict], detailed_rows: list[dict]) -> str:
    lines = [
        "# Multi-Model Summarization & Prompt Evaluation Report",
        "",
        "## Aggregate Comparison by Model & Prompt Version",
        "",
        "| Model | Prompt | Samples | Avg Latency (ms) | ROUGE-1 | ROUGE-2 | ROUGE-L | Grounding | Faithfulness | Conciseness | Coherence | Overall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| `{row['model']}` | `{row['prompt_version']}` | {row['samples']} | "
            f"{row['avg_latency_ms']:.1f} | {row['avg_rouge1']:.4f} | {row['avg_rouge2']:.4f} | "
            f"{row['avg_rougeL']:.4f} | {row['avg_grounding']:.4f} | "
            f"{row['avg_faithfulness']:.2f} | {row['avg_conciseness']:.2f} | "
            f"{row['avg_coherence']:.2f} | **{row['avg_overall']:.2f}** |"
        )

    lines.extend(["", "## Per-Document Outputs", ""])
    for item in detailed_rows:
        lines.append(f"### {item['doc_id']} — `{item['model']}` (`{item['prompt_version']}`)")
        if item["status"] != "ok":
            lines.append(f"- **Error**: `{item['error']}`")
        else:
            lines.append(f"- **Latency**: {item['latency_ms']:.1f} ms | **Compression**: {item['compression_ratio']:.2%}")
            if item.get("rouge"):
                r = item["rouge"]
                lines.append(f"- **ROUGE**: R1={r['rouge1']:.4f}, R2={r['rouge2']:.4f}, RL={r['rougeL']:.4f}")
            if item.get("judge"):
                j = item["judge"]
                lines.append(
                    f"- **Judge ({j['judge_model']})**: Faithfulness={j['faithfulness']}/5, "
                    f"Conciseness={j['conciseness']}/5, Coherence={j['coherence']}/5 "
                    f"(Overall={j['overall']}/5) — _{j['rationale']}_"
                )
            lines.append(f"- **Summary**: {item['summary']}")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate BART/T5 vs prompt-based LLMs across versioned prompts."
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset.json"))
    parser.add_argument("--prompt-versions", nargs="+", default=["v1", "v2", "v3"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mock:mock-llm"],
        help="Model specs in <provider>:<model_name> format (e.g. huggingface:sshleifer/distilbart-cnn-12-6 gemini:gemini-4-hydrogen mock:mock-llm)",
    )
    parser.add_argument("--max-length", type=int, default=140)
    parser.add_argument("--min-length", type=int, default=35)
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM-as-a-judge checks.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    settings = get_settings()
    services = build_service_container(settings)

    detailed_rows: list[dict] = []
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for model_spec in args.models:
        provider, model_name = parse_model_spec(model_spec)
        resolved_model = services.llm_service.resolve_model_name(provider, model_name)
        label = f"{provider.value}:{resolved_model}"

        # Encoder-Decoder does not change output across prompt templates; still tag prompt_version for matrix parity
        for prompt_version in args.prompt_versions:
            for item in dataset:
                doc_id = item["id"]
                document = item["document"]
                ref = item.get("reference_summary")
                start = time.perf_counter()

                try:
                    if provider == ModelProvider.HUGGINGFACE:
                        res = services.hf_summarizer.summarize(
                            document=document,
                            model_name=resolved_model,
                            max_length=args.max_length,
                            min_length=args.min_length,
                        )
                        summary = res.summary
                        chunks = res.chunks_processed
                        rendered_prompt = res.rendered_prompt
                    else:
                        res = services.llm_service.summarize(
                            document=document,
                            provider=provider,
                            model_name=resolved_model,
                            prompt_version=prompt_version,
                            max_length=args.max_length,
                            min_length=args.min_length,
                        )
                        summary = res.text
                        chunks = res.chunks_processed
                        rendered_prompt = res.rendered_prompt

                    latency_ms = (time.perf_counter() - start) * 1000.0
                    metrics = services.evaluator.evaluate(
                        document=document,
                        candidate_summary=summary,
                        latency_ms=latency_ms,
                        reference_summary=ref,
                        run_judge=not args.no_judge,
                    )
                    services.trace_logger.log(
                        endpoint="cli:evaluate",
                        provider=provider.value,
                        model_name=resolved_model,
                        prompt_version=prompt_version,
                        rendered_prompt=rendered_prompt,
                        input_chars=len(document),
                        chunks_count=chunks,
                        raw_response=summary,
                        latency_ms=latency_ms,
                        status="ok",
                    )

                    row = {
                        "doc_id": doc_id,
                        "model": label,
                        "prompt_version": prompt_version,
                        "status": "ok",
                        "summary": summary,
                        "latency_ms": metrics.latency_ms,
                        "compression_ratio": metrics.compression_ratio,
                        "lexical_grounding": metrics.lexical_grounding,
                        "rouge": metrics.rouge.model_dump() if metrics.rouge else None,
                        "judge": metrics.judge.model_dump() if metrics.judge else None,
                    }
                    detailed_rows.append(row)
                    grouped[(label, prompt_version)].append(row)

                except Exception as exc:
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    services.trace_logger.log(
                        endpoint="cli:evaluate",
                        provider=provider.value,
                        model_name=resolved_model,
                        prompt_version=prompt_version,
                        rendered_prompt=f"[eval error prompt={prompt_version}]",
                        input_chars=len(document),
                        chunks_count=0,
                        raw_response=None,
                        latency_ms=latency_ms,
                        status="error",
                        error_type=type(exc).__name__,
                        error_detail=str(exc),
                    )
                    detailed_rows.append(
                        {
                            "doc_id": doc_id,
                            "model": label,
                            "prompt_version": prompt_version,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

    summary_rows: list[dict] = []
    for (label, prompt_version), rows in grouped.items():
        n = len(rows)
        avg = lambda vals: sum(vals) / max(len(vals), 1)
        rouge_rows = [r["rouge"] for r in rows if r.get("rouge")]
        judge_rows = [r["judge"] for r in rows if r.get("judge")]
        summary_rows.append(
            {
                "model": label,
                "prompt_version": prompt_version,
                "samples": n,
                "avg_latency_ms": round(avg([r["latency_ms"] for r in rows]), 2),
                "avg_rouge1": round(avg([r["rouge1"] for r in rouge_rows]), 4) if rouge_rows else 0.0,
                "avg_rouge2": round(avg([r["rouge2"] for r in rouge_rows]), 4) if rouge_rows else 0.0,
                "avg_rougeL": round(avg([r["rougeL"] for r in rouge_rows]), 4) if rouge_rows else 0.0,
                "avg_grounding": round(avg([r["lexical_grounding"] for r in rows]), 4),
                "avg_faithfulness": round(avg([r["faithfulness"] for r in judge_rows]), 2) if judge_rows else 0.0,
                "avg_conciseness": round(avg([r["conciseness"] for r in judge_rows]), 2) if judge_rows else 0.0,
                "avg_coherence": round(avg([r["coherence"] for r in judge_rows]), 2) if judge_rows else 0.0,
                "avg_overall": round(avg([r["overall"] for r in judge_rows]), 2) if judge_rows else 0.0,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "eval_results.json"
    md_path = args.output_dir / "eval_report.md"

    json_path.write_text(
        json.dumps({"summary": summary_rows, "details": detailed_rows}, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(build_markdown_report(summary_rows, detailed_rows), encoding="utf-8")

    print(f"Evaluation complete. Saved:\n- {json_path}\n- {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
