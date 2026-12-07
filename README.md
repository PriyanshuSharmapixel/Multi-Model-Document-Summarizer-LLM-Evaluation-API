# Multi-Model Document Summarizer & LLM Evaluation API

A production-ready FastAPI service for **long-document summarization** and **content generation** that benchmarks local **Hugging Face Encoder-Decoder models (BART / T5)** against **prompt-based LLM APIs via LangChain**, complete with **versioned prompt engineering**, **ROUGE + LLM-as-a-judge evaluation**, **structured prompt/response error tracing**, **Docker packaging**, and **AWS EC2 deployment** tooling.

---

## Architecture

```
                         ┌─────────────────────────────────────────┐
                         │           FastAPI Service               │
                         │  Pydantic v2 Validation & Error Tracing │
                         └───────┬─────────────────────────┬───────┘
                                 │                         │
           ┌─────────────────────▼──────┐         ┌────────▼─────────────────────┐
           │ Encoder-Decoder Engine     │         │ Prompt-Based LLM Engine      │
           │ (Hugging Face + PyTorch)   │         │ (LangChain + Gemini/OpenAI)  │
           │ • BART / Flan-T5           │         │ • Versioned Prompts (v1-v3)  │
           │ • Token-aware chunking     │         │ • Map-Reduce long-doc chain  │
           └─────────────────────┬──────┘         └────────┬─────────────────────┘
                                 │                         │
                                 └───────────┬─────────────┘
                                             ▼
                         ┌─────────────────────────────────────────┐
                         │      Evaluation & Trace Pipeline        │
                         │ • ROUGE-1 / ROUGE-2 / ROUGE-L           │
                         │ • LLM-as-a-Judge (Faithfulness,         │
                         │   Conciseness, Coherence)               │
                         │ • Latency (ms) & Compression Ratio      │
                         │ • JSONL + SQLite Prompt/Response Logs   │
                         └─────────────────────────────────────────┘
```

---

## Key Features

- **Multi-Model Summarization & Comparison (`/api/v1/summarize`, `/api/v1/compare`)**:
  - Run **BART** (`facebook/bart-large-cnn`, `sshleifer/distilbart-cnn-12-6`) or **T5/Flan-T5** (`google/flan-t5-base`, `t5-small`) locally with PyTorch & Hugging Face `transformers`.
  - Run prompt-based LLMs via **LangChain** (Google Gemini `gemini-4-hydrogen` / `gemini-3.5-flash-lite`, OpenAI `gpt-4o-mini`, Anthropic, or deterministic local mock for offline testing).
  - Automatic token-aware **long-document chunking** and hierarchical map-reduce summarization for documents exceeding model context windows.
- **Content Generation (`/api/v1/generate`)**:
  - Generate executive briefs, technical blogs, bullet takeaways, or Q&A digests from source documents using versioned prompt templates.
- **Versioned Prompt Engineering (`prompts/`)**:
  - YAML-defined prompt templates (`v1`, `v2`, `v3`) with explicit parameters, system instructions, and changelogs.
- **Automated Evaluation Engine (`/api/v1/evaluate` & `scripts/evaluate.py`)**:
  - Computes **ROUGE-1, ROUGE-2, ROUGE-L**, **compression ratio**, **latency (ms)**, **lexical grounding**, and **LLM-as-a-judge** scores (faithfulness, conciseness, coherence on a 1–5 scale).
  - Generates Markdown & JSON comparison reports across models and prompt versions.
- **Prompt & Response Error Tracing (`/api/v1/traces`)**:
  - Logs every rendered prompt, model configuration, raw output, latency, and error stack trace to SQLite + JSONL for rapid root-cause debugging.
- **Docker & AWS EC2 Ready**:
  - Multi-stage `Dockerfile`, `docker-compose.yml`, and `deploy/ec2-setup.sh` for fast EC2 provisioning.

---

## Project Structure

```text
.
├── app/
│   ├── main.py                  # FastAPI entrypoint, lifespan, exception handlers
│   ├── core/
│   │   └── config.py            # Pydantic Settings environment configuration
│   ├── schemas/
│   │   └── models.py            # Strict Pydantic v2 request/response/eval/trace models
│   ├── api/
│   │   └── routes.py            # REST endpoints (/health, /summarize, /generate, /compare, /evaluate, /prompts, /traces)
│   └── services/
│       ├── chunker.py           # Token/character-aware long-document splitter
│       ├── hf_summarizer.py     # Hugging Face BART/T5 PyTorch inference service
│       ├── llm_service.py       # LangChain multi-provider LLM client + mock fallback
│       ├── prompt_registry.py   # Versioned YAML prompt loader & renderer
│       ├── evaluator.py         # ROUGE + conciseness + LLM-as-a-judge evaluator
│       └── trace_logger.py      # SQLite + JSONL prompt/response/error tracer
├── prompts/
│   ├── summarize_v1.yaml
│   ├── summarize_v2.yaml
│   ├── summarize_v3.yaml
│   └── generate_v1.yaml
├── data/
│   └── eval_dataset.json        # Sample benchmark documents & reference summaries
├── scripts/
│   └── evaluate.py              # CLI evaluation & prompt benchmarking script
├── deploy/
│   ├── ec2-setup.sh             # Ubuntu EC2 bootstrap script (Docker + Compose + firewall)
│   └── docker-compose.prod.yml  # Production compose with Nginx / persistent volumes
├── tests/
│   ├── test_api.py
│   ├── test_chunker_and_prompts.py
│   └── test_evaluator_and_traces.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Quick Start (Local)

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add GEMINI_API_KEY and/or OPENAI_API_KEY (optional for mock/HF-only runs)
```

### 3. Run the FastAPI server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open interactive Swagger docs at `http://localhost:8000/docs`.

---

## API Examples

### Summarize with BART/T5 or LangChain LLM

```bash
curl -X POST http://localhost:8000/api/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "document": "Long article or technical report text...",
    "provider": "huggingface",
    "model_name": "sshleifer/distilbart-cnn-12-6",
    "prompt_version": "v2",
    "max_length": 150,
    "min_length": 40
  }'
```

### Compare Encoder-Decoder vs. Prompt-Based LLM

```bash
curl -X POST http://localhost:8000/api/v1/compare \
  -H "Content-Type: application/json" \
  -d '{
    "document": "Long document text...",
    "reference_summary": "Optional reference summary for ROUGE scoring...",
    "prompt_version": "v3",
    "models": [
      {"provider": "huggingface", "model_name": "sshleifer/distilbart-cnn-12-6"},
      {"provider": "gemini", "model_name": "gemini-4-hydrogen"}
    ],
    "run_judge": true
  }'
```

### Run Offline / CLI Evaluation Script

```bash
python scripts/evaluate.py \
  --dataset data/eval_dataset.json \
  --prompt-versions v1 v2 v3 \
  --models huggingface:sshleifer/distilbart-cnn-12-6 mock:mock-llm \
  --output-dir reports
```

---

## Docker Deployment

```bash
# Build and run with Docker Compose
docker compose up --build -d

# Check health
curl http://localhost:8000/api/v1/health
```

---

## AWS EC2 Deployment Guide

1. **Launch an EC2 Instance**:
   - AMI: **Ubuntu 24.04 LTS**
   - Instance type: `t3.large` (8 GB RAM recommended for BART/T5 PyTorch inference; `g4dn.xlarge` if using GPU)
   - Storage: **30 GB gp3 EBS** (PyTorch + Hugging Face model weights cache)
   - Security Group inbound rules: SSH (`22`), HTTP (`80`), API (`8000`)

2. **Bootstrap the EC2 instance**:
   ```bash
   ssh -i your-key.pem ubuntu@<EC2_PUBLIC_IP>
   git clone https://github.com/PriyanshuSharmapixel/Multi-Model-Document-Summarizer-LLM-Evaluation-API.git
   cd Multi-Model-Document-Summarizer-LLM-Evaluation-API
   bash deploy/ec2-setup.sh
   ```

3. **Configure secrets & launch**:
   ```bash
   cp .env.example .env
   nano .env   # Add GEMINI_API_KEY / OPENAI_API_KEY
   docker compose -f deploy/docker-compose.prod.yml up -d --build
   ```

4. **Trace Output Errors**:
   - Inspect `/api/v1/traces?status=error` or tail `logs/traces.jsonl` on the mounted volume.

---

## Running Tests

```bash
pytest -v
```
