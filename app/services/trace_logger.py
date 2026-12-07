"""Structured prompt/response trace logger (SQLite + JSONL) for debugging output errors."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Lock
import uuid

from app.schemas.models import TraceRecord


class TraceLogger:
    """Persists prompt inputs, model outputs, latencies, and error traces."""

    def __init__(self, db_path: Path | str, jsonl_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.jsonl_path = Path(jsonl_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    rendered_prompt TEXT NOT NULL,
                    input_chars INTEGER NOT NULL,
                    chunks_count INTEGER NOT NULL,
                    raw_response TEXT,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    error_type TEXT,
                    error_detail TEXT
                )
                """
            )
            conn.commit()

    def log(
        self,
        *,
        endpoint: str,
        provider: str,
        model_name: str,
        prompt_version: str,
        rendered_prompt: str,
        input_chars: int,
        chunks_count: int,
        raw_response: str | None,
        latency_ms: float,
        status: str,
        error_type: str | None = None,
        error_detail: str | None = None,
        trace_id: str | None = None,
    ) -> TraceRecord:
        """Record a single inference or evaluation trace to SQLite and JSONL."""
        record = TraceRecord(
            trace_id=trace_id or str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc),
            endpoint=endpoint,
            provider=provider,
            model_name=model_name,
            prompt_version=prompt_version,
            rendered_prompt=rendered_prompt[:8000],
            input_chars=input_chars,
            chunks_count=chunks_count,
            raw_response=raw_response[:8000] if raw_response is not None else None,
            latency_ms=round(latency_ms, 2),
            status=status,
            error_type=error_type,
            error_detail=error_detail,
        )
        payload = record.model_dump(mode="json")

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO traces (
                        trace_id, timestamp, endpoint, provider, model_name,
                        prompt_version, rendered_prompt, input_chars, chunks_count,
                        raw_response, latency_ms, status, error_type, error_detail
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["trace_id"],
                        payload["timestamp"],
                        payload["endpoint"],
                        payload["provider"],
                        payload["model_name"],
                        payload["prompt_version"],
                        payload["rendered_prompt"],
                        payload["input_chars"],
                        payload["chunks_count"],
                        payload["raw_response"],
                        payload["latency_ms"],
                        payload["status"],
                        payload["error_type"],
                        payload["error_detail"],
                    ),
                )
                conn.commit()

            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        return record

    def list_traces(
        self,
        status: str | None = None,
        provider: str | None = None,
        prompt_version: str | None = None,
        limit: int = 50,
    ) -> list[TraceRecord]:
        """Query stored traces ordered from newest to oldest."""
        clauses: list[str] = []
        params: list[object] = []

        if status:
            clauses.append("status = ?")
            params.append(status)
        if provider:
            clauses.append("provider = ?")
            params.append(provider)
        if prompt_version:
            clauses.append("prompt_version = ?")
            params.append(prompt_version)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM traces {where_sql} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [TraceRecord(**dict(row)) for row in rows]

    def get_trace(self, trace_id: str) -> TraceRecord | None:
        """Retrieve a single trace by ID."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        return TraceRecord(**dict(row)) if row else None
