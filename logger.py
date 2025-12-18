from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional


# --- tiny helpers -----------------------------------------------------------

def _utc_now_iso() -> str:
    # Chill: always log in UTC, makes debugging across machines way easier.
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _safe_json_value(v: Any) -> Any:
    """
    Make sure logs never crash because some field isn't JSON serializable.
    If it's not a basic type, we convert it to str().
    """
    if v is None:
        return None
    if isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_safe_json_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe_json_value(val) for k, val in v.items()}
    # fallback for dataclasses / objects / exceptions / whatever
    return str(v)


# --- JSON formatter ---------------------------------------------------------

class JsonFormatter(logging.Formatter):
    """
    Structured logs in JSON.
    Perfect for:
    - terminal debugging
    - saving JSONL to file
    - later ingestion into ELK / Loki / etc.
    """

    # These are the fields we *care about* in your project.
    PROJECT_FIELDS = {
        "trace_id",
        "agent",
        "stage",
        "event",
        "job_file",
        "job_title",
        "company",
        "before_score",
        "after_score",
        "improvement",
        "duration_ms",
        "attempt",
    }

    def format(self, record: logging.LogRecord) -> str:
        base: Dict[str, Any] = {
            "ts": _utc_now_iso(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Pull supported "extra" fields if they exist on the record
        for key in self.PROJECT_FIELDS:
            if hasattr(record, key):
                base[key] = _safe_json_value(getattr(record, key))

        # If an exception is logged, include it in a readable way
        if record.exc_info:
            base["exc"] = self.formatException(record.exc_info)

        return json.dumps(base, ensure_ascii=False)


# --- public API -------------------------------------------------------------

def get_logger(name: str = "ai_agents") -> logging.Logger:
    """
    Create (or return) a singleton-style logger.
    It won't add duplicate handlers if imported multiple times.
    """

    logger = logging.getLogger(name)

    # If it's already configured, just reuse it (prevents duplicate logs).
    if getattr(logger, "_configured", False):
        return logger

    level_str = os.getenv("LOG_LEVEL", "INFO").upper().strip()
    level = getattr(logging, level_str, logging.INFO)
    logger.setLevel(level)
    logger.propagate = False  # don't double-log via root logger

    formatter = JsonFormatter()

    # 1) stdout handler (always on)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(level)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    # 2) optional JSONL file handler
    #    Example: set LOG_PATH=outputs/run_logs.jsonl
    log_path = os.getenv("LOG_PATH", "").strip()
    if log_path:
        # make sure folder exists
        folder = os.path.dirname(log_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger._configured = True
    return logger


def log_event(logger: logging.Logger, msg: str, **fields: Any) -> None:
    """
    Small convenience wrapper so your orchestrator code stays clean.
    You pass structured fields, we attach them via logging 'extra'.

    Example:
        log_event(logger, "agent_start", trace_id=..., agent="JobAnalysisAgent", stage="job_analysis", event="agent_start")
    """
    safe_fields = {k: _safe_json_value(v) for k, v in fields.items()}
    logger.info(msg, extra=safe_fields)
