"""
Centralized logging utility for the Diabetes XAI System.

Features:
  - Rotating file handler (10 MB, 5 backups) per log category
  - Color-coded console output
  - Per-module named loggers
  - Structured JSON log option for API layer
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


# ── ANSI colour codes ──────────────────────────────────────────────────────────
class _Colours:
    RESET   = "\033[0m"
    GREY    = "\033[90m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    RED     = "\033[91m"
    BOLD_RED= "\033[1;91m"

    LEVEL_COLOURS = {
        "DEBUG":    GREY,
        "INFO":     CYAN,
        "WARNING":  YELLOW,
        "ERROR":    RED,
        "CRITICAL": BOLD_RED,
    }


class _ColourFormatter(logging.Formatter):
    """Console formatter with per-level ANSI colours."""

    FMT = "%(asctime)s | %(name)-22s | %(levelname)-8s | %(message)s"
    DATE_FMT = "%Y-%m-%d %H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        colour = _Colours.LEVEL_COLOURS.get(record.levelname, _Colours.RESET)
        formatter = logging.Formatter(
            f"{colour}{self.FMT}{_Colours.RESET}",
            datefmt=self.DATE_FMT,
        )
        return formatter.format(record)


class _JsonFormatter(logging.Formatter):
    """Structured JSON log formatter — useful for API/inference logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.utcfromtimestamp(record.created).isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


# ── Registry — avoid duplicate handlers ───────────────────────────────────────
_REGISTRY: dict[str, logging.Logger] = {}
_LOG_DIR: Optional[Path] = None


def _ensure_log_dir(log_dir: str | Path = "logs") -> Path:
    global _LOG_DIR
    if _LOG_DIR is None:
        _LOG_DIR = Path(log_dir)
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
    return _LOG_DIR


def get_logger(
    name: str,
    *,
    log_file: Optional[str] = None,
    level: str = "INFO",
    log_dir: str | Path = "logs",
    json_file: bool = False,
    max_bytes: int = 10_485_760,
    backup_count: int = 5,
) -> logging.Logger:
    """
    Return (or create) a named logger.

    Parameters
    ----------
    name        : Module/component name shown in every log line.
    log_file    : Filename for the rotating log file (under log_dir/).
                  Pass ``None`` to skip file logging.
    level       : Log level string.  Default "INFO".
    log_dir     : Directory for log files.  Default "logs/".
    json_file   : If True the *file* handler writes JSON lines (API use-case).
    max_bytes   : Rotating file max size.
    backup_count: Number of backup files.
    """
    if name in _REGISTRY:
        return _REGISTRY[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # ── Console handler ───────────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(_ColourFormatter())
    logger.addHandler(console_handler)

    # ── Rotating file handler ─────────────────────────────────────────────────
    if log_file is not None:
        log_path = _ensure_log_dir(log_dir) / log_file
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        fmt = _JsonFormatter() if json_file else logging.Formatter(
            "%(asctime)s | %(name)-22s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    _REGISTRY[name] = logger
    return logger


# ── Convenience pre-built loggers ─────────────────────────────────────────────
def get_training_logger() -> logging.Logger:
    return get_logger("training", log_file="training.log")

def get_inference_logger() -> logging.Logger:
    return get_logger("inference", log_file="inference.log", json_file=True)

def get_api_logger() -> logging.Logger:
    return get_logger("api", log_file="api.log", json_file=True)

def get_data_logger() -> logging.Logger:
    return get_logger("data_processing", log_file="training.log")

def get_shap_logger() -> logging.Logger:
    return get_logger("shap_explainer", log_file="training.log")
