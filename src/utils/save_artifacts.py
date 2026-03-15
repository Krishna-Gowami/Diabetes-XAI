"""
Artifact saving utilities — atomic writes to prevent partial saves.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

log = get_logger("artifact_saver")


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_pickle(obj: Any, dest: str | Path, label: str = "object") -> str:
    """Atomically pickle *obj* to *dest*. Returns sha256 of saved file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, delete=False, suffix=".tmp"
    ) as tmp:
        tmp_path = Path(tmp.name)
        pickle.dump(obj, tmp)

    shutil.move(str(tmp_path), dest)
    checksum = _compute_sha256(dest)
    log.info("Saved %s -> %s  [sha256=%s...]", label, dest, checksum[:12])
    return checksum


def save_json(data: dict | list, dest: str | Path, label: str = "json") -> None:
    """Atomically write *data* as JSON to *dest*."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, delete=False, suffix=".tmp", mode="w", encoding="utf-8"
    ) as tmp:
        tmp_path = Path(tmp.name)
        json.dump(data, tmp, indent=2, default=str)

    shutil.move(str(tmp_path), dest)
    log.info("Saved %s -> %s", label, dest)


def save_all_training_artifacts(
    *,
    best_model: Any,
    scaler: Any,
    ctgan_model: Any,
    feature_columns: list[str],
    evaluation_report: dict,
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, str]:
    """Save every training artifact atomically. Returns {name: checksum}."""
    ad = Path(artifacts_dir)
    checksums: dict[str, str] = {}

    checksums["diabetes_model"] = save_pickle(best_model,  ad / "diabetes_model.pkl", "best_model")
    checksums["scaler"]         = save_pickle(scaler,       ad / "scaler.pkl",         "scaler")
    checksums["ctgan_model"]    = save_pickle(ctgan_model,  ad / "ctgan_model.pkl",    "ctgan")
    save_json(feature_columns,   ad / "feature_columns.json", "feature_columns")
    save_json(evaluation_report, ad / "evaluation_report.json", "eval_report")

    # Write a manifest so inference can verify artifact integrity
    manifest = {
        "checksums": checksums,
        "artifact_dir": str(ad.resolve()),
    }
    save_json(manifest, ad / "manifest.json", "manifest")
    return checksums
