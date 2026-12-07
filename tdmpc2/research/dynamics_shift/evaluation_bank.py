"""Read-only loading of existing fixed NS-Gym trajectory banks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bank_index(directory: Path) -> list[dict[str, Any]]:
    directory = directory.resolve(strict=True)
    rows = json.loads((directory / "dataset_index.json").read_text())
    if not isinstance(rows, list):
        raise ValueError("Bank index is not a list")
    for row in rows:
        if not isinstance(row, dict) or not all(key in row for key in ("file", "sha256", "seed", "condition")):
            raise ValueError("Incomplete bank index row")
        source = directory / row["file"]
        if source.resolve().parent != directory:
            raise ValueError("Bank file escapes its directory")
        if not source.is_file() or _sha256(source) != row["sha256"]:
            raise ValueError(f"Bank hash mismatch: {source}")
    return rows


def bank_provenance(directory: Path) -> dict[str, Any]:
    directory = directory.resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    completion = json.loads((directory / "completion.json").read_text())
    if completion.get("status") != "PASS" or not manifest.get("expected_checkpoint_sha256"):
        raise ValueError("Bank provenance is incomplete")
    return dict(expected_checkpoint_sha256=manifest["expected_checkpoint_sha256"],
                stage=manifest.get("stage"), completion_status=completion["status"])


def load_trajectory(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    directory = directory.resolve(strict=True)
    source = directory / record["file"]
    if source.resolve().parent != directory or _sha256(source) != record["sha256"]:
        raise ValueError("Bank file identity changed")
    with np.load(source, allow_pickle=False) as source_file:
        observations = source_file["observations"].copy()
        actions = source_file["actions"].copy()
    if observations.ndim != 2 or actions.ndim != 2 or len(observations) != len(actions) + 1:
        raise ValueError("Bank trajectory has incompatible observation/action lengths")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("Bank trajectory contains nonfinite values")
    return dict(observations=observations, actions=actions,
                bank_sha256=record["sha256"], seed=record["seed"],
                condition=record["condition"])
