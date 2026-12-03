"""Validated one-step physical counterfactuals with identical pre-state/actions."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .checkpoints import file_sha256


@dataclass(frozen=True)
class PairedBank:
    observations: np.ndarray
    actions: np.ndarray
    nominal_next: np.ndarray
    shifted_next: np.ndarray
    source_states: np.ndarray
    nominal_readback: np.ndarray
    shifted_readback: np.ndarray
    sha256: str
    metadata: dict


def validate_arrays(arrays, metadata):
    required = ("observations", "shifted_observations", "actions", "nominal_next",
                "shifted_next", "source_states", "nominal_readback", "shifted_readback")
    if any(name not in arrays for name in required):
        raise ValueError("Paired bank fields missing")
    obs = np.asarray(arrays["observations"])
    shifted_obs = np.asarray(arrays["shifted_observations"])
    action = np.asarray(arrays["actions"])
    n = len(action)
    if n < 1 or obs.shape != shifted_obs.shape or obs.shape != np.asarray(arrays["nominal_next"]).shape or \
            obs.shape != np.asarray(arrays["shifted_next"]).shape or obs.ndim != 2 or \
            action.ndim != 2 or len(obs) != n or len(arrays["source_states"]) != n or \
            any(len(arrays[name]) != n for name in ("nominal_readback", "shifted_readback")):
        raise ValueError("Paired bank shapes differ")
    if not np.allclose(obs, shifted_obs, rtol=0, atol=1e-10):
        raise ValueError("Physical pre-state observations differ")
    if any(not np.isfinite(np.asarray(arrays[name])).all() for name in required):
        raise ValueError("Nonfinite paired bank")
    if metadata.get("parameter") != "bthigh_damping" or metadata.get("severity") != 2.0 or \
            metadata.get("environment_id") != "HalfCheetah-v5":
        raise ValueError("Unexpected physical intervention")
    nominal = float(metadata["nominal_parameter"])
    if not np.allclose(arrays["nominal_readback"], nominal, rtol=0, atol=1e-10) or \
            not np.allclose(arrays["shifted_readback"], 2 * nominal, rtol=0, atol=1e-10):
        raise ValueError("Physical parameter readback differs")
    return n


def load_paired_bank(path: Path, expected_sha256: str, *, manifest: Path | None = None):
    path = Path(path)
    if file_sha256(path) != expected_sha256:
        raise ValueError("Paired bank hash mismatch")
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    if "metadata" not in arrays:
        raise ValueError("Paired bank metadata missing")
    metadata = json.loads(str(arrays.pop("metadata")))
    validate_arrays(arrays, metadata)
    if manifest is not None:
        record = json.loads(Path(manifest).read_text())
        if record["bank_sha256"] != expected_sha256 or record["source_bank_sha256"] != metadata["source_bank_sha256"]:
            raise ValueError("Paired bank manifest mismatch")
        source_path = Path(metadata["source_bank"])
        if file_sha256(source_path) != metadata["source_bank_sha256"]:
            raise ValueError("Source physical bank hash mismatch")
        index_sha = metadata.get("source_index_sha256")
        if index_sha is not None and file_sha256(source_path.parent / "dataset_index.json") != index_sha:
            raise ValueError("Source bank index hash mismatch")
        source_manifest_sha = metadata.get("source_manifest_sha256")
        if source_manifest_sha is not None and file_sha256(source_path.parent / "manifest.json") != source_manifest_sha:
            raise ValueError("Source bank manifest hash mismatch")
    if file_sha256(path) != expected_sha256:
        raise ValueError("Paired bank changed while reading")
    return PairedBank(arrays["observations"], arrays["actions"], arrays["nominal_next"],
                      arrays["shifted_next"], arrays["source_states"],
                      arrays["nominal_readback"], arrays["shifted_readback"], expected_sha256, metadata)
