"""Select completed representative P3 snapshots for fixed-bank geometry."""

from __future__ import annotations

import json
from pathlib import Path

from . import p4a_evaluation as p4a
from .evaluation_bank import bank_provenance


def selected_bank(directory: Path, *, parameter: str | None = None,
                  severity: float | None = None) -> dict:
    """Select the first indexed trajectory; geometry_job verifies its hash."""
    rows = json.loads((directory / "dataset_index.json").read_text())
    matched = [row for row in rows if (
        row["condition"].get("schedule") == ("nominal" if parameter is None else "fixed") and
        (parameter is None or (row["condition"].get("parameter") == parameter and
                               row["condition"].get("severity") == severity)))]
    if not matched:
        raise ValueError(f"No geometry bank trajectory in {directory}: {parameter} {severity}")
    return min(matched, key=lambda row: row["seed"])


def geometry_jobs(p3root: Path, queue: dict, nominal: Path, nominal_bank: Path,
                  shifted_bank: Path, *, radii: list[float], directions: int,
                  lanczos_iterations: int) -> list[dict]:
    nominal_sha = p4a.file_sha(nominal / "model.pt")
    if nominal_sha != queue["nominal_sha256"]:
        raise ValueError("Nominal checkpoint identity differs from P3")
    for directory in (nominal_bank, shifted_bank):
        if bank_provenance(directory)["expected_checkpoint_sha256"] != nominal_sha:
            raise ValueError(f"Bank nominal checkpoint identity differs: {directory}")
    nominal_row = selected_bank(nominal_bank)
    bank_by_shift = {
        shift: selected_bank(shifted_bank, parameter=shift[0], severity=shift[1])
        for shift in p4a.REPRESENTATIVE_SHIFTS}
    jobs = []

    def append(*, checkpoint: Path, snapshot_sha: str, method: str,
               adaptation_seed: int, shift: tuple[str, float] | None,
               bank_dir: Path, bank_row: dict):
        identity = dict(snapshot_sha256=snapshot_sha, bank_sha256=bank_row["sha256"],
                        bank_seed=bank_row["seed"], metric="geometry", radii=radii,
                        directions=directions, lanczos_iterations=lanczos_iterations)
        jobs.append(dict(job_id=p4a.digest(identity), checkpoint_id=snapshot_sha,
                         checkpoint_path=str(checkpoint), snapshot_sha256=snapshot_sha,
                         method=method, adaptation_seed=adaptation_seed,
                         training_shift=(dict(parameter=shift[0], severity=shift[1])
                                         if shift else None), environment_steps=(10000 if shift else 0),
                         bank_dir=str(bank_dir), bank_file=bank_row["file"],
                         bank_sha256=bank_row["sha256"], evaluation_seed=bank_row["seed"],
                         environment=bank_row["condition"]))

    for directory, bank_row in [(nominal_bank, nominal_row)] + [
            (shifted_bank, bank_by_shift[shift]) for shift in sorted(bank_by_shift)]:
        append(checkpoint=nominal / "model.pt", snapshot_sha=nominal_sha,
               method="Frozen", adaptation_seed=0, shift=None,
               bank_dir=directory, bank_row=bank_row)

    for task in queue["tasks"]:
        shift = (task["parameter"], task["severity"])
        if task["experiment"] != "e2-shifted" or shift not in p4a.REPRESENTATIVE_SHIFTS:
            continue
        child = p4a.child_path(p3root, queue, task)
        if p4a.completed_child(child, task, nominal_sha) is None:
            raise ValueError(f"P3 run is incomplete: {child}")
        snapshot = child / "snapshot-0010000.pt"
        snapshot_sha = p4a.file_sha(snapshot)
        for directory, bank_row in ((nominal_bank, nominal_row),
                                    (shifted_bank, bank_by_shift[shift])):
            append(checkpoint=snapshot, snapshot_sha=snapshot_sha,
                   method=task["method"], adaptation_seed=task["seed"], shift=shift,
                   bank_dir=directory, bank_row=bank_row)
    if len(jobs) != 99 or len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError(f"Expected 99 distinct representative geometry jobs, found {len(jobs)}")
    return jobs
