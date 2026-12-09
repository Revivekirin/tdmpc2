"""Select immutable representative P3 snapshots for error propagation."""

from __future__ import annotations

from pathlib import Path

from . import p4a_evaluation as p4a
from .evaluation_bank import bank_provenance
from .p4b_geometry import selected_bank


SNAPSHOTS = (3000, 10000)
HORIZONS = (1, 3, 5, 10, 20)


def propagation_jobs(p3root: Path, queue: dict, nominal: Path,
                     nominal_bank: Path, shifted_bank: Path,
                     *, start_stride: int, jacobian_iterations: int) -> list[dict]:
    nominal_sha = p4a.file_sha(nominal / "model.pt")
    if nominal_sha != queue["nominal_sha256"]:
        raise ValueError("Nominal checkpoint identity differs from P3")
    for directory in (nominal_bank, shifted_bank):
        if bank_provenance(directory)["expected_checkpoint_sha256"] != nominal_sha:
            raise ValueError(f"Bank nominal checkpoint identity differs: {directory}")
    nominal_row = selected_bank(nominal_bank)
    shifted_rows = {shift: selected_bank(shifted_bank, parameter=shift[0], severity=shift[1])
                    for shift in p4a.REPRESENTATIVE_SHIFTS}
    jobs = []

    def add(checkpoint: Path, sha: str, method: str, seed: int, step: int,
            training_shift: tuple[str, float] | None, directory: Path, bank: dict):
        identity = dict(metric="p5a_error_propagation", snapshot_sha256=sha,
                        bank_sha256=bank["sha256"], horizons=HORIZONS,
                        start_stride=start_stride, jacobian_iterations=jacobian_iterations)
        jobs.append(dict(job_id=p4a.digest(identity), checkpoint_id=sha,
                         checkpoint_path=str(checkpoint), snapshot_sha256=sha,
                         method=method, adaptation_seed=seed, environment_steps=step,
                         training_shift=(dict(parameter=training_shift[0], severity=training_shift[1])
                                         if training_shift else None),
                         bank_dir=str(directory), bank_file=bank["file"],
                         bank_sha256=bank["sha256"], bank_seed=bank["seed"],
                         bank_condition=bank["condition"]))

    for directory, bank in [(nominal_bank, nominal_row)] + [
            (shifted_bank, shifted_rows[shift]) for shift in sorted(shifted_rows)]:
        add(nominal / "model.pt", nominal_sha, "Frozen", 0, 0, None, directory, bank)
    for task in queue["tasks"]:
        shift = task["parameter"], task["severity"]
        if task["experiment"] != "e2-shifted" or shift not in p4a.REPRESENTATIVE_SHIFTS:
            continue
        child = p4a.child_path(p3root, queue, task)
        if p4a.completed_child(child, task, nominal_sha) is None:
            raise ValueError(f"P3 run is incomplete: {child}")
        for step in SNAPSHOTS:
            snapshot = child / f"snapshot-{step:07d}.pt"
            sha = p4a.file_sha(snapshot)
            for directory, bank in ((nominal_bank, nominal_row),
                                    (shifted_bank, shifted_rows[shift])):
                add(snapshot, sha, task["method"], task["seed"], step, shift,
                    directory, bank)
    if len(jobs) != 195 or len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError(f"Expected 195 distinct P5-A jobs, found {len(jobs)}")
    return jobs
